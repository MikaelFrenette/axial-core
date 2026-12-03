"""Small training primitives; caller owns optimizer, scheduling and experiment policy."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .masking import MaskSampler


def masked_loss(prediction, target, mask, *, kind="mse", delta=1.0, reduction="mean"):
    """Select BEFORE arithmetic so NaNs outside targets never contaminate gradients."""
    if prediction.shape != target.shape or mask.shape != target.shape or mask.dtype != torch.bool:
        raise ValueError("prediction, target and boolean mask must have the same shape")
    if not mask.any():
        raise ValueError("loss requires at least one target")
    predicted, truth = prediction[mask], target[mask]
    if not torch.isfinite(predicted).all() or not torch.isfinite(truth).all():
        raise ValueError("selected predictions and targets must be finite")
    if kind == "mse":
        loss = (predicted - truth).square()
    elif kind == "mae":
        loss = (predicted - truth).abs()
    elif kind == "huber":
        if not math.isfinite(delta) or delta <= 0:
            raise ValueError("Huber delta must be positive and finite")
        loss = F.huber_loss(predicted, truth, reduction="none", delta=delta)
    else:
        raise ValueError("kind must be mse, mae or huber")
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError("reduction must be mean or sum")


def _to_device(batch, device):
    return {
        key: (_to_device(value, device) if isinstance(value, dict) else value.to(device))
        for key, value in batch.items()
    }


def model_inputs(batch, config):
    return {
        "values": batch["values"],
        "observed_mask": batch["observed_mask"],
        "valid_mask": batch["valid_mask"],
        "positions": batch["positions"],
        "axis_ids": {
            axis: ids
            for axis, ids in batch.get("axis_ids", {}).items()
            if axis in config.vocab_sizes
        },
    }


@dataclass(frozen=True)
class EpochMetrics:
    loss: float
    target_count: int
    steps: int
    skipped_batches: int


def train_epoch(
    model, batches, optimizer, *, sampler=None, generator=None, kind="mse", delta=1.0, grad_clip=1.0
):
    """Train one epoch; report a target-cell-weighted loss and skip empty batches.

    Mask draws use the input batch device, before transfer to the model device.
    A supplied generator must match that device (usually CPU). No implicit
    validation split, scaler fit, scheduler step, file write or mode switch to
    causal attention occurs here. Model config owns causality in every phase.
    """
    if grad_clip is not None and (not math.isfinite(grad_clip) or grad_clip <= 0):
        raise ValueError("grad_clip must be positive and finite")
    sampler = sampler or MaskSampler()
    model.train()
    total, count, steps, skipped = 0.0, 0, 0, 0
    for batch in batches:
        eligible = batch["observed_mask"] & batch["valid_mask"]
        if "target_mask" in batch:
            if (batch["target_mask"] & batch["observed_mask"]).any():
                raise ValueError("reserved evaluation targets must be hidden from training input")
            eligible = eligible & ~batch["target_mask"]
        hidden = sampler(
            eligible,
            time_dim=model.config.axes.index(model.config.time_axis) + 1,
            generator=generator,
        )
        n = int(hidden.sum())
        if n == 0:
            skipped += 1
            continue
        device = next(model.parameters()).device
        batch = _to_device(batch, device)
        hidden = hidden.to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(**model_inputs(batch, model.config), hide_mask=hidden)
        loss = masked_loss(prediction, batch["values"], hidden, kind=kind, delta=delta)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            float("inf") if grad_clip is None else grad_clip,
            error_if_nonfinite=True,
        )
        optimizer.step()
        total += float(loss.detach()) * n
        count += n
        steps += 1
    if count == 0:
        raise ValueError("epoch contained no eligible reconstruction targets")
    return EpochMetrics(total / count, count, steps, skipped)


def evaluate(model, batches, *, kind="mse", delta=1.0):
    """Evaluate explicit held-out targets, without changing attention policy.

    Metrics weight target occurrences, so overlapping windows count a cell more
    than once. For unique-cell evaluation, use impute_series and masked_loss on
    its merged predictions instead. Model training/eval state is restored.
    """
    was_training = model.training
    model.eval()
    total, count, steps, skipped = 0.0, 0, 0, 0
    try:
        with torch.inference_mode():
            for batch in batches:
                batch = _to_device(batch, next(model.parameters()).device)
                mask = batch["target_mask"]
                n = int(mask.sum())
                if not n:
                    skipped += 1
                    continue
                if (mask & (~batch["valid_mask"] | batch["observed_mask"])).any():
                    raise ValueError("evaluation targets must be valid and hidden")
                prediction = model(**model_inputs(batch, model.config))
                total += float(
                    masked_loss(
                        prediction, batch["values"], mask, kind=kind, delta=delta, reduction="sum"
                    )
                )
                count += n
                steps += 1
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("evaluation contained no targets")
    return EpochMetrics(total / count, count, steps, skipped)
