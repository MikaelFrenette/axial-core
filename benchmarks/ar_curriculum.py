"""Single-series AR curriculum ablation with strictly past-only later-period evaluation."""

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from axial_core import AxialConfig, AxialReconstructor, MaskSampler, masked_loss, save_checkpoint

ARMS = ("original_mix", "short_gaps", "tail_only", "mixed_fixed", "mixed_curriculum")


def generate_ar(length, seed, phi=0.85):
    rng = np.random.default_rng(seed)
    x = np.empty(length)
    x[0] = rng.normal()
    for t in range(1, length):
        x[t] = phi * x[t - 1] + np.sqrt(1 - phi**2) * rng.normal()
    return x


def masks_for_segment(length, start, stop, seed):
    rng = np.random.default_rng(seed)
    random = np.zeros(length, dtype=bool)
    random[start:stop] = rng.random(stop - start) < 0.2
    blocks = np.zeros(length, dtype=bool)
    for offset in range(start + 16, stop - 7, 32):
        blocks[offset : offset + 8] = True
    return {"random_cells": random, "blocks8": blocks}


def training_mask(
    arm, step, total_steps, batch, window, generator, *, curriculum_steps=None, eligible=None
):
    """Propose gaps/tails, then restrict targets to known, valid, non-reserved cells.

    ``eligible`` is a CPU boolean (batch, window, 1) tensor, normally
    observed_mask & valid_mask & ~reserved_targets for the target channel.
    An empty result is allowed: callers must skip the update, not invent labels.
    Omission retains the fully observed synthetic benchmark behavior.
    """
    if eligible is not None and (
        eligible.dtype != torch.bool
        or eligible.shape != (batch, window, 1)
        or eligible.device.type != "cpu"
    ):
        raise ValueError("eligible must be a CPU boolean tensor shaped (batch, window, 1)")
    hidden, causal = _training_mask_proposal(
        arm, step, total_steps, batch, window, generator, curriculum_steps=curriculum_steps
    )
    return (hidden if eligible is None else hidden & eligible), causal


def _training_mask_proposal(
    arm, step, total_steps, batch, window, generator, *, curriculum_steps=None
):
    """Sample the original curriculum geometry independently of availability."""
    if arm not in ARMS:
        raise ValueError("unknown curriculum arm")
    if window <= 8 or step < 1 or step > total_steps:
        raise ValueError("window must exceed 8, and step must be within the run")
    schedule_steps = total_steps if curriculum_steps is None else curriculum_steps
    if schedule_steps < 1:
        raise ValueError("curriculum_steps must be positive")
    if arm == "original_mix":
        mode = ("element", "block", "trajectory")[(step - 1) % 3]
        return MaskSampler(ratio=0.25, mode=mode, min_span=4, max_span=8)(
            torch.ones(batch, window, 1, dtype=torch.bool), time_dim=1, generator=generator
        ), False
    tail = arm == "tail_only" or (arm in {"mixed_fixed", "mixed_curriculum"} and step % 2 == 0)
    hidden = torch.zeros(batch, window, 1, dtype=torch.bool)
    if tail:
        stage = min(3, (step - 1) * 4 // schedule_steps)
        max_horizon = (1, 2, 4, 8)[stage] if arm == "mixed_curriculum" else 8
        lengths = torch.randint(1, max_horizon + 1, (batch,), generator=generator)
        for b, length in enumerate(lengths):
            hidden[b, window - int(length) :, 0] = True
        # Future-tail tasks use causal attention, matching deployment.
        return hidden, True
    for b in range(batch):
        length = int(torch.randint(1, 3, (), generator=generator))
        start = int(torch.randint(1, window - length, (), generator=generator))
        hidden[b, start : start + length, 0] = True
    # Only historical training-window interior gaps can look in both directions.
    return hidden, False


def rolling_predict(model, values, hidden, indices, window=32):
    """Each row ends at its target time; future values/masks are never supplied.

    Values are already scaled using training statistics. No hidden predictions
    are fed back as observations. Model default and explicit override are causal.
    """
    if any(t < window - 1 or t >= len(values) for t in indices):
        raise ValueError("every target needs a full past-only context window")
    model.eval()
    result = np.empty(len(indices), dtype=np.float64)
    with torch.inference_mode():
        for offset in range(0, len(indices), 128):
            selected = indices[offset : offset + 128]
            x = torch.stack([values[t - window + 1 : t + 1] for t in selected])[..., None]
            unavailable = torch.tensor(
                np.stack([hidden[t - window + 1 : t + 1] for t in selected])
            )[..., None]
            unavailable[:, -1] = True
            output = model(x, observed_mask=~unavailable, causal=True)
            result[offset : offset + len(selected)] = output[:, -1, 0].numpy()
    return result


def ar_baseline(values, hidden, indices, coefficient, intercept=0.0):
    result, horizons = [], []
    for t in indices:
        previous = t - 1
        while previous >= 0 and hidden[previous]:
            previous -= 1
        if previous < 0:
            raise ValueError("no past observation")
        h = t - previous
        prediction = values[previous]
        for _ in range(h):
            prediction = intercept + coefficient * prediction
        result.append(prediction)
        horizons.append(h)
    return np.asarray(result), np.asarray(horizons)


def validation_score(model, scaled, masks, start, stop, window):
    scores = []
    for hidden in masks.values():
        indices = np.flatnonzero(
            hidden & (np.arange(len(hidden)) >= start) & (np.arange(len(hidden)) < stop)
        )
        prediction = rolling_predict(model, scaled, hidden, indices, window)
        scores.append(np.mean((prediction - scaled[indices].numpy()) ** 2))
    return float(np.mean(scores))


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/ar-curriculum-causal-v1"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument(
        "--curriculum-steps",
        type=int,
        help="Duration of horizon progression; defaults to total steps",
    )
    args = parser.parse_args()
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("positive steps and unique seeds required")
    if args.curriculum_steps is not None and args.curriculum_steps < 1:
        parser.error("curriculum-steps must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = {
        "process": "x_t=0.85*x_(t-1)+sqrt(1-0.85^2)*N(0,1); stationary x_0; one variable",
        "seeds": args.seeds,
        "split_lengths": [1024, 256, 256],
        "steps": args.steps,
        "curriculum_steps": args.steps if args.curriculum_steps is None else args.curriculum_steps,
        "window": 32,
        "batch_size": 16,
        "lr": 0.002,
        "weight_decay": 0.001,
        "arms": list(ARMS),
        "checkpoint_selection": "mean causal validation NMSE across random cells and 8-step blocks, every 200 updates",
        "attention_policy": "historical training interior gaps: bidirectional; training tails: causal; validation/test: causal AND physical prefix truncation",
        "deployment": "online patching: prior timestamps' visible observations are available; future observations and hidden truth never supplied",
        "training_data": "same 1024 points per seed, same initialized parameters and random window stream across arms",
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "source_hashes": {
            p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__).relative_to(Path.cwd()),
                *sorted(Path("src/axial_core").glob("*.py")),
            ]
        },
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rows, logs = [], []
    for seed in args.seeds:
        values = generate_ar(1536, seed)
        mean, scale = float(values[:1024].mean()), float(values[:1024].std())
        scaled = torch.tensor((values - mean) / scale, dtype=torch.float32)
        validation = masks_for_segment(len(values), 1024, 1280, seed + 30000)
        test = masks_for_segment(len(values), 1280, 1536, seed + 40000)
        # Retain artificial validation missingness when using validation history for test.
        test = {name: mask | validation[name] for name, mask in test.items()}
        folder = args.output / str(seed)
        folder.mkdir()
        artifacts = {
            "values": values,
            "mean": mean,
            "scale": scale,
            **{f"val_{k}": v for k, v in validation.items()},
            **{f"test_{k}": v for k, v in test.items()},
        }
        design = np.column_stack([values[:1023], np.ones(1023)])
        coefficient, intercept = np.linalg.lstsq(design, values[1:1024], rcond=None)[0]
        for scenario, hidden in test.items():
            indices = np.flatnonzero(hidden & (np.arange(1536) >= 1280))
            for name, a, b in (
                ("known_ar", 0.85, 0.0),
                ("fitted_ar", coefficient, intercept),
                ("persistence", 1.0, 0.0),
            ):
                prediction, horizon = ar_baseline(values, hidden, indices, a, b)
                artifacts[f"{name}_{scenario}"] = prediction
                rows.append(
                    {
                        "seed": seed,
                        "model": name,
                        "scenario": scenario,
                        "nmse": float(np.mean(((prediction - values[indices]) / scale) ** 2)),
                        "targets": len(indices),
                    }
                )
            artifacts[f"indices_{scenario}"], artifacts[f"horizon_{scenario}"] = indices, horizon
            prediction = np.full(len(indices), mean)
            artifacts[f"train_mean_{scenario}"] = prediction
            rows.append(
                {
                    "seed": seed,
                    "model": "train_mean",
                    "scenario": scenario,
                    "nmse": float(np.mean(((prediction - values[indices]) / scale) ** 2)),
                    "targets": len(indices),
                }
            )
        for arm in ARMS:
            torch.manual_seed(seed + 10000)
            model = AxialReconstructor(
                AxialConfig(
                    tokenization="row",
                    num_features=1,
                    d_model=24,
                    n_heads=4,
                    depth=1,
                    ff_dim=48,
                    dropout=0.0,
                    causal=True,
                )
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
            window_rng = torch.Generator().manual_seed(seed + 20000)
            mask_rng = torch.Generator().manual_seed(seed + 21000)
            best, best_state, best_step, history = float("inf"), None, 0, []
            started = time.perf_counter()
            for step in range(1, args.steps + 1):
                model.train()
                starts = torch.randint(0, 1024 - 32 + 1, (16,), generator=window_rng)
                x = torch.stack([scaled[s : s + 32] for s in starts])[..., None]
                hidden, causal = training_mask(
                    arm, step, args.steps, 16, 32, mask_rng, curriculum_steps=args.curriculum_steps
                )
                optimizer.zero_grad(set_to_none=True)
                output = model(x, observed_mask=~hidden, causal=causal)
                loss = masked_loss(output, x, hidden)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                if step % 200 == 0 or step == args.steps:
                    val_loss = validation_score(model, scaled, validation, 1024, 1280, 32)
                    history.append(
                        {
                            "step": step,
                            "validation_nmse": val_loss,
                            "train_batch_mse": float(loss.detach()),
                        }
                    )
                    if val_loss < best:
                        best, best_step = val_loss, step
                        best_state = {
                            key: value.detach().clone() for key, value in model.state_dict().items()
                        }
            model.load_state_dict(best_state)
            model.eval()
            elapsed = time.perf_counter() - started
            save_checkpoint(
                folder / f"{arm}.pt",
                model,
                metadata={
                    "arm": arm,
                    "seed": seed,
                    "mean": mean,
                    "scale": scale,
                    "selected_step": best_step,
                    "deployment": "causal rolling prefix only",
                },
            )
            logs.append(
                {
                    "seed": seed,
                    "model": arm,
                    "selected_step": best_step,
                    "validation_nmse": best,
                    "seconds": elapsed,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "history": history,
                }
            )
            for scenario, hidden in test.items():
                indices = artifacts[f"indices_{scenario}"]
                prediction = rolling_predict(model, scaled, hidden, indices) * scale + mean
                artifacts[f"{arm}_{scenario}"] = prediction
                rows.append(
                    {
                        "seed": seed,
                        "model": arm,
                        "scenario": scenario,
                        "nmse": float(np.mean(((prediction - values[indices]) / scale) ** 2)),
                        "targets": len(indices),
                    }
                )
            # Operational no-future-value test, using a target in the test period.
            hidden = test["blocks8"]
            target = int(artifacts["indices_blocks8"][0])
            altered = scaled.clone()
            altered[target + 1 :] = 10000
            a = rolling_predict(model, scaled, hidden, np.array([target]))
            b = rolling_predict(model, altered, hidden, np.array([target]))
            np.testing.assert_array_equal(a, b)
            print(
                f"seed={seed} {arm}: val={best:.4f} checkpoint={best_step} seconds={elapsed:.1f}; future-invariance PASS",
                flush=True,
            )
        np.savez_compressed(folder / "artifacts.npz", **artifacts)
        write_rows(args.output / "scores.csv", rows)
        (args.output / "training.json").write_text(json.dumps(logs, indent=2))
    print(f"Completed {len(logs)} fits; results: {args.output}", flush=True)


if __name__ == "__main__":
    main()
