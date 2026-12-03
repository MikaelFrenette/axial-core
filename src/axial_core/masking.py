"""Reproducible element, temporal-block and whole-trajectory masking."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MaskSampler:
    """Mask visible cells only, never padding or reserved validation targets.

    In element mode ratio is the cell sampling probability. In other modes it
    is the fraction of nonempty trajectories selected per example. Mixed mode
    chooses a temporal block or full trajectory once per example, as in the
    original model. A positive ratio guarantees a target for nonempty examples.
    Pass a torch.Generator on the same device as eligible for repeatable draws.
    """

    ratio: float = 0.15
    mode: str = "mixed"
    min_span: int = 2
    max_span: int = 8
    block_probability: float = 0.625

    def __post_init__(self):
        if not 0 <= self.ratio <= 1 or not 0 <= self.block_probability <= 1:
            raise ValueError("probabilities must be in [0, 1]")
        if self.mode not in {"element", "block", "trajectory", "mixed"}:
            raise ValueError("unknown masking mode")
        if self.min_span < 1 or self.max_span < self.min_span:
            raise ValueError("require 1 <= min_span <= max_span")

    def __call__(self, eligible, *, time_dim: int, generator=None):
        if eligible.dtype != torch.bool or eligible.ndim < 3:
            raise ValueError("eligible must be a boolean batched time-series grid")
        if not 1 <= time_dim < eligible.ndim or any(n == 0 for n in eligible.shape):
            raise ValueError("time_dim must name a nonempty non-batch axis")
        if generator is not None and torch.device(generator.device) != eligible.device:
            raise ValueError("generator and eligible must be on the same device")
        moved = eligible.movedim(time_dim, -1)
        batch, length = moved.shape[0], moved.shape[-1]
        trajectories = moved.reshape(batch, -1, length)
        result = torch.zeros_like(trajectories)
        if self.ratio == 0:
            return torch.zeros_like(eligible)

        def randint(low, high):
            return int(torch.randint(low, high, (), generator=generator, device=eligible.device))

        for b in range(batch):
            candidates = trajectories[b].any(-1).nonzero().flatten()
            if candidates.numel() == 0:
                continue
            if self.mode == "element":
                result[b] = trajectories[b] & (
                    torch.rand(trajectories[b].shape, device=eligible.device, generator=generator)
                    < self.ratio
                )
                if not result[b].any():
                    cells = trajectories[b].nonzero()
                    row, time = cells[randint(0, len(cells))]
                    result[b, row, time] = True
                continue
            count = max(1, math.ceil(len(candidates) * self.ratio))
            selected = candidates[
                torch.randperm(len(candidates), device=eligible.device, generator=generator)[:count]
            ]
            block = self.mode == "block" or (
                self.mode == "mixed"
                and float(torch.rand((), device=eligible.device, generator=generator))
                < self.block_probability
            )
            for row in selected:
                if not block:
                    result[b, row] = trajectories[b, row]
                    continue
                span = randint(min(length, self.min_span), min(length, self.max_span) + 1)
                observed_times = trajectories[b, row].nonzero().flatten()
                anchor = int(observed_times[randint(0, len(observed_times))])
                start = randint(max(0, anchor - span + 1), min(anchor, length - span) + 1)
                result[b, row, start : start + span] = trajectories[b, row, start : start + span]
        return result.reshape(moved.shape).movedim(-1, time_dim)
