"""In-memory time-series grids, lazy windows and chronological splitting."""

from dataclasses import dataclass, field, replace

import numpy as np
import torch
from torch.utils.data import Dataset


def window_starts(length: int, window_size: int, stride: int = 1):
    """Cover a sequence, including its tail; short sequences form one window."""
    if min(length, window_size, stride) < 1 or stride > window_size:
        raise ValueError("require positive length/window/stride and stride <= window_size")
    last = max(0, length - window_size)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


@dataclass
class TimeSeries:
    """An unbatched (time, feature) or (entity, time, feature) CPU grid.

    ``valid_mask=False`` means structural absence or padding, supplied explicitly.
    All-NaN trajectories remain valid missing data by default. ``observed_mask``
    controls visibility; finite but unobserved values may be held-out targets.
    ``axis_ids`` are stable IDs for embeddings, independent of grid order.
    Values and metadata are cloned at construction; datasets slice them lazily.
    """

    values: torch.Tensor
    observed_mask: torch.Tensor | None = None
    valid_mask: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    axis_ids: dict[str, torch.Tensor] = field(default_factory=dict)
    labels: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self):
        raw = (
            self.values
            if torch.is_tensor(self.values)
            else torch.from_numpy(np.array(self.values, copy=True))
        )
        if raw.is_complex():
            raise ValueError("complex-valued data is not supported")
        self.values = raw.detach().to(device="cpu", dtype=torch.float32).clone()
        if self.values.ndim not in (2, 3) or any(n < 1 for n in self.values.shape):
            raise ValueError("values must have shape (T,F) or (E,T,F), all dimensions positive")
        self.valid_mask = self._mask(
            self.valid_mask, torch.ones_like(self.values, dtype=torch.bool)
        )
        self.observed_mask = self._mask(
            self.observed_mask, torch.isfinite(self.values) & self.valid_mask
        )
        if (self.observed_mask & ~self.valid_mask).any():
            raise ValueError("observed cells must be valid")
        if not torch.isfinite(self.values[self.observed_mask]).all():
            raise ValueError("observed cells must be finite")
        length = self.values.shape[-2]
        self.positions = (
            torch.arange(length, dtype=torch.float32)
            if self.positions is None
            else torch.as_tensor(self.positions, dtype=torch.float32).detach().cpu().clone()
        )
        if self.positions.shape != (length,) or not torch.isfinite(self.positions).all():
            raise ValueError("positions must be finite and match the time dimension")
        if (self.positions[1:] <= self.positions[:-1]).any():
            raise ValueError("positions must be strictly increasing")
        self.axis_ids = dict(self.axis_ids)
        self.labels = {a: tuple(labels) for a, labels in self.labels.items()}
        for axis, ids in self.axis_ids.items():
            if axis not in self.axes or axis == "time":
                raise ValueError("axis_ids must name feature or entity axes present in the data")
            ids = torch.as_tensor(ids)
            if ids.dtype != torch.long or ids.shape != (self.values.shape[self.axes.index(axis)],):
                raise ValueError("axis IDs must be an int64 vector matching the axis")
            if (ids < 0).any():
                raise ValueError("axis IDs must be nonnegative")
            self.axis_ids[axis] = ids.detach().cpu().clone()
        for axis, labels in self.labels.items():
            if axis not in self.axes or len(labels) != self.values.shape[self.axes.index(axis)]:
                raise ValueError("labels must match their axis")
            if len(set(labels)) != len(labels):
                raise ValueError("axis labels must be unique")

    def _mask(self, mask, default):
        if mask is None:
            return default
        mask = torch.as_tensor(mask)
        if mask.dtype != torch.bool or mask.shape != self.values.shape:
            raise ValueError("masks must be boolean and match values")
        return mask.detach().cpu().clone()

    @property
    def axes(self):
        return ("time", "feature") if self.values.ndim == 2 else ("entity", "time", "feature")

    def time_slice(self, start: int, stop: int):
        length = self.values.shape[-2]
        if not 0 <= start < stop <= length:
            raise ValueError("require 0 <= start < stop <= time length")
        labels = dict(self.labels)
        if "time" in labels:
            labels["time"] = labels["time"][start:stop]
        return replace(
            self,
            values=self.values[..., start:stop, :],
            observed_mask=self.observed_mask[..., start:stop, :],
            valid_mask=self.valid_mask[..., start:stop, :],
            positions=self.positions[start:stop],
            labels=labels,
        )

    def holdout(self, mask):
        """Hide cells globally before windowing. Return data and explicit targets."""
        mask = self._mask(mask, None)
        if mask is None or not mask.any() or (mask & ~self.observed_mask).any():
            raise ValueError("holdout must select at least one observed cell only")
        return replace(self, observed_mask=self.observed_mask & ~mask), mask


def chronological_split(series: TimeSeries, train_stop: int, *, gap: int = 0):
    """Split raw time points BEFORE making windows; no timestamps are shared."""
    length = series.values.shape[-2]
    if gap < 0 or not 0 < train_stop < length - gap:
        raise ValueError("split must leave nonempty train/validation sets and a nonnegative gap")
    return series.time_slice(0, train_stop), series.time_slice(train_stop + gap, length)


class WindowDataset(Dataset):
    """Slice windows on demand; no materialization of overlapping copies.

    For evaluation, ``target_mask`` selects held-out ground truth, which must
    already be hidden in ``series.observed_mask``. During training the trainer
    samples reconstruction targets only from visible observations.
    """

    def __init__(self, series: TimeSeries, window_size: int, *, stride: int = 1, target_mask=None):
        self.series = series
        self.window_size = window_size
        self.starts = window_starts(series.values.shape[-2], window_size, stride)
        self.target_mask = series._mask(target_mask, torch.zeros_like(series.valid_mask))
        if (self.target_mask & (~series.valid_mask | series.observed_mask)).any():
            raise ValueError("evaluation targets must be valid and hidden from input")
        if not torch.isfinite(series.values[self.target_mask]).all():
            raise ValueError("evaluation targets must have finite ground truth")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        stop = start + self.window_size
        return {
            "values": self.series.values[..., start:stop, :],
            "observed_mask": self.series.observed_mask[..., start:stop, :],
            "valid_mask": self.series.valid_mask[..., start:stop, :],
            "target_mask": self.target_mask[..., start:stop, :],
            "positions": self.series.positions[start:stop],
            "axis_ids": self.series.axis_ids,
        }
