"""Window aggregation that preserves observations and excludes structural absence."""

import torch
from torch.utils.data import DataLoader

from .data import TimeSeries, WindowDataset
from .training import _to_device, model_inputs


def impute_series(
    model, series: TimeSeries, *, window_size: int, stride: int = 1, batch_size: int = 16
):
    """Return a CPU tensor in the input's units (apply a fitted scaler externally).

    Windows use the series' absolute positions and stable axis IDs. Short series
    are supported. Uniform averaging merges every covered window. Observations
    are copied exactly; invalid cells remain NaN. Causal models never see future
    values within any window, but may use visible covariates at the same time.
    """
    if tuple(model.config.axes) != series.axes:
        raise ValueError("model axes and series layout must match")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    dataset = WindowDataset(series, window_size, stride=stride)
    sums = torch.zeros_like(series.values, dtype=torch.float64)
    counts = torch.zeros_like(series.values, dtype=torch.long)
    was_training = model.training
    model.eval()
    offset = 0
    try:
        with torch.inference_mode():
            for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
                batch = _to_device(batch, next(model.parameters()).device)
                predictions = model(**model_inputs(batch, model.config)).cpu()
                for prediction in predictions:
                    start = dataset.starts[offset]
                    stop = start + prediction.shape[-2]
                    valid = series.valid_mask[..., start:stop, :]
                    if not torch.isfinite(prediction[valid]).all():
                        raise FloatingPointError("non-finite predictions")
                    sums[..., start:stop, :] += torch.where(valid, prediction.double(), 0.0)
                    counts[..., start:stop, :] += valid.long()
                    offset += 1
    finally:
        model.train(was_training)
    if (series.valid_mask & (counts == 0)).any():
        raise RuntimeError("some valid cells were not covered by inference windows")
    predicted = (sums / counts.clamp_min(1)).to(series.values.dtype)
    output = torch.where(series.observed_mask, series.values, predicted)
    return torch.where(series.valid_mask, output, float("nan"))
