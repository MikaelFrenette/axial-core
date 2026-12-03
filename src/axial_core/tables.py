"""Optional pandas/CSV adapters. No country, frequency or feature-name conventions."""

from pathlib import Path

import numpy as np
import torch

from .data import TimeSeries


def from_frame(
    frame,
    *,
    time_column: str,
    feature_columns,
    entity_column: str | None = None,
    time_kind: str = "datetime",
    time_scale: float = 86400.0,
    missing_rows: str = "missing",
):
    """Convert wide rows to a sorted, aligned grid without duplicate aggregation.

    Datetime positions are elapsed seconds/time_scale from the first timestamp;
    numeric positions are (time-first)/time_scale. Use time_scale=1 for numeric
    steps. Datetimes are normalized to UTC without discarding intraday precision.
    Unrepresented entity/time rows are missing by default, or invalid if requested.
    Explicit NaN values in represented rows always remain valid missing values.
    """
    import pandas as pd

    features = tuple(feature_columns)
    if not features or len(set(features)) != len(features):
        raise ValueError("provide unique, explicit feature_columns")
    if time_column in features or entity_column in features or entity_column == time_column:
        raise ValueError("time, entity and feature columns must be distinct")
    if not frame.columns.is_unique:
        raise ValueError("duplicate dataframe columns are ambiguous")
    required = [time_column, *features] + ([] if entity_column is None else [entity_column])
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if frame.empty or not np.isfinite(time_scale) or time_scale <= 0:
        raise ValueError("need nonempty rows and positive finite time_scale")
    if missing_rows not in {"missing", "invalid"}:
        raise ValueError("missing_rows must be missing or invalid")
    working = frame.loc[:, required].copy()
    if time_kind == "datetime":
        working[time_column] = pd.to_datetime(working[time_column], errors="raise", utc=True)
    elif time_kind == "numeric":
        working[time_column] = pd.to_numeric(working[time_column], errors="raise")
        if not np.isfinite(working[time_column]).all():
            raise ValueError("numeric times must be finite")
    else:
        raise ValueError("time_kind must be datetime or numeric")
    if working[time_column].isna().any():
        raise ValueError("time labels may not be missing")
    keys = [time_column] if entity_column is None else [entity_column, time_column]
    if entity_column is not None:
        if working[entity_column].isna().any():
            raise ValueError("entity labels may not be missing")
        original = working[entity_column].nunique()
        working[entity_column] = working[entity_column].astype(str)
        if working[entity_column].nunique() != original:
            raise ValueError("entity labels collide when converted to strings")
    if working.duplicated(keys).any():
        raise ValueError("duplicate entity/time rows; aggregate explicitly before conversion")
    for feature in features:
        working[feature] = pd.to_numeric(working[feature], errors="raise")
        if np.isinf(working[feature].to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError("feature values may contain NaN, but not infinity")
    times = pd.Index(working[time_column].unique()).sort_values()
    if time_kind == "datetime":
        positions = (times - times[0]).total_seconds().to_numpy() / time_scale
        time_labels = tuple(t.isoformat() for t in times)
    else:
        positions = (times.to_numpy(dtype=float) - float(times[0])) / time_scale
        time_labels = tuple(str(t) for t in times)
    labels = {"time": time_labels, "feature": features}
    if entity_column is None:
        indexed = working.set_index(time_column)
        values = indexed.reindex(times)[list(features)].to_numpy(dtype=np.float32, na_value=np.nan)
        valid = np.ones_like(values, dtype=bool)
    else:
        entities = tuple(sorted(working[entity_column].unique()))
        labels["entity"] = entities
        grid = pd.MultiIndex.from_product([entities, times], names=[entity_column, time_column])
        indexed = working.set_index([entity_column, time_column])
        values = indexed.reindex(grid)[list(features)].to_numpy(dtype=np.float32, na_value=np.nan)
        values = values.reshape(len(entities), len(times), len(features))
        present = grid.isin(indexed.index).reshape(len(entities), len(times), 1)
        valid = (
            np.broadcast_to(present, values.shape).copy()
            if missing_rows == "invalid"
            else np.ones_like(values, dtype=bool)
        )
    return TimeSeries(values, valid_mask=valid, positions=positions, labels=labels)


def read_csv(path: str | Path, **kwargs):
    """Read a CSV through the explicit from_frame schema."""
    import pandas as pd

    return from_frame(pd.read_csv(path), **kwargs)


def to_frame(series: TimeSeries, values=None, *, time_column="time", entity_column="entity"):
    """Export the complete aligned grid, including originally absent rows."""
    import pandas as pd

    values = series.values if values is None else torch.as_tensor(values)
    if values.shape != series.values.shape:
        raise ValueError("export values must match the series shape")
    times = series.labels.get("time", tuple(str(float(p)) for p in series.positions))
    features = series.labels.get("feature", tuple(f"feature_{i}" for i in range(values.shape[-1])))
    if time_column in features or entity_column in features or time_column == entity_column:
        raise ValueError("export identifier names must not collide with features")
    if values.ndim == 2:
        index = pd.Index(times, name=time_column)
    else:
        entities = series.labels.get("entity", tuple(str(i) for i in range(values.shape[0])))
        index = pd.MultiIndex.from_product([entities, times], names=[entity_column, time_column])
    return pd.DataFrame(
        values.detach().cpu().numpy().reshape(-1, len(features)), index=index, columns=features
    ).reset_index()
