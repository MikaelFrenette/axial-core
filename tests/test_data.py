import numpy as np
import pandas as pd
import pytest
import torch

from axial_core import FeatureStandardizer, TimeSeries, WindowDataset, chronological_split
from axial_core.tables import from_frame, read_csv, to_frame


def test_split_before_windows_is_disjoint_and_windows_are_lazy():
    series = TimeSeries(torch.arange(60).reshape(20, 3))
    train, val = chronological_split(series, 11, gap=2)
    a, b = WindowDataset(train, 4, stride=3), WindowDataset(val, 4, stride=3)
    assert a.starts == [0, 3, 6, 7]
    assert max(torch.cat([a[i]["positions"] for i in range(len(a))])) < min(
        torch.cat([b[i]["positions"] for i in range(len(b))])
    )
    assert a[0]["values"].untyped_storage().data_ptr() == train.values.untyped_storage().data_ptr()
    assert len(WindowDataset(series.time_slice(0, 2), 8)) == 1


def test_global_holdout_is_hidden_in_every_overlapping_window_and_scaler():
    series = TimeSeries(torch.arange(24).reshape(8, 3))
    holdout = torch.zeros_like(series.values, dtype=torch.bool)
    holdout[3, 1] = True
    hidden, targets = series.holdout(holdout)
    dataset = WindowDataset(hidden, 5, target_mask=targets)
    for batch in dataset:
        assert not (batch["target_mask"] & batch["observed_mask"]).any()
    scaler = FeatureStandardizer().fit(hidden.values, hidden.observed_mask)
    changed = hidden.values.clone()
    changed[holdout] = 1e20
    other = FeatureStandardizer().fit(changed, hidden.observed_mask)
    torch.testing.assert_close(scaler.mean, other.mean)
    torch.testing.assert_close(scaler.scale, other.scale)


def test_scaler_roundtrip_constant_missing_feature_and_state():
    x = torch.tensor([[1.0, 7.0], [3.0, 7.0], [float("nan"), 7.0]])
    scaler = FeatureStandardizer().fit(x, torch.isfinite(x))
    assert scaler.scale[1] == 1
    torch.testing.assert_close(scaler.inverse_transform(scaler.transform(x)), x, equal_nan=True)
    other = FeatureStandardizer.from_state_dict(scaler.state_dict())
    torch.testing.assert_close(scaler.transform(x), other.transform(x), equal_nan=True)
    with pytest.raises(ValueError, match="every feature"):
        FeatureStandardizer().fit(x, torch.zeros_like(x, dtype=torch.bool))


def test_explicit_structure_and_numpy_input():
    series = TimeSeries(np.array([[1, np.nan], [2, np.nan]], dtype=float))
    assert series.valid_mask.all()  # all-missing is not automatically structural
    assert not series.observed_mask[:, 1].any()
    with pytest.raises(ValueError, match="boolean"):
        TimeSeries(series.values, valid_mask=np.ones((2, 2)))
    with pytest.raises(ValueError, match="hidden"):
        WindowDataset(series, 2, target_mask=series.observed_mask)


def test_dataframe_intraday_panel_missing_rows_and_roundtrip(tmp_path):
    frame = pd.DataFrame(
        {
            "machine": ["b", "a", "a"],
            "stamp": ["2025-01-01 12:30", "2025-01-01 12:00", "2025-01-01 12:30"],
            "temperature": [4.0, 2.0, np.nan],
            "pressure": [10.0, 11.0, 12.0],
        }
    )
    kwargs = dict(
        time_column="stamp",
        entity_column="machine",
        feature_columns=["temperature", "pressure"],
        time_scale=60,
    )
    series = from_frame(frame, **kwargs)
    assert series.values.shape == (2, 2, 2)
    torch.testing.assert_close(series.positions, torch.tensor([0.0, 30.0]))
    assert series.valid_mask.all()
    invalid_rows = from_frame(frame, missing_rows="invalid", **kwargs)
    assert not invalid_rows.valid_mask[1, 0].any()
    assert invalid_rows.valid_mask[0, 1].all()
    exported = to_frame(series, time_column="stamp", entity_column="machine")
    restored = from_frame(exported, **kwargs)
    torch.testing.assert_close(restored.values, series.values, equal_nan=True)
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    torch.testing.assert_close(read_csv(path, **kwargs).values, series.values, equal_nan=True)


def test_table_schema_errors_are_explicit():
    frame = pd.DataFrame({"t": [1, 1], "v": [3, 4]})
    with pytest.raises(ValueError, match="duplicate"):
        from_frame(frame, time_column="t", feature_columns=["v"], time_kind="numeric", time_scale=1)
    with pytest.raises(ValueError, match="missing columns"):
        from_frame(frame, time_column="t", feature_columns=["missing"])
    single = from_frame(
        pd.DataFrame({"t": [2.0, 5.0], "v": [3.0, 8.0]}),
        time_column="t",
        feature_columns=["v"],
        time_kind="numeric",
        time_scale=1,
    )
    assert single.axes == ("time", "feature")
    torch.testing.assert_close(single.positions, torch.tensor([0.0, 3.0]))
