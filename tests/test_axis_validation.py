import numpy as np
import pytest
import torch

from axial_core import AxialReconstructor
from benchmarks.axis_validation import config_for, generate, predict


@pytest.mark.parametrize("case", ["ar", "covariates", "panel"])
@pytest.mark.parametrize("mode", ["full", "removed", "shuffled"])
def test_axis_rolling_never_uses_hidden_truth_or_future_values_and_masks(case, mode):
    model = AxialReconstructor(config_for(case)).eval()
    values = torch.tensor(generate(case, 123, 100), dtype=torch.float32)
    hidden = np.zeros(100, dtype=bool)
    hidden[60:68] = True
    expected = predict(model, values, hidden, [60, 63], case, mode)
    changed = values.clone()
    changed[hidden, 0] = float("nan")
    changed[64:] = 10000
    changed_mask = hidden.copy()
    changed_mask[64:] = ~changed_mask[64:]
    np.testing.assert_array_equal(
        expected, predict(model, changed, changed_mask, [60, 63], case, mode)
    )


@pytest.mark.parametrize("case", ["covariates", "panel"])
def test_removed_auxiliary_values_cannot_influence_predictions(case):
    model = AxialReconstructor(config_for(case)).eval()
    values = torch.tensor(generate(case, 123, 100), dtype=torch.float32)
    hidden = np.zeros(100, dtype=bool)
    hidden[60:68] = True
    expected = predict(model, values, hidden, [60, 63], case, "removed")
    values[:, 1:] = float("nan")
    np.testing.assert_array_equal(
        expected, predict(model, values, hidden, [60, 63], case, "removed")
    )
