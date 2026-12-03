import numpy as np
import torch

from benchmarks.processes import defined_processes, gaussian_conditional, holdouts, linear_fill
from benchmarks.run_defined import build_model, forward, predict, score


def test_process_covariances_obey_stationary_equation_and_are_positive():
    for process in defined_processes().values():
        sigma = process.stationary_covariance()
        np.testing.assert_allclose(
            sigma,
            process.transition @ sigma @ process.transition.T + process.innovation,
            atol=1e-11,
        )
        covariance = process.observation_covariance(5)
        np.testing.assert_allclose(covariance, covariance.T, atol=1e-12)
        assert np.linalg.eigvalsh(covariance).min() > 0
        a = process.sample(32, 17)
        np.testing.assert_array_equal(a, process.sample(32, 17))
        assert a.shape == (process.entities, 32, process.features)


def test_oracle_uses_only_visible_values_and_white_noise_has_no_signal():
    for process in defined_processes().values():
        values = process.sample(16, 3)
        mask = holdouts(values.shape, 4)["blocks"]
        covariance = process.observation_covariance(16)
        prediction = gaussian_conditional(values, mask, covariance)
        changed = values.copy()
        changed[mask] = np.nan
        np.testing.assert_allclose(prediction, gaussian_conditional(changed, mask, covariance))
        if process.name == "white_noise":
            np.testing.assert_allclose(prediction[mask], 0, atol=0)


def test_known_ar_bridge_matches_closed_form():
    process = defined_processes()["independent_ar"]
    values = np.zeros((1, 3, 4))
    values[0, 0, 0], values[0, 2, 0] = 1.0, 2.0
    hidden = np.zeros_like(values, dtype=bool)
    hidden[0, 1, 0] = True
    prediction = gaussian_conditional(values, hidden, process.observation_covariance(3))
    assert np.isclose(prediction[0, 1, 0], 0.85 / (1 + 0.85**2) * 3)


def test_baselines_do_not_read_hidden_truth_and_metrics_count_unique_targets():
    x = np.arange(32.0, dtype=float).reshape(1, 16, 2)
    mask = np.zeros_like(x, dtype=bool)
    mask[0, 3:8, 0] = True
    mean = np.array([[[1.0, 2.0]]])
    prediction = linear_fill(x, mask, mean)
    changed = x.copy()
    changed[mask] = 999
    np.testing.assert_allclose(prediction, linear_fill(changed, mask, mean))
    result = score(x + 2, x, mask, np.ones_like(mean) * 2)
    assert result == {"nmse": 1.0, "rmse": 2.0, "targets": 5}


def test_new_models_share_input_mask_contract_and_cover_sequence():
    for name in ("row", "cell"):
        model = build_model(name, 1, 4, 8, None).eval()
        values = torch.randn(2, 1, 24, 4)
        hidden = torch.rand_like(values) < 0.2
        expected = forward(model, name, values, hidden, training=False)
        values[hidden] = float("nan")
        torch.testing.assert_close(expected, forward(model, name, values, hidden, training=False))
        series = torch.randn(1, 31, 4)
        output = predict(model, name, series, torch.zeros_like(series, dtype=torch.bool))
        assert output.shape == series.shape and torch.isfinite(output).all()
