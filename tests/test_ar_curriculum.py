import numpy as np
import pytest
import torch

from axial_core import AxialConfig, AxialReconstructor
from benchmarks.ar_curriculum import ar_baseline, generate_ar, rolling_predict, training_mask


def test_progressive_tail_horizons_and_attention_policy():
    for step, maximum in ((2, 1), (26, 2), (52, 4), (100, 8)):
        mask, causal = training_mask(
            "mixed_curriculum", step, 100, 64, 32, torch.Generator().manual_seed(1)
        )
        assert causal
        lengths = mask.sum(dim=1).flatten()
        assert lengths.min() >= 1 and lengths.max() <= maximum
        assert not mask[:, 0].any() and mask[:, -1].all()
        for row in mask[:, :, 0]:
            first = int(row.nonzero()[0])
            assert row[first:].all()
    gap, causal = training_mask(
        "mixed_curriculum", 51, 100, 64, 32, torch.Generator().manual_seed(1)
    )
    assert not causal
    assert not gap[:, 0].any() and not gap[:, -1].any()
    assert ((gap.sum(1) >= 1) & (gap.sum(1) <= 2)).all()


def test_fixed_and_progressive_mix_match_at_final_stage_with_same_rng():
    for step in (81, 82):
        a, policy_a = training_mask(
            "mixed_fixed", step, 100, 16, 32, torch.Generator().manual_seed(4)
        )
        b, policy_b = training_mask(
            "mixed_curriculum", step, 100, 16, 32, torch.Generator().manual_seed(4)
        )
        assert torch.equal(a, b) and policy_a == policy_b


def test_longer_run_preserves_original_curriculum_stream_and_final_stage():
    old_rng = torch.Generator().manual_seed(42)
    extended_rng = torch.Generator().manual_seed(42)
    for step in range(1, 101):
        a, ca = training_mask("mixed_curriculum", step, 100, 4, 32, old_rng)
        b, cb = training_mask(
            "mixed_curriculum", step, 200, 4, 32, extended_rng, curriculum_steps=100
        )
        assert torch.equal(a, b) and ca == cb
    for step in (101, 102, 199, 200):
        a, ca = training_mask("mixed_fixed", step, 200, 16, 32, torch.Generator().manual_seed(4))
        b, cb = training_mask(
            "mixed_curriculum",
            step,
            200,
            16,
            32,
            torch.Generator().manual_seed(4),
            curriculum_steps=100,
        )
        assert torch.equal(a, b) and ca == cb


def test_rolling_pipeline_ignores_future_values_masks_and_hidden_truth():
    model = AxialReconstructor(
        AxialConfig(d_model=8, n_heads=2, depth=2, dropout=0.0, causal=False)
    ).eval()
    values = torch.tensor(generate_ar(100, 7), dtype=torch.float32)
    hidden = np.zeros(100, dtype=bool)
    hidden[60:68] = True
    indices = np.array([60, 61, 63])
    expected = rolling_predict(model, values, hidden, indices)
    altered = values.clone()
    altered[hidden] = float("nan")
    altered[64:] = 1000
    changed_mask = hidden.copy()
    changed_mask[64:] = ~changed_mask[64:]
    np.testing.assert_array_equal(expected, rolling_predict(model, altered, changed_mask, indices))


def test_explicit_causal_override_applies_to_every_layer():
    model = AxialReconstructor(
        AxialConfig(
            axes=("entity", "time", "feature"),
            d_model=8,
            n_heads=2,
            depth=2,
            dropout=0.0,
            causal=False,
        )
    ).eval()
    values = torch.randn(1, 2, 8, 2)
    changed = values.clone()
    changed[:, :, 4:] += 100
    torch.testing.assert_close(
        model(values, causal=True)[:, :, :4],
        model(changed, causal=True)[:, :, :4],
        atol=1e-6,
        rtol=1e-6,
    )
    with pytest.raises(TypeError, match="boolean"):
        model(values, causal="yes")


def test_ar_baseline_uses_last_observed_past_and_correct_horizon():
    values = np.array([1.0, 2.0, 999.0, 888.0, -5.0])
    hidden = np.array([False, False, True, True, False])
    prediction, horizons = ar_baseline(values, hidden, [2, 3], 0.85)
    np.testing.assert_allclose(prediction, [2 * 0.85, 2 * 0.85**2])
    np.testing.assert_array_equal(horizons, [1, 2])
