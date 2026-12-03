import pytest
import torch

from axial_core import AxialConfig, AxialReconstructor, AxisAttention


def make_model(
    *, panel=False, tokenization="cell", causal=False, schedule="interleaved", dropout=0.0
):
    return AxialReconstructor(
        AxialConfig(
            axes=("entity", "time", "feature") if panel else ("time", "feature"),
            attention_axes=("time", "entity") if panel and tokenization == "row" else None,
            d_model=12,
            n_heads=3,
            depth=2,
            ff_dim=20,
            dropout=dropout,
            causal=causal,
            schedule=schedule,
            tokenization=tokenization,
            num_features=3 if tokenization == "row" else None,
            vocab_sizes={"feature": 5},
        )
    )


@pytest.mark.parametrize("panel", [False, True])
@pytest.mark.parametrize("tokenization", ["cell", "row"])
@pytest.mark.parametrize("schedule", ["interleaved", "stacked"])
def test_causal_future_invariance(panel, tokenization, schedule):
    torch.manual_seed(3)
    model = make_model(
        panel=panel, tokenization=tokenization, causal=True, schedule=schedule
    ).eval()
    x = torch.randn((2, 2, 7, 3) if panel else (2, 7, 3))
    changed = x.clone()
    changed[..., 4:, :] += 100
    with torch.no_grad():
        torch.testing.assert_close(
            model(x)[..., :4, :], model(changed)[..., :4, :], atol=1e-6, rtol=1e-6
        )
    assert model(x).shape == x.shape


@pytest.mark.parametrize("tokenization", ["cell", "row"])
def test_hidden_truth_missing_fill_and_structural_values_cannot_leak(tokenization):
    model = make_model(panel=True, tokenization=tokenization).eval()
    x = torch.randn(2, 2, 5, 3)
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[:, 1, :, 2] = False
    observed = valid.clone()
    observed[:, 0, 1, 0] = False
    hide = torch.zeros_like(valid)
    hide[:, 0, 2, 1] = True
    changed = x.clone()
    changed[~observed | hide] = float("nan")
    out = model(x, observed_mask=observed, valid_mask=valid, hide_mask=hide)
    altered = model(changed, observed_mask=observed, valid_mask=valid, hide_mask=hide)
    torch.testing.assert_close(out, altered)
    assert (out[~valid] == 0).all()
    # A synthetic holdout and a natural missing value have identical encoding.
    natural = model(x, observed_mask=observed & ~hide, valid_mask=valid)
    torch.testing.assert_close(out, natural)
    out.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_empty_axes_and_padding_are_safe_and_cannot_affect_real_cells():
    model = make_model(panel=True, causal=True).eval()
    x = torch.randn(1, 1, 4, 3)
    padded = torch.cat((x, torch.full_like(x, float("nan"))), dim=1)
    valid = torch.ones_like(padded, dtype=torch.bool)
    valid[:, 1] = False
    out = model(padded, valid_mask=valid)
    torch.testing.assert_close(model(x), out[:, :1], atol=1e-6, rtol=1e-6)
    entirely_invalid = model(
        torch.full_like(padded, float("nan")), valid_mask=torch.zeros_like(valid)
    )
    assert torch.isfinite(entirely_invalid).all() and (entirely_invalid == 0).all()
    entirely_invalid.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_cell_mode_supports_subsets_and_permutations_with_stable_ids():
    torch.manual_seed(4)
    model = make_model(panel=True).eval()
    x = torch.randn(2, 3, 5, 3)
    order = torch.tensor([2, 0, 1])
    y = model(x)
    shuffled = model(x[..., order], axis_ids={"feature": order})
    torch.testing.assert_close(y[..., order], shuffled, atol=1e-6, rtol=1e-6)
    entity_order = torch.tensor([1, 2, 0])
    torch.testing.assert_close(y[:, entity_order], model(x[:, entity_order]), atol=1e-6, rtol=1e-6)
    assert model(x[..., :2]).shape == (2, 3, 5, 2)


def test_axis_attention_matches_manual_softmax_on_nontrivial_axis():
    torch.manual_seed(7)
    layer = AxisAttention(6, 2, 9).double().eval()
    x = torch.randn(2, 3, 4, 6, dtype=torch.float64)
    valid = torch.ones(2, 3, 4, dtype=torch.bool)
    valid[:, 1, 2] = False
    expected = torch.zeros_like(x)
    for batch in range(2):
        for t in range(4):
            ok = valid[batch, :, t]
            h = torch.where(ok[:, None], x[batch, :, t], 0.0)
            q, k, v = layer.qkv(layer.norm1(h)).reshape(3, 3, 2, 3).permute(1, 2, 0, 3).unbind(0)
            scores = q @ k.transpose(-1, -2) / (3**0.5)
            scores = scores.masked_fill(~ok[None, None, :], float("-inf"))
            attention = (scores.softmax(-1) @ v).transpose(0, 1).reshape(3, 6)
            h = h + layer.projection(attention)
            h = h + layer.ff(layer.norm2(h))
            expected[batch, :, t] = torch.where(ok[:, None], h, 0.0)
    torch.testing.assert_close(layer(x, valid, axis=0), expected, atol=1e-10, rtol=1e-10)


def test_odd_dimensions_irregular_positions_and_eval_dropout():
    model = AxialReconstructor(AxialConfig(d_model=9, n_heads=3, dropout=0.5)).eval()
    x = torch.randn(2, 4, 2)
    positions = torch.tensor([0.0, 0.1, 3.0, 20.0])
    torch.testing.assert_close(model(x, positions=positions), model(x, positions=positions))
    assert not torch.allclose(model(x, positions=positions), model(x))
    with pytest.raises(ValueError, match="increasing"):
        model(x, positions=positions.flip(0))


def test_no_cross_batch_mixing_and_independent_initialization():
    model = make_model().eval()
    x = torch.randn(2, 4, 3)
    y = model(x)
    x[1] += 50
    torch.testing.assert_close(y[0], model(x)[0])
    assert not torch.equal(model.layers[0].qkv.weight, model.layers[2].qkv.weight)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"d_model": 7, "n_heads": 2},
        {"depth": 0},
        {"dropout": float("nan")},
        {"axes": ("feature",)},
        {"attention_axes": ("time",)},
        {"vocab_sizes": {"time": 2}},
        {"tokenization": "row"},
        {"num_features": 2},
        {"schedule": "unknown"},
    ],
)
def test_invalid_config_fails_early(kwargs):
    with pytest.raises((ValueError, TypeError)):
        AxialConfig(**kwargs)


def test_invalid_input_contracts():
    model = make_model()
    x = torch.randn(1, 3, 3)
    with pytest.raises(ValueError, match="boolean"):
        model(x, observed_mask=torch.ones_like(x))
    with pytest.raises(ValueError, match="finite"):
        model(x.fill_(float("nan")), observed_mask=torch.ones_like(x, dtype=torch.bool))
    with pytest.raises(ValueError, match="vocabulary"):
        model(torch.zeros_like(x), axis_ids={"feature": torch.tensor([0, 1, 8])})


def test_arbitrary_axis_names_order_and_time_position():
    model = AxialReconstructor(
        AxialConfig(
            axes=("training", "channel", "time"),
            vocab_sizes={"training": 2},
            d_model=8,
            n_heads=2,
            depth=1,
            causal=True,
            dropout=0,
        )
    ).eval()
    x = torch.randn(1, 2, 3, 5)
    changed = x.clone()
    changed[..., 3:] += 200
    torch.testing.assert_close(model(x)[..., :3], model(changed)[..., :3])


def test_causal_policy_is_independent_of_future_missingness():
    model = make_model(panel=True, causal=True).eval()
    x = torch.randn(1, 2, 6, 3)
    original = model(x)
    observed = torch.ones_like(x, dtype=torch.bool)
    observed[..., 3:, :] = False
    torch.testing.assert_close(original[..., :3, :], model(x, observed_mask=observed)[..., :3, :])
