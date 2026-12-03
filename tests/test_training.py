from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch.utils.data import DataLoader

from axial_core import (
    AxialConfig,
    AxialReconstructor,
    FeatureStandardizer,
    MaskSampler,
    TimeSeries,
    WindowDataset,
    evaluate,
    impute_series,
    load_checkpoint,
    masked_loss,
    save_checkpoint,
    train_epoch,
)


@pytest.mark.parametrize("mode", ["element", "block", "trajectory", "mixed"])
def test_sampler_reproducible_nonempty_and_respects_eligibility(mode):
    eligible = torch.zeros(3, 2, 8, 4, dtype=torch.bool)
    eligible[0, 0, 2, 1] = True
    eligible[1, :, 1:7, :2] = True
    sampler = MaskSampler(mode=mode, ratio=0.5)
    a = sampler(eligible, time_dim=2, generator=torch.Generator().manual_seed(17))
    b = sampler(eligible, time_dim=2, generator=torch.Generator().manual_seed(17))
    assert torch.equal(a, b) and not (a & ~eligible).any()
    assert a[0].any() and a[1].any() and not a[2].any()
    assert not MaskSampler(ratio=0)(eligible, time_dim=2).any()


def test_selected_losses_ignore_nan_and_have_correct_gradients():
    predicted = torch.tensor([1.0, 5.0, float("nan")], requires_grad=True)
    truth = torch.tensor([3.0, 2.0, float("nan")])
    mask = torch.tensor([True, True, False])
    loss = masked_loss(predicted, truth, mask)
    assert float(loss.detach()) == 6.5
    loss.backward()
    torch.testing.assert_close(predicted.grad, torch.tensor([-2.0, 3.0, 0.0]))
    assert masked_loss(predicted, truth, mask, kind="mae") == 2.5
    assert masked_loss(predicted, truth, mask, kind="huber") == 2.0
    with pytest.raises(ValueError, match="at least one"):
        masked_loss(predicted, truth, torch.zeros_like(mask))


def tiny_model():
    return AxialReconstructor(
        AxialConfig(
            d_model=12, n_heads=3, depth=1, ff_dim=24, dropout=0, vocab_sizes={"feature": 2}
        )
    )


def test_training_never_uses_reserved_targets():
    torch.manual_seed(8)
    series = TimeSeries(torch.randn(10, 2))
    held = torch.zeros_like(series.observed_mask)
    held[3:6, 0] = True
    hidden, held = series.holdout(held)
    changed = hidden.values.clone()
    changed[held] = 99999
    second = replace(hidden, values=changed)
    model = tiny_model()
    other = deepcopy(model)
    for m, data in ((model, hidden), (other, second)):
        batches = DataLoader(WindowDataset(data, 6, target_mask=held), batch_size=2)
        train_epoch(
            m,
            batches,
            torch.optim.Adam(m.parameters(), lr=0.001),
            generator=torch.Generator().manual_seed(3),
        )
    for a, b in zip(model.parameters(), other.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_end_to_end_learning_holdout_checkpoint_and_unique_cell_imputation(tmp_path):
    torch.manual_seed(42)
    # Two predictable trajectories; holdout values never enter the fit statistics.
    t = torch.linspace(0, 2, 24)
    series = TimeSeries(torch.stack((t.sin() + 2, t.cos() - 1), dim=-1))
    holdout = torch.zeros_like(series.observed_mask)
    holdout[5::5] = True
    hidden, targets = series.holdout(holdout)
    scaler = FeatureStandardizer().fit(hidden.values, hidden.observed_mask)
    scaled = replace(hidden, values=scaler.transform(hidden.values))
    loader = DataLoader(WindowDataset(scaled, 24, target_mask=targets), batch_size=1)
    model = tiny_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    initial = evaluate(model, loader).loss
    generator = torch.Generator().manual_seed(11)
    for _ in range(65):
        train_epoch(
            model,
            loader,
            optimizer,
            sampler=MaskSampler(ratio=0.3, mode="element"),
            generator=generator,
        )
    final = evaluate(model, loader).loss
    assert final < initial * 0.5
    assert model.training  # evaluation restores caller's mode
    prediction = impute_series(model, scaled, window_size=24)
    assert model.training
    torch.testing.assert_close(
        prediction[scaled.observed_mask], scaled.values[scaled.observed_mask], rtol=0, atol=0
    )
    assert torch.isfinite(prediction).all()
    metadata = {"features": ["signal_a", "signal_b"], "time_unit": "step"}
    path = tmp_path / "bundle.pt"
    save_checkpoint(path, model, scaler=scaler, metadata=metadata)
    restored, restored_scaler, restored_metadata = load_checkpoint(path)
    torch.testing.assert_close(impute_series(restored, scaled, window_size=24), prediction)
    torch.testing.assert_close(restored_scaler.mean, scaler.mean)
    assert restored_metadata == metadata
    with pytest.raises(FileExistsError):
        save_checkpoint(path, model)


def test_inference_covers_short_series_tail_and_excludes_structural_cells():
    model = tiny_model()
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.fill_(7)
    series = TimeSeries(
        torch.tensor([[1.0, float("nan")], [float("nan"), float("nan")], [2.0, 3.0]]),
        valid_mask=torch.tensor([[True, True], [True, False], [True, True]]),
    )
    for length, stride in ((2, 2), (10, 1)):
        output = impute_series(model, series, window_size=length, stride=stride)
        torch.testing.assert_close(
            output, torch.tensor([[1.0, 7.0], [7.0, float("nan")], [2.0, 3.0]]), equal_nan=True
        )


def test_evaluation_weights_target_cells_and_restores_mode_on_error():
    model = tiny_model().train()
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
    series = TimeSeries(torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]))
    mask = torch.tensor([[True, False], [False, False], [True, True], [True, True]])
    hidden, targets = series.holdout(mask)
    loader = DataLoader(WindowDataset(hidden, 2, stride=2, target_mask=targets), batch_size=1)
    metrics = evaluate(model, loader)
    assert metrics.target_count == 5
    assert metrics.loss == pytest.approx(float(series.values[mask].square().mean()))
    with pytest.raises(ValueError, match="no targets"):
        evaluate(model, DataLoader(WindowDataset(series, 2), batch_size=1))
    assert model.training


def test_train_empty_batches_do_not_step_optimizer():
    model = tiny_model()
    data = TimeSeries(torch.full((4, 2), float("nan")))
    optimizer = torch.optim.AdamW(model.parameters())
    before = deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="no eligible"):
        train_epoch(model, DataLoader(WindowDataset(data, 4)), optimizer)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], atol=0, rtol=0)


def test_row_checkpoint_double_precision_and_embedding_identity(tmp_path):
    config = AxialConfig(
        axes=("entity", "time", "feature"),
        tokenization="row",
        num_features=2,
        attention_axes=("time", "entity"),
        schedule="stacked",
        d_model=9,
        n_heads=3,
        depth=1,
        dropout=0,
        vocab_sizes={"entity": 4, "feature": 3},
    )
    model = AxialReconstructor(config).double().eval()
    x = torch.randn(2, 2, 4, 2, dtype=torch.float64)
    ids = {"entity": torch.tensor([3, 1]), "feature": torch.tensor([2, 0])}
    expected = model(x, axis_ids=ids)
    path = tmp_path / "row.pt"
    save_checkpoint(path, model)
    loaded, _, _ = load_checkpoint(path)
    assert next(loaded.parameters()).dtype == torch.float64
    torch.testing.assert_close(loaded(x, axis_ids=ids), expected, atol=0, rtol=0)


def test_custom_training_batches_cannot_expose_reserved_targets():
    model = tiny_model()
    sample = next(iter(DataLoader(WindowDataset(TimeSeries(torch.ones(4, 2)), 4))))
    sample["target_mask"].fill_(True)
    with pytest.raises(ValueError, match="hidden from training"):
        train_epoch(model, [sample], torch.optim.Adam(model.parameters()))
