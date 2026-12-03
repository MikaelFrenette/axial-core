"""Real optimizer updates with natural missingness and structural absence."""

import pytest
import torch

from axial_core import AxialReconstructor, masked_loss
from benchmarks.ar_curriculum import ARMS, training_mask
from benchmarks.axis_validation import config_for, generate, pack, target


@pytest.mark.parametrize("arm", ARMS)
def test_curriculum_intersects_eligibility_without_changing_proposals(arm):
    eligible = torch.rand(4, 32, 1, generator=torch.Generator().manual_seed(8)) > 0.5
    eligible[0] = False
    for step in range(1, 21):
        proposal, policy = training_mask(arm, step, 20, 4, 32, torch.Generator().manual_seed(step))
        actual, actual_policy = training_mask(
            arm, step, 20, 4, 32, torch.Generator().manual_seed(step), eligible=eligible
        )
        assert torch.equal(actual, proposal & eligible)
        assert policy == actual_policy
        assert not actual[0].any()
        empty, _ = training_mask(
            arm,
            step,
            20,
            4,
            32,
            torch.Generator().manual_seed(step),
            eligible=torch.zeros_like(eligible),
        )
        assert not empty.any()


@pytest.mark.parametrize("case", ["ar", "covariates", "panel"])
def test_training_with_missing_targets_auxiliaries_and_structural_gaps(case):
    torch.manual_seed(17)
    model = AxialReconstructor(config_for(case))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    truth = torch.tensor(generate(case, 707, 128), dtype=torch.float32)
    x = torch.stack([truth[start : start + 32] for start in (0, 32, 64, 96)])
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[0, :8] = False  # Structural padding across all channels.
    valid[1, 12:16, 0] = False  # Target cells that do not exist.
    if x.shape[-1] > 1:
        valid[1, :, -1] = False  # Structurally absent feature/entity.
    observed = (torch.rand(x.shape) > 0.3) & valid
    observed[2] = False  # Entirely unavailable window: contributes no targets.
    if x.shape[-1] > 1:
        observed[3, :, 1:] = False  # Entire auxiliary histories unavailable.
    reserved = torch.zeros_like(observed)
    reserved[3, 10:14, 0] = observed[3, 10:14, 0]
    observed &= ~reserved
    values = x.clone()
    values[~observed] = float("nan")
    # Reserved truth can be stored but must never become a training label/input.
    values[reserved] = x[reserved]
    eligible = (observed & valid & ~reserved)[:, :, :1]
    rng = torch.Generator().manual_seed(9)
    updates = 0
    for step in range(1, 41):
        hidden, causal = training_mask(
            "mixed_curriculum", step, 40, 4, 32, rng, curriculum_steps=20, eligible=eligible
        )
        assert not (hidden & ~eligible).any()
        if not hidden.any():
            continue
        seen = observed.clone()
        seen[:, :, 0] &= ~hidden[:, :, 0]
        optimizer.zero_grad(set_to_none=True)
        output = model(
            pack(values, case),
            observed_mask=pack(seen, case),
            valid_mask=pack(valid, case),
            causal=causal,
        )
        assert torch.isfinite(output).all()
        loss = masked_loss(target(output, case), values[:, :, 0], hidden[:, :, 0])
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
        updates += 1
    assert updates > 0
    model.eval()
    with torch.no_grad():
        expected = model(
            pack(values, case),
            observed_mask=pack(observed, case),
            valid_mask=pack(valid, case),
            causal=True,
        )
        changed = values.clone()
        changed[~observed] = 9999
        actual = model(
            pack(changed, case),
            observed_mask=pack(observed, case),
            valid_mask=pack(valid, case),
            causal=True,
        )
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        changed[:, 24:] = 10000
        changed_seen, changed_valid = observed.clone(), valid.clone()
        changed_valid[:, 24:] = True
        changed_seen[:, 24:] = ~observed[:, 24:]
        actual = model(
            pack(changed, case),
            observed_mask=pack(changed_seen, case),
            valid_mask=pack(changed_valid, case),
            causal=True,
        )
        torch.testing.assert_close(
            target(expected, case)[:, :24], target(actual, case)[:, :24], atol=0, rtol=0
        )


def test_curriculum_rejects_malformed_eligibility():
    with pytest.raises(ValueError, match="eligible"):
        training_mask("mixed_curriculum", 1, 20, 4, 32, None, eligible=torch.ones(4, 32, 1))
