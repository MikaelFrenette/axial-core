import argparse
import json
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description="Reproduce legacy Axial API pitfalls")
    parser.add_argument(
        "--source", type=Path, required=True, help="Path to legacy axial-timeseries root"
    )
    args_cli = parser.parse_args()
    sys.path.insert(0, str(args_cli.source / "src"))
    from ts_bert.axial.loss import MaskedPanelMSELoss
    from ts_bert.axial.model import AxialReconstructionTransformer
    from ts_bert.panel.masking import PanelMaskScheduler

    result = {}
    kwargs = dict(
        country_vocab_size=2,
        feature_vocab_size=3,
        num_features=3,
        seq_proj_dim=6,
        country_embed_dim=6,
        name_embed_dim=6,
        model_dim=6,
        num_layers=2,
        num_heads=2,
        ff_dim=12,
        dropout=0.0,
        max_seq_len=8,
    )
    torch.manual_seed(1)
    m = AxialReconstructionTransformer(**kwargs).eval()
    x = torch.randn(1, 2, 4, 3)
    observed = torch.ones_like(x, dtype=torch.bool)
    observed[0, 0, 1, 1] = False
    args = dict(
        observed_mask=observed,
        structural_mask=torch.zeros_like(observed),
        country_ids=torch.tensor([[0, 1]]),
        feature_ids=torch.tensor([[0, 1, 2]]),
    )
    y = m(x, **args)
    x2 = x.clone()
    x2[~observed] = float("nan")
    result["unobserved_nan_reaches_output"] = not bool(torch.isfinite(m(x2, **args)).all())
    x2[~observed] = 1000
    result["unobserved_filler_changes_output_max_abs"] = float(
        (y - m(x2, **args)).abs().max().detach()
    )
    result["encoder_layers_start_identical"] = torch.equal(
        m.temporal_backbone.encoder.layers[0].self_attn.in_proj_weight,
        m.temporal_backbone.encoder.layers[1].self_attn.in_proj_weight,
    )
    try:
        AxialReconstructionTransformer(**(kwargs | dict(model_dim=9, num_heads=3)))
        result["odd_model_dimension_error"] = None
    except Exception as e:
        result["odd_model_dimension_error"] = type(e).__name__ + ": " + str(e)
    result["zero_ratio_still_masks"] = int(
        PanelMaskScheduler(country_feature_ratio=0)
        .sample_mask_with_result(
            observed_mask=torch.ones_like(observed),
            structural_mask=torch.zeros_like(observed),
            deterministic=True,
        )
        .reconstruct_mask.sum()
    )
    loss = MaskedPanelMSELoss(fail_on_empty_mask=False)(
        torch.ones(2, requires_grad=True), torch.ones(2), torch.zeros(2, dtype=torch.bool)
    )
    result["empty_allowed_loss_requires_grad"] = loss.requires_grad
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
