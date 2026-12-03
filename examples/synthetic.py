"""CPU quickstart: python examples/synthetic.py --layout panel --tokenization cell."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from axial_core import (
    AxialConfig,
    AxialReconstructor,
    FeatureStandardizer,
    MaskSampler,
    TimeSeries,
    WindowDataset,
    chronological_split,
    impute_series,
    load_checkpoint,
    masked_loss,
    save_checkpoint,
    train_epoch,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=["series", "panel"], default="series")
    parser.add_argument("--tokenization", choices=["cell", "row"], default="cell")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("outputs/synthetic.pt"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(23)
    t = torch.arange(96, dtype=torch.float32)
    values = torch.stack(
        (torch.sin(t / 8), torch.cos(t / 11), torch.sin(t / 8) + torch.cos(t / 11)), -1
    )
    if args.layout == "panel":
        values = torch.stack((values, values * 0.8 + 0.2, values * 1.1 - 0.1))
    missing = torch.rand_like(values) < 0.08
    values[missing] = float("nan")
    series = TimeSeries(values)
    train, validation = chronological_split(series, 64)
    scaler = FeatureStandardizer().fit(train.values, train.observed_mask)
    train = replace(train, values=scaler.transform(train.values))
    validation = replace(validation, values=scaler.transform(validation.values))
    sampler = MaskSampler(ratio=0.2, mode="element")
    targets = sampler(
        validation.observed_mask[None],
        time_dim=len(series.axes) - 1,
        generator=torch.Generator().manual_seed(100),
    )[0]
    validation, targets = validation.holdout(targets)
    config = AxialConfig(
        axes=series.axes,
        d_model=24,
        n_heads=4,
        depth=1,
        ff_dim=48,
        dropout=0,
        tokenization=args.tokenization,
        num_features=3 if args.tokenization == "row" else None,
        vocab_sizes={"feature": 3},
        attention_axes=("time", "entity")
        if args.layout == "panel" and args.tokenization == "row"
        else None,
    )
    model = AxialReconstructor(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loader = DataLoader(
        WindowDataset(train, 16, stride=8),
        batch_size=4,
        shuffle=True,
        generator=torch.Generator().manual_seed(40),
    )
    mask_rng = torch.Generator().manual_seed(41)
    for epoch in range(args.epochs):
        metrics = train_epoch(
            model, loader, optimizer, sampler=MaskSampler(ratio=0.25), generator=mask_rng
        )
        prediction = impute_series(model, validation, window_size=16, stride=8)
        score = masked_loss(prediction, validation.values, targets)
        print(f"epoch={epoch + 1} train_mse={metrics.loss:.4f} heldout_cell_mse={float(score):.4f}")
    save_checkpoint(
        args.output,
        model,
        scaler=scaler,
        metadata={
            "layout": args.layout,
            "features": ["signal_a", "signal_b", "signal_c"],
            "positions": "absolute synthetic step index",
            "window_size": 16,
        },
    )
    restored, _, _ = load_checkpoint(args.output)
    torch.testing.assert_close(
        impute_series(restored, validation, window_size=16, stride=8), prediction
    )
    print(f"Saved and verified {args.output}")


if __name__ == "__main__":
    main()
