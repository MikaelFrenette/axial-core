"""Generic CSV reconstruction example with chronological validation and train-only scaling."""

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
    WindowDataset,
    chronological_split,
    impute_series,
    masked_loss,
    save_checkpoint,
    train_epoch,
)
from axial_core.tables import read_csv, to_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--time", required=True)
    parser.add_argument("--features", nargs="+", required=True)
    parser.add_argument("--entity")
    parser.add_argument("--time-kind", choices=["datetime", "numeric"], default="datetime")
    parser.add_argument(
        "--time-scale",
        type=float,
        default=86400,
        help="seconds per position unit for datetime; numeric units otherwise",
    )
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--causal",
        action="store_true",
        help="past and same-time inputs only; not an automatic forecasting setup",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/csv-run"))
    args = parser.parse_args()
    if not 0 < args.train_fraction < 1 or min(args.epochs, args.window, args.batch_size) < 1:
        parser.error(
            "positive epochs/window/batch-size and train-fraction between 0 and 1 required"
        )
    if args.output.exists():
        parser.error("output path already exists; choose a new run directory")
    torch.manual_seed(42)
    torch.set_num_threads(1)
    series = read_csv(
        args.csv,
        time_column=args.time,
        entity_column=args.entity,
        feature_columns=args.features,
        time_kind=args.time_kind,
        time_scale=args.time_scale,
    )
    train, val = chronological_split(series, int(series.values.shape[-2] * args.train_fraction))
    scaler = FeatureStandardizer().fit(train.values, train.observed_mask)
    train, val = (replace(s, values=scaler.transform(s.values)) for s in (train, val))
    target_mask = MaskSampler(mode="element", ratio=0.2)(
        val.observed_mask[None],
        time_dim=len(series.axes) - 1,
        generator=torch.Generator().manual_seed(123),
    )[0]
    val, target_mask = val.holdout(target_mask)
    model = AxialReconstructor(
        AxialConfig(
            axes=series.axes,
            vocab_sizes={"feature": len(args.features)},
            causal=args.causal,
            d_model=32,
            n_heads=4,
            depth=2,
            ff_dim=64,
        )
    ).to(args.device)
    loader = DataLoader(
        WindowDataset(train, args.window),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(44),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    mask_rng = torch.Generator().manual_seed(45)
    for epoch in range(args.epochs):
        metrics = train_epoch(model, loader, optimizer, generator=mask_rng)
        predicted = impute_series(model, val, window_size=args.window, batch_size=args.batch_size)
        score = masked_loss(predicted, val.values, target_mask)
        print(f"epoch={epoch + 1} train_mse={metrics.loss:.6f} heldout_cell_mse={float(score):.6f}")
    save_checkpoint(
        args.output / "model.pt",
        model,
        scaler=scaler,
        metadata={
            "labels": series.labels,
            "time_column": args.time,
            "entity_column": args.entity,
            "feature_columns": args.features,
            "time_kind": args.time_kind,
            "time_scale": args.time_scale,
            "position_origin": series.labels["time"][0],
            "window_size": args.window,
            "train_stop": int(series.values.shape[-2] * args.train_fraction),
        },
    )
    scaled = replace(series, values=scaler.transform(series.values))
    filled = scaler.inverse_transform(
        impute_series(model, scaled, window_size=args.window, batch_size=args.batch_size)
    )
    # Preserve original values bit-for-bit even through the scaling round trip.
    filled = torch.where(series.observed_mask, series.values, filled)
    to_frame(series, filled, time_column=args.time, entity_column=args.entity or "entity").to_csv(
        args.output / "imputed.csv", index=False
    )
    print(f"Saved model and imputed grid to {args.output}")


if __name__ == "__main__":
    main()
