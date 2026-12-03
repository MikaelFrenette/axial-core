"""Show saved-model reconstructions on training and unseen test data."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch

from .processes import defined_processes
from .run_defined import build_model, predict

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/defined-processes-v1"))
    parser.add_argument("--legacy-source", type=Path, default=Path("../axial-timeseries"))
    parser.add_argument(
        "--output", type=Path, default=Path("docs/benchmarks/defined-processes-v1/train-test")
    )
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    titles = {
        "independent_ar": "Independent AR — feature 0 (coefficient 0.85)",
        "coupled_var": "Coupled VAR — feature 0",
        "factor_panel": "Shared-factor panel — entity 0, feature 0",
        "white_noise": "White noise — feature 0 (negative control)",
    }
    styles = [
        ("legacy", "Old Axial", "#9259ac"),
        ("row", "New row", "#2476bc"),
        ("cell", "New cell", "#169f73"),
    ]
    for name, process in defined_processes().items():
        folder = args.run / f"{name}-{args.seed}"
        data = np.load(folder / "data.npz")
        mean, scale = data["train_mean"], data["train_scale"]
        models = {}
        for key, _, _ in styles:
            model = build_model(
                key,
                process.entities,
                process.features,
                args.seed + 10000,
                args.legacy_source.resolve(),
            )
            model.load_state_dict(
                torch.load(folder / f"{key}.pt", map_location="cpu", weights_only=True)
            )
            models[key] = model.eval()
        fig, axes = plt.subplots(2, 1, figsize=(12, 6.8), sharey=True, constrained_layout=True)
        artifacts = {}
        for axis, split, start in zip(
            axes,
            ("TRAIN — previously seen during fitting", "TEST — never used for fitting"),
            (0, 256),
        ):
            values = data["values"][:, start : start + 64]
            hidden = np.zeros(values.shape, dtype=bool)
            hidden[0, 16:24, 0] = True
            hidden[0, 40:48, 0] = True
            mask = hidden[0, :, 0]
            t = np.arange(start, start + 64)
            axis.plot(
                t, values[0, :, 0], color="#444444", linewidth=1.6, label="Ground truth", zorder=2
            )
            axis.scatter(
                t[~mask],
                values[0, ~mask, 0],
                color="#444444",
                s=12,
                label="Visible values",
                zorder=3,
            )
            for left, right in ((16, 24), (40, 48)):
                axis.axvspan(
                    start + left - 0.5,
                    start + right - 0.5,
                    color="#f6cf78",
                    alpha=0.35,
                    label="Hidden from model" if left == 16 else None,
                    zorder=0,
                )
            x = torch.tensor((values - mean) / scale, dtype=torch.float32)
            for key, label, color in styles:
                predictions = (
                    predict(models[key], key, x, torch.from_numpy(hidden)).numpy() * scale + mean
                )
                # Only show predictions where inputs are genuinely hidden.
                axis.plot(
                    t,
                    np.where(mask, predictions[0, :, 0], np.nan),
                    color=color,
                    linewidth=2.3,
                    marker="o",
                    markersize=3,
                    label=label,
                    zorder=4,
                )
                artifacts[f"{start}_{key}"] = predictions
            artifacts[f"{start}_truth"], artifacts[f"{start}_hidden"] = values, hidden
            axis.set_title(split, loc="left", fontsize=11, fontweight="bold")
            axis.set_xlabel("Time index")
            axis.set_ylabel("Value")
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=0.15)
        fig.suptitle(
            titles[name]
            + f"\nSeed {args.seed} · same saved checkpoints · other features/entities remain visible",
            fontsize=14,
        )
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
        fig.savefig(args.output / f"{name}.png", dpi=150)
        plt.close(fig)
        np.savez_compressed(args.output / f"{name}.npz", **artifacts)
        print(args.output / f"{name}.png")
    (args.output / "README.md").write_text(
        "# Train/test reconstruction plots\n\n"
        f"Seed {args.seed}, entity 0/feature 0 for every process; no example selected by score. "
        "Training segment 0–63 was part of fitting; test segment 256–319 was not. "
        "The validation-selected saved checkpoints are reused without retraining.\n\n"
        "Two eight-step gaps (local indices 16–23 and 40–47) hide only the displayed "
        "trajectory; all other inputs remain visible. These are new diagnostic masks, "
        "not the masks used for the published benchmark scores. Training reconstructions "
        "are in-sample diagnostics and must not be interpreted as generalization results. "
        "Attention is bidirectional: these are imputations, not forecasts. "
        "Colored lines show hidden-cell predictions only, without copying truth into them.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
