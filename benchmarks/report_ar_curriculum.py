"""Report the causal AR curriculum ablation without fitting or selecting any model."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import torch

from axial_core import load_checkpoint
from axial_core.data import window_starts

from .ar_curriculum import ARMS

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {
    "original_mix": "Previous mask mix",
    "short_gaps": "Short gaps only",
    "tail_only": "Causal tails only",
    "mixed_fixed": "Gap/tail: fixed horizons",
    "mixed_curriculum": "Gap/tail: progressive horizons",
    "fitted_ar": "Fitted AR(1)",
    "known_ar": "Known AR(1)",
    "persistence": "Last observation",
    "train_mean": "Training mean",
}
COLORS = ["#9863a7", "#b49a44", "#236fc0", "#44a8b3", "#15966d"]


def historical_predict(model, values, hidden, window=32):
    """Bidirectional reconstruction of a supplied training-only segment."""
    sums, counts = np.zeros(len(values)), np.zeros(len(values))
    with torch.inference_mode():
        for start in window_starts(len(values), window, stride=4):
            x = values[start : start + window][None, :, None]
            seen = torch.tensor(~hidden[start : start + window])[None, :, None]
            y = model(x, observed_mask=seen, causal=False)[0, :, 0].numpy()
            sums[start : start + len(y)] += y
            counts[start : start + len(y)] += 1
    return sums / counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/ar-curriculum-causal-v1"))
    parser.add_argument(
        "--output", type=Path, default=Path("docs/benchmarks/ar-curriculum-causal-v1")
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    manifest = json.loads((args.run / "manifest.json").read_text())
    seeds = manifest["seeds"]
    with (args.run / "scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["nmse"] = float(row["nmse"])
        row["seed"] = int(row["seed"])
    ordered = [*ARMS, "fitted_ar", "known_ar", "persistence", "train_mean"]
    summary = []
    for model in ordered:
        entry = {"model": model}
        for scenario in ("random_cells", "blocks8", "average"):
            samples = [
                np.mean(
                    [
                        r["nmse"]
                        for r in rows
                        if r["model"] == model
                        and r["seed"] == seed
                        and (scenario == "average" or r["scenario"] == scenario)
                    ]
                )
                for seed in seeds
            ]
            entry[f"{scenario}_mean"] = float(np.mean(samples))
            entry[f"{scenario}_std"] = float(np.std(samples, ddof=1))
        summary.append(entry)
    with (args.output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for filename in ("manifest.json", "scores.csv", "training.json"):
        shutil.copy2(args.run / filename, args.output / filename)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    bar_colors = COLORS + ["#dd7b26", "#333333", "#8e8e8e", "#c4c4c4"]
    for axis, scenario, title in zip(
        axes, ("random_cells", "blocks8"), ("Random missing cells", "Eight-step missing blocks")
    ):
        axis.barh(
            range(len(summary)),
            [r[f"{scenario}_mean"] for r in summary],
            color=bar_colors,
            xerr=[r[f"{scenario}_std"] for r in summary],
            capsize=3,
        )
        axis.set_yticks(range(len(summary)), [NAMES[r["model"]] for r in summary])
        axis.invert_yaxis()
        axis.set_title(title)
        axis.set_xlabel("Causal test NMSE (lower is better)")
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"AR(1), coefficient 0.85: strictly past-only later-period reconstruction\n{len(seeds)} seeds; identical model and {manifest['steps']:,} updates per training recipe",
        fontsize=13,
    )
    fig.savefig(args.output / "comparison.png", dpi=150)
    plt.close(fig)

    # First seed by protocol, never selected by reconstruction quality.
    seed = seeds[0]
    artifacts = np.load(args.run / str(seed) / "artifacts.npz")
    values, mean, scale = artifacts["values"], float(artifacts["mean"]), float(artifacts["scale"])
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    illustrated = ("original_mix", "tail_only", "mixed_curriculum")
    colors = (COLORS[0], COLORS[2], COLORS[4])
    training_values = values[256:320]
    train_hidden = np.zeros(64, dtype=bool)
    train_hidden[16:24] = train_hidden[48:56] = True
    for axis, start, title in zip(
        axes,
        (256, 1280),
        (
            "TRAIN — bidirectional historical reconstruction",
            "TEST — causal, past-only reconstruction",
        ),
    ):
        t = np.arange(start, start + 64)
        hidden = train_hidden if start == 256 else artifacts["test_blocks8"][start : start + 64]
        axis.plot(t, values[start : start + 64], color="#424242", lw=1.5, label="Ground truth")
        axis.scatter(t[~hidden], values[start : start + 64][~hidden], color="#424242", s=12)
        for left in (16, 48):
            axis.axvspan(start + left - 0.5, start + left + 7.5, color="#f6cf78", alpha=0.3)
        for model_name, color in zip(illustrated, colors):
            if start == 256:
                model, _, _ = load_checkpoint(args.run / str(seed) / f"{model_name}.pt")
                pred = (
                    historical_predict(
                        model,
                        torch.tensor((training_values - mean) / scale, dtype=torch.float32),
                        train_hidden,
                    )
                    * scale
                    + mean
                )
            else:
                pred = np.full(64, np.nan)
                indices = artifacts["indices_blocks8"]
                chosen = (indices >= start) & (indices < start + 64)
                pred[indices[chosen] - start] = artifacts[f"{model_name}_blocks8"][chosen]
            axis.plot(
                t,
                np.where(hidden, pred, np.nan),
                color=color,
                lw=2.1,
                marker="o",
                ms=2.5,
                label=NAMES[model_name],
            )
        if start == 1280:
            indices = artifacts["indices_blocks8"]
            chosen = (indices >= start) & (indices < start + 64)
            pred = np.full(64, np.nan)
            pred[indices[chosen] - start] = artifacts["fitted_ar_blocks8"][chosen]
            axis.plot(
                t, pred, color="#dd7b26", lw=2, linestyle="--", label="Fitted AR(1), past-only"
            )
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xlabel("Time index")
        axis.set_ylabel("Value")
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"Same validation-selected checkpoints, seed {seed}\nYellow = hidden targets; future context permitted only in the training panel",
        fontsize=13,
    )
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(args.output / "train-test.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    horizon_rows = []
    for model_name, color in zip([*ARMS, "fitted_ar", "known_ar"], [*COLORS, "#dd7b26", "#333333"]):
        by_horizon = []
        for h in range(1, 9):
            losses = []
            for seed in seeds:
                data = np.load(args.run / str(seed) / "artifacts.npz")
                which = data["horizon_blocks8"] == h
                truth = data["values"][data["indices_blocks8"]][which]
                losses.append(
                    np.mean(((data[f"{model_name}_blocks8"][which] - truth) / data["scale"]) ** 2)
                )
            by_horizon.append(float(np.mean(losses)))
            horizon_rows.append(
                {
                    "model": model_name,
                    "steps_since_last_observation": h,
                    "nmse_mean": float(np.mean(losses)),
                }
            )
        axis.plot(range(1, 9), by_horizon, color=color, marker="o", label=NAMES[model_name])
    axis.set(
        xlabel="Steps since last visible observation",
        ylabel="Causal test NMSE",
        title="Error within eight-step gaps (mean across three seeds)",
    )
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(ncol=2, fontsize=9)
    fig.savefig(args.output / "horizon-errors.png", dpi=150)
    plt.close(fig)
    (args.output / "horizon-errors.json").write_text(json.dumps(horizon_rows, indent=2))

    lines = [
        "# AR curriculum with causal later-period evaluation",
        "",
        f"Protocol: [temporal policy](../../TEMPORAL_POLICY.md). {len(seeds)} seeds, 1024/256/256 time-point splits; one AR(1) variable with coefficient 0.85; identical model and {manifest['steps']} updates per arm. Curriculum progression lasts {manifest.get('curriculum_steps', manifest['steps'])} updates.",
        "",
        "All validation and test predictions use causal attention and a physically truncated window ending at the target. No future values or future missingness indicators are supplied. Earlier visible test observations are available as time progresses: this is online patching, not a single fixed-origin forecast.",
        "",
        "## Test results",
        "",
        "Mean ± standard deviation across three seeds, lower is better. Average gives each masking scenario equal weight.",
        "",
        "| Recipe/reference | Random cells | Eight-step gaps | Average |",
        "| --- | ---: | ---: | ---: |",
    ]
    for result in summary:
        lines.append(
            "| "
            + NAMES[result["model"]]
            + " | "
            + " | ".join(
                f"{result[f'{s}_mean']:.3f} ± {result[f'{s}_std']:.3f}"
                for s in ("random_cells", "blocks8", "average")
            )
            + " |"
        )
    lines += [
        "",
        "![Comparison](comparison.png)",
        "",
        "## Reconstructions",
        "",
        "First seed, preselected training/test segments. Training panel uses newly hidden in-sample gaps and bidirectional attention; test panel uses saved causal predictions on the evaluation mask. Colored lines show hidden targets only.",
        "",
        "![Train and test](train-test.png)",
        "",
        "![Errors by horizon](horizon-errors.png)",
        "",
        "## Controls and limitations",
        "",
        "The two mixed arms differ only in tail horizon progression; both alternate bidirectional short interior gaps with causal tails. The previous-mix and short-gap-only arms use bidirectional training, so comparisons with tail-only also change the attention/task mix. Every arm saves causal deployment defaults. Checkpoint selection uses causal validation only; test data never selects weights.",
        "",
        f"Past-only AR references use training-fitted coefficients (or known true coefficient). Checkpoints, raw arrays, masks and predictions are in `{args.run.as_posix()}`. Adjacent CSV/JSON files record metrics, histories, source hashes and protocol. All {len(seeds) * len(ARMS)} fitted models passed an operational future-value-invariance check. Unit tests also perturb hidden truth and future masks and verify causal overrides across multiple axial layers.",
        "",
        "The first offline benchmark used different data sizes, variables, seeds and budgets and allowed future test context. Do not compare its numerical scores directly. Three seeds and one process are a diagnostic, not a general architecture ranking. No real dataset or multi-entity case was tested in this ablation.",
    ]
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
