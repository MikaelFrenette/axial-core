"""Create reviewable tables and figures from an already completed benchmark."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["train_mean", "linear_interpolation", "legacy", "row", "cell", "known_process_oracle"]
LABELS = ["Train mean", "Interpolation", "Legacy", "New row", "New cell", "Known-process oracle"]
COLORS = ["#aaaaaa", "#db9c40", "#7659a3", "#287db4", "#26a37c", "#292929"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/benchmarks/defined-processes-v1"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.run / "scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["seed"], row["nmse"] = int(row["seed"]), float(row["nmse"])
    manifest = json.loads((args.run / "manifest.json").read_text())
    processes = [p["name"] for p in manifest["processes"]]
    seeds = manifest["seeds"]
    masks = ["random_cells", "blocks", "trajectory"]
    training = json.loads((args.run / "training.json").read_text())
    aggregate = []
    for process in processes:
        for model in MODELS:
            per_seed = [
                np.mean(
                    [
                        r["nmse"]
                        for r in rows
                        if r["process"] == process and r["model"] == model and r["seed"] == seed
                    ]
                )
                for seed in seeds
            ]
            aggregate.append(
                {
                    "process": process,
                    "model": model,
                    "mean": float(np.mean(per_seed)),
                    "std_across_seeds": float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else 0.0,
                }
            )
    with (args.output / "aggregate.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)
    for filename in ("manifest.json", "scores.csv", "summary.csv", "training.json"):
        shutil.copy2(args.run / filename, args.output / filename)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for axis, process in zip(axes.flat, processes):
        for index, (model, label, color) in enumerate(zip(MODELS, LABELS, COLORS)):
            means, errors = [], []
            for mask in masks:
                values = [
                    r["nmse"]
                    for r in rows
                    if (r["process"], r["mask"], r["model"]) == (process, mask, model)
                ]
                means.append(np.mean(values))
                errors.append(np.std(values, ddof=1) if len(values) > 1 else 0)
            axis.bar(
                np.arange(3) + (index - 2.5) * 0.13,
                means,
                width=0.12,
                color=color,
                label=label,
                yerr=errors,
                capsize=2,
                error_kw={"linewidth": 0.7},
            )
        axis.set_title(process.replace("_", " ").title())
        axis.set_xticks(range(3), ["Random cells", "8-step blocks", "Whole trajectory"])
        axis.set_ylabel("Test NMSE (lower is better)")
        axis.axhline(1, color="gray", linestyle=":", linewidth=0.8)
        axis.set_ylim(bottom=0)
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.suptitle(
        "Defined-process imputation: 3 seeds, 200 updates per learned model\nError bars: standard deviation across seeds; oracle has privileged process knowledge",
        fontsize=13,
    )
    fig.savefig(args.output / "comparison.png", dpi=160)
    plt.close(fig)

    # Predeclared illustrative case: first seed, factor-panel block and trajectory masks.
    if "factor_panel" in processes:
        folder = args.run / f"factor_panel-{seeds[0]}"
        data, predictions = np.load(folder / "data.npz"), np.load(folder / "predictions.npz")
        truth = data["values"][:, 256:]
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
        for axis, mask_name in zip(axes, ["blocks", "trajectory"]):
            hidden = data[f"test_{mask_name}"]
            entity, feature = np.argwhere(hidden.any(axis=1))[0]
            mask = hidden[entity, :, feature]
            x = np.arange(64)
            axis.plot(
                x, truth[entity, :, feature], color="gray", linestyle="--", label="Ground truth"
            )
            axis.scatter(
                x[~mask],
                truth[entity, ~mask, feature],
                color="black",
                s=12,
                label="Visible input",
                zorder=5,
            )
            for model, label, color in zip(MODELS[2:], LABELS[2:], COLORS[2:]):
                p = predictions[f"{model}_{mask_name}"][entity, :, feature]
                axis.plot(x, np.where(mask, p, np.nan), color=color, label=label)
            axis.set_title(
                f"Factor panel, seed {seeds[0]}, {mask_name}: entity {entity}, feature {feature}"
            )
            axis.set_xlabel("Test time index")
            axis.set_ylabel("Value")
            axis.spines[["top", "right"]].set_visible(False)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
        fig.savefig(args.output / "factor-reconstructions.png", dpi=160)
        plt.close(fig)

    lines = [
        "# Defined-process benchmark: first results",
        "",
        "CPU experiment, three seeds (11, 23, 37), 200 updates/model. Offline imputation, not forecasting.",
        "",
        "Protocol and process equations: [benchmark README](../../../benchmarks/README.md).",
        "",
        "## Test NMSE",
        "",
        "Each entry is mean ± sample standard deviation across three seeds, after equally averaging the three missingness scenarios within each seed. Lower is better. These are descriptive uncertainties, not confidence intervals.",
        "",
        "| Process | " + " | ".join(LABELS) + " |",
        "| --- | " + " | ".join(["---:"] * len(MODELS)) + " |",
    ]
    for process in processes:
        cells = []
        for model in MODELS:
            result = next(r for r in aggregate if r["process"] == process and r["model"] == model)
            cells.append(f"{result['mean']:.3f} ± {result['std_across_seeds']:.3f}")
        lines.append(f"| {process} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "![Comparison by missingness](comparison.png)",
        "",
        "## Size and training cost",
        "",
        "Times include training and validation checkpoint selection; they exclude test inference, data generation and oracle solves. CPU wall times are environment-specific.",
        "",
        "| Layout | Model | Parameters | Mean fit + selection seconds |",
        "| --- | --- | ---: | ---: |",
    ]
    for panel, label in ((False, "Time × features"), (True, "Entity × time × features")):
        for model in ("legacy", "row", "cell"):
            selected = [
                r
                for r in training
                if (r["process"] == "factor_panel") == panel and r["model"] == model
            ]
            lines.append(
                f"| {label} | {model} | {selected[0]['parameters']:,} | {np.mean([r['fit_and_selection_seconds'] for r in selected]):.2f} |"
            )
    if "factor_panel" in processes:
        lines += [
            "",
            "## Reconstruction example",
            "",
            "The first seed and first masked trajectory are shown without choosing an example by model score. Ground truth is shown only for assessment; models receive the visible cells.",
            "",
            "![Factor reconstructions](factor-reconstructions.png)",
        ]
    lines += [
        "",
        "## Reproducibility and limits",
        "",
        "The adjacent CSV/JSON files contain per-seed scores, summaries, validation histories, process matrices, configuration and source hashes. Raw generated arrays, masks, predictions and weights are in `outputs/defined-processes-v1/` and ignored by Git. No private dataset was used.",
        "",
        "The oracle knows the exact process and uses a longer context. Neural models share updates/windows/masks, not parameter count or compute. One small hyperparameter setting and three seeds do not establish an architecture ranking. Legacy code is evaluated under the common clean harness, not its original experiment pipeline.",
    ]
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
