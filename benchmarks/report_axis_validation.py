"""Summarize frozen axis diagnostics; no model fitting or checkpoint selection."""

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

from .axis_validation import CASES, pack, target

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {
    "full": "Full inputs",
    "removed": "Aux removed at inference",
    "shuffled": "Aux shuffled at inference",
    "no_aux_retrained": "Retrained without aux",
    "fitted_ar": "Fitted AR(1)",
    "persistence": "Last observation",
    "linear_aux": "Linear auxiliary regression",
}
COLORS = {
    "full": "#15966d",
    "removed": "#cc5a43",
    "shuffled": "#b39b36",
    "no_aux_retrained": "#9863a7",
    "fitted_ar": "#236fc0",
    "persistence": "#888888",
    "linear_aux": "#dd7b26",
}


def historical(model, values, hidden, case, removed=False):
    sums, counts = np.zeros(len(values)), np.zeros(len(values))
    model.eval()
    with torch.inference_mode():
        for start in window_starts(len(values), 32, stride=4):
            x = values[start : start + 32][None]
            seen = torch.ones_like(x, dtype=torch.bool)
            seen[0, :, 0] = ~torch.tensor(hidden[start : start + 32])
            if removed:
                seen[:, :, 1:] = False
            p = target(model(pack(x, case), observed_mask=pack(seen, case), causal=False), case)[
                0
            ].numpy()
            sums[start : start + len(p)] += p
            counts[start : start + len(p)] += 1
    return sums / counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    manifest = json.loads((args.run / "manifest.json").read_text())
    seeds = manifest["seeds"]
    with (args.run / "scores.csv").open() as handle:
        scores = list(csv.DictReader(handle))
    summary = []
    for case in CASES:
        for name in NAMES:
            rows = [r for r in scores if r["case"] == case and r["model"] == name]
            if not rows:
                continue
            entry = dict(case=case, model=name)
            for scenario in ("random_cells", "blocks8", "average"):
                sample = [
                    np.mean(
                        [
                            float(r["nmse"])
                            for r in rows
                            if int(r["seed"]) == seed
                            and (scenario == "average" or r["scenario"] == scenario)
                        ]
                    )
                    for seed in seeds
                ]
                entry[f"{scenario}_mean"] = float(np.mean(sample))
                entry[f"{scenario}_std"] = float(np.std(sample, ddof=1))
            summary.append(entry)
    with (args.output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for name in ("manifest.json", "scores.csv", "training.json"):
        shutil.copy2(args.run / name, args.output / name)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for axis, case in zip(axes, CASES):
        rows = [r for r in summary if r["case"] == case]
        axis.barh(
            [NAMES[r["model"]] for r in rows],
            [r["average_mean"] for r in rows],
            xerr=[r["average_std"] for r in rows],
            color=[COLORS[r["model"]] for r in rows],
            capsize=3,
        )
        axis.invert_yaxis()
        axis.set(title=case.upper(), xlabel="Test NMSE (mean ± seed SD)")
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Frozen configuration, three new seeds; all test inputs end at the target")
    fig.savefig(args.output / "comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(15, 10), constrained_layout=True)
    seed = seeds[0]
    for row, case in enumerate(CASES):
        folder = args.run / case / str(seed)
        data = np.load(folder / "artifacts.npz")
        scaled = torch.tensor((data["values"] - data["mean"]) / data["scale"], dtype=torch.float32)
        for col, start in enumerate((256, 1280)):
            axis = axes[row, col]
            times = np.arange(start, start + 64)
            hidden = (
                np.zeros(64, dtype=bool) if col == 0 else data["test_blocks8"][start : start + 64]
            )
            if col == 0:
                hidden[16:24] = True
                hidden[48:56] = True
            axis.plot(
                times, data["values"][times, 0], color="#444444", label="Truth", linewidth=1.5
            )
            for t in times[hidden]:
                axis.axvspan(t - 0.5, t + 0.5, color="#efba48", alpha=0.2, linewidth=0)
            names = ("full",) if case == "ar" else ("full", "no_aux_retrained")
            for name in names:
                if col == 0:
                    model, _, _ = load_checkpoint(
                        folder / ("full.pt" if name == "full" else "no_aux.pt")
                    )
                    prediction = (
                        historical(model, scaled[start : start + 64], hidden, case, name != "full")
                        * data["scale"][0]
                        + data["mean"][0]
                    )
                    prediction[~hidden] = np.nan
                else:
                    ix = data["indices_blocks8"]
                    selected = (ix >= start) & (ix < start + 64)
                    prediction = np.full(64, np.nan)
                    prediction[ix[selected] - start] = data[f"{name}_blocks8"][selected]
                axis.plot(
                    times,
                    prediction,
                    color=COLORS[name],
                    marker=".",
                    label=NAMES[name],
                    linewidth=2,
                )
            if col == 1:
                name = "fitted_ar" if case == "ar" else "linear_aux"
                ix = data["indices_blocks8"]
                selected = (ix >= start) & (ix < start + 64)
                prediction = np.full(64, np.nan)
                prediction[ix[selected] - start] = data[f"{name}_blocks8"][selected]
                axis.plot(times, prediction, color=COLORS[name], linestyle="--", label=NAMES[name])
            axis.set(
                title=f"{case.upper()}: {'TRAIN (bidirectional)' if col == 0 else 'TEST (past-only)'}",
                xlabel="Time",
                ylabel="Target value",
            )
            axis.legend(fontsize=8)
    fig.suptitle(
        f"Preselected seed {seed} and segments; yellow = hidden target; auxiliary inputs observable at target time"
    )
    fig.savefig(args.output / "train-test.png", dpi=150)
    plt.close(fig)

    lines = [
        "# Frozen causal axis validation",
        "",
        "[Predeclared protocol](../../../benchmarks/AXIS_VALIDATION.md). Three fresh seeds; 4,000 updates, curriculum duration 2,000, window 32, batch 16, LR 0.002. Hidden width, depth and optimizer settings frozen; tokenization and axes reflect each dataset, so parameter counts differ across layouts. Checkpoints selected exclusively on causal validation.",
        "",
        "Only target channel zero is hidden. Contemporaneous auxiliary observations are assumed available. Training-only scaling; validation/test inputs end at the target and never contain future data or future missingness. Missing validation targets remain unavailable in test history.",
        "",
        "Mean ± sample SD over seeds; each seed weights the two masking scenarios equally. Lower NMSE is better.",
        "",
    ]
    for case in CASES:
        lines += [
            f"## {case}",
            "",
            "| Model / condition | Random cells | Eight-step gaps | Average |",
            "| --- | ---: | ---: | ---: |",
        ]
        for r in summary:
            if r["case"] == case:
                cells = " | ".join(
                    f"{r[f'{s}_mean']:.4f} ± {r[f'{s}_std']:.4f}"
                    for s in ("random_cells", "blocks8", "average")
                )
                lines.append(f"| {NAMES[r['model']]} | {cells} |")
        lines.append("")
    lines += [
        "## Paired information-availability check",
        "",
        "| Process / seed | Full inputs | Retrained without auxiliary inputs |",
        "| --- | ---: | ---: |",
    ]
    for case in ("covariates", "panel"):
        for seed in seeds:
            means = [
                np.mean(
                    [
                        float(r["nmse"])
                        for r in scores
                        if r["case"] == case and int(r["seed"]) == seed and r["model"] == name
                    ]
                )
                for name in ("full", "no_aux_retrained")
            ]
            lines.append(f"| {case} / {seed} | {means[0]:.4f} | {means[1]:.4f} |")
    lines += [
        "",
        "## Selected checkpoints",
        "",
        "| Process / seed | Recipe | Parameters | Selected update | Validation NMSE |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for record in json.loads((args.run / "training.json").read_text()):
        lines.append(
            f"| {record['case']} / {record['seed']} | {record['recipe']} | {record['parameters']} | {record['selected_step']} | {record['validation_nmse']:.4f} |"
        )
    lines.append("")
    lines += [
        "![Comparison](comparison.png)",
        "",
        "## Reconstructions",
        "",
        "First seed and fixed segments chosen by protocol, not by visual quality. Historical panels use fresh eight-step interior gaps and bidirectional reconstruction; the training curriculum itself uses one-to-two-step interior gaps and up-to-eight-step causal tails. Test panels use saved causal predictions. These are target reconstructions, not forecasts of a fully unavailable future interval.",
        "",
        "![Train/test](train-test.png)",
        "",
        "## Interpretation boundaries",
        "",
        "Inference removal/shuffling is a distribution shift. Compare the independently retrained no-auxiliary model to measure the benefit of available information. The paired models retain identical architecture, initialization, and training window/mask streams. This is not a comparison proving attention is necessary or superior to other architectures. The simple auxiliary regression is trained only on the training segment and uses current auxiliary values, not target history.",
        "",
        "The panel tests one target entity and two observed peers; the feature case tests one target, one informative covariate and one distractor. Arbitrary missingness across all channels, unseen entities, real data and GPU execution remain untested here. Three seeds are a diagnostic, not strong evidence of generalization.",
        "",
        "All fitted models and inference conditions passed hidden-truth, future-value and future-mask invariance checks. Configurations, hashes, scores and histories are saved alongside this report; raw arrays and checkpoints are in `"
        + args.run.as_posix()
        + "`.",
    ]
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
