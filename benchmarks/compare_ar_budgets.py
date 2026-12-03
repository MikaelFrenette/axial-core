"""Compare paired AR runs and verify their common training prefix."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from .ar_curriculum import ARMS
from .report_ar_curriculum import NAMES

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    histories = [json.loads((p / "training.json").read_text()) for p in (args.before, args.after)]
    old = {(r["seed"], r["model"]): r for r in histories[0]}
    new = {(r["seed"], r["model"]): r for r in histories[1]}
    assert old.keys() == new.keys()
    for key, record in old.items():
        assert record["history"] == new[key]["history"][: len(record["history"])], key
    seeds = sorted({key[0] for key in old})
    for seed in seeds:
        a, b = [np.load(p / str(seed) / "artifacts.npz") for p in (args.before, args.after)]
        assert set(a.files) == set(b.files)
        for key in a.files:
            if not any(key.startswith(arm + "_") for arm in ARMS):
                np.testing.assert_array_equal(a[key], b[key], err_msg=f"{seed}: {key}")
    scores = []
    for path in (args.before, args.after):
        with (path / "scores.csv").open() as handle:
            scores.append(list(csv.DictReader(handle)))
    lines = [
        "# Paired training-budget comparison",
        "",
        "The first 2,000 updates match exactly for all 15 fits (training losses and validation scores). Data, scaling, evaluation masks, target indices and baseline predictions also match exactly. Curriculum timing is fixed at 2,000 updates; only the maximum training budget changes. Each budget selects checkpoints using validation only.",
        "",
        "Test NMSE, equally weighted across the two masking scenarios and three seeds; lower is better.",
        "",
        "| Recipe | 2,000 updates | 4,000 updates | Change | Selected steps at 4k (seed order) |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    results = []
    for arm in [*ARMS, "fitted_ar"]:
        means = [
            float(np.mean([float(r["nmse"]) for r in rows if r["model"] == arm])) for rows in scores
        ]
        change = 100 * (means[1] / means[0] - 1)
        steps = [new[(seed, arm)]["selected_step"] for seed in seeds] if arm in ARMS else []
        lines.append(
            f"| {NAMES[arm]} | {means[0]:.4f} | {means[1]:.4f} | {change:+.1f}% | {', '.join(map(str, steps))} |"
        )
        results.append(
            {
                "model": arm,
                "before": means[0],
                "after": means[1],
                "change_percent": change,
                "selected_steps": steps,
            }
        )
    lines += [
        "",
        "Negative changes mean lower error. Three seeds and one AR process remain a diagnostic; repeated inspection of this test set is not an independent final confirmation.",
        "",
        "![Validation curves](budget-validation.png)",
    ]
    (args.report / "BUDGET_COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.report / "budget-comparison.json").write_text(json.dumps(results, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for axis, arm in zip(axes, ("original_mix", "mixed_curriculum")):
        values = np.array(
            [[h["validation_nmse"] for h in new[(seed, arm)]["history"]] for seed in seeds]
        )
        steps = [h["step"] for h in new[(seeds[0], arm)]["history"]]
        axis.plot(steps, values.mean(axis=0), label="Checkpoint validation mean")
        axis.plot(
            steps,
            np.minimum.accumulate(values, axis=1).mean(axis=0),
            label="Best validation so far",
        )
        axis.axvline(2000, color="gray", linestyle="--", label="Previous budget")
        axis.set(title=NAMES[arm], xlabel="Optimizer updates", ylabel="Causal validation NMSE")
        axis.legend(fontsize=8)
    fig.savefig(args.report / "budget-validation.png", dpi=150)
    plt.close(fig)
    print(json.dumps(results, indent=2))
    print("PASS: common training prefix and all non-model artifacts match exactly.")


if __name__ == "__main__":
    main()
