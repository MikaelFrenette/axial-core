"""Frozen causal checks of temporal, feature and entity information use."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from axial_core import AxialConfig, AxialReconstructor, masked_loss, save_checkpoint

from .ar_curriculum import ar_baseline, generate_ar, masks_for_segment, training_mask, write_rows

CASES = ("ar", "covariates", "panel")


def generate(case, seed, length=1536):
    """Return time x channels; column zero is always the reconstruction target."""
    if case == "ar":
        return generate_ar(length, seed)[:, None]
    rng = np.random.default_rng(seed)
    n = length + 256
    if case == "covariates":
        u = generate_ar(n, seed + 1, 0.7)
        distractor = generate_ar(n, seed + 2, 0.3)
        y = np.zeros(n)
        noise = rng.normal(size=n)
        for t in range(1, n):
            y[t] = 0.5 * y[t - 1] + 0.7 * u[t] + 0.2 * noise[t]
        return np.column_stack((y, u, distractor))[256:]
    if case == "panel":
        factor = generate_ar(n, seed + 1, 0.8)
        individual = np.column_stack([generate_ar(n, seed + 10 + i, 0.4) for i in range(3)])
        return (factor[:, None] * np.array([1.0, 0.8, -0.7]) + 0.25 * individual)[256:]
    raise ValueError("unknown process")


def config_for(case):
    common = dict(d_model=24, n_heads=4, depth=1, ff_dim=48, dropout=0.0, causal=True)
    if case == "ar":
        return AxialConfig(tokenization="row", num_features=1, **common)
    if case == "covariates":
        return AxialConfig(tokenization="cell", vocab_sizes={"feature": 3}, **common)
    if case == "panel":
        return AxialConfig(
            axes=("entity", "time", "feature"),
            attention_axes=("time", "entity"),
            tokenization="row",
            num_features=1,
            vocab_sizes={"entity": 3},
            **common,
        )
    raise ValueError("unknown process")


def pack(x, case):
    return x.transpose(1, 2)[..., None] if case == "panel" else x


def target(output, case):
    return output[:, 0, :, 0] if case == "panel" else output[:, :, 0]


def predict(model, values, hidden, indices, case, mode="full"):
    """Target-only missingness; each prediction receives only its own past prefix."""
    if mode not in {"full", "removed", "shuffled"}:
        raise ValueError("unknown auxiliary input mode")
    model.eval()
    result = []
    with torch.inference_mode():
        for offset in range(0, len(indices), 128):
            times = indices[offset : offset + 128]
            if any(t < 31 or t >= len(values) for t in times):
                raise ValueError("target needs a complete context")
            x = torch.stack([values[t - 31 : t + 1] for t in times]).clone()
            seen = torch.ones_like(x, dtype=torch.bool)
            seen[:, :, 0] = ~torch.tensor(np.stack([hidden[t - 31 : t + 1] for t in times]))
            seen[:, -1, 0] = False
            if mode == "removed":
                seen[:, :, 1:] = False
            elif mode == "shuffled":
                # Independently permute each auxiliary's available prefix, never the full series.
                for b, t in enumerate(times):
                    rng = np.random.default_rng(900000 + int(t))
                    for k in range(1, x.shape[-1]):
                        x[b, :, k] = x[b, torch.tensor(rng.permutation(32)), k]
            y = target(model(pack(x, case), observed_mask=pack(seen, case), causal=True), case)
            result.extend(y[:, -1].numpy())
    return np.asarray(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[404, 505, 606])
    args = parser.parse_args()
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("positive steps and unique seeds required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = dict(
        seeds=args.seeds,
        steps=args.steps,
        curriculum_steps=2000,
        window=32,
        batch_size=16,
        lr=0.002,
        weight_decay=0.001,
        split=[1024, 256, 256],
        configs={c: asdict(config_for(c)) for c in CASES},
        protocol="benchmarks/AXIS_VALIDATION.md",
        versions={"torch": torch.__version__, "numpy": np.__version__},
        source_hashes={
            p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__).relative_to(Path.cwd()),
                Path("benchmarks/ar_curriculum.py"),
                Path("benchmarks/AXIS_VALIDATION.md"),
                *sorted(Path("src/axial_core").glob("*.py")),
            ]
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rows, logs = [], []
    for case in CASES:
        for seed in args.seeds:
            folder = args.output / case / str(seed)
            folder.mkdir(parents=True)
            values = generate(case, seed)
            mean, scale = values[:1024].mean(0), values[:1024].std(0)
            scaled = torch.tensor((values - mean) / scale, dtype=torch.float32)
            val = masks_for_segment(len(values), 1024, 1280, seed + 30000)
            test = masks_for_segment(len(values), 1280, 1536, seed + 40000)
            test = {s: h | val[s] for s, h in test.items()}
            artifacts = dict(
                values=values,
                mean=mean,
                scale=scale,
                **{f"val_{s}": h for s, h in val.items()},
                **{f"test_{s}": h for s, h in test.items()},
            )
            indices = {
                s: np.flatnonzero(h & (np.arange(len(values)) >= 1280)) for s, h in test.items()
            }
            val_indices = {s: np.flatnonzero(h) for s, h in val.items()}

            def score(name, scenario, prediction):
                ix = indices[scenario]
                artifacts[f"{name}_{scenario}"] = prediction
                rows.append(
                    dict(
                        case=case,
                        seed=seed,
                        model=name,
                        scenario=scenario,
                        nmse=float(np.mean(((prediction - values[ix, 0]) / scale[0]) ** 2)),
                        targets=len(ix),
                    )
                )

            a, b = np.linalg.lstsq(
                np.column_stack((values[:1023, 0], np.ones(1023))), values[1:1024, 0], rcond=None
            )[0]
            if case != "ar":
                beta = np.linalg.lstsq(
                    np.column_stack((np.ones(1024), values[:1024, 1:])),
                    values[:1024, 0],
                    rcond=None,
                )[0]
            for scenario, ix in indices.items():
                artifacts[f"indices_{scenario}"] = ix
                for name, coef, intercept in (("fitted_ar", a, b), ("persistence", 1, 0)):
                    p, _ = ar_baseline(values[:, 0], test[scenario], ix, coef, intercept)
                    score(name, scenario, p)
                if case != "ar":
                    score(
                        "linear_aux",
                        scenario,
                        np.column_stack((np.ones(len(ix)), values[ix, 1:])) @ beta,
                    )
            for recipe in ("full",) if case == "ar" else ("full", "no_aux"):
                torch.manual_seed(seed + 10000)
                model = AxialReconstructor(config_for(case))
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
                window_rng = torch.Generator().manual_seed(seed + 20000)
                mask_rng = torch.Generator().manual_seed(seed + 21000)
                best, state, selected, history = float("inf"), None, None, []
                started = time.perf_counter()
                for step in range(1, args.steps + 1):
                    model.train()
                    starts = torch.randint(0, 993, (16,), generator=window_rng)
                    x = torch.stack([scaled[s : s + 32] for s in starts])
                    hidden, causal = training_mask(
                        "mixed_curriculum",
                        step,
                        args.steps,
                        16,
                        32,
                        mask_rng,
                        curriculum_steps=2000,
                    )
                    seen = torch.ones_like(x, dtype=torch.bool)
                    seen[:, :, 0] = ~hidden[:, :, 0]
                    if recipe == "no_aux":
                        seen[:, :, 1:] = False
                    optimizer.zero_grad(set_to_none=True)
                    y = target(
                        model(pack(x, case), observed_mask=pack(seen, case), causal=causal), case
                    )
                    loss = masked_loss(y, x[:, :, 0], hidden[:, :, 0])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    if step % 200 == 0 or step == args.steps:
                        errors = [
                            np.mean(
                                (
                                    predict(
                                        model,
                                        scaled,
                                        h,
                                        val_indices[s],
                                        case,
                                        "removed" if recipe == "no_aux" else "full",
                                    )
                                    - scaled[val_indices[s], 0].numpy()
                                )
                                ** 2
                            )
                            for s, h in val.items()
                        ]
                        metric = float(np.mean(errors))
                        history.append(
                            dict(
                                step=step,
                                validation_nmse=metric,
                                train_batch_mse=float(loss.detach()),
                            )
                        )
                        if metric < best:
                            best, selected = metric, step
                            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(state)
                save_checkpoint(
                    folder / f"{recipe}.pt",
                    model,
                    metadata=dict(
                        case=case,
                        seed=seed,
                        selected_step=selected,
                        mean=mean.tolist(),
                        scale=scale.tolist(),
                    ),
                )
                modes = (
                    ("removed",)
                    if recipe == "no_aux"
                    else (("full",) if case == "ar" else ("full", "removed", "shuffled"))
                )
                for mode in modes:
                    name = "no_aux_retrained" if recipe == "no_aux" else mode
                    for scenario, h in test.items():
                        p = (
                            predict(model, scaled, h, indices[scenario], case, mode) * scale[0]
                            + mean[0]
                        )
                        score(name, scenario, p)
                    t = int(indices["blocks8"][0])
                    changed = scaled.clone()
                    changed[test["blocks8"], 0] = float("nan")
                    changed[t + 1 :] = 1e4
                    changed_mask = test["blocks8"].copy()
                    changed_mask[t + 1 :] = ~changed_mask[t + 1 :]
                    np.testing.assert_array_equal(
                        predict(model, scaled, test["blocks8"], [t], case, mode),
                        predict(model, changed, changed_mask, [t], case, mode),
                    )
                logs.append(
                    dict(
                        case=case,
                        seed=seed,
                        recipe=recipe,
                        selected_step=selected,
                        validation_nmse=best,
                        history=history,
                        seconds=time.perf_counter() - started,
                        parameters=sum(p.numel() for p in model.parameters()),
                        invariance="PASS: hidden truth, future values, future masks",
                    )
                )
                print(
                    f"{case} seed={seed} {recipe}: validation={best:.4f} step={selected}; invariance PASS",
                    flush=True,
                )
                (args.output / "training.json").write_text(json.dumps(logs, indent=2))
                write_rows(args.output / "scores.csv", rows)
            np.savez_compressed(folder / "artifacts.npz", **artifacts)
    print("Completed frozen validation", flush=True)


if __name__ == "__main__":
    main()
