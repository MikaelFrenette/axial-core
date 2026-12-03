"""Run: python -m benchmarks.run_defined --legacy-source ../axial-timeseries."""

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from axial_core import AxialConfig, AxialReconstructor, MaskSampler, masked_loss
from axial_core.data import window_starts

from .processes import defined_processes, gaussian_conditional, holdouts, linear_fill


def build_model(name, entities, features, seed, legacy_source, width=24):
    torch.manual_seed(seed)
    if name == "legacy":
        if str(legacy_source / "src") not in sys.path:
            sys.path.insert(0, str(legacy_source / "src"))
        from ts_bert.axial.model import AxialReconstructionTransformer

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="enable_nested_tensor")
            return AxialReconstructionTransformer(
                country_vocab_size=entities,
                feature_vocab_size=features,
                num_features=features,
                seq_proj_dim=6,
                country_embed_dim=width,
                name_embed_dim=6,
                model_dim=width,
                num_layers=1,
                num_heads=4,
                ff_dim=2 * width,
                dropout=0.0,
                max_seq_len=256,
            )
    panel = entities > 1
    axes = ("entity", "time", "feature") if panel else ("time", "feature")
    tokenization = "row" if name == "row" else "cell"
    order = ("time", "entity") if panel else ("time",)
    if tokenization == "cell":
        order += ("feature",)
    return AxialReconstructor(
        AxialConfig(
            axes=axes,
            attention_axes=order,
            d_model=width,
            n_heads=4,
            depth=1,
            ff_dim=2 * width,
            dropout=0.0,
            causal=False,
            schedule="stacked",
            tokenization=tokenization,
            num_features=features if tokenization == "row" else None,
            vocab_sizes={"feature": features, **({"entity": entities} if panel else {})},
        )
    )


def forward(model, name, values, hidden, *, training):
    """Common E,T,F representation. Preserve legacy mask-flag semantics explicitly."""
    if name == "legacy":
        batch, entities, _, features = values.shape
        observed = torch.ones_like(hidden) if training else ~hidden
        return model(
            panel=torch.where(hidden, 0.0, values),
            observed_mask=observed,
            structural_mask=torch.zeros_like(hidden),
            country_ids=torch.arange(entities)[None].expand(batch, -1),
            feature_ids=torch.arange(features)[None].expand(batch, -1),
            reconstruct_mask=hidden,
            causal_temporal=False,
        )
    if values.shape[1] == 1:
        return model(values[:, 0], observed_mask=~hidden[:, 0])[:, None]
    return model(values, observed_mask=~hidden)


def predict(model, name, values, hidden, window=24):
    model.eval()
    starts = window_starts(values.shape[1], window, stride=4)
    sums = torch.zeros_like(values, dtype=torch.float64)
    counts = torch.zeros_like(values, dtype=torch.float64)
    with torch.inference_mode():
        for offset in range(0, len(starts), 16):
            selected = starts[offset : offset + 16]
            x = torch.stack([values[:, s : s + window] for s in selected])
            masks = torch.stack([hidden[:, s : s + window] for s in selected])
            predictions = forward(model, name, x, masks, training=False)
            for s, p in zip(selected, predictions):
                sums[:, s : s + p.shape[1]] += p
                counts[:, s : s + p.shape[1]] += 1
    if not (counts > 0).all():
        raise RuntimeError("uncovered test cells")
    return (sums / counts).float()


def score(prediction, truth, hidden, scale):
    errors = (prediction - truth)[hidden]
    normalized = ((prediction - truth) / scale)[hidden]
    if not np.isfinite(normalized).all():
        raise ValueError("nonfinite score")
    return {
        "nmse": float(np.mean(normalized**2)),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "targets": int(hidden.sum()),
    }


def fit(model, name, train, validation, masks, seed, steps, window):
    rng = torch.Generator().manual_seed(seed + 20000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    samplers = [
        MaskSampler(ratio=0.25, mode=mode, min_span=4, max_span=8)
        for mode in ("element", "block", "trajectory")
    ]
    best_loss, best_state, best_step = float("inf"), None, 0
    history = []
    start_time = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        starts = torch.randint(0, train.shape[1] - window + 1, (8,), generator=rng)
        batch = torch.stack([train[:, s : s + window] for s in starts])
        hidden = samplers[(step - 1) % 3](
            torch.ones_like(batch, dtype=torch.bool), time_dim=2, generator=rng
        )
        optimizer.zero_grad(set_to_none=True)
        prediction = forward(model, name, batch, hidden, training=True)
        loss = masked_loss(prediction, batch, hidden)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 50 == 0 or step == steps:
            val_loss = float(
                np.mean(
                    [
                        float(
                            (
                                (
                                    predict(model, name, validation, torch.from_numpy(mask), window)
                                    - validation
                                )[mask]
                                ** 2
                            ).mean()
                        )
                        for mask in masks.values()
                    ]
                )
            )
            history.append(
                {"step": step, "train_batch_mse": float(loss.detach()), "validation_nmse": val_loss}
            )
            if val_loss < best_loss:
                best_loss, best_step = val_loss, step
                best_state = {
                    key: value.detach().clone() for key, value in model.state_dict().items()
                }
    model.load_state_dict(best_state)
    return {
        "selected_step": best_step,
        "validation_nmse": best_loss,
        "fit_and_selection_seconds": time.perf_counter() - start_time,
        "history": history,
    }


def summarize(rows):
    summary = []
    keys = sorted({(r["process"], r["mask"], r["model"]) for r in rows})
    for process, mask, model in keys:
        selected = [
            r for r in rows if (r["process"], r["mask"], r["model"]) == (process, mask, model)
        ]
        values = [r["nmse"] for r in selected]
        summary.append(
            {
                "process": process,
                "mask": mask,
                "model": model,
                "seeds": len(values),
                "nmse_mean": float(np.mean(values)),
                "nmse_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            }
        )
    return summary


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-source", type=Path, default=Path("../axial-timeseries"))
    parser.add_argument("--output", type=Path, default=Path("outputs/defined-processes-v1"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument(
        "--processes",
        nargs="+",
        choices=list(defined_processes()),
        default=list(defined_processes()),
    )
    args = parser.parse_args()
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("positive steps and unique seeds required")
    args.legacy_source = args.legacy_source.resolve()
    if not (args.legacy_source / "src/ts_bert/axial/model.py").is_file():
        parser.error("legacy source model not found")
    if args.output.exists():
        parser.error("output exists; choose a new run folder")
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    processes = defined_processes()
    manifest = {
        "protocol": "Offline bidirectional imputation; disjoint chronological train/validation/test; validation-only checkpoint selection",
        "seeds": args.seeds,
        "steps": args.steps,
        "split_lengths": [192, 64, 64],
        "window": 24,
        "batch_size": 8,
        "optimizer": {"name": "AdamW", "lr": 0.002, "weight_decay": 0.001},
        "positional_policy": "local 0..23 for ALL architectures; stationary-process comparison",
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "processes": [processes[name].specification() for name in args.processes],
        "source_hashes": {
            p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(
                [*Path("benchmarks").glob("*.py"), *Path("src/axial_core").glob("*.py")]
            )
        },
        "legacy_model_sha256": hashlib.sha256(
            (args.legacy_source / "src/ts_bert/axial/model.py").read_bytes()
        ).hexdigest(),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows, training_records = [], []
    for process_name in args.processes:
        process = processes[process_name]
        covariance = process.observation_covariance(64)
        for seed in args.seeds:
            values = process.sample(320, seed)
            train, validation, test = values[:, :192], values[:, 192:256], values[:, 256:]
            mean = train.mean(axis=1, keepdims=True)
            scale = np.maximum(train.std(axis=1, keepdims=True), 1e-6)
            val_masks, test_masks = (
                holdouts(validation.shape, seed + 30000),
                holdouts(test.shape, seed + 40000),
            )
            folder = args.output / f"{process_name}-{seed}"
            folder.mkdir()
            predictions = {}
            arrays = {
                "values": values,
                "train_mean": mean,
                "train_scale": scale,
                **{f"validation_{k}": v for k, v in val_masks.items()},
                **{f"test_{k}": v for k, v in test_masks.items()},
            }
            np.savez_compressed(folder / "data.npz", **arrays)
            for mask_name, mask in test_masks.items():
                for model_name, prediction in (
                    ("train_mean", np.broadcast_to(mean, test.shape)),
                    ("linear_interpolation", linear_fill(test, mask, mean)),
                    ("known_process_oracle", gaussian_conditional(test, mask, covariance)),
                ):
                    rows.append(
                        {
                            "process": process_name,
                            "seed": seed,
                            "mask": mask_name,
                            "model": model_name,
                            **score(prediction, test, mask, scale),
                        }
                    )
                    predictions[f"{model_name}_{mask_name}"] = prediction
            normalized_train, normalized_val, normalized_test = [
                torch.tensor((a - mean) / scale, dtype=torch.float32)
                for a in (train, validation, test)
            ]
            for name in ("legacy", "row", "cell"):
                model = build_model(
                    name, process.entities, process.features, seed + 10000, args.legacy_source
                )
                metrics = fit(
                    model, name, normalized_train, normalized_val, val_masks, seed, args.steps, 24
                )
                metrics.update(
                    {
                        "process": process_name,
                        "seed": seed,
                        "model": name,
                        "parameters": sum(p.numel() for p in model.parameters()),
                    }
                )
                training_records.append(metrics)
                torch.save(model.state_dict(), folder / f"{name}.pt")
                for mask_name, mask in test_masks.items():
                    prediction = (
                        predict(model, name, normalized_test, torch.from_numpy(mask)).numpy()
                        * scale
                        + mean
                    )
                    predictions[f"{name}_{mask_name}"] = prediction
                    rows.append(
                        {
                            "process": process_name,
                            "seed": seed,
                            "mask": mask_name,
                            "model": name,
                            **score(prediction, test, mask, scale),
                        }
                    )
                print(
                    f"{process_name} seed={seed} {name}: validation={metrics['validation_nmse']:.4f} step={metrics['selected_step']} time={metrics['fit_and_selection_seconds']:.1f}s",
                    flush=True,
                )
            np.savez_compressed(folder / "predictions.npz", **predictions)
            write_csv(args.output / "scores.csv", rows)
            (args.output / "training.json").write_text(
                json.dumps(training_records, indent=2), encoding="utf-8"
            )
    write_csv(args.output / "summary.csv", summarize(rows))
    print(f"Completed {len(rows)} scores: {args.output}", flush=True)


if __name__ == "__main__":
    main()
