# Defined-process imputation benchmark

## Curriculum with existing missingness

`ar_curriculum.training_mask` accepts an optional CPU boolean `eligible` tensor
of shape `(batch, window, 1)` for the selected target channel. Supply
`observed_mask & valid_mask & ~reserved_targets` before drawing artificial masks.
The returned mask intersects the original gap/tail proposal with eligibility;
it never manufactures targets or resamples outside the proposed interval. Skip
the optimizer update if no targets remain. Keep input visibility as the original
observation mask minus the artificial mask, and pass structural validity to the
model separately. Loss includes only artificially hidden known values.

The existing synthetic accuracy runners generate fully observed data and retain
their default behavior. `tests/test_curriculum_missingness.py` exercises the
eligibility-aware helper with real optimizer updates and missing/invalid inputs
in all three layouts. These checks do not establish accuracy under arbitrary
missingness patterns.

For the subsequent frozen feature/entity and fresh-seed checks, see the
[axis-validation protocol](AXIS_VALIDATION.md) and its reproduction commands.
These use causal later-period inputs, with contemporaneous auxiliary observations
explicitly available, and compare against retraining without those observations.

For the subsequent **causal later-period** curriculum experiment, use:

```sh
python -m benchmarks.ar_curriculum --output outputs/ar-curriculum-causal-v1
python -m benchmarks.report_ar_curriculum --run outputs/ar-curriculum-causal-v1 --output docs/benchmarks/my-causal-run
```

Its [protocol](../docs/TEMPORAL_POLICY.md) and
[results](../docs/benchmarks/ar-curriculum-causal-v1/REPORT.md) are separate from
the original offline-imputation experiment below. It needs no legacy model code.

For a paired longer-training run, retain the original curriculum duration:

```sh
python -m benchmarks.ar_curriculum --steps 4000 --curriculum-steps 2000 --output outputs/ar-curriculum-causal-4k
python -m benchmarks.report_ar_curriculum --run outputs/ar-curriculum-causal-4k --output docs/benchmarks/ar-curriculum-causal-4k
python -m benchmarks.compare_ar_budgets --before outputs/ar-curriculum-causal-v1 --after outputs/ar-curriculum-causal-4k --report docs/benchmarks/ar-curriculum-causal-4k
```

The comparison verifies identical training histories through 2,000 updates and
identical data, evaluation masks and baseline predictions. Without an explicit
`--curriculum-steps`, curriculum progression follows the total training budget.

Run from the repository root:

```sh
python -m pip install -e ".[benchmark]"
python -m benchmarks.run_defined --legacy-source ../axial-timeseries --output outputs/defined-processes-v1
python -m benchmarks.report outputs/defined-processes-v1 --output docs/benchmarks/my-run
```

The legacy comparison needs the dependencies from `../axial-timeseries`, in
addition to axial-core. It imports only that project's model, not its trainer,
preprocessor or inference pipeline. Results directories must be new.

## Processes

Every process is zero-mean stationary Gaussian:

`z[t] = A z[t-1] + eta[t]`, `x[t] = H z[t] + epsilon[t]`,
with independent Gaussian innovations of covariance `Q` and measurement noise
of covariance `R`. The initial state is drawn from the stationary distribution.
Full matrices are saved in the manifest, and generation is seeded.

| Process | Definition | Intended check |
| --- | --- | --- |
| Independent AR | Four independent AR(1) features; coefficients 0.85, 0.60, -0.50, 0; Q diagonal 1-phi²; H=I; R=0 | Temporal persistence, anticorrelation, and one unpredictable feature |
| Coupled VAR | Four features; A=0.55I+0.25P for a cyclic shift P; Q=0.2I; H=I; R=0 | Cross-feature lagged information |
| Factor panel | Three entities × four features; two latent AR factors with coefficients 0.92 and 0.65, unit stationary variance; row j of H is (cos(theta_j), sin(theta_j)), theta evenly spaced from 0.2 to 2.6; R=0.12²I | Shared cross-feature and cross-entity information |
| White noise | Four independent unit-variance Gaussian features; A=0, Q=I, H=I, R=0 | Negative control: hidden values cannot be recovered from observed values |

## Protocol fixed before the main test run

- Seeds: 11, 23, 37. Each seed changes process realization, masks and model initialization.
- 320 timestamps: first 192 training, next 64 validation, last 64 test. No window
  crosses a split. These are consecutive segments of a stationary realization,
  not independent draws; temporal dependence across boundaries remains.
- Fit each entity/feature mean and standard deviation using training values only.
- Three independent held-out scenarios per evaluation segment: 20% random cells;
  one eight-step gap in half of the trajectories; one entire entity/feature
  trajectory absent for the segment. Validation/test masks use different seeds.
- Offline bidirectional reconstruction. All visible values within an evaluation
  segment may be used; these scores are not forecasts or causal assessments.
- Models: original Axial, rebuilt row mode, rebuilt cell mode. Hidden width 24,
  four heads, one layer per attention axis, feed-forward width 48, no dropout.
  Identity embeddings are used for the available feature/entity axes. Legacy
  entry/feature embedding width is 6; row mode uses the new implementation's
  width 24. Parameter counts are reported rather than assumed equal.
- Time then entity attention in row mode; time, entity, feature in cell mode
  (omitting entity for ordinary time series). One depth makes stack/interleave
  ordering equivalent. Legacy singleton-entity attention remains in its model.
- All models use **local window positions** for this stationary benchmark. This
  is explicit in the harness; the library's ordinary adapter still preserves
  absolute positions. This choice avoids confounding the comparison with legacy
  positional resets versus extrapolation to unseen absolute positions.
- AdamW, lr=0.002, weight decay=0.001, clipping=1, 200 updates, batch size 8,
  window length 24. Seeded random training windows and masks are identical across
  model choices. Mask types cycle element/block/trajectory at 25% cell or
  trajectory selection. Blocks have spans 4–8.
- Checkpoints at updates 50, 100, 150, 200. Select minimum equally weighted
  validation NMSE across the three scenarios. Test scores never select weights.
- Evaluation uses stride-four windows plus tail coverage and uniform prediction
  averaging. Each hidden test cell contributes exactly once to the final score.
- Metric: MSE divided cellwise by that entity/feature's training variance, then
  averaged over hidden cells (NMSE). Lower is better. Raw-unit RMSE is also saved.
  Aggregate scores weight each seed and masking scenario equally, not by cell count.

## Baselines and interpretation

Training-mean filling uses no test values. Linear interpolation uses visible
same-trajectory values, nearest-value extrapolation at boundaries, and the
training mean for entirely missing trajectories. The known-process Gaussian
conditional mean uses the exact stationary observation covariance and only
visible test-segment observations. It knows A,Q,H,R and conditions on the full
segment, so it has both privileged process knowledge and a longer context than
the neural models. It is a reference, not a deployable fitted baseline.

The oracle is optimal in expected squared error for these specified processes,
not guaranteed to win every finite realization. White-noise oracle predictions
are exactly zero at targets. Report variability across seeds; three seeds are
too few for strong significance claims.

The original model's architecture and training-vs-inference mask-flag distinction
are preserved. Its pipeline's leakage and metric issues are bypassed by the
common harness. Thus the comparison is not a reproduction of its old experiment
results, nor an ablation isolating only a single architectural change.

This is an initial small-data, equal-update experiment. It does not equalize
parameter count or compute, tune hyperparameters per model, measure accelerator
memory, test nonlinear/regime-changing dynamics or establish project-independent
accuracy. Persisted arrays and selected weights allow further analysis without
rerunning training. Outputs contain manifests, source hashes, data/masks,
checkpoints, predictions, validation histories, per-seed scores and summaries.
