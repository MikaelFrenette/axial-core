# Validation record

Final pre-commit check (2026-12-03): all 76 tests, repository-wide Ruff lint and
format checks pass. Source distribution and wheel build in an isolated build
environment. The wheel was installed into a fresh temporary target and imported
from outside the repository in isolated Python mode, with its import path checked.
Time-by-feature cell mode and panel row mode both passed finite missing-input
inference, exact prediction/scaler/metadata checkpoint round-trips, configuration
preservation and future-value invariance using the restored causal default.
The source archive includes current tests, examples and benchmark protocol and
excludes raw runs/checkpoints. Runtime dependencies were reused from the validated
Windows/Python 3.12 CPU environment; this was not a fresh dependency-resolution
or minimum-supported-version test. GitHub's OS/Python matrix remains unexecuted.

Curriculum missingness checks bring the suite to **76 passing tests**. All five
curriculum recipes restrict proposed targets to an explicit eligibility mask;
empty results remain empty. Three optimizer integration checks run 40 updates
each on AR, time-by-feature cell tokens and entity-by-time row tokens with 30%
random missingness, structural padding/gaps, an absent channel/entity, unavailable
auxiliary histories, a fully unobserved window and reserved evaluation targets.
Outputs and gradients remain finite; changing unavailable truth or future values,
observation masks and validity masks leaves the relevant causal predictions
unchanged. This is a correctness smoke test, not a missing-data accuracy benchmark.

Frozen axis validation adds eleven checks covering hidden truth, future values,
future masks and removed auxiliary inputs in temporal, feature and entity layouts.
**67 tests passed at that stage**. See the [protocol](../benchmarks/AXIS_VALIDATION.md) and
[experiment report](benchmarks/axis-validation-v1/REPORT.md).
All 15 frozen-config fits and all 27 fitted-model/inference-condition combinations
passed the operational hidden-truth/future-value/future-mask check. The raw results
and checkpoints are retained under `outputs/axis-validation-v1`.

The longer-training control adds an exact curriculum-prefix and final-stage test:
**56 tests passed at that stage**. The curriculum duration can stay fixed while the training
budget increases.

The causal AR curriculum work adds five further masking/availability tests:
**55 tests passed at that stage**. All 15 experiment fits also passed an operational check
that perturbing future values cannot change an earlier prediction. See the
[causal experiment](benchmarks/ar-curriculum-causal-v1/REPORT.md) for results.

Subsequent defined-process benchmark work added five process/oracle/harness tests:
the current suite has **50 passing tests**. The benchmark results and limitations
are recorded in [the experiment report](benchmarks/defined-processes-v1/REPORT.md).
The 45-test record below describes the original rebuild validation.

Executed on 2026-12-03: Windows, Python 3.12, CPU, PyTorch 2.15.0,
NumPy 2.5.5, pandas 3.1.2, pytest 9.2.0, Ruff 0.17.6. Validation used a temporary
environment outside Dropbox. The declared minimum dependency versions and other
platforms have not been executed locally. CI is configured for Ubuntu/Windows
and Python 3.10/3.12, but has not run on GitHub.

## Correctness tests

`python -m pytest -q`: **45 passed**, no skips or warnings.

- Explicit softmax oracle agrees with the axial attention calculation.
- Both cell/row modes, both stacked/interleaved schedules and both series/panel
  layouts obey causal future-value invariance.
- Causal outputs also ignore future missingness changes.
- Hidden truth, arbitrary missing filler, invalid cells and padded entities do
  not influence eligible predictions; gradients remain finite with empty axes.
- Natural missingness and artificially hidden targets have identical encoding.
- Cell-mode feature permutation/subsets preserve stable identity behavior;
  entity permutations work without identity embeddings.
- Nonstandard axis names/order, odd hidden widths and irregular positions work.
- Batch elements do not interact; layers initialize independently; evaluation
  dropout is deterministic; malformed configs/masks/IDs fail explicitly.
- Chronological splits have disjoint times, windows share storage and cover tails.
- Global holdouts stay hidden in every overlapping window and do not affect
  scaler statistics or training updates when their truths are perturbed.
- Standardization handles constant features and round trips with saved state.
- CSV/dataframe adapters preserve intraday timestamps and structural row choices;
  NumPy inputs, missing schema columns and duplicate-row errors are covered.
- All masking regimes respect eligibility and seeded reproducibility.
- Losses ignore unselected NaNs, have the expected gradients and reject empty masks.
- A synthetic learning test reduces held-out MSE to less than half its initial
  value within 65 updates (this is a correctness check, not a dataset benchmark).
- Inference preserves observations, excludes structural cells and covers short
  series and tails; model train/eval state is restored.
- Metrics use target counts, empty epochs do not step the optimizer, and custom
  batches cannot expose reserved validation targets.
- Cell and row checkpoints round trip, including float64 weights, identity
  embeddings, scaler state, metadata and overwrite protection.

## Executed workflows

- Editable installation and dependency consistency checks.
- Ruff lint and formatting checks.
- Synthetic series/cell, panel/cell and panel/row training with checkpoint reload.
- Generic CSV series and causal panel workflows: split, scale, train, assess
  held-out cells, save a bundle and export imputed data.
- Source distribution and wheel build.
- Installed wheel imported from an isolated temporary target and completed a
  finite forward pass without importing any legacy ts_bert module. Source archive
  inspection confirmed examples, review documentation and test setup are included.
- Six legacy API probes, recorded separately in legacy-probe-results.json.

The tiny example validation losses are not used to choose a preferred model.
The panel row-mode score worsened over its short three-epoch demo, illustrating
why a proper matched experiment is still needed. There has been no original-data
benchmark, GPU performance test, multi-GPU validation or accuracy-equivalence claim.

## Remaining boundaries

This is a reusable reconstruction foundation, not an automatic forecasting or
experiment-management platform. See DESIGN.md for memory costs, identity/time
contracts, float32 adapter precision, overlapping-window metric interpretation,
and intentionally excluded legacy tools. No license or GitHub publication was
chosen as part of the implementation.
