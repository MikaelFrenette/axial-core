# Defined-process benchmark: first results

CPU experiment, three seeds (11, 23, 37), 200 updates/model. Offline imputation, not forecasting.

Protocol and process equations: [benchmark README](../../../benchmarks/README.md).

## Test NMSE

Each entry is mean ± sample standard deviation across three seeds, after equally averaging the three missingness scenarios within each seed. Lower is better. These are descriptive uncertainties, not confidence intervals.

| Process | Train mean | Interpolation | Legacy | New row | New cell | Known-process oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| independent_ar | 1.062 ± 0.124 | 1.268 ± 0.287 | 1.076 ± 0.081 | 1.055 ± 0.105 | 1.082 ± 0.094 | 0.859 ± 0.098 |
| coupled_var | 1.109 ± 0.246 | 1.078 ± 0.277 | 1.085 ± 0.463 | 0.985 ± 0.283 | 1.019 ± 0.315 | 0.663 ± 0.196 |
| factor_panel | 0.934 ± 0.168 | 0.679 ± 0.050 | 0.066 ± 0.007 | 0.075 ± 0.016 | 0.059 ± 0.014 | 0.016 ± 0.002 |
| white_noise | 0.918 ± 0.106 | 1.363 ± 0.252 | 0.922 ± 0.129 | 0.950 ± 0.116 | 0.934 ± 0.127 | 0.923 ± 0.110 |

![Comparison by missingness](comparison.png)

## Interpretation

- **Shared-factor structure is learned.** Averaged factor-panel NMSE is 0.066
  for the legacy model, 0.075 for new row mode and 0.059 for new cell mode,
  versus 0.934 for mean filling and 0.679 for interpolation. New cell mode has
  the lowest mean in each factor-panel masking scenario, but three paired seeds
  and overlapping variability do not establish a general architecture winner.
- **Temporal-only learning is weak in this setup.** Independent-AR neural
  results are close to mean filling. On random missing cells, the process-aware
  reference reaches 0.687 while the neural models are around 1.26–1.31. There is
  usable temporal information they are not exploiting well under this training
  setting. Entirely missing independent trajectories, by contrast, cannot be
  recovered from the other independent features; near-mean predictions are
  appropriate for that scenario.
- **Coupled VAR shows modest gains and large seed variation.** New row mode
  averages 0.985 versus 1.109 for mean filling. The process-aware reference is
  0.663. Do not treat the small model ranking as statistically settled.
- **The negative control behaves sensibly.** White-noise neural predictions
  perform around mean filling. Interpolation hurts because independent noise
  has no temporal smoothness. The known zero-mean predictor need not beat an
  estimated mean on every finite test sample.
- **Cell attention costs more.** For the factor panel it takes about 5.36 seconds
  per fit/selection run, versus 1.89 for row mode and 1.66 for legacy, and has more
  parameters. This experiment matches optimizer updates, not capacity or compute.

The next focused experiment should test temporal learning with more independent
training sequences, a larger update budget selected using validation, and a
fitted AR/VAR baseline. Keep this run fixed, use fresh test seeds for new design
decisions, and separate random-gap imputation from whole-trajectory recovery.

## Size and training cost

Times include training and validation checkpoint selection; they exclude test inference, data generation and oracle solves. CPU wall times are environment-specific.

| Layout | Model | Parameters | Mean fit + selection seconds |
| --- | --- | ---: | ---: |
| Time × features | legacy | 10,522 | 1.14 |
| Time × features | row | 7,564 | 0.87 |
| Time × features | cell | 10,033 | 1.84 |
| Entity × time × features | legacy | 10,570 | 1.66 |
| Entity × time × features | row | 12,508 | 1.89 |
| Entity × time × features | cell | 14,977 | 5.36 |

## Reconstruction example

The first seed and first masked trajectory are shown without choosing an example by model score. Ground truth is shown only for assessment; models receive the visible cells.

![Factor reconstructions](factor-reconstructions.png)

## Reproducibility and limits

The adjacent CSV/JSON files contain per-seed scores, summaries, validation histories, process matrices, configuration and source hashes. Raw generated arrays, masks, predictions and weights are in `outputs/defined-processes-v1/` and ignored by Git. No private dataset was used.

The oracle knows the exact process and uses a longer context. Neural models share updates/windows/masks, not parameter count or compute. One small hyperparameter setting and three seeds do not establish an architecture ranking. Legacy code is evaluated under the common clean harness, not its original experiment pipeline.
