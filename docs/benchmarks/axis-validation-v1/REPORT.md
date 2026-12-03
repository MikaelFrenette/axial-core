# Frozen causal axis validation

The checks support useful temporal, feature and entity information use without
surfacing a blocking correctness issue. Fresh-seed AR NMSE is 0.5603 versus 0.5264
for fitted AR and 0.5863 for persistence. Covariate NMSE falls from 0.5198 with
matched no-auxiliary retraining to 0.0445 with full inputs (91.4% lower); panel
NMSE falls from 0.5954 to 0.1108 (81.4% lower). Full-input models outperform
their matched no-auxiliary controls on each of the three seeds in both layouts.

Removing or shuffling auxiliary inputs at inference substantially degrades both
full-input models, supporting actual dependence on that information. This alone
would be insufficient because it changes the input distribution; the matched
retraining results are the stronger benefit check. The auxiliary linear reference
scores 0.1848 on the covariate process and 0.1026 on the panel process: Axial is
better on the former and slightly worse on the latter. These diagnostics support
moving to reusable examples and real-data validation, not universal superiority
or readiness for arbitrary channel-availability patterns.

[Predeclared protocol](../../../benchmarks/AXIS_VALIDATION.md). Three fresh seeds; 4,000 updates, curriculum duration 2,000, window 32, batch 16, LR 0.002. Hidden width, depth and optimizer settings frozen; tokenization and axes reflect each dataset, so parameter counts differ across layouts. Checkpoints selected exclusively on causal validation.

Only target channel zero is hidden. Contemporaneous auxiliary observations are assumed available. Training-only scaling; validation/test inputs end at the target and never contain future data or future missingness. Missing validation targets remain unavailable in test history.

Mean ± sample SD over seeds; each seed weights the two masking scenarios equally. Lower NMSE is better.

## ar

| Model / condition | Random cells | Eight-step gaps | Average |
| --- | ---: | ---: | ---: |
| Full inputs | 0.4052 ± 0.1272 | 0.7154 ± 0.2790 | 0.5603 ± 0.2030 |
| Fitted AR(1) | 0.3514 ± 0.0887 | 0.7015 ± 0.2606 | 0.5264 ± 0.1731 |
| Last observation | 0.3507 ± 0.0548 | 0.8219 ± 0.3065 | 0.5863 ± 0.1735 |

## covariates

| Model / condition | Random cells | Eight-step gaps | Average |
| --- | ---: | ---: | ---: |
| Full inputs | 0.0399 ± 0.0203 | 0.0492 ± 0.0339 | 0.0445 ± 0.0271 |
| Aux removed at inference | 0.9931 ± 0.2651 | 0.9487 ± 0.2207 | 0.9709 ± 0.2407 |
| Aux shuffled at inference | 1.3610 ± 0.1424 | 1.0058 ± 0.3838 | 1.1834 ± 0.2320 |
| Retrained without aux | 0.2977 ± 0.1158 | 0.7419 ± 0.2276 | 0.5198 ± 0.1678 |
| Fitted AR(1) | 0.2772 ± 0.0761 | 0.6759 ± 0.1490 | 0.4766 ± 0.1103 |
| Last observation | 0.3111 ± 0.0859 | 1.0946 ± 0.1510 | 0.7028 ± 0.0346 |
| Linear auxiliary regression | 0.1918 ± 0.0578 | 0.1778 ± 0.0316 | 0.1848 ± 0.0388 |

## panel

| Model / condition | Random cells | Eight-step gaps | Average |
| --- | ---: | ---: | ---: |
| Full inputs | 0.1141 ± 0.0178 | 0.1075 ± 0.0196 | 0.1108 ± 0.0163 |
| Aux removed at inference | 0.9615 ± 0.2287 | 0.8777 ± 0.2482 | 0.9196 ± 0.2380 |
| Aux shuffled at inference | 1.5123 ± 0.4827 | 1.1082 ± 0.4285 | 1.3103 ± 0.4465 |
| Retrained without aux | 0.4673 ± 0.1259 | 0.7236 ± 0.3788 | 0.5954 ± 0.2521 |
| Fitted AR(1) | 0.4027 ± 0.1094 | 0.6381 ± 0.2799 | 0.5204 ± 0.1900 |
| Last observation | 0.5360 ± 0.0936 | 1.0486 ± 0.3099 | 0.7923 ± 0.2001 |
| Linear auxiliary regression | 0.1061 ± 0.0121 | 0.0992 ± 0.0126 | 0.1026 ± 0.0108 |

## Paired information-availability check

| Process / seed | Full inputs | Retrained without auxiliary inputs |
| --- | ---: | ---: |
| covariates / 404 | 0.0302 | 0.5100 |
| covariates / 505 | 0.0277 | 0.3571 |
| covariates / 606 | 0.0758 | 0.6923 |
| panel / 404 | 0.1004 | 0.4957 |
| panel / 505 | 0.1025 | 0.4084 |
| panel / 606 | 0.1296 | 0.8822 |

## Selected checkpoints

| Process / seed | Recipe | Parameters | Selected update | Validation NMSE |
| --- | --- | ---: | ---: | ---: |
| ar / 404 | full | 5665 | 1600 | 0.3030 |
| ar / 505 | full | 5665 | 2800 | 0.5432 |
| ar / 606 | full | 5665 | 1800 | 0.4773 |
| covariates / 404 | full | 10009 | 3800 | 0.0413 |
| covariates / 404 | no_aux | 10009 | 2800 | 0.5286 |
| covariates / 505 | full | 10009 | 2600 | 0.0339 |
| covariates / 505 | no_aux | 10009 | 3800 | 0.2963 |
| covariates / 606 | full | 10009 | 1600 | 0.0500 |
| covariates / 606 | no_aux | 10009 | 2400 | 0.6667 |
| panel / 404 | full | 10609 | 2600 | 0.0967 |
| panel / 404 | no_aux | 10609 | 2800 | 0.5122 |
| panel / 505 | full | 10609 | 1800 | 0.0742 |
| panel / 505 | no_aux | 10609 | 1800 | 0.2867 |
| panel / 606 | full | 10609 | 400 | 0.0790 |
| panel / 606 | no_aux | 10609 | 3600 | 0.6903 |

![Comparison](comparison.png)

## Reconstructions

First seed and fixed segments chosen by protocol, not by visual quality. Historical panels use fresh eight-step interior gaps and bidirectional reconstruction; the training curriculum itself uses one-to-two-step interior gaps and up-to-eight-step causal tails. Test panels use saved causal predictions. These are target reconstructions, not forecasts of a fully unavailable future interval.

![Train/test](train-test.png)

## Interpretation boundaries

Inference removal/shuffling is a distribution shift. Compare the independently retrained no-auxiliary model to measure the benefit of available information. The paired models retain identical architecture, initialization, and training window/mask streams. This is not a comparison proving attention is necessary or superior to other architectures. The simple auxiliary regression is trained only on the training segment and uses current auxiliary values, not target history.

The panel tests one target entity and two observed peers; the feature case tests one target, one informative covariate and one distractor. Arbitrary missingness across all channels, unseen entities, real data and GPU execution remain untested here. Three seeds are a diagnostic, not strong evidence of generalization.

All fitted models and inference conditions passed hidden-truth, future-value and future-mask invariance checks. Configurations, hashes, scores and histories are saved alongside this report; raw arrays and checkpoints are in `outputs/axis-validation-v1`.
