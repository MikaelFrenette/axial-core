# AR curriculum with causal later-period evaluation

Compared with the paired 2,000-update run, progressive gap/tail training reduces
average test NMSE from 0.5452 to 0.5102 (6.4%). Fixed gap/tail training improves
from 0.5618 to 0.5306 (5.6%). Fitted AR(1) remains better overall at 0.4831.
Progressive training selects updates 2200, 2600 and 3600 for seeds 101, 202 and
303 respectively. This is a modest average gain across three seeds, not evidence
of a general advantage. See the [paired controls and full comparison](BUDGET_COMPARISON.md).

Protocol: [temporal policy](../../TEMPORAL_POLICY.md). 3 seeds, 1024/256/256 time-point splits; one AR(1) variable with coefficient 0.85; identical model and 4000 updates per arm. Curriculum progression lasts 2000 updates.

All validation and test predictions use causal attention and a physically truncated window ending at the target. No future values or future missingness indicators are supplied. Earlier visible test observations are available as time progresses: this is online patching, not a single fixed-origin forecast.

## Test results

Mean ± standard deviation across three seeds, lower is better. Average gives each masking scenario equal weight.

| Recipe/reference | Random cells | Eight-step gaps | Average |
| --- | ---: | ---: | ---: |
| Previous mask mix | 0.350 ± 0.125 | 0.757 ± 0.195 | 0.553 ± 0.060 |
| Short gaps only | 0.444 ± 0.310 | 0.890 ± 0.413 | 0.667 ± 0.209 |
| Causal tails only | 0.468 ± 0.165 | 0.776 ± 0.074 | 0.622 ± 0.050 |
| Gap/tail: fixed horizons | 0.380 ± 0.119 | 0.681 ± 0.125 | 0.531 ± 0.096 |
| Gap/tail: progressive horizons | 0.366 ± 0.180 | 0.654 ± 0.131 | 0.510 ± 0.132 |
| Fitted AR(1) | 0.294 ± 0.094 | 0.672 ± 0.125 | 0.483 ± 0.060 |
| Known AR(1) | 0.291 ± 0.092 | 0.673 ± 0.137 | 0.482 ± 0.044 |
| Last observation | 0.311 ± 0.081 | 0.979 ± 0.378 | 0.645 ± 0.224 |
| Training mean | 1.065 ± 0.560 | 1.175 ± 0.432 | 1.120 ± 0.369 |

![Comparison](comparison.png)

## Reconstructions

First seed, preselected training/test segments. Training panel uses newly hidden in-sample gaps and bidirectional attention; test panel uses saved causal predictions on the evaluation mask. Colored lines show hidden targets only.

![Train and test](train-test.png)

![Errors by horizon](horizon-errors.png)

## Controls and limitations

The two mixed arms differ only in tail horizon progression; both alternate bidirectional short interior gaps with causal tails. The previous-mix and short-gap-only arms use bidirectional training, so comparisons with tail-only also change the attention/task mix. Every arm saves causal deployment defaults. Checkpoint selection uses causal validation only; test data never selects weights.

Past-only AR references use training-fitted coefficients (or known true coefficient). Checkpoints, raw arrays, masks and predictions are in `outputs/ar-curriculum-causal-4k`. Adjacent CSV/JSON files record metrics, histories, source hashes and protocol. All 15 fitted models passed an operational future-value-invariance check. Unit tests also perturb hidden truth and future masks and verify causal overrides across multiple axial layers.

The first offline benchmark used different data sizes, variables, seeds and budgets and allowed future test context. Do not compare its numerical scores directly. Three seeds and one process are a diagnostic, not a general architecture ranking. No real dataset or multi-entity case was tested in this ablation.
