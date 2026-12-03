# AR curriculum with causal later-period evaluation

Protocol: [temporal policy](../../TEMPORAL_POLICY.md). Three fresh seeds, 1024/256/256 time-point splits; one AR(1) variable with coefficient 0.85; identical model and 2000 updates per arm.

All validation and test predictions use causal attention and a physically truncated window ending at the target. No future values or future missingness indicators are supplied. Earlier visible test observations are available as time progresses: this is online patching, not a single fixed-origin forecast.

## Test results

Mean ± standard deviation across three seeds, lower is better. Average gives each masking scenario equal weight.

| Recipe/reference | Random cells | Eight-step gaps | Average |
| --- | ---: | ---: | ---: |
| Previous mask mix | 0.341 ± 0.132 | 0.771 ± 0.331 | 0.556 ± 0.144 |
| Short gaps only | 0.441 ± 0.312 | 0.843 ± 0.473 | 0.642 ± 0.253 |
| Causal tails only | 0.468 ± 0.165 | 0.776 ± 0.074 | 0.622 ± 0.050 |
| Gap/tail: fixed horizons | 0.430 ± 0.195 | 0.694 ± 0.140 | 0.562 ± 0.133 |
| Gap/tail: progressive horizons | 0.387 ± 0.135 | 0.704 ± 0.145 | 0.545 ± 0.062 |
| Fitted AR(1) | 0.294 ± 0.094 | 0.672 ± 0.125 | 0.483 ± 0.060 |
| Known AR(1) | 0.291 ± 0.092 | 0.673 ± 0.137 | 0.482 ± 0.044 |
| Last observation | 0.311 ± 0.081 | 0.979 ± 0.378 | 0.645 ± 0.224 |
| Training mean | 1.065 ± 0.560 | 1.175 ± 0.432 | 1.120 ± 0.369 |

![Comparison](comparison.png)

## Interpretation

The progressive mixture has the lowest mean among the neural training recipes,
but its advantage is small: 0.545 versus 0.562 for the fixed mixture and 0.556
for the previous mask mix. Across three seeds these differences are not decisive.
Progression improves the fixed mixture's random-cell mean but slightly worsens
its eight-step-block mean (0.704 versus 0.694); it is not a uniform improvement.

All neural arms beat training-mean filling on average. Temporal dependence is
being learned under this larger-data, longer-training, single-variable setup.
The previous mix also improves, so this experiment does not identify curriculum
as the cause of the earlier mean-like reconstruction failure. Data volume,
training duration, dimensionality and evaluation protocol changed relative to
the archived initial experiment.

The fitted AR(1) baseline remains stronger at 0.483 average NMSE. For this exactly
linear process that baseline is correctly specified and is an important target.
The tail-only recipe is not the best neural recipe here. More seeds and targeted
diagnostics are needed before making progressive masking the library default.

## Reconstruction example

First seed, preselected training/test segments. Training panel uses newly hidden in-sample gaps and bidirectional attention; test panel uses saved causal predictions on the evaluation mask. Colored lines show hidden targets only.

![Train and test](train-test.png)

![Errors by horizon](horizon-errors.png)

## Controls and limitations

The two mixed arms differ only in tail horizon progression; both alternate bidirectional short interior gaps with causal tails. The previous-mix and short-gap-only arms use bidirectional training, so comparisons with tail-only also change the attention/task mix. Every arm saves causal deployment defaults. Checkpoint selection uses causal validation only; test data never selects weights.

Past-only AR references use training-fitted coefficients (or known true coefficient). Checkpoints, raw arrays, masks and predictions are in `outputs/ar-curriculum-causal-v1`. Adjacent CSV/JSON files record metrics, histories, source hashes and protocol. All 15 fitted models passed an operational future-value-invariance check. Unit tests also perturb hidden truth and future masks and verify causal overrides across multiple axial layers.

The first offline benchmark used different data sizes, variables, seeds and budgets and allowed future test context. Do not compare its numerical scores directly. Three seeds and one process are a diagnostic, not a general architecture ranking. No real dataset or multi-entity case was tested in this ablation.
