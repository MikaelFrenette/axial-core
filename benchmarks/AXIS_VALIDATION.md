# Frozen causal axis validation

Protocol written before inspecting these results. Seeds 404, 505 and 606 are
new relative to the earlier AR runs. No hyperparameter search or post-result
process changes. Train/validation/test sizes 1024/256/256; AdamW lr 0.002,
weight decay 0.001, clipping 1, batch 16, window 32, 4000 updates. Progressive
gap/tail curriculum reaches its final stage during the original 2000 updates.
Width 24, four heads, depth one, feed-forward 48, zero dropout. Every 200
updates select minimum validation NMSE, equally weighting random 20% missingness
and eight-step gaps. Test never selects weights.

Processes (all innovations independent unless the equations share a variable):

- AR: stationary x[t] = .85 x[t-1] + sqrt(1-.85^2) epsilon[t]. Row tokens.
- Covariates: stationary unit-variance u follows AR(.7), distractor v follows
  AR(.3); y[t] = .5 y[t-1] + .7 u[t] + .2 epsilon[t]. Discard 256 warmup points.
  Three columns [y,u,v], cell tokens, time then feature attention, feature IDs.
- Panel: stationary unit-variance common factor f follows AR(.8); each e_i
  independently follows stationary unit-variance AR(.4). Observations are
  x_i[t] = loading_i f[t] + .25 e_i[t], loadings [1,.8,-.7]. Discard 256 warmup
  points. Three entities, one feature, row tokens; time then entity attention,
  entity IDs. Entity zero is the reconstruction target.

Only target channel zero is artificially hidden and contributes to training
loss/evaluation. Auxiliary features/entities are observed, including at the target
timestamp. This is a deliberate information-availability diagnostic, not a test
of arbitrary simultaneous missingness. Each channel is standardized using training
statistics only. Missing validation targets remain missing in later test history.
Every validation/test input physically ends at the target; attention is causal.
Historical interior training gaps may use bidirectional context.

For covariates and panel, train two identically initialized models with identical
window/mask streams: auxiliary inputs visible versus always marked unavailable.
The latter retains the same architecture and parameter count. Separately evaluate
the full-input selected model with auxiliaries removed or independently permuted
within each target's 32-step prefix (permutation seed 900000+target timestamp).
Shuffling never draws from after the target. These inference perturbations are
distribution shifts; they show dependence, not causal feature importance. Matched
retraining measures the benefit of available auxiliary information. No claim that
attention beats other multivariate architectures follows from this design.

References: target-only fitted AR(1), persistence, and training-fitted linear
regression on contemporaneous auxiliary channels. The latter has no target-history
input and is not an optimal-process oracle. Metrics are target MSE divided by its
training variance; average scenarios equally within seed, then report seed mean
and sample standard deviation. No acceptance threshold based on test performance.

For every fitted model and inference condition, perturb hidden truth plus all
future values and masks and require identical earlier predictions. Store process
arrays, masks, checkpoints, predictions, histories, configuration and source hashes.

Reproduce from repository root:

```sh
python -m benchmarks.axis_validation --output outputs/axis-validation-v1
python -m benchmarks.report_axis_validation --run outputs/axis-validation-v1 --output docs/benchmarks/axis-validation-v1
```
