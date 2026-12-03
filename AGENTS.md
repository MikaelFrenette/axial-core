# Temporal information boundary

User requirement: bidirectional temporal context is permitted when patching the
historical training set. Patching later periods (validation, test, deployment)
must never use observations or missingness information from after the target
timestamp. Keep this distinction explicit in implementations, plots and reports.

Use causal deployment defaults and past-only rolling contexts for later-period
evaluation. Test future-value and future-mask invariance. Do not fit preprocessing
on later-period values. Earlier observations may be used as time advances; a
fixed-origin forecasting task must instead hide all unavailable future inputs.

The archived defined-processes-v1 benchmark is bidirectional offline imputation.
Do not describe it as causal test performance. See docs/TEMPORAL_POLICY.md and
the causal AR curriculum report for the current protocol.
