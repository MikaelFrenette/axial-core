# Temporal availability policy

For this project, later-period patching (validation, test and deployment) must
use only information available at or before the timestamp being reconstructed.
Historical training-set imputation may use bidirectional temporal context inside
the training partition. Never let training preprocessing or windows cross into
later partitions.

- Save deployment models with `AxialConfig(causal=True)`.
- Explicit `model(..., causal=False)` is available for historical training gaps.
- Explicit `model(..., causal=True)` applies causality to every temporal layer.
- For later-period evaluation, use rolling windows ending at the target time,
  hide the target, and exclude any unavailable covariates. Physical truncation
  provides an additional boundary beyond causal attention masks.
- Earlier observations in a later period may be used after they become available.
  This is online patching, not a fixed-origin forecast with the entire future hidden.
- Do not feed hidden ground truth back as observed values. Train scalers on the
  training partition only and select checkpoints using causal validation scores.
- Verify that changing future values and future visibility masks leaves earlier
  predictions unchanged.

The earlier `defined-processes-v1` experiment allowed bidirectional test context.
It remains an offline-imputation reference, not an acceptable later-period
patching result. Its scores are not directly comparable to causal evaluation.

The AR curriculum experiment uses a single AR(1) series, coefficient 0.85, fresh
seeds 101/202/303, and disjoint 1024/256/256 time-point partitions. Five arms share
the same row-token temporal model, initialization, window stream and 2000-update
budget: original mask mix; one/two-step interior gaps; causal tails of length
1–8; 50/50 interior-gap/fixed-tail mixture; and the same mixture with maximum
tail length progressing 1,2,4,8 over four equal training stages. The last two arms
isolate horizon progression while keeping the attention-task mixture fixed.

All validation/test predictions use a 32-point window ending at the target and
causal attention. Two validation/test scenarios are random missing cells and
eight-step blocks. Mean validation NMSE across the scenarios selects checkpoints
every 200 updates; test data never selects weights. Fitted AR, known AR, last
observation and training-mean references all use past observations only.
