# Design and migration

## Preserved ideas

Masked self-supervised reconstruction; explicit value/missingness information;
sinusoidal time positions; optional feature/entity embeddings; attention applied
along one axis at a time; temporal-block and full-trajectory masks; MSE, MAE and
Huber losses; overlapping-window imputation; preservation of observed values.

## Architecture

`AxialReconstructor` encodes four channels per cell: sanitized value, visible,
missing-but-valid, and valid. Observed targets become missing when hidden. No
channel tells the model the true target's original availability status.

In **cell mode**, each scalar becomes a hidden vector. Optional identity
embeddings are added. Attention traverses the configured axes. In **row mode**,
embedded features are flattened and projected to one hidden vector per remaining
grid coordinate, and the output head emits the full feature row. Row mode keeps
the original fixed-width feature bottleneck for comparison.

`schedule="interleaved"` cycles through all attention axes once per depth.
`schedule="stacked"` applies depth layers along the first axis, then the second,
and so on. Every layer has independently initialized parameters, pre-norm
attention, a feed-forward sublayer and residuals. Final normalization precedes
the prediction head. There are no inherited experiment classes.

`AxisAttention` folds non-attended axes into batch, attends along the chosen axis,
then restores shape. Boolean allowed-key masks follow [PyTorch SDPA semantics](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
Empty key sets temporarily allow a diagonal to avoid undefined softmax; invalid
query outputs are then cleared. Valid queries can always attend to themselves.
Attention dropout is disabled explicitly during evaluation.

For a grid with N cells and axis lengths L_i, attention scores scale as roughly
N times the sum of L_i per head/layer, rather than N squared for joint attention.
Cell mode still has many more tokens than row mode. Dense masks and hidden states
can consume substantial memory for large grids; this release does not implement
sparse attention or automatic chunk-size selection. Missing-but-valid query
tokens remain keys so their evolving contextual representations can communicate.

## Time and identity

Core values are `(batch, *config.axes)`. Positions may be `(T,)` or `(B,T)`, must
be finite and increasing, and can describe irregular time gaps. Causality follows
axis order. Default positions are 0..T-1; the window adapter supplies positions
from the original series so windows share a time origin.

Array adapters use ordinal positions unless supplied. CSV adapters subtract the
first timestamp and divide elapsed seconds by `time_scale`; numeric times use
the same subtraction/division convention. Persist the training origin and units
when preparing separately loaded inference data. Two independently loaded files
will otherwise have different position origins. TimeSeries stores float32 values
and positions; precision collisions in increasing positions are rejected. The
core model accepts higher precision tensors if needed and can be converted with
`.double()`. Very long sequences or very large position offsets may need an
appropriate time scale or a different positional encoding.

Identity embeddings are optional, not mandatory panel assumptions. If no
embedding is configured, non-time axes in cell mode are permutation equivariant.
If an embedding is configured and IDs are omitted, IDs default to axis indices.
Supply stable `axis_ids` when changing order or selecting a feature/entity subset.
Vocabulary size bounds IDs, not necessarily the current axis length. Out-of-range
IDs raise an error; there is no silently invented unknown-ID mapping.

The fitted standardizer uses the final feature dimension, pooled over all other
dimensions. It never fits itself during transform or inference. Preserve feature
order or reorder the fitted statistics explicitly. Per-entity normalization is
a dataset-specific choice and is not part of this initial reusable scaler.

## Data contracts and validation

`TimeSeries` supports unbatched `(T,F)` and `(E,T,F)` CPU data. Structural absence
is always caller-supplied. For tabular panels, absent entity/time rows may be
marked missing or invalid. Entirely unobserved features are not automatically
declared structural. No frequency resampling or duplicate aggregation happens
implicitly. Required feature names are explicit. Identifier labels and full
timestamps survive table conversion.

For future-data validation, split raw time points first, with an optional gap.
Then fit scaling on the training partition and build each partition's windows.
This conservative split does not use training context in the first validation
window. A production rolling-origin forecast evaluator may choose to supply
past context explicitly, while scoring only future targets.

For imputation validation on the same grid, hold out cells globally before
scaling and windowing. Their values remain in the target tensor but their input
visibility is false in every window. The scaler's fit mask excludes them. The
model sanitizes unavailable values before any learned operation. WindowDataset
rejects evaluation targets that are still visible, and train_epoch also rejects
this contract violation when handed custom batches.

Epoch training and window-evaluation losses are weighted by actual selected
target counts. Repeated targets in overlapping windows are repeated occurrences;
they are not independent validation examples. Use merged imputation followed by
`masked_loss` for unique-cell metrics, as the examples do. Empty training batches
are skipped without optimizer steps; an entirely empty epoch raises an error.

## Deliberately outside the core

No hardcoded countries, feature families, cutoff years, winsorization defaults,
country OOV dropout, AR benchmark, bootstrap orchestration, tuning grid, plotting
framework or cluster launch scripts. The original project retains those tools.
No automatic feature selection, implicit clipping, or post-fit scaler fallback.

The trainer exposes one epoch rather than a second experiment framework. Callers
own scheduling, early stopping, logging and optimizer choices. Checkpoints store
inference state, not optimizer/RNG/scheduler state for exact training resumption.
Distributed training, mixed-precision training orchestration and calibrated
uncertainty are not implemented. The PyTorch model can be integrated into a
larger trainer, but those integrations need their own validation.

## Migration

1. Express data as a grid and explicitly choose missing versus structural cells.
2. Record feature/entity identities and time units; set matching config axes.
3. Select cell attention, or row mode with a fixed feature count for a closer
   legacy-style baseline. A panel row baseline uses `attention_axes=("time",
   "entity")` and `schedule="stacked"`.
4. Split/hide targets before fitting statistics; use the fitted scaler everywhere.
5. Train from scratch. Old weights cannot be loaded into this implementation.
6. Compare both modes and the old model on the same leakage-controlled task,
   training budget, masks and preprocessing. Correctness tests do not establish
   forecast/imputation performance equivalence or superiority.
