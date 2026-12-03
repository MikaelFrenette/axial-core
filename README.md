# Axial Core

Reusable PyTorch axial attention for time-series reconstruction and imputation.
Built from scratch after reviewing the original Transformik Axial model.

The model knows tensor axes, masks and optional identity IDs. It does not know
countries, economic variables, CSV paths, dataset cutoffs or experiment folders.

## Install and run

Python 3.10+:

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python examples/synthetic.py --layout series --epochs 5
python examples/synthetic.py --layout panel --tokenization cell --output outputs/panel.pt
python examples/synthetic.py --layout panel --tokenization row --output outputs/row.pt
```

For library use, `pip install -e .` installs the torch/numpy core.
Add `.[tables]` for pandas and CSV adapters. Choose a PyTorch build appropriate to
your hardware. The examples default to CPU; no external dataset is required.

## A model without a dataset-specific pipeline

```python
import torch
from axial_core import AxialConfig, AxialReconstructor

model = AxialReconstructor(
    AxialConfig(
        axes=("time", "feature"),
        vocab_sizes={"feature": 8},
        d_model=32,
        n_heads=4,
        depth=2,
    )
)
values = torch.randn(4, 48, 8)  # batch, time, feature
values[:, 10:14, 2] = float("nan")
prediction = model(values)  # same shape; NaNs are treated as missing
```

For a panel, use `axes=("entity", "time", "feature")` and a `(B,E,T,F)` tensor.
The low-level model supports any named grid containing a time axis. The supplied
data/window adapters cover `(T,F)` and `(E,T,F)` unbatched time series.

| Mode | Tokens | Attention | Feature count |
| --- | --- | --- | --- |
| `cell` (default) | One scalar cell | Every named axis, including features | Variable; IDs must fit any configured vocabulary |
| `row` | All features at one time/entity | Time and other non-feature axes | Fixed count and order |

Cell mode is a deliberate extension of the old architecture. Row mode retains
its feature-compression approach. Set `attention_axes=("time", "entity")` and
`schedule="stacked"` in row mode to follow its time-stack-then-entity-stack order.
Neither mode is weight-compatible or numerically identical to the legacy model.

## Masks and causal behavior

For later-period patching, follow the [temporal availability policy](docs/TEMPORAL_POLICY.md):
save a causal model and evaluate using past-only windows. Bidirectional context
is permitted for historical training-set reconstruction. An explicit
`model(..., causal=False)` override supports those training tasks; the saved
configuration can remain `causal=True` for deployment.

- `observed_mask`: values visible to the model; inferred from finite values if omitted.
- `valid_mask`: cells that exist; false means structural absence or padding.
- `hide_mask`: temporarily hide observed targets for self-supervised training.

All masks are boolean and match the values. Hidden and naturally missing cells
are encoded identically. Their filler values cannot influence predictions.
Invalid cells cannot act as attention keys and output zero. The imputation helper
leaves them NaN and preserves observed values exactly.

`causal=True` applies a causal mask along time in **every** temporal layer.
The config is the default in every phase; a per-call boolean override explicitly
selects a different policy for historical training tasks. It allows same-time
covariates. Forecasting still requires hiding unavailable targets/covariates and
using a suitable future holdout; causal attention alone does not set up a forecast.
Default bidirectional attention is appropriate for offline imputation.

## Data and training

```python
from dataclasses import replace
from torch.utils.data import DataLoader
from axial_core import (
    TimeSeries,
    chronological_split,
    FeatureStandardizer,
    WindowDataset,
    MaskSampler,
    train_epoch,
    impute_series,
)

series = TimeSeries(torch.randn(120, 8))  # also accepts NumPy arrays
train, validation = chronological_split(series, train_stop=90)
scaler = FeatureStandardizer().fit(train.values, train.observed_mask)
train = replace(train, values=scaler.transform(train.values))
loader = DataLoader(WindowDataset(train, window_size=24), batch_size=4)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
metrics = train_epoch(model, loader, optimizer, sampler=MaskSampler(mode="mixed"))

scaled = replace(series, values=scaler.transform(series.values))
filled = scaler.inverse_transform(impute_series(model, scaled, window_size=24))
filled = torch.where(series.observed_mask, series.values, filled)
```

Split time points **before** creating windows. For masked holdout validation,
use `series.holdout(mask)` before fitting statistics or making windows, and pass
the returned target mask to `WindowDataset`. `evaluate` scores explicit targets;
the examples also show unique-cell scoring after merging window predictions.

Missingness is not automatically interpreted as structural absence. Empty
training features are rejected by the scaler, and epochs without eligible
targets raise an error. Windows are sliced lazily, including sequence tails.

## Bring your own CSV

```sh
python examples/train_csv.py sensors.csv --time timestamp --features temperature pressure --epochs 10 --output outputs/sensors
python examples/train_csv.py machines.csv --time timestamp --entity machine_id --features temperature pressure --output outputs/machines
```

Use `--time-kind numeric --time-scale 1` for numeric time steps. Datetime input is
normalized to UTC and retains intraday precision; the default position unit is
one day (`--time-scale 86400`). The adapter rejects duplicate entity/time keys and
missing requested columns. CSV export writes the full aligned grid. See
[data contracts](docs/DESIGN.md) for structural gaps, positions and identity mapping.

## Save and reuse

`save_checkpoint` stores model config, weights, optional fitted scaler and
caller-supplied JSON metadata in one versioned bundle. `load_checkpoint` returns
all three using weights-only loading. Record feature order, identity mappings,
time units and origin in metadata; the CSV example does this. Existing files are
not overwritten by default. These are inference bundles, not training-resume files.

The code is reusable across datasets; trained weights are not automatically
universal. Learned IDs and scaling statistics retain the meaning of the training
data. Use the same mapping at inference, or train a model for the new schema.

## Review and scope

The [causal AR curriculum experiment](docs/benchmarks/ar-curriculum-causal-v1/REPORT.md)
compares five masking recipes while strictly excluding future information from
validation and test predictions. It follows the later-period information boundary.

The [longer-training comparison](docs/benchmarks/ar-curriculum-causal-4k/BUDGET_COMPARISON.md)
doubles the budget to 4,000 updates while retaining the original curriculum timing.

The [frozen axis validation](docs/benchmarks/axis-validation-v1/REPORT.md) checks
fresh AR realizations, informative covariates in cell mode, and shared-factor
entities in row mode. It includes matched retraining without auxiliary inputs
and past-only removal/shuffling diagnostics.

The [defined-process benchmark](docs/benchmarks/defined-processes-v1/REPORT.md)
compares legacy, row and cell models on known AR, VAR, factor-panel and white-noise
processes. It includes seeded data generation, three missingness scenarios,
simple baselines and a known-process conditional predictor. See the
[benchmark protocol](benchmarks/README.md) to reproduce the run.

- [Legacy review](docs/LEGACY_REVIEW.md): confirmed defects, evaluation risks and retained logic.
- [Design and migration](docs/DESIGN.md): contracts, tradeoffs and excluded experiment machinery.
- [Validation](docs/VALIDATION.md): executed tests and practical limits.

The original extraction in `../axial-timeseries` remains unchanged. This project
has its own Git repository and CI definition.
No open-source license has been selected yet.
