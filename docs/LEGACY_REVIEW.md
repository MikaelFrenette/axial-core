# Review of the original Axial implementation

Reviewed the copied `../axial-timeseries` implementation on 2026-12-03. Scope:
model/backbone, preprocessing/scaler, window data, mask sampling, losses, trainer,
validation splitting and assessment, inference, checkpoint behavior, distributed
training flow, configs and the existing test baseline. Plotting and cluster
utilities were inventoried as application code, not ported or fully revalidated.
References below are relative to `../axial-timeseries/src/ts_bert/`.

## What the old model actually does

`axial/model.py:124-188` embeds each value and its flags, combines feature identity,
flattens every feature in a row into a fixed-width vector, adds country identity
and time position, applies all temporal layers, then all country layers. Its
feature embeddings do not make the feature dimension an attention axis. This
is a valid architecture, but it fixes feature count/order and assumes a panel.
The rewrite retains this option as row mode and adds true cell-axis attention.

## Confirmed defects and behavior mismatches

| Finding and evidence | Implication | Rebuild treatment |
| --- | --- | --- |
| `axial/model.py:124-135` clears reconstruct_mask values but not arbitrary unobserved input values. Probe: putting NaN in an unobserved cell makes outputs nonfinite; changing its filler to 1000 changes outputs (max absolute difference 62.1462 in a seeded tiny model). | Existing loaders usually fill missing cells, but the model itself is unsafe as a reusable API. | Sanitize every unavailable/invalid cell before encoding; invariance and gradient tests. |
| `axial/model.py:206-212` assigns a full cosine vector into the shorter odd-index slice. Probe: model_dim=9 with three heads fails construction. | Valid odd hidden dimensions fail. | Sinusoidal encoding handles odd widths; tested. |
| `model/backbone.py:64-74` constructs one layer then clones it via TransformerEncoder. Probe: layer 0 and 1 attention weights are exactly equal initially. | Independent parameters start identically, which is an initialization pitfall, not proof of failed learning. [PyTorch documents this behavior](https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.transformer.TransformerEncoder.html). | Construct every layer independently. |
| `panel/masking.py`, `_sample_one`: max(1, round(ratio*n)) masks at least one pair even with ratio=0. Probe: zero ratio selected four cells. | Direct sampler calls do not honor zero masking. | Validate probabilities; zero ratio returns an empty mask. |
| `axial/loss.py`: allowed empty masks return a detached scalar zero. Probe: requires_grad=False. | train_step's unconditional backward fails if the empty-mask escape hatch is used. | Skip empty batches before forward/backward/optimizer; fail clearly if an epoch has no targets. |
| `axial/preprocessing.py:130-135` clips scaled values, but `axial/predictor.py` `_scale_dataframe` only scales. | When winsorization is enabled, inference receives a different value range than training. | No implicit clipping; one reusable fitted transform. |
| `axial/predictor.py`, `_normalize_date_value`, formats dates as YYYY-MM-DD while the panel date axis preserves full timestamps. | Intraday keys can fail lookup or collapse time distinctions. | Full UTC timestamps retained and tested with intraday panel data. |
| `_build_panel` and `_build_scaled_panel` assign rows into the same entity/date cells without rejecting duplicates. | Later duplicate rows can silently overwrite earlier values. | Reject duplicates; caller must choose aggregation. |
| Existing suite: 47 pass, 4 fail. Two AR tests use removed statsmodels `old_names`, one test hardcodes `/tmp`, one predictor fixture lacks dates. | Baseline is not portable or fully green with the tested dependencies. These four also fail in the original repo. | Optional AR evaluator omitted; new tests use portable temporary directories and explicit contracts. |

Probe code and the captured output are in `tools/audit_legacy.py` and
`legacy-probe-results.json`. These probes operate on the old source, not on a
mock recreation. Existing loaders mitigate some model-input defects; the table
does not claim every historical experiment was affected.

To rerun the optional probes, use an environment with the legacy project's
dependencies installed, then run `python tools/audit_legacy.py --source
../axial-timeseries`. Those legacy dependencies are not required by axial-core.

## Evaluation and modeling pitfalls found by code inspection

| Finding | Why it matters | Rebuild policy |
| --- | --- | --- |
| Scaling runs in preprocessing before `train_cli._split_dataset` selects validation cells. | Even globally hidden input targets influence fitted means/stds and possibly feature retention. Default cutoff avoids post-cutoff scale fitting but does not remove in-period cell holdouts from preprocessing. | Hide/split before scaler fit; tested by perturbing held-out truths. |
| `random_window` uses random_split on stride-one overlapping windows (`axial/train_cli.py:190-197`). | The same observations can occur in both training and validation windows. This is not a clean future-data estimate. | Split raw time points before windows; optional gap. |
| Training reconstruction targets keep observed_mask=True while natural missing cells have False. Holdout wrapper clears it for validation. | Encoded flags differ between ordinary training masks and deployment/validation missingness. The model can distinguish task origin. | Visibility is computed after hiding; both use identical input channels. |
| Trainer `_resolve_causal_temporal` unconditionally returns True during evaluation; training defaults to full attention. Predictor also defaults causal. | Evaluation may silently test a different attention policy. Full-context imputation and causal nowcasting answer different questions. | Causality is persisted in model config and shared across phases. |
| Fallback validation without a validation_mask reconstructs every observed nonstructural cell. | It hides all visible observations, a different task from ordinary partial corruption; sparse windows may be empty. | Require explicit finite hidden targets. |
| Structural pairs are inferred from no observations over the available time span, but no structural/padding attention mask is passed to either backbone. | Missingness is conflated with nonexistence, and invalid token representations can affect other predictions. | Explicit validity mask; invalid keys and outputs excluded. |
| Predictor targets `~observed_window`, including structural cells; full reconstruction mode also sees observed inputs. | Structural absence is filled, and full-reconstruction output is not an honest held-out reconstruction score. | Impute valid missing cells only; evaluation uses separate hidden truth. |
| `fit_scaler_on_full_data=True` permits future-statistics fitting. Inverse fallback `_compute_global_feature_stats` uses the full raw frame. | Future information can enter nominally causal preprocessing under those paths. | No automatic full-data fit or inference fallback. |
| Single-device trainer averages batch means using configured batch size, including the partial last batch. DDP averages using example count, not target-cell count. | Reported epoch losses can be biased when masked target counts differ. | Accumulate loss sums weighted by actual targets. |
| DDP uses drop_last=False DistributedSampler for validation. | Samples may be repeated to divide work evenly; reported metrics need deduplication or explicit occurrence semantics. Multi-GPU behavior was not executed here. | Initial trainer is single-process; no unverified distributed claims. |
| Preprocessing materializes every overlapping window and copies repeated IDs. | Storage grows roughly with window length times the original grid. | Slice windows lazily. |
| Positions restart at zero for every old window; absolute date IDs are discarded before model forward. | One timestamp receives different position codes across overlapping windows. Relative windows can be intentional, but averaging mixes those contexts. | Window adapter uses a consistent position origin; core allows caller-supplied positions. |
| Feature selection/prediction silently filters missing or nonnumeric requested columns. | Data schema drift can change dimensions or feature meaning. | CSV adapter requires explicit columns and rejects missing/nonnumeric values. |
| Scaler `get_stats` is described as incremental but `_merge_stats` overwrites means/stds for repeated features rather than merging sufficient statistics. | Repeated fits should not be interpreted as an online mean/variance estimator. | Plain fit replaces state; no incremental claim. |
| Model weights, config, scalers and tokenizers are separate files, with pickle-based preprocessing objects. | Reuse requires matching the right files and identities. | Versioned inference bundle with architecture, weights, optional tensor scaler state and JSON metadata. |

## What is not established

These findings do not show that the old model's useful results were invalid.
Their effect depends on the selected configs, masks and task. No original
private dataset or checkpoint was copied into this project, and no large-scale
retraining or old/new predictive benchmark was run. The new implementation has
correctness and synthetic learning evidence, not a claim of superior accuracy.
