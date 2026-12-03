# Train/test reconstruction plots

Seed 11, entity 0/feature 0 for every process; no example selected by score. Training segment 0–63 was part of fitting; test segment 256–319 was not. The validation-selected saved checkpoints are reused without retraining.

Two eight-step gaps (local indices 16–23 and 40–47) hide only the displayed trajectory; all other inputs remain visible. These are new diagnostic masks, not the masks used for the published benchmark scores. Training reconstructions are in-sample diagnostics and must not be interpreted as generalization results. Attention is bidirectional: these are imputations, not forecasts. Colored lines show hidden-cell predictions only, without copying truth into them.
