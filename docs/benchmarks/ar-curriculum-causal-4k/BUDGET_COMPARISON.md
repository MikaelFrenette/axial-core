# Paired training-budget comparison

The first 2,000 updates match exactly for all 15 fits (training losses and validation scores). Data, scaling, evaluation masks, target indices and baseline predictions also match exactly. Curriculum timing is fixed at 2,000 updates; only the maximum training budget changes. Each budget selects checkpoints using validation only.

Test NMSE, equally weighted across the two masking scenarios and three seeds; lower is better.

| Recipe | 2,000 updates | 4,000 updates | Change | Selected steps at 4k (seed order) |
| --- | ---: | ---: | ---: | --- |
| Previous mask mix | 0.5557 | 0.5533 | -0.4% | 2000, 2800, 3600 |
| Short gaps only | 0.6420 | 0.6670 | +3.9% | 400, 2000, 3000 |
| Causal tails only | 0.6220 | 0.6220 | +0.0% | 1800, 1800, 1400 |
| Gap/tail: fixed horizons | 0.5618 | 0.5306 | -5.6% | 3200, 2600, 3200 |
| Gap/tail: progressive horizons | 0.5452 | 0.5102 | -6.4% | 2200, 2600, 3600 |
| Fitted AR(1) | 0.4831 | 0.4831 | +0.0% |  |

Negative changes mean lower error. Three seeds and one AR process remain a diagnostic; repeated inspection of this test set is not an independent final confirmation.

![Validation curves](budget-validation.png)
