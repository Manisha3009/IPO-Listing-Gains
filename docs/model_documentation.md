# Model documentation

Version `v1.0.0`, trained on real data. All numbers come from `artifacts/v1.0.0/*/metrics.json`.

## Task

Predict the listing gain of an Indian mainboard IPO: `100 × (opening price / issue price - 1)`. Two moments are supported.

| Scenario | Moment | Allowed information |
|---|---|---|
| A, `pre_subscription` | Day before the issue opens | Issue terms, sector, index, earlier listings |
| B, `post_subscription` | After bidding closes and before listing | Scenario A plus subscription and the last GMP |

## Data split

| Period | Issues opened | IPOs | With GMP | Median gain |
|---|---|---:|---:|---:|
| Training | Aug 2006 to Dec 2024 | 611 | 142 | 8.6% |
| Validation | Jan to Dec 2025 | 96 | 93 | 4.4% |
| Test | Jan to Nov 2026 | 98 | 60 | 8.0% |

One IPO opened in 2024 and listed in 2025. Its outcome was unknown at the end of the training period, so it is in no set.

Training runs through 2024 because verified GMP values start in 2023. An earlier cut would have left too few of them.

## Architecture

- **Trunk:** two blocks of Linear, BatchNorm, ReLU and Dropout (0.5) with 32 and 16 units.
- **Regression head:** one linear unit. Its output is added to the anchor.
- **Category head:** learns a spread (sigma) and computes how much of a bell curve around the forecast falls into each category. The reported category contains the median of that curve, so it always matches the predicted percentage.
- **Ensemble:** five networks with different seeds, averaged. 1,650 parameters each in scenario B and 1,330 in scenario A.

### The anchor

With 142 GMP examples a network cannot reliably learn even "roughly repeat the GMP". It therefore starts from the GMP and learns only the correction. If the GMP is missing, a ridge regression estimates it from subscription demand. In scenario A the anchor is a constant.

Together with recency weighting, this cut the MAE from about 14 to about 11 points on folds before 2026.

### Target

`asinh(gain / 20)` is close to linear for ordinary gains and logarithmic for extreme ones. One 250% listing no longer dominates the loss, and the GMP uses the same scale.

## Training

| Setting | Value |
|---|---|
| Loss | Huber (delta 1) + 0.5 × cross-entropy, both weighted |
| Sample weight | Half-life of 3 years |
| Optimiser | AdamW, learning rate 0.003, weight decay 0.01 |
| Schedule | ReduceLROnPlateau, factor 0.5, patience 12 |
| Early stopping | Patience 35, best epoch restored |
| Batch size | 64 |
| Gradient clipping | 2.0 |
| Seeds | 42 to 46 |

Settings were compared on four time-ordered folds ending in 2025.

**Disclosure:** the rule that turns scores into a category was changed after the first look at the 2026 results, because the old rule could show "+4%" together with "Potential Loss". The new rule was better on three of the four earlier folds. It raised 2026 accuracy from 50% to 56%, so treat that number as slightly optimistic. Gain forecasts were not affected.

## Test results, scenario B

| Metric | Value |
|---|---:|
| MAE | 9.77 points |
| MSE | 225.5 |
| RMSE | 15.02 points |
| R² | 0.60 |
| MAE with a known GMP (60 IPOs) | 7.29 points |
| MAE without a GMP (38 IPOs) | 13.69 points |
| Accuracy | 56% |
| Within one category | 93% |
| Precision, recall, F1 (macro) | 0.55, 0.58, 0.55 |
| Coverage of the 80% range | 81% |

| Baseline | MAE | R² | Accuracy |
|---|---:|---:|---:|
| GMP anchor alone | 9.62 | 0.64 | 59% |
| Ridge regression | 11.62 | 0.51 | |
| Random forest | 11.65 | 0.45 | 56% |
| Logistic regression | | | 53% |
| Training median | 16.30 | -0.08 | |

The network does not beat its own anchor on this test set. The difference of 0.15 points is small for 98 IPOs, so the fair statement is that they are equally good.

## Test results, scenario A

MAE 16.67, R² 0.02, accuracy 22%. The training median reaches an MAE of 16.30. This scenario has **no useful skill**, and the app shows a warning with every such forecast.

## Walk-forward test, scenario B

The model is trained again for each year on earlier years only.

| Year | IPOs | Network MAE | Median MAE | R² |
|---|---:|---:|---:|---:|
| 2018 | 24 | 11.2 | 16.1 | 0.54 |
| 2019 | 16 | 10.0 | 20.0 | 0.66 |
| 2020 | 15 | 29.6 | 45.0 | 0.21 |
| 2021 | 63 | 24.3 | 34.1 | 0.30 |
| 2022 | 40 | 8.3 | 12.1 | 0.55 |
| 2023 | 57 | 16.4 | 25.5 | 0.47 |
| 2024 | 91 | 21.1 | 27.8 | 0.37 |
| 2025 | 96 | 8.5 | 12.9 | 0.47 |
| 2026 | 98 | 9.6 | 16.3 | 0.61 |

The network beats the median in all nine years. The size of the error depends strongly on the market.

## What the model relies on

Permutation importance on the test set: the MAE rises by about 7.8 points when the GMP is shuffled and by 6.2 points when all subscription figures are shuffled. Sector, market direction and issue size add almost nothing.

## The range

Split conformal prediction: each 2025 error is divided by the spread the network expected, and the 80% quantile of these ratios sets the width. On 2026 IPOs the range held in 81% of cases. Its average width is 34 points, which shows how uncertain a single listing is. The guarantee assumes that new IPOs resemble 2025.

Category scores inside the network are **not calibrated**, so the API does not present them as probabilities.

## Category limits

The thresholds 0%, 10% and 25% are round numbers. Gains just above and below a limit are practically the same, and "Low Gain" is a narrow band that is hard to hit. The percentage and its range say more than the category.

## Do not use this model for

- SME issues, FPOs, REITs or InvITs
- Decisions about money without your own research
- Periods of market stress, where errors were two to three times larger
