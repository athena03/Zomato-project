# Part B, Stage 1: delivery-time (ETA) model

## Problem framing

- **Business brief:** show customers a delivery time they can trust.
- **Target:** `delivery_time_min`, the minutes from order to delivery.
- **Problem type:** supervised regression (predict a number).
- **Success metric:** RMSE (root mean squared error), in minutes. It is the typical size of a prediction error and punishes big misses more than small ones.
- **Baseline:** predict the training-set mean (53.92 min) for every order. Its test RMSE is **14.75 min** (a reporting figure; nothing is chosen with it).
- **Success criterion:** the final model must reduce test RMSE by at least 30 percent, that is to **10.32 min or lower**.

## Features and preprocessing

`build_features(df, freq_counts)` is the first step of every pipeline (`FunctionTransformer` with `kw_args`). It joins `restaurants.csv`, extracts the hour and a peak-hour flag (19 to 21), encodes the hour with sine and cosine, frequency-encodes `restaurant_id`, and creates an interaction (`distance_x_rain` = distance_km x rainy-weather indicator) and a binned feature (`value_band` from `order_value_inr`: low up to 400, medium up to 800, high up to 1,500, very_high above).

The restaurant counts come from the training set only and use no target, so computing them once on the whole training set is acceptable; they travel inside the saved pipeline.

Preprocessing is a column transformer fitted on training data only: median imputation and scaling for numeric columns, most-frequent imputation and one-hot encoding for categorical columns (unknown categories ignored). The linear-family models use `drop="first"`, so each dummy is a difference from a baseline category (the alphabetically first category).

**Rank check:** the linear-family design matrix has 30 columns plus an intercept = 31; `np.linalg.matrix_rank` returns **31**, so it has full column rank.

Numeric features (13): items, order_value_inr, distance_km, rider_load, promo_used, rating, avg_prep_min, price_tier, hour_sin, hour_cos, is_peak_hour, restaurant_freq, distance_x_rain.

Categorical features (5): city, weather, payment_mode, cuisine, value_band.

## Leakage register

| Column | Decision | Reason |
| --- | --- | --- |
| order_id | Excluded | An identifier with no predictive meaning. |
| customer_id | Excluded | An identifier; the ETA does not use customer history. |
| restaurant_id | Replaced | Used only through `restaurant_freq` and the joined restaurant attributes. |
| order_ts | Replaced | Used only through hour, peak-hour flag and sine/cosine of the hour. |
| delivery_time_min | Excluded | This is the target. |
| cancelled | Excluded | An outcome known only after the order ends. |
| refund_issued | Excluded | Recorded after the order outcome, so unavailable when the estimate is shown. |
| is_value_outlier | Excluded | Derived from `order_value_inr` with thresholds learned in Part A; redundant. |
| prep_time_min | **Excluded** | The order's actual kitchen preparation time is only known once the kitchen has finished cooking, which is after the estimate is shown. The restaurant's typical `avg_prep_min`, known in advance, is used instead. |
| rider_load | **Kept** | The number of orders already assigned to the rider is a live dispatch quantity that the system knows when the order is allocated, before the estimate is displayed. Part E must supply it at serving time. |

## Linear and distance-based models

Linear regression: cross-validated RMSE **5.421** min, validation RMSE 5.420 min.

k-nearest neighbours (scaled features), 5-fold cross-validation on the training set (shuffle, seed 42). Mean cross-validated RMSE per k:

| k | mean CV RMSE (min) |
| --- | --- |
| 3 | 8.720 |
| 5 | 8.205 |
| 7 | 8.045 |
| 9 | 7.956 |
| 11 | 7.898 |
| 13 | 7.892 |
| 15 | 7.881 |
| 17 | 7.884 |
| 19 | 7.901 |
| 21 | 7.912 |
| 23 | 7.924 |
| 25 | 7.941 |
| 27 | 7.958 |
| 29 | 7.976 |
| 31 | 8.003 |

The best k is **15** (CV RMSE 7.881 min).

Three largest linear coefficients by absolute value (numeric features are standardised, so their coefficients are minutes per one standard deviation):

| Feature | Coefficient (min) | Meaning |
| --- | --- | --- |
| weather = heavy_rain | +14.04 | Compared with the baseline category weather = clear, this category adds +14.04 minutes, other things equal. |
| distance_km | +11.33 | A one-standard-deviation increase in distance_km (1 SD = 2.71) changes the estimate by +11.33 minutes; that is +4.18 minutes per original unit. |
| weather = rain | +5.98 | Compared with the baseline category weather = clear, this category adds +5.98 minutes, other things equal. |

## Regularisation

Each model's penalty strength (alpha) was chosen by 5-fold cross-validation on the training set over a logarithmic grid (ElasticNet uses l1_ratio = 0.5). Features are standardised.

**Ridge**

| alpha | mean CV RMSE (min) |
| --- | --- |
| 0.001 | 5.421 |
| 0.003162 | 5.421 |
| 0.01 | 5.421 |
| 0.03162 | 5.421 |
| 0.1 | 5.421 |
| 0.3162 | 5.421 |
| 1 | 5.421 |
| 3.162 | 5.421 |
| 10 | 5.422 |
| 31.62 | 5.430 |
| 100 | 5.483 |

Chosen alpha: **1** (CV RMSE 5.421 min).

**Lasso**

| alpha | mean CV RMSE (min) |
| --- | --- |
| 0.0001 | 5.421 |
| 0.0003162 | 5.421 |
| 0.001 | 5.420 |
| 0.003162 | 5.419 |
| 0.01 | 5.416 |
| 0.03162 | 5.418 |
| 0.1 | 5.461 |
| 0.3162 | 5.779 |
| 1 | 6.488 |

Chosen alpha: **0.01** (CV RMSE 5.416 min).

**ElasticNet**

| alpha | mean CV RMSE (min) |
| --- | --- |
| 0.0001 | 5.421 |
| 0.0003162 | 5.421 |
| 0.001 | 5.421 |
| 0.003162 | 5.422 |
| 0.01 | 5.434 |
| 0.03162 | 5.510 |
| 0.1 | 5.745 |
| 0.3162 | 6.228 |
| 1 | 7.650 |

Chosen alpha: **0.001** (CV RMSE 5.421 min).

At its chosen strength, Lasso sets **11** of 30 coefficients exactly to zero: `items`, `rating`, `hour_sin`, `restaurant_freq`, `city_Delhi`, `city_Mumbai`, `city_Pune`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_Pizza`, `value_band_very_high`. A zeroed dummy means that category is no different from its baseline category.

**Why Lasso can zero a coefficient and Ridge cannot.** Ridge penalises the *square* of each coefficient, so as a coefficient shrinks the penalty on it shrinks even faster and there is no pressure to reach exactly zero. Lasso penalises the *absolute value*, which pushes with constant force all the way down, so a weak feature's coefficient is driven to exactly zero and Lasso performs feature selection.

## Tree ensembles

**Random forest** ({'n_estimators': 200, 'min_samples_leaf': 10, 'max_features': 0.5}), fitted on the 80 percent part of the training set:

- Out-of-bag R-squared: **0.8366**
- R-squared on the 20 percent ETA validation split: **0.8371**
- R-squared on the test set (reporting figure only, nothing chosen with it): 0.8328
- The out-of-bag and validation values are close, so the forest is not overfitting: each tree is scored on the rows it did not see, which is an honest estimate.

Five most important features of the random forest:

| Rank | Impurity-based | Permutation (validation split) |
| --- | --- | --- |
| 1 | distance_km (0.613) | distance_km (0.931) |
| 2 | distance_x_rain (0.133) | avg_prep_min (0.193) |
| 3 | avg_prep_min (0.124) | distance_x_rain (0.094) |
| 4 | rider_load (0.025) | rider_load (0.036) |
| 5 | weather_clear (0.025) | is_peak_hour (0.031) |

The two rankings can disagree because impurity importance is computed from the training fit and favours features with many possible split points, while permutation importance measures how much held-out accuracy drops when a feature is shuffled; when features are correlated, shuffling one leaves its correlated partner to compensate.

**XGBoost with early stopping** (learning rate 0.05, depth 4, up to 2,000 rounds, stop after 50 rounds without improvement on the ETA validation split): best iteration **147**, validation RMSE 5.472 min.

**Randomised search** (20 sampled XGBoost configurations, 5-fold CV): best CV RMSE 5.498 min with {"colsample_bytree": 1.0, "learning_rate": 0.05, "max_depth": 2, "min_child_weight": 1, "n_estimators": 400, "subsample": 0.6}.

## Final model and success criterion

**Selection rule:** the configuration with the lowest mean 5-fold cross-validated RMSE among all 67 logged runs, chosen without looking at the test set. It is run `lasso_a0.01` (Lasso, {"alpha": 0.01}), with CV RMSE 5.416 min and validation RMSE 5.412 min. It was then refitted on the whole training set and evaluated on the test set once.

| Figure | Value |
| --- | --- |
| Baseline test RMSE | 14.750 min |
| Target (30% lower) | 10.325 min |
| FINAL test RMSE (FINAL row of the log) | **5.579 min** |
| FINAL test MAE | 4.145 min |
| FINAL test R-squared | 0.8569 |
| Reduction versus baseline | 62.2% |
| Success criterion met | **Yes** |

Candidates within about one standard deviation of each other on cross-validation (the linear family, the random forest and XGBoost) are practically tied; the rule simply takes the lowest.

## Residual and segment analysis (test set)

Residual (actual minus predicted): mean **0.007** min, standard deviation **5.579** min.

| City | Orders | RMSE (min) | Residual SD (min) |
| --- | --- | --- | --- |
| Bengaluru | 518 | 5.281 | 5.287 |
| Delhi | 450 | 5.481 | 5.485 |
| Hyderabad | 426 | 5.428 | 5.434 |
| Mumbai | 525 | 5.427 | 5.429 |
| Pune | 473 | 6.250 | 6.250 |

Distance bands (cut points at 3 km and 5 km):

| Segment | Orders | RMSE (min) | Residual SD (min) |
| --- | --- | --- | --- |
| short (<=3 km) | 950 | 4.346 | 4.349 |
| medium (3-5 km) | 665 | 4.918 | 4.921 |
| long (>5 km) | 686 | 5.680 | 5.681 |
| distance missing | 91 | 14.178 | 14.163 |

The spread of errors **grows** with distance (residual SD by band: 4.35, 4.92, 5.68 min). Because the error is not the same everywhere, the estimate should be shown as a range or with a margin for long and unclear trips rather than as one exact minute.

**In business terms:** a typical estimate is off by about 5.6 minutes (the average miss is 4.1 minutes), compared with 14.7 minutes if every customer were quoted the average.

**Limitations:** the model only knows the features listed in the leakage register, so events outside them (traffic incidents, a rider's breakdown) are invisible to it, and it was trained on January to April data only. It is least reliable where the errors are widest in the table above, and for orders with no recorded distance, where the distance feature is filled with a typical value.

## Saved artefact

- File: `models/eta_pipeline.joblib` (0.003 MB, saved with `joblib.dump(..., compress=3)`; under the 25 MB limit)
- SHA-256: `9799a9c6643809753cb1ed40c641e1dd7cd10e2ad5613fc302761ac37e584d21`
- The pipeline starts with `build_features` (through `FunctionTransformer` with the training-set restaurant counts inside), so loading it needs the repository's `src` folder on the Python path.
- It loads and predicts the first five rows of `data/test.csv`.
- **Security note:** a model file is a pickle and can run arbitrary code when loaded. Never load a model file from an untrusted source.

