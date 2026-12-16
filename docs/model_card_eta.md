# Model card: ETA (delivery-time) model

## Intended use
Estimate the delivery time in minutes of a food order at the moment it is placed, to show the customer an expected time and to plan rider capacity.
Not for judging individual riders or restaurants, not for orders outside the five cities, and not for anything where a one-off error of 15 to 20 minutes would cause serious harm.

## Model and training data
- Model: Lasso (alpha 0.01) inside a pipeline whose first step is `build_features`, saved as `models/eta_pipeline.joblib`. The restaurant order counts used by `build_features` come from the training set and are stored in the pipeline.
- Training data: `data/train.csv`, 9,568 synthetic orders placed 01 Jan 2026 to 30 Apr 2026 in Bengaluru, Delhi, Hyderabad, Mumbai and Pune. The data are generated, not real customers.
- Features: Numeric: items, order_value_inr, distance_km, rider_load, promo_used, rating, avg_prep_min, price_tier, hour_sin, hour_cos, is_peak_hour, restaurant_freq, distance_x_rain. Categorical: city, weather, payment_mode, cuisine, value_band. `prep_time_min`, the delivery outcome and refunds are excluded because they are not known when the order is placed (see the leakage register in `reports/partB_eta_model.md`).

## Metrics (test set, 2,392 orders, used once)
| Measure | Value |
| --- | --- |
| RMSE | 5.58 min |
| MAE | 4.14 min |
| Baseline RMSE (predict the training mean) | 14.75 min |
| Improvement over the baseline | 62% (target: at least 30%) |

**By city**

| city | Orders | RMSE (min) | MAE (min) |
| --- | --- | --- | --- |
| Bengaluru | 518 | 5.28 | 4.10 |
| Delhi | 450 | 5.48 | 4.03 |
| Hyderabad | 426 | 5.43 | 3.86 |
| Mumbai | 525 | 5.43 | 4.09 |
| Pune | 473 | 6.25 | 4.62 |

**By distance band**

| band | Orders | RMSE (min) | MAE (min) |
| --- | --- | --- | --- |
| distance missing | 91 | 14.18 | 10.27 |
| long (>5 km) | 686 | 5.68 | 4.50 |
| medium (3-5 km) | 665 | 4.92 | 3.88 |
| short (<=3 km) | 950 | 4.35 | 3.49 |

## Limitations
- Errors grow with distance and are largest for long trips; show a range rather than one exact minute for them.
- When `distance_km` is missing, the pipeline fills it with the training median and the error is far larger (see the distance-missing row above).
- The data are synthetic and cover one season; real traffic, festivals, rider breakdowns and new restaurants are invisible to the model. A restaurant unseen in training receives a frequency count of 0.
- Drift in distance or weather mix (see the drift section of the Part E report) makes the estimates unreliable; the retraining rule applies.

## Ethical considerations
- The model uses city and restaurant details but no personal attributes of customers or riders. City can correlate with income or neighbourhood, so errors by city are reported above and should be reviewed regularly.
- A systematically optimistic estimate misleads customers and can push riders to hurry; the estimate must not be used to set rider penalties.
- Prediction logs hold no request body and no identifiers (see the privacy decision in the Part E report).
