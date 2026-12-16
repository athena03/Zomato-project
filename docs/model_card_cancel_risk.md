# Model card: cancellation-risk model

## Intended use
Rank orders by the probability that the customer cancels, so that support can send a confirmation message or make a call before the order is wasted (bands in the human-oversight policy of the Part E report).
The model only prioritises contacts. It must never be used to refuse, delay or penalise a customer's order, and a person decides on every call.

## Model and training data
- Model: LogisticRegression inside a pipeline whose first step is `build_features` (`models/cancel_pipeline.joblib`), chosen by cross-validated PR-AUC on training data only; the decision threshold **0.13** comes from the cost sweep on out-of-fold training predictions (missed cancellation INR 120, unnecessary contact INR 15).
- Training data: `data/train.csv`, 9,568 synthetic orders (01 Jan 2026 to 30 Apr 2026); 6.5% of orders are cancelled, so accuracy is a misleading measure and PR-AUC is used.
- Features: Numeric: items, order_value_inr, distance_km, rider_load, promo_used, rating, avg_prep_min, price_tier, hour_sin, hour_cos, is_peak_hour, restaurant_freq, distance_x_rain. Categorical: city, weather, payment_mode, cuisine, value_band. Fields recorded after the outcome (delivery time, refunds) are excluded to prevent leakage.

## Metrics (test set, 2,392 orders, threshold fixed before testing)
| Measure | Value |
| --- | --- |
| Positive (cancelled) rate | 0.066 |
| PR-AUC | 0.339 (a random model scores 0.066) |
| ROC-AUC | 0.810 |
| Recall at 0.13 | 0.516 |
| Precision at 0.13 | 0.248 |
| Cost per 1,000 orders at 0.13 | INR 5,349 (INR 7,249 at the default 0.5) |

**By city**

| city | Orders | Cancelled | Flagged | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 70 | 0.39 | 0.19 |
| Delhi | 450 | 25 | 48 | 0.44 | 0.23 |
| Hyderabad | 426 | 29 | 62 | 0.62 | 0.29 |
| Mumbai | 525 | 29 | 87 | 0.62 | 0.21 |
| Pune | 473 | 41 | 59 | 0.51 | 0.36 |

**By payment mode**

| payment_mode | Orders | Cancelled | Flagged | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| card | 466 | 23 | 45 | 0.43 | 0.22 |
| cod | 482 | 63 | 165 | 0.70 | 0.27 |
| upi | 1227 | 62 | 106 | 0.39 | 0.23 |
| wallet | 217 | 9 | 10 | 0.33 | 0.30 |

## Limitations
- Precision is about one in four at the chosen threshold: three of four flagged orders would not have cancelled. That is the price of catching about half of all cancellations.
- Each segment has few cancellations (a few dozen per city), so segment recall and precision are noisy; see the fairness section for intervals.
- The probabilities are only roughly calibrated; use bands, not exact values.
- Synthetic, one season of data; behaviour of real customers will differ, and drift in the input mix invalidates the threshold.

## Ethical considerations
- Fairness by city was measured (selection ratio and true-positive-rate gaps are in the Part E report); the gaps are within sampling noise but are monitored, and a per-city threshold is a documented option, not a deployed one.
- Payment mode is a model input; it must not be used to treat cash-on-delivery customers worse than others beyond a confirmation message.
- A false flag costs a customer an unnecessary contact; keep messages polite and offer an easy way to dismiss them.
- No identifiers are stored in the prediction log.
