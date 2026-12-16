# Part E: serving, MLOps, monitoring and responsible AI

<!-- BEGIN drift -->
## Drift detection

Reference: `data/train.csv` (9,568 rows). Each input is compared with the reference by the two-sample Kolmogorov-Smirnov test and by the
**Population Stability Index**, PSI = sum over bins of (actual share - expected share) x ln(actual share / expected share), with up to 10 bins whose edges are the
reference quantiles (duplicate edges dropped, outer edges opened so shifted values still land in a bin, 1e-4 added to an empty bin). Missing values are ignored for the
numeric inputs. `weather` uses four categories, clear, rain, heavy_rain and **missing** (missing is its own category: 193 of 9,568 reference rows and
46 of 2,392 test rows). `prep_time_min` is monitored as a data input although the leakage register excluded it from the models.
Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. Items, rider_load and promo_used have few distinct values, so they use fewer than 10 bins;
promo_used collapses to one bin and its PSI is 0 by definition.

### (a) Reference against the test set

| Input | Model feature? | Bins used | KS statistic | KS p-value | PSI | Flag |
| --- | --- | --- | --- | --- | --- | --- |
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | yes | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | yes | 4 | n/a | n/a | 0.0007 | no drift |

No input exceeds a PSI of 0.2: the test set was drawn from the same process as the training set, which is what an unshifted comparison should show.

### (b) Reference against a shifted copy of the test set

The copy adds 4 km to `distance_km` and relabels randomly chosen rows of every other weather value, including the 46 rows with missing weather,
as heavy_rain (seed 42) until heavy_rain is exactly 25% of the rows: 184 to 598 rows, so 414 rows were relabelled.

| Input | Model feature? | Bins used | KS statistic | KS p-value | PSI | Flag |
| --- | --- | --- | --- | --- | --- | --- |
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | yes | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | yes | 4 | n/a | n/a | 0.2326 | significant drift |

Significant drift is flagged for: distance_km, weather. `distance_km` is a model feature with a PSI far above 0.2, so ETA and cancel-risk predictions for such traffic would be extrapolating
beyond the distances the models were trained on.

### Retraining rule

Retrain and re-run all three release gates when a model feature shows a PSI above 0.2 in two consecutive weekly windows, or when a live accuracy check (ETA error or cancel-risk PR-AUC on orders with known outcomes) falls below its gate threshold.
A single week in the 0.1 to 0.2 band only triggers closer monitoring and a note in the decision log, because one noisy week should not cause a retrain.
<!-- END drift -->

<!-- BEGIN fairness -->
### (i) Fairness by city

Cancel-risk model at the saved threshold **0.13**, evaluated on the 2,392-order test set (city is the only grouping available; it is not itself a protected characteristic,
but it can stand in for income, language or neighbourhood). The interval is a 95% Wilson interval for the true-positive rate.

| City | Orders | Positives | Selection rate | TPR (95% interval) | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.135 | 0.394 (0.25 to 0.56) | 0.118 | 0.186 |
| Delhi | 450 | 25 | 0.107 | 0.440 (0.27 to 0.63) | 0.087 | 0.229 |
| Hyderabad | 426 | 29 | 0.146 | 0.621 (0.44 to 0.77) | 0.111 | 0.290 |
| Mumbai | 525 | 29 | 0.166 | 0.621 (0.44 to 0.77) | 0.139 | 0.207 |
| Pune | 473 | 41 | 0.125 | 0.512 (0.36 to 0.66) | 0.088 | 0.356 |

| Fairness measure | Value | Reading |
| --- | --- | --- |
| Demographic parity difference (highest minus lowest selection rate) | 0.059 | Mumbai is flagged most often, Delhi least |
| Equal-opportunity difference (highest minus lowest TPR) | 0.227 | Hyderabad catches the largest share of its cancellations, Bengaluru the smallest |
| Selection ratio (lowest selection rate / highest) | 0.644 | **flagged: below 0.80** |

**Honest interpretation.** Each city has only about 25 to 41 cancelled orders in the test set, so every true-positive rate rests on a few dozen events.
The intervals for the best and worst city overlap, so the gap in true-positive rate is within what chance alone can produce; it is a reason to keep watching, not proof of unfair treatment.
The selection-rate gap may partly reflect real differences in cancellation rates between cities (demographic parity ignores base rates), which is why the equal-opportunity and false-positive columns matter more for a decision about *who gets an unnecessary call*.
The model has no city-specific fairness constraint and was not tuned for one.

**Proposed mitigation: city-specific thresholds chosen on out-of-fold training predictions to equalise the true-positive rate.** For illustration on this test set, Bengaluru would need a threshold of about 0.07 (instead of 0.13) to reach the TPR of Hyderabad (0.621); it would then flag 263 instead of 135 orders per 1,000 and its cost would fall from INR 6,284 to INR 5,589 per 1,000 orders. That number is computed on the test set it would be judged on, so it is an illustration of the size of the effect, not a tuned result.
*Trade-off:* the support team makes about 1.9 times as many contacts in that city, so workload rises and a larger share of the contacts are unnecessary; each per-city threshold rests on few positives and so is noisy; and using city to set the cut-off is itself a design choice that must be reviewed.
<!-- END fairness -->

<!-- BEGIN privacy -->
### (ii) Privacy

**Definitions.** *Pseudonymisation* replaces an identifier with a token (for example a keyed hash) so that records can still be linked, and re-identified by anyone who holds the key or a lookup table, so the data remains personal data.
*Anonymisation* removes or aggregates the information so that no person can be identified by any reasonably likely means, and the result is no longer personal data.

| File | Column or key | Classification | Reason | Decision for prediction logs |
| --- | --- | --- | --- | --- |
| orders.csv | order_id | direct identifier | Unique key of one order; with the order table it points to one person's purchase. | Never log. |
| orders.csv | customer_id | direct identifier | Key that links an order to a customer profile. | Never log. |
| orders.csv | restaurant_id | non-identifying | Identifies a business, not a person. | May log, but not needed. |
| orders.csv | order_ts | quasi-identifier | Exact time plus city and distance can single out a person's order. | Never log (log server time only). |
| orders.csv | city | quasi-identifier | Coarse location; identifying in combination with time and distance. | Do not log. |
| orders.csv | items | non-identifying | A small count shared by thousands of orders. | Do not log (not needed). |
| orders.csv | order_value_inr | quasi-identifier | Unusual basket values can single out an order. | Do not log. |
| orders.csv | distance_km | quasi-identifier | A proxy for where the customer lives relative to the restaurant. | Do not log. |
| orders.csv | prep_time_min | non-identifying | Kitchen property, not a person's. | Do not log (not needed). |
| orders.csv | rider_load | non-identifying | Operational count. | Do not log (not needed). |
| orders.csv | weather | non-identifying | Public condition. | Do not log (not needed). |
| orders.csv | payment_mode | non-identifying | Four values shared by many orders. | Do not log. |
| orders.csv | promo_used | non-identifying | A yes/no flag. | Do not log. |
| orders.csv | delivery_time_min | non-identifying | An outcome measured per order, but it carries no identity. | Do not log. |
| orders.csv | cancelled | non-identifying | A yes/no outcome (behaviour, but not identifying alone). | Do not log. |
| orders.csv | refund_issued | non-identifying | A yes/no outcome. | Do not log. |
| restaurants.csv | restaurant_id | non-identifying | A business attribute, not a person's. | Not applicable to prediction logs. |
| restaurants.csv | cuisine | non-identifying | A business attribute, not a person's. | Not applicable to prediction logs. |
| restaurants.csv | rating | non-identifying | A business attribute, not a person's. | Not applicable to prediction logs. |
| restaurants.csv | avg_prep_min | non-identifying | A business attribute, not a person's. | Not applicable to prediction logs. |
| restaurants.csv | price_tier | non-identifying | A business attribute, not a person's. | Not applicable to prediction logs. |
| customers.csv | customer_id | direct identifier | Key to a customer profile. | Never log. |
| customers.csv | city | quasi-identifier | Coarse location of a customer. | Do not log. |
| customers.csv | monthly_orders | quasi-identifier | A behavioural profile value; extreme values are distinctive. | Do not log. |
| customers.csv | avg_order_value_inr | quasi-identifier | A spending profile value; distinctive in combination. | Do not log. |
| customers.csv | promo_share | non-identifying | A share between 0 and 1 shared by many customers. | Do not log. |
| customers.csv | late_night_share | non-identifying | A share between 0 and 1 shared by many customers. | Do not log. |
| interactions.csv | user_id | direct identifier | Key of a rating-panel member (not the customer_id of customers.csv). | Never log. |
| interactions.csv | restaurant_id | non-identifying | A business. | Not applicable to prediction logs. |
| interactions.csv | rating | non-identifying | A 1 to 5 score; only a fingerprint in combination with many others. | Not applicable to prediction logs. |
| tickets.csv | ticket_id | direct identifier | Key of one customer's complaint. | Never log. |
| tickets.csv | text | quasi-identifier | Free text can contain names, phone numbers or addresses (a direct-identifier risk). | Never log the question text; mask it on storage. |
| tickets.csv | category | non-identifying | One of six topics. | May log the category. |
| anomaly_truth.csv | order_id | direct identifier | Key of an order flagged as injected-abnormal. | Never log. |
| help_center.json | doc_id | non-identifying | Identifier of a company policy. | May log (used as source). |
| help_center.json | text | non-identifying | Company policy text, written for everyone. | Not applicable. |
| golden_set.json | question | non-identifying | Evaluation question written by the project team. | Not applicable. |
| golden_set.json | expected_doc_id | non-identifying | Identifier of a company policy. | Not applicable. |

**Decision: prediction logs store no identifiers at all, not even pseudonymised ones.** The logs exist to measure latency, error counts and the distribution of predictions; none of that needs to know who placed an order.
A pseudonymous customer or order token would stay personal data, could be joined back to the order table, and would add risk (and a key to manage) for no monitoring benefit.
The log line therefore holds only a timestamp, model version, endpoint, the prediction, a confidence value and latency; the request body and the support question text are never written, and the output guard masks e-mails, phone and card numbers in answers.
If a future debugging need arises, a short-lived keyed hash with the key kept outside the repository would be the minimum acceptable form, approved through the decision log.
<!-- END privacy -->

<!-- BEGIN oversight -->
### (iv) Human oversight policy

The lower boundary is the **cost-optimal threshold 0.13** from the Part B Stage 2 sweep (a missed cancellation costs INR 120, an unnecessary contact INR 15). The upper boundary,
**0.40**, is the lowest threshold at which the *out-of-fold* training predictions flag orders that cancel at least half of the time (precision 0.50); above it a person's time is justified, below it an automated message is cheaper.
Volumes and cancellations are measured on the test set; the INR 120 value per cancellation is the Part B assumption. **Assumption:** an automated message costs INR 3 (not given in the brief; edit `MESSAGE_COST` in the script), a human call costs INR 15.

| Band | Probability | Action | Expected orders per 1,000 | Expected cancellations per 1,000 | Action cost (INR per 1,000 orders) | Cancellation value at risk (INR per 1,000 orders) |
| --- | --- | --- | --- | --- | --- | --- |
| Low risk | below 0.13 | No action | 864 | 31.8 | 0 | 3,813 |
| Medium risk | 0.13 to below 0.40 | Proactive confirmation message | 116 | 21.3 | 347 | 2,559 |
| High risk | 0.40 and above | Human support call | 20 | 12.5 | 307 | 1,505 |

Cost implication: the policy spends about INR 655 per 1,000 orders on contacts. A person decides on every call in the high band, can overrule any flag, and the thresholds are reviewed whenever the drift rule fires or the gates fail.
The model never cancels or penalises an order by itself; it only prioritises contacts.
<!-- END oversight -->

<!-- BEGIN documentation -->
### (iii) Documentation

- `docs/model_card_eta.md`: intended use, training data, overall and by-segment metrics (city, distance band), limitations and ethical considerations of the ETA model.
- `docs/model_card_cancel_risk.md`: the same for the cancel-risk model, including metrics by city and payment mode.
- `docs/decisions.md`: five decision records (context, decision, consequence) and a risk register of eight risks.
- `docs/verification_log.md`: the evidence of every check (API tests, gates, latency, Docker).
<!-- END documentation -->

<!-- BEGIN serving -->
## Serving and monitoring

- **API** (`app/main.py`, FastAPI): `GET /`, `GET /health`, `GET /info`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`. Bodies are validated with Pydantic (`app/schemas.py`): items at least 1, weather only clear, rain or heavy_rain, promo_used 0 or 1, and so on; an invalid body returns 422.
- **No training-serving skew:** both saved pipelines start with `build_features` carrying the training restaurant counts, so the API passes raw rows to the pipeline. `tests/api_checks.py` checks that the API's ETA and cancel probability equal the offline pipeline's for five test rows to within 1e-9, that invalid bodies return 422 and that an injection attempt is refused. Its output is in `docs/verification_log.md`.
- **Release gates** (`mlops/pipeline_gates.py`): data quality, model quality and output sanity; exit status 1 on failure. One passing and one deliberately failing run are in the verification log.
- **Monitoring** (`mlops/monitoring.py`): a counter (predictions and errors), a gauge (share of the last 100 cancel-risk predictions flagged) and a latency distribution; one JSON line per prediction with no request body or identifiers.

| Latency over 200 requests (server side) | P50 | P95 | P99 |
| --- | --- | --- | --- |
| Milliseconds | 31.99 | 56.67 | 99.25 |
<!-- END serving -->
