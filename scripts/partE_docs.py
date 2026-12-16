"""Writes docs/model_card_eta.md, docs/model_card_cancel_risk.md and docs/decisions.md with numbers computed from the saved models."""
import json
import os

import joblib
import numpy as np
import pandas as pd
from app.reporting import write_section
from sklearn.metrics import average_precision_score, roc_auc_score

from src.features import CATEGORICAL, NUMERIC

os.makedirs("docs", exist_ok=True)
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
threshold = json.load(open("models/cancel_threshold.json", encoding="utf-8"))["threshold"]
bands_cfg = json.load(open("models/oversight_bands.json")) if os.path.exists("models/oversight_bands.json") else {"threshold_high": None}
dates = pd.to_datetime(train["order_ts"])
period = f"{dates.min():%d %b %Y} to {dates.max():%d %b %Y}"
feature_text = f"Numeric: {', '.join(NUMERIC)}. Categorical: {', '.join(CATEGORICAL)}."

# ---------------- ETA ----------------
y = test["delivery_time_min"].to_numpy()
pred = eta.predict(test)
err = y - pred
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))  # noqa: E731
baseline = rmse(y - train["delivery_time_min"].mean())
test = test.assign(err=err, band=pd.cut(test["distance_km"], [0, 3, 5, np.inf], labels=["short (<=3 km)", "medium (3-5 km)", "long (>5 km)"]).astype(object))
test.loc[test["distance_km"].isna(), "band"] = "distance missing"


def seg_table(col):
    rows = [f"| {col} | Orders | RMSE (min) | MAE (min) |", "| --- | --- | --- | --- |"]
    for k, g in test.groupby(col):
        rows.append(f"| {k} | {len(g)} | {rmse(g['err']):.2f} | {g['err'].abs().mean():.2f} |")
    return "\n".join(rows)


final = eta.steps[-1][1]
eta_card = f"""# Model card: ETA (delivery-time) model

## Intended use
Estimate the delivery time in minutes of a food order at the moment it is placed, to show the customer an expected time and to plan rider capacity.
Not for judging individual riders or restaurants, not for orders outside the five cities, and not for anything where a one-off error of 15 to 20 minutes would cause serious harm.

## Model and training data
- Model: {type(final).__name__} (alpha {final.get_params().get('alpha')}) inside a pipeline whose first step is `build_features`, saved as `models/eta_pipeline.joblib`. The restaurant order counts used by `build_features` come from the training set and are stored in the pipeline.
- Training data: `data/train.csv`, {len(train):,} synthetic orders placed {period} in Bengaluru, Delhi, Hyderabad, Mumbai and Pune. The data are generated, not real customers.
- Features: {feature_text} `prep_time_min`, the delivery outcome and refunds are excluded because they are not known when the order is placed (see the leakage register in `reports/partB_eta_model.md`).

## Metrics (test set, {len(test):,} orders, used once)
| Measure | Value |
| --- | --- |
| RMSE | {rmse(err):.2f} min |
| MAE | {np.mean(np.abs(err)):.2f} min |
| Baseline RMSE (predict the training mean) | {baseline:.2f} min |
| Improvement over the baseline | {(1 - rmse(err) / baseline) * 100:.0f}% (target: at least 30%) |

**By city**

{seg_table('city')}

**By distance band**

{seg_table('band')}

## Limitations
- Errors grow with distance and are largest for long trips; show a range rather than one exact minute for them.
- When `distance_km` is missing, the pipeline fills it with the training median and the error is far larger (see the distance-missing row above).
- The data are synthetic and cover one season; real traffic, festivals, rider breakdowns and new restaurants are invisible to the model. A restaurant unseen in training receives a frequency count of 0.
- Drift in distance or weather mix (see the drift section of the Part E report) makes the estimates unreliable; the retraining rule applies.

## Ethical considerations
- The model uses city and restaurant details but no personal attributes of customers or riders. City can correlate with income or neighbourhood, so errors by city are reported above and should be reviewed regularly.
- A systematically optimistic estimate misleads customers and can push riders to hurry; the estimate must not be used to set rider penalties.
- Prediction logs hold no request body and no identifiers (see the privacy decision in the Part E report).
"""

# ---------------- cancel risk ----------------
p = cancel.predict_proba(test)[:, 1]
yc = test["cancelled"].to_numpy()
flag = p >= threshold
tp, fp, fn = int((flag & (yc == 1)).sum()), int((flag & (yc == 0)).sum()), int((~flag & (yc == 1)).sum())
cost = (120 * fn + 15 * fp) / len(yc) * 1000
cost_half = (120 * int(((p < .5) & (yc == 1)).sum()) + 15 * int(((p >= .5) & (yc == 0)).sum())) / len(yc) * 1000
cfinal = cancel.steps[-1][1]


def cseg(col):
    rows = [f"| {col} | Orders | Cancelled | Flagged | Recall | Precision |", "| --- | --- | --- | --- | --- | --- |"]
    for k, g in test.assign(flag=flag, p=p).groupby(col):
        pos = int(g["cancelled"].sum())
        tpk = int(((g["flag"]) & (g["cancelled"] == 1)).sum())
        nfl = int(g["flag"].sum())
        rows.append(f"| {k} | {len(g)} | {pos} | {nfl} | {tpk / pos:.2f} | {(tpk / nfl if nfl else float('nan')):.2f} |")
    return "\n".join(rows)


cancel_card = f"""# Model card: cancellation-risk model

## Intended use
Rank orders by the probability that the customer cancels, so that support can send a confirmation message or make a call before the order is wasted (bands in the human-oversight policy of the Part E report).
The model only prioritises contacts. It must never be used to refuse, delay or penalise a customer's order, and a person decides on every call.

## Model and training data
- Model: {type(cfinal).__name__} inside a pipeline whose first step is `build_features` (`models/cancel_pipeline.joblib`), chosen by cross-validated PR-AUC on training data only; the decision threshold **{threshold:.2f}** comes from the cost sweep on out-of-fold training predictions (missed cancellation INR 120, unnecessary contact INR 15).
- Training data: `data/train.csv`, {len(train):,} synthetic orders ({period}); {train['cancelled'].mean():.1%} of orders are cancelled, so accuracy is a misleading measure and PR-AUC is used.
- Features: {feature_text} Fields recorded after the outcome (delivery time, refunds) are excluded to prevent leakage.

## Metrics (test set, {len(test):,} orders, threshold fixed before testing)
| Measure | Value |
| --- | --- |
| Positive (cancelled) rate | {yc.mean():.3f} |
| PR-AUC | {average_precision_score(yc, p):.3f} (a random model scores {yc.mean():.3f}) |
| ROC-AUC | {roc_auc_score(yc, p):.3f} |
| Recall at {threshold:.2f} | {tp / (tp + fn):.3f} |
| Precision at {threshold:.2f} | {tp / (tp + fp):.3f} |
| Cost per 1,000 orders at {threshold:.2f} | INR {cost:,.0f} (INR {cost_half:,.0f} at the default 0.5) |

**By city**

{cseg('city')}

**By payment mode**

{cseg('payment_mode')}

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
"""

# ---------------- decisions ----------------
decisions = f"""# Decision records and risk register

## Decision records

### D1. Serve the logistic regression, not the neural network
- **Context:** Part B Stage 3 trained a small PyTorch network to compete with the logistic regression on the same split and features.
- **Decision:** serve the logistic regression. In the Stage 3 comparison the network reached a lower PR-AUC (0.263 against 0.339) and a higher cost (INR 6,058 against INR 5,349 per 1,000 orders).
- **Consequence:** a simpler, faster model that can be explained coefficient by coefficient, a 4 KB artefact and no PyTorch needed at prediction time. We give up the chance that a larger network wins on richer data.

### D2. Use a cost-based threshold of {threshold:.2f}, not 0.5
- **Context:** only about {train['cancelled'].mean():.1%} of orders cancel, and a missed cancellation (INR 120) costs eight times an unnecessary contact (INR 15).
- **Decision:** choose the threshold on out-of-fold training predictions, then fix it for the test set and the service (`models/cancel_threshold.json`).
- **Consequence:** about {flag.mean() * 1000:.0f} orders per 1,000 are flagged and {tp / (tp + fn):.0%} of the cancellations are caught, at INR {cost:,.0f} per 1,000 orders against INR {cost_half:,.0f} at 0.5. Support teams must handle many false alarms, so the oversight bands limit who gets a human call.

### D3. Build features inside the saved pipeline (`build_features` as the first step)
- **Context:** training-serving skew happens when serving code re-implements feature logic or recomputes statistics from live data.
- **Decision:** both pipelines start with `FunctionTransformer(build_features, kw_args={{"freq_counts": ...}})`, with the training restaurant counts stored inside; the API passes raw order rows to the pipeline and tests assert equality with the offline predictions to within 1e-9.
- **Consequence:** no second implementation to keep in step. The service needs the `src` package and `data/restaurants.csv`, and a saved pipeline can only be loaded where `src.features` is importable.

### D4. A small local model with layered guards for the support assistant
- **Context:** the assistant must answer only from help-centre policies, resist prompt injection and cost nothing to run.
- **Decision:** retrieval with a similarity-threshold guard (refuse when nothing relevant is found), a two-level injection guard, a harmful-content policy and an output guard that masks personal data and removes unknown links; a deterministic stub replaces the model if it cannot load.
- **Consequence:** answers are short and policy-grounded, and many borderline questions are refused. The small model cannot be fully trusted, so the guards are checked by tests that include a failure case and a miss, and the answers are evaluated with a judge compared with human grades.

### D5. Prediction logs contain no identifiers and no request bodies
- **Context:** logs are copied around and kept for a long time.
- **Decision:** log only timestamp, model version, endpoint, prediction, confidence and latency; not even pseudonymised identifiers (see the privacy section).
- **Consequence:** monitoring and drift checks work, but a single customer's request cannot be traced for debugging.

## Risk register
| # | Risk | Likelihood | Impact | Mitigation | Evidence |
| --- | --- | --- | --- | --- | --- |
| 1 | Input drift (distance, weather mix) makes predictions unreliable | Medium | High | PSI and KS monitoring, retraining rule, release gates before redeploying | drift section; `mlops/drift.py` |
| 2 | Training-serving skew | Low | High | `build_features` inside the pipeline; API-equals-offline test to 1e-9 | `tests/api_checks.py` |
| 3 | Unfair flagging of one city | Medium | Medium | Per-city metrics with intervals; per-city threshold documented as a mitigation | fairness section |
| 4 | Prompt injection or data leakage through the assistant | Medium | High | Two-level input guard, similarity threshold, output guard; refusal on doubt | Part D guard tables |
| 5 | Personal data in logs | Low | High | Fixed log schema, no body, no identifiers; asserted in code | `mlops/monitoring.py` |
| 6 | Over-trust in the automated flag | Medium | Medium | Human decides on high band; model only prioritises contacts | oversight section |
| 7 | Loading a tampered model file (pickle) | Low | High | Load only artefacts built by `scripts/partB_*.py`; hash recorded in the Part B reports | Part B reports |
| 8 | Synthetic data does not match real behaviour | High | High | Documented in the model cards; revalidate on real data before any real use | model cards |
"""
for path, text in (("docs/model_card_eta.md", eta_card), ("docs/model_card_cancel_risk.md", cancel_card), ("docs/decisions.md", decisions)):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"Wrote {path}")

write_section("reports/partE_serving_and_responsible_ai.md", "documentation", """### (iii) Documentation

- `docs/model_card_eta.md`: intended use, training data, overall and by-segment metrics (city, distance band), limitations and ethical considerations of the ETA model.
- `docs/model_card_cancel_risk.md`: the same for the cancel-risk model, including metrics by city and payment mode.
- `docs/decisions.md`: five decision records (context, decision, consequence) and a risk register of eight risks.
- `docs/verification_log.md`: the evidence of every check (API tests, gates, latency, Docker).
""", title="Part E: serving, MLOps, monitoring and responsible AI")
