import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from app.reporting import write_section

REPORT = "reports/partE_serving_and_responsible_ai.md"
TITLE = "Part E: serving, MLOps, monitoring and responsible AI"
COST_FN, COST_FP = 120, 15              # from Part B Stage 2: a missed cancellation vs an unnecessary contact
MESSAGE_COST = 3                        # ASSUMPTION (not in the brief): cost of one automated confirmation message, INR

train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
cancel = joblib.load("models/cancel_pipeline.joblib")
threshold = json.load(open("models/cancel_threshold.json", encoding="utf-8"))["threshold"]
p = cancel.predict_proba(test)[:, 1]
y = test["cancelled"].to_numpy()
flag = (p >= threshold).astype(int)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    centre = (k + z * z / 2) / (n + z * z)
    half = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return centre - half, centre + half


# ============================ (i) Fairness by city ============================
rows = []
for city, g in test.assign(p=p, flag=flag).groupby("city"):
    pos, neg = g[g["cancelled"] == 1], g[g["cancelled"] == 0]
    tp, fp = int(pos["flag"].sum()), int(neg["flag"].sum())
    n_flag = int(g["flag"].sum())
    lo, hi = wilson(tp, len(pos))
    rows.append({"city": city, "orders": len(g), "positives": len(pos), "selection": g["flag"].mean(), "tpr": tp / len(pos),
                 "fpr": fp / len(neg), "precision": tp / n_flag if n_flag else float("nan"), "tpr_lo": lo, "tpr_hi": hi, "tp": tp, "fp": fp})
fair = pd.DataFrame(rows)
assert len(fair) == 5
dp_diff = fair["selection"].max() - fair["selection"].min()
eo_diff = fair["tpr"].max() - fair["tpr"].min()
ratio = fair["selection"].min() / fair["selection"].max()
hi_city, lo_city = fair.loc[fair["selection"].idxmax(), "city"], fair.loc[fair["selection"].idxmin(), "city"]
best_tpr, worst_tpr = fair.loc[fair["tpr"].idxmax()], fair.loc[fair["tpr"].idxmin()]
overlap = worst_tpr["tpr_hi"] >= best_tpr["tpr_lo"]
print(f"Fairness at threshold {threshold}: parity difference {dp_diff:.3f}, equal-opportunity difference {eo_diff:.3f}, selection ratio {ratio:.3f}")

# Illustrative mitigation: the lowest threshold the weakest city would need to match the best city's TPR (illustration on the test set)
sub = test.assign(p=p)[test["city"] == worst_tpr["city"]]
needed, new_row = None, None
for t in np.round(np.arange(threshold, 0.0, -0.01), 2):
    f = (sub["p"] >= t)
    tpr_t = f[sub["cancelled"] == 1].mean()
    if tpr_t >= best_tpr["tpr"]:
        needed = float(t)
        break


def city_cost(t):
    f = (sub["p"] >= t).to_numpy()
    yy = sub["cancelled"].to_numpy()
    return (COST_FN * ((~f) & (yy == 1)).sum() + COST_FP * (f & (yy == 0)).sum()) / len(sub) * 1000, f.mean() * 1000


if needed is not None:
    c0, s0 = city_cost(threshold)
    c1, s1 = city_cost(needed)
    direction = "fall" if c1 < c0 else "rise"
    mitigation_numbers = (f"For illustration on this test set, {worst_tpr['city']} would need a threshold of about {needed:.2f} (instead of {threshold:.2f}) to reach "
                          f"the TPR of {best_tpr['city']} ({best_tpr['tpr']:.3f}); it would then flag {s1:.0f} instead of {s0:.0f} orders per 1,000 and its cost "
                          f"would {direction} from INR {c0:,.0f} to INR {c1:,.0f} per 1,000 orders. "
                          f"That number is computed on the test set it would be judged on, so it is an illustration of the size of the effect, not a tuned result.")
    workload = f"about {s1 / s0:.1f} times as many contacts in that city" 
else:
    workload = "more contacts in that city"
    mitigation_numbers = "No threshold reachable by lowering it would match the best city's true-positive rate on this test set."

fmt = lambda v: "n/a" if pd.isna(v) else f"{v:.3f}"  # noqa: E731
fair_rows = ["| City | Orders | Positives | Selection rate | TPR (95% interval) | FPR | Precision |", "| --- | --- | --- | --- | --- | --- | --- |"]
for r in fair.itertuples():
    fair_rows.append(f"| {r.city} | {r.orders} | {r.positives} | {r.selection:.3f} | {r.tpr:.3f} ({r.tpr_lo:.2f} to {r.tpr_hi:.2f}) | {r.fpr:.3f} | {fmt(r.precision)} |")

fairness = f"""### (i) Fairness by city

Cancel-risk model at the saved threshold **{threshold:.2f}**, evaluated on the {len(test):,}-order test set (city is the only grouping available; it is not itself a protected characteristic,
but it can stand in for income, language or neighbourhood). The interval is a 95% Wilson interval for the true-positive rate.

{chr(10).join(fair_rows)}

| Fairness measure | Value | Reading |
| --- | --- | --- |
| Demographic parity difference (highest minus lowest selection rate) | {dp_diff:.3f} | {hi_city} is flagged most often, {lo_city} least |
| Equal-opportunity difference (highest minus lowest TPR) | {eo_diff:.3f} | {best_tpr['city']} catches the largest share of its cancellations, {worst_tpr['city']} the smallest |
| Selection ratio (lowest selection rate / highest) | {ratio:.3f} | {'**flagged: below 0.80**' if ratio < 0.8 else 'not flagged (0.80 or above)'} |

**Honest interpretation.** Each city has only about {int(fair['positives'].min())} to {int(fair['positives'].max())} cancelled orders in the test set, so every true-positive rate rests on a few dozen events.
{'The intervals for the best and worst city overlap, so the gap in true-positive rate is within what chance alone can produce; it is a reason to keep watching, not proof of unfair treatment.' if overlap else 'The intervals for the best and worst city do not overlap, so the gap is unlikely to be chance alone and deserves investigation.'}
The selection-rate gap may partly reflect real differences in cancellation rates between cities (demographic parity ignores base rates), which is why the equal-opportunity and false-positive columns matter more for a decision about *who gets an unnecessary call*.
The model has no city-specific fairness constraint and was not tuned for one.

**Proposed mitigation: city-specific thresholds chosen on out-of-fold training predictions to equalise the true-positive rate.** {mitigation_numbers}
*Trade-off:* the support team makes {workload}, so workload rises and a larger share of the contacts are unnecessary; each per-city threshold rests on few positives and so is noisy; and using city to set the cut-off is itself a design choice that must be reviewed.
"""

# ============================ (ii) Privacy ============================
D, Q, N = "direct identifier", "quasi-identifier", "non-identifying"
privacy_spec = {
    "orders.csv": {
        "order_id": (D, "Unique key of one order; with the order table it points to one person's purchase.", "Never log."),
        "customer_id": (D, "Key that links an order to a customer profile.", "Never log."),
        "restaurant_id": (N, "Identifies a business, not a person.", "May log, but not needed."),
        "order_ts": (Q, "Exact time plus city and distance can single out a person's order.", "Never log (log server time only)."),
        "city": (Q, "Coarse location; identifying in combination with time and distance.", "Do not log."),
        "items": (N, "A small count shared by thousands of orders.", "Do not log (not needed)."),
        "order_value_inr": (Q, "Unusual basket values can single out an order.", "Do not log."),
        "distance_km": (Q, "A proxy for where the customer lives relative to the restaurant.", "Do not log."),
        "prep_time_min": (N, "Kitchen property, not a person's.", "Do not log (not needed)."),
        "rider_load": (N, "Operational count.", "Do not log (not needed)."),
        "weather": (N, "Public condition.", "Do not log (not needed)."),
        "payment_mode": (N, "Four values shared by many orders.", "Do not log."),
        "promo_used": (N, "A yes/no flag.", "Do not log."),
        "delivery_time_min": (N, "An outcome measured per order, but it carries no identity.", "Do not log."),
        "cancelled": (N, "A yes/no outcome (behaviour, but not identifying alone).", "Do not log."),
        "refund_issued": (N, "A yes/no outcome.", "Do not log."),
    },
    "restaurants.csv": {c: (N, "A business attribute, not a person's.", "Not applicable to prediction logs.") for c in
                        ["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]},
    "customers.csv": {
        "customer_id": (D, "Key to a customer profile.", "Never log."),
        "city": (Q, "Coarse location of a customer.", "Do not log."),
        "monthly_orders": (Q, "A behavioural profile value; extreme values are distinctive.", "Do not log."),
        "avg_order_value_inr": (Q, "A spending profile value; distinctive in combination.", "Do not log."),
        "promo_share": (N, "A share between 0 and 1 shared by many customers.", "Do not log."),
        "late_night_share": (N, "A share between 0 and 1 shared by many customers.", "Do not log."),
    },
    "interactions.csv": {
        "user_id": (D, "Key of a rating-panel member (not the customer_id of customers.csv).", "Never log."),
        "restaurant_id": (N, "A business.", "Not applicable to prediction logs."),
        "rating": (N, "A 1 to 5 score; only a fingerprint in combination with many others.", "Not applicable to prediction logs."),
    },
    "tickets.csv": {
        "ticket_id": (D, "Key of one customer's complaint.", "Never log."),
        "text": (Q, "Free text can contain names, phone numbers or addresses (a direct-identifier risk).", "Never log the question text; mask it on storage."),
        "category": (N, "One of six topics.", "May log the category."),
    },
    "anomaly_truth.csv": {"order_id": (D, "Key of an order flagged as injected-abnormal.", "Never log.")},
    "help_center.json": {"doc_id": (N, "Identifier of a company policy.", "May log (used as source)."),
                         "text": (N, "Company policy text, written for everyone.", "Not applicable.")},
    "golden_set.json": {"question": (N, "Evaluation question written by the project team.", "Not applicable."),
                        "expected_doc_id": (N, "Identifier of a company policy.", "Not applicable.")},
}
# Every column of every file must be classified (checked against the files themselves)
for fname, spec in privacy_spec.items():
    if fname.endswith(".csv"):
        actual = set(pd.read_csv(f"data/{fname}", nrows=1).columns)
    else:
        actual = set(json.load(open(f"data/{fname}", encoding="utf-8"))[0].keys())
    assert set(spec) == actual, f"{fname}: classification does not cover exactly its columns/keys {actual ^ set(spec)}"
privacy_rows = ["| File | Column or key | Classification | Reason | Decision for prediction logs |", "| --- | --- | --- | --- | --- |"]
n_cols = 0
for fname, spec in privacy_spec.items():
    for col, (cls, why, decision) in spec.items():
        privacy_rows.append(f"| {fname} | {col} | {cls} | {why} | {decision} |")
        n_cols += 1
print(f"Privacy table covers {n_cols} columns/keys in {len(privacy_spec)} files")

privacy = f"""### (ii) Privacy

**Definitions.** *Pseudonymisation* replaces an identifier with a token (for example a keyed hash) so that records can still be linked, and re-identified by anyone who holds the key or a lookup table, so the data remains personal data.
*Anonymisation* removes or aggregates the information so that no person can be identified by any reasonably likely means, and the result is no longer personal data.

{chr(10).join(privacy_rows)}

**Decision: prediction logs store no identifiers at all, not even pseudonymised ones.** The logs exist to measure latency, error counts and the distribution of predictions; none of that needs to know who placed an order.
A pseudonymous customer or order token would stay personal data, could be joined back to the order table, and would add risk (and a key to manage) for no monitoring benefit.
The log line therefore holds only a timestamp, model version, endpoint, the prediction, a confidence value and latency; the request body and the support question text are never written, and the output guard masks e-mails, phone and card numbers in answers.
If a future debugging need arises, a short-lived keyed hash with the key kept outside the repository would be the minimum acceptable form, approved through the decision log.
"""

# ============================ (iv) Human oversight ============================
oof = cross_val_predict(clone(cancel), train, train["cancelled"], cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
yt = train["cancelled"].to_numpy()


def oof_precision(t):
    f = oof >= t
    return yt[f].mean() if f.sum() else 0.0


grid = np.round(np.arange(threshold, 0.96, 0.01), 2)
t_high = next((float(t) for t in grid if oof_precision(t) >= 0.5), float(grid[-1]))
bands = [("Low risk", f"below {threshold:.2f}", p < threshold, "No action", 0.0),
         ("Medium risk", f"{threshold:.2f} to below {t_high:.2f}", (p >= threshold) & (p < t_high), "Proactive confirmation message", MESSAGE_COST),
         ("High risk", f"{t_high:.2f} and above", p >= t_high, "Human support call", COST_FP)]
n = len(p)
oversight_rows = ["| Band | Probability | Action | Expected orders per 1,000 | Expected cancellations per 1,000 | Action cost (INR per 1,000 orders) | Cancellation value at risk (INR per 1,000 orders) |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
total_action = 0.0
for name, rng_text, mask, action, unit_cost in bands:
    orders_k = mask.mean() * 1000
    canc_k = (y[mask].sum() / n) * 1000
    action_cost = orders_k * unit_cost
    total_action += action_cost
    oversight_rows.append(f"| {name} | {rng_text} | {action} | {orders_k:.0f} | {canc_k:.1f} | {action_cost:,.0f} | {canc_k * COST_FN:,.0f} |")
assert abs(sum(m.mean() for _, _, m, _, _ in bands) - 1) < 1e-9
oversight = f"""### (iv) Human oversight policy

The lower boundary is the **cost-optimal threshold {threshold:.2f}** from the Part B Stage 2 sweep (a missed cancellation costs INR {COST_FN}, an unnecessary contact INR {COST_FP}). The upper boundary,
**{t_high:.2f}**, is the lowest threshold at which the *out-of-fold* training predictions flag orders that cancel at least half of the time (precision {oof_precision(t_high):.2f}); above it a person's time is justified, below it an automated message is cheaper.
Volumes and cancellations are measured on the test set; the INR {COST_FN} value per cancellation is the Part B assumption. **Assumption:** an automated message costs INR {MESSAGE_COST} (not given in the brief; edit `MESSAGE_COST` in the script), a human call costs INR {COST_FP}.

{chr(10).join(oversight_rows)}

Cost implication: the policy spends about INR {total_action:,.0f} per 1,000 orders on contacts. A person decides on every call in the high band, can overrule any flag, and the thresholds are reviewed whenever the drift rule fires or the gates fail.
The model never cancels or penalises an order by itself; it only prioritises contacts.
"""

write_section(REPORT, "fairness", fairness, title=TITLE)
write_section(REPORT, "privacy", privacy, title=TITLE)
write_section(REPORT, "oversight", oversight, title=TITLE)
json.dump({"threshold_low": threshold, "threshold_high": t_high}, open("models/oversight_bands.json", "w"))
print(f"Wrote fairness, privacy and oversight sections of {REPORT}; bands at {threshold:.2f} and {t_high:.2f}")
