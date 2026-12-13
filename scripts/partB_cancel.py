import hashlib
import inspect
import json
import os

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text
import shap
from xgboost import XGBClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features, make_preprocessor

train = pd.read_csv("data/train.csv")      # cleaned, missing values still present
test = pd.read_csv("data/test.csv")
y_train = train["cancelled"]
y_test = test["cancelled"]
freq_counts = train["restaurant_id"].value_counts().to_dict()   # no target used
report = ["# Part B, Stage 2: cancellation-risk model", ""]


def make_pipeline(model, linear=True, extra_numeric=None):
    """The same code path as Stage 1: build_features, then preprocessing, then the model."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear=linear, extra_numeric=extra_numeric)),
        ("model", model),
    ])


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


# =====================================================================
# Framing and imbalance diagnostics
# =====================================================================
n_pos_tr, n_neg_tr = int(y_train.sum()), int((y_train == 0).sum())
n_pos_te, n_neg_te = int(y_test.sum()), int((y_test == 0).sum())
pos_rate_te = y_test.mean()
dummy_acc = float((y_test == 0).mean())          # "never cancelled" classifier on the test set
no_skill_pr = float(pos_rate_te)                  # PR-AUC of a no-skill classifier
print(f"Train: {n_pos_tr} cancelled / {n_neg_tr} completed; test: {n_pos_te} / {n_neg_te}")
print(f"'Never cancelled' accuracy on test: {dummy_acc:.4f}; no-skill PR-AUC: {no_skill_pr:.4f}")

report += [
    "## Framing and imbalance diagnostics", "",
    "- **Positive class:** `cancelled = 1` (the order is cancelled). The aim is to flag shaky orders at "
    "order time so operations can confirm them proactively.",
    "- **Business costs:** a missed cancellation (false negative) costs INR 120; an unnecessary "
    "confirmation call (false positive) costs INR 15.", "",
] + table([["Training", n_pos_tr, n_neg_tr, f"{n_pos_tr / len(train):.4f}"],
           ["Test", n_pos_te, n_neg_te, f"{pos_rate_te:.4f}"]],
          ["Set", "Cancelled (1)", "Completed (0)", "Positive rate"]) + [
    "",
    f"- A dummy classifier that always predicts \"never cancelled\" scores **{dummy_acc:.4f} accuracy** "
    "on the test set while catching no cancellation at all.",
    f"- A no-skill classifier has a precision-recall AUC equal to the positive rate: **{no_skill_pr:.4f}**. "
    "(Precision-recall AUC is computed here with `average_precision_score`.)",
    "- **Why not accuracy or ROC-AUC as the headline?** Accuracy rewards predicting the majority class, "
    "so a useless model looks excellent, and ROC-AUC is dominated by the huge number of true negatives "
    "so it can look strong even when most flagged orders are false alarms. Precision-recall AUC "
    "ignores true negatives and shows directly how well the rare cancellations are found and how "
    "many flags are right, which is what the operations team pays for.", "",
]

# =====================================================================
# Leakage audit with evidence
# =====================================================================
LEAKY = ["refund_issued", "delivery_time_min"]
leaky_pipe = make_pipeline(LogisticRegression(max_iter=1000), linear=True,
                           extra_numeric=LEAKY).fit(train, y_train)
leaky_auc = float(roc_auc_score(y_test, leaky_pipe.predict_proba(test)[:, 1]))
print(f"Leaky logistic regression (with refund_issued and delivery_time_min): test ROC-AUC {leaky_auc:.4f}")

report += [
    "## Leakage audit", "",
    f"A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` as features "
    f"reaches a test ROC-AUC of **{leaky_auc:.4f}** (a reporting figure only). That is far too good to be real.", "",
    "- `refund_issued` is recorded after the order has been cancelled or completed, so it effectively "
    "contains the answer. It does not exist at order time.",
    "- `delivery_time_min` is only known once the order has finished (or been abandoned), so it cannot be "
    "known when the order is placed and the decision to confirm it has to be taken.",
    "", "Both are removed. Everything that follows uses the leak-free feature set from Stage 1, with "
    "the same decisions about `prep_time_min` and `rider_load`.", "",
    "Additions to the leakage register (extends the Stage 1 table):", "",
] + table([
    ["refund_issued", "Excluded", "Recorded after the outcome; carries the answer."],
    ["delivery_time_min", "Excluded", "Only known after the order finishes; was the Stage 1 target."],
    ["cancelled", "Target", "The label being predicted."],
    ["prep_time_min", "Excluded (same as Stage 1)", "The order's actual kitchen preparation time is only known after cooking; the restaurant's typical `avg_prep_min` is used instead."],
    ["rider_load", "Kept (same as Stage 1)", "A live dispatch quantity known when the order is allocated, before the confirmation decision."],
], ["Column", "Decision", "Reason"]) + [""]

# =====================================================================
# Logistic regression: default and class-weighted, at the 0.5 threshold
# =====================================================================
def metrics_at_half(name, pipe):
    pipe.fit(train, y_train)
    proba = pipe.predict_proba(test)[:, 1]
    pred = pipe.predict(test)
    cm = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    # by hand from the confusion-matrix cells
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    # the library values
    assert np.isclose(prec, precision_score(y_test, pred, zero_division=0)), "precision mismatch"
    assert np.isclose(rec, recall_score(y_test, pred)), "recall mismatch"
    assert np.isclose(f1, f1_score(y_test, pred, zero_division=0)), "F1 mismatch"
    print(f"{name}: TN {tn} FP {fp} FN {fn} TP {tp}; precision {prec:.3f}, recall {rec:.3f}, F1 {f1:.3f} "
          "(hand-computed values equal the library values)")
    return pipe, proba, pred, (tn, fp, fn, tp), (prec, rec, f1)


lr_default, p_def, c_def, cm_def, m_def = metrics_at_half(
    "Logistic regression (default)", make_pipeline(LogisticRegression(), linear=True))
lr_weighted, p_w, c_w, cm_w, m_w = metrics_at_half(
    "Logistic regression (class_weight='balanced')",
    make_pipeline(LogisticRegression(class_weight="balanced"), linear=True))

# Class predictions versus probabilities: the five highest-risk test orders that the
# default 0.5 rule still labels "not cancelled"
below = [i for i in np.argsort(-p_def) if p_def[i] < 0.5][:5]
five_rows = [[int(test.loc[i, "order_id"]), f"{p_def[i]:.3f}", int(c_def[i]),
              int(y_test.iloc[i])] for i in below]
n_actually = sum(r[3] for r in five_rows)
lo, hi = min(p_def[i] for i in below), max(p_def[i] for i in below)
print("Five highest-risk orders labelled 'not cancelled' at 0.5 (order_id, probability, class, actual):")
for r in five_rows:
    print("  ", r)

report += [
    "## Logistic regression at the default 0.5 threshold", "",
    "Both models use `drop=\"first\"` dummies and scaled numeric features. The default model uses the "
    "library default settings; the second uses `class_weight=\"balanced\"` (weights inversely "
    "proportional to class frequency).", "",
] + table([
    ["Default", *cm_def, f"{m_def[0]:.3f}", f"{m_def[1]:.3f}", f"{m_def[2]:.3f}"],
    ["Class-weighted", *cm_w, f"{m_w[0]:.3f}", f"{m_w[1]:.3f}", f"{m_w[2]:.3f}"],
], ["Model", "TN", "FP", "FN", "TP", "Precision", "Recall", "F1"]) + [
    "",
    "Precision, recall and F1 were also computed by hand from the confusion-matrix cells "
    "(precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R)); assertions confirm "
    "they equal scikit-learn's values for both models.", "",
    "**Class predictions versus probabilities.** The five highest-risk test orders that the default model "
    "still labels \"not cancelled\" at 0.5:", "",
] + table(five_rows, ["order_id", "Predicted probability of cancellation", "Class at 0.5", "Actually cancelled"]) + [
    "",
    f"A class prediction is just the probability compared with a threshold. These five orders have "
    f"predicted probabilities between {lo:.2f} and {hi:.2f}, several times the average cancellation "
    f"rate of {pos_rate_te:.3f}, yet the 0.5 rule labels every one of them \"not cancelled\"; "
    f"{n_actually} of the five were in fact cancelled. The default model flags very few orders "
    "(low recall); class weights move the effective cut-off and trade many more false alarms for "
    "catching far more real cancellations.", "",
]

# =====================================================================
# Five approaches compared with stratified 5-fold cross-validation
# (the SAME folds for every approach; SMOTE only inside each training fold)
# =====================================================================
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scale_pos = float((y_train == 0).sum() / (y_train == 1).sum())


def make_smote_pipeline():
    """imblearn pipeline: the SMOTE step is applied only when fitting, i.e. only on the
    training part of each fold; the validation fold and the test set pass through untouched."""
    return ImbPipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear=True)),
        ("smote", SMOTE(random_state=42)),
        ("model", LogisticRegression()),
    ])


approaches = {
    "(a) Logistic regression, default": make_pipeline(LogisticRegression(), linear=True),
    "(b) Logistic regression, class weights": make_pipeline(LogisticRegression(class_weight="balanced"), linear=True),
    "(c) Logistic regression + SMOTE": make_smote_pipeline(),
    "(d) Random forest, class weights": make_pipeline(
        RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced",
                               n_jobs=-1, random_state=42), linear=False),
    "(e) XGBoost, scale_pos_weight": make_pipeline(
        XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                      scale_pos_weight=scale_pos, random_state=42, n_jobs=-1), linear=False),
}
SCORING = {"precision": "precision", "recall": "recall", "f1": "f1",
           "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cv_rows = []
for name, pipe in approaches.items():
    res = cross_validate(pipe, train, y_train, cv=FOLDS, scoring=SCORING)
    row = {"name": name}
    for key in SCORING:
        row[key] = float(res[f"test_{key}"].mean())
    row["pr_auc_sd"] = float(res["test_pr_auc"].std())
    cv_rows.append(row)
    print(f"{name}: P {row['precision']:.3f} R {row['recall']:.3f} F1 {row['f1']:.3f} "
          f"PR-AUC {row['pr_auc']:.3f} (sd {row['pr_auc_sd']:.3f}) ROC-AUC {row['roc_auc']:.3f}")

ranked = sorted(cv_rows, key=lambda r: r["pr_auc"], reverse=True)
best_cv = ranked[0]
gap = ranked[0]["pr_auc"] - ranked[1]["pr_auc"]
near_tie = gap < best_cv["pr_auc_sd"]
print(f"Best by mean CV PR-AUC: {best_cv['name']} ({best_cv['pr_auc']:.3f}); "
      f"gap to second {gap:.3f}; fold sd {best_cv['pr_auc_sd']:.3f}; near-tie: {near_tie}")

report += [
    "## Five approaches compared (stratified 5-fold cross-validation on the training set)", "",
    "Folds: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, identical for every approach. "
    "Precision, recall and F1 are at the default 0.5 threshold; PR-AUC is `average_precision_score`.", "",
] + table([[r["name"], f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1']:.3f}",
            f"{r['pr_auc']:.3f}", f"{r['pr_auc_sd']:.3f}", f"{r['roc_auc']:.3f}"] for r in cv_rows],
          ["Approach", "Precision", "Recall", "F1", "PR-AUC (mean)", "PR-AUC (fold SD)", "ROC-AUC"]) + [
    "",
    "**How oversampling stays inside the training folds.** Approach (c) uses `imblearn.pipeline.Pipeline` "
    "(scikit-learn's own `Pipeline` rejects a sampler step). The SMOTE step runs only during `fit`, so in "
    "each cross-validation round it adds synthetic cancellations to the training part of that fold only; "
    "the validation fold, and the test set, are never oversampled. The structure is:", "",
    "```", inspect.getsource(make_smote_pipeline).split('"""')[2].strip(), "```", "",
    f"**Choice (criterion: highest mean cross-validated PR-AUC):** {best_cv['name']} "
    f"({best_cv['pr_auc']:.3f}).",
    (f"The runner-up is only {gap:.3f} behind, which is less than one fold standard deviation "
     f"({best_cv['pr_auc_sd']:.3f}), so this is a **near-tie**; the stated criterion still picks "
     f"{best_cv['name']}."
     if near_tie else
     f"The runner-up is {gap:.3f} behind, more than one fold standard deviation "
     f"({best_cv['pr_auc_sd']:.3f}), so the lead is clear."), "",
]

# =====================================================================
# Interpretable decision tree: unlimited versus pruned
# =====================================================================
tree_prep = make_pipeline(DecisionTreeClassifier(), linear=False)[:-1].fit(train)
Xtr = tree_prep.transform(train)
Xte = tree_prep.transform(test)
tree_names = [str(n).replace("num__", "").replace("cat__", "")
              for n in tree_prep.named_steps["prep"].get_feature_names_out()]


def pr_auc(model, X, y):
    return float(average_precision_score(y, model.predict_proba(X)[:, 1]))


full_tree = DecisionTreeClassifier(criterion="gini", random_state=42).fit(Xtr, y_train)
full_tr, full_te = pr_auc(full_tree, Xtr, y_train), pr_auc(full_tree, Xte, y_test)

grid = GridSearchCV(DecisionTreeClassifier(criterion="gini", random_state=42),
                    {"max_depth": [2, 3, 4], "min_samples_leaf": [20, 50, 100]},
                    scoring="average_precision", cv=FOLDS)
grid.fit(Xtr, y_train)
pruned = grid.best_estimator_
pr_tr, pr_te = pr_auc(pruned, Xtr, y_train), pr_auc(pruned, Xte, y_test)
print(f"Unlimited tree: depth {full_tree.get_depth()}, leaves {full_tree.get_n_leaves()}, "
      f"train PR-AUC {full_tr:.3f}, test PR-AUC {full_te:.3f}")
print(f"Pruned tree {grid.best_params_}: train PR-AUC {pr_tr:.3f}, test PR-AUC {pr_te:.3f}")

# Gini impurity of the root node by hand: 1 - sum of squared class proportions
p1 = float(y_train.mean())
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
gini_lib = float(pruned.tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9, "root Gini mismatch"
print(f"Root Gini by hand {gini_hand:.6f} equals the library value {gini_lib:.6f} (assertion passed)")

rules = export_text(pruned, feature_names=tree_names, max_depth=4)
report += [
    "## Decision tree: unlimited versus pruned", "",
] + table([
    ["Unlimited depth", f"depth {full_tree.get_depth()}, {full_tree.get_n_leaves()} leaves", f"{full_tr:.3f}", f"{full_te:.3f}", f"{full_tr - full_te:.3f}"],
    [f"Pruned {grid.best_params_}", f"depth {pruned.get_depth()}, {pruned.get_n_leaves()} leaves", f"{pr_tr:.3f}", f"{pr_te:.3f}", f"{pr_tr - pr_te:.3f}"],
], ["Tree", "Size", "Train PR-AUC", "Test PR-AUC", "Train minus test"]) + [
    "",
    "The unlimited tree memorises the training orders (near-perfect training score) and falls back on "
    "the test set; pruning gives up training accuracy but shrinks the gap, which is the sign of a "
    "model that generalises. The pruning settings were chosen by cross-validated PR-AUC on the training set.", "",
    f"**Root Gini impurity by hand:** 1 - (p0^2 + p1^2) with p1 = {p1:.4f} gives **{gini_hand:.6f}**, "
    f"equal to the library's root impurity {gini_lib:.6f} to within 1e-9 (asserted).", "",
    "Rules of the pruned tree (depth at most 4):", "", "```", rules.rstrip(), "```", "",
]

# =====================================================================
# Threshold tuning by business cost (chosen on training out-of-fold predictions only)
# =====================================================================
COST_FN, COST_FP = 120, 15          # INR per missed cancellation / per unnecessary call
chosen_name = best_cv["name"]
chosen_pipe = approaches[chosen_name]

oof = cross_val_predict(chosen_pipe, train, y_train, cv=FOLDS, method="predict_proba")[:, 1]


def cost_per_1000(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    fn = int(((pred == 0) & (np.asarray(y_true) == 1)).sum())
    fp = int(((pred == 1) & (np.asarray(y_true) == 0)).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y_true) * 1000


thresholds = np.round(np.arange(0.05, 0.95 + 1e-9, 0.01), 2)
sweep = [(float(t), cost_per_1000(y_train, oof, t)) for t in thresholds]
best_t, best_oof_cost = min(sweep, key=lambda r: r[1])
cost_at_half_oof = cost_per_1000(y_train, oof, 0.5)
print(f"Chosen threshold {best_t:.2f}: out-of-fold cost INR {best_oof_cost:.0f} per 1,000 orders "
      f"(INR {cost_at_half_oof:.0f} at 0.5)")

# Fit on the whole training set, then apply the FIXED threshold to the test set
chosen_pipe.fit(train, y_train)
p_test = chosen_pipe.predict_proba(test)[:, 1]


def test_summary(threshold):
    pred = (p_test >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, pred).ravel())
    return {"threshold": threshold, "cost": cost_per_1000(y_test, p_test, threshold),
            "recall": tp / (tp + fn), "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


at_best, at_half = test_summary(best_t), test_summary(0.5)
for lab, r in (("chosen", at_best), ("0.5", at_half)):
    print(f"Test at threshold {lab} ({r['threshold']:.2f}): cost INR {r['cost']:.0f} per 1,000, "
          f"recall {r['recall']:.3f}, precision {r['precision']:.3f}, "
          f"TN {r['tn']} FP {r['fp']} FN {r['fn']} TP {r['tp']}")

os.makedirs("models", exist_ok=True)
with open("models/cancel_threshold.json", "w", encoding="utf-8") as fh:
    json.dump({"threshold": best_t, "positive_class": "cancelled = 1",
               "cost_false_negative_inr": COST_FN, "cost_false_positive_inr": COST_FP,
               "selected_on": "training out-of-fold predictions",
               "oof_cost_inr_per_1000_orders": round(best_oof_cost, 2),
               "model": chosen_name}, fh, indent=2)

cheaper = at_half["cost"] - at_best["cost"]
report += [
    "## Threshold tuning by business cost", "",
    f"Model: {chosen_name}. Out-of-fold probabilities came from `cross_val_predict` on the training set "
    "with the same stratified folds. Cost per 1,000 orders = (120 x false negatives + 15 x false positives) "
    "/ number of orders x 1,000. Thresholds 0.05 to 0.95 in steps of 0.01 were swept; the threshold "
    f"with the lowest out-of-fold cost is **{best_t:.2f}** (INR {best_oof_cost:.0f} per 1,000 orders; "
    f"INR {cost_at_half_oof:.0f} at 0.5). It is saved in `models/cancel_threshold.json`.", "",
    "Cost at selected thresholds on the training out-of-fold predictions:", "",
] + table([[f"{t:.2f}", f"{c:.0f}"] for t, c in sweep if round(t * 100) % 10 == 5 or t == best_t],
          ["Threshold", "INR per 1,000 orders"]) + [
    "", "That **fixed** threshold, applied to the test set (the test set was not used to choose it):", "",
] + table([[f"{r['threshold']:.2f}", f"{r['cost']:.0f}", f"{r['recall']:.3f}", f"{r['precision']:.3f}",
            r["tn"], r["fp"], r["fn"], r["tp"]] for r in (at_best, at_half)],
          ["Threshold", "Test cost (INR per 1,000 orders)", "Recall", "Precision", "TN", "FP", "FN", "TP"]) + [
    "",
    f"Moving from 0.5 to {best_t:.2f} lowers the test cost by INR {cheaper:.0f} per 1,000 orders. "
    "A missed cancellation costs eight times as much as an unnecessary call, so the cost-optimal "
    "threshold sits far below 0.5: it is cheaper to make more calls than to miss cancellations.", "",
]

# =====================================================================
# SHAP explanations for the tree-based model (XGBoost)
# =====================================================================
xgb_pipe = make_pipeline(
    XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                  scale_pos_weight=scale_pos, random_state=42, n_jobs=-1), linear=False
).fit(train, y_train)
Xt_test = xgb_pipe[:-1].transform(test)
raw_test = xgb_pipe.named_steps["features"].transform(test)       # human-readable values
xgb_model = xgb_pipe.named_steps["model"]
shap_names = [str(n).replace("num__", "").replace("cat__", "")
              for n in xgb_pipe.named_steps["prep"].get_feature_names_out()]

explainer = shap.TreeExplainer(xgb_model)
shap_vals = np.asarray(explainer.shap_values(Xt_test))
base_value = float(np.ravel(explainer.expected_value)[0])
margin = xgb_model.predict(Xt_test, output_margin=True)           # raw log-odds
prob_x = xgb_model.predict_proba(Xt_test)[:, 1]

mean_abs = pd.Series(np.abs(shap_vals).mean(axis=0), index=shap_names).sort_values(ascending=False)
print("Top-5 mean |SHAP|:", [(n, round(float(v), 3)) for n, v in mean_abs.head(5).items()])


def describe(name, row_idx):
    """Describe a feature's value for one order in words a manager can read."""
    for col in CATEGORICAL_NAMES:
        if name.startswith(col + "_"):
            level = name[len(col) + 1:].replace("_", " ")
            return {"weather": f"{level} weather", "payment_mode": f"{level.upper()} payment"
                    if level == "cod" else f"{level} payment", "city": f"the {level.title()} location",
                    "cuisine": f"{level} cuisine", "value_band": f"a {level} order-value band"}[col]
    val = raw_test[name].iloc[row_idx] if name in raw_test.columns else np.nan
    if pd.isna(val):
        return f"a missing {name.replace('_', ' ')}"
    phrases = {
        "distance_km": f"a trip of {val:.1f} km",
        "rider_load": f"a rider who already carries {val:.0f} order(s)",
        "order_value_inr": f"an order value of INR {val:,.0f}",
        "promo_used": "a promo code was used" if val >= 0.5 else "no promo code",
        "avg_prep_min": f"a restaurant that typically needs {val:.0f} minutes to prepare",
        "items": f"{val:.0f} item(s) in the basket",
        "rating": f"a restaurant rating of {val:.1f}",
        "restaurant_freq": f"a restaurant with {val:.0f} past orders",
        "distance_x_rain": f"distance in rainy weather ({val:.1f})",
        "is_peak_hour": "an order at the evening peak" if val >= 0.5 else "an order outside the evening peak",
        "price_tier": f"price tier {val:.0f}",
    }
    return phrases.get(name, f"{name.replace('_', ' ')} = {val:.2f}")


def join_words(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


CATEGORICAL_NAMES = ["city", "weather", "payment_mode", "cuisine", "value_band"]
order_idx = {
    "highest predicted risk": int(np.argmax(prob_x)),
    "near the median": int(np.argsort(prob_x)[len(prob_x) // 2]),
    "lowest predicted risk": int(np.argmin(prob_x)),
}
shap_report = []
for label, i in order_idx.items():
    total = base_value + float(shap_vals[i].sum())
    assert abs(total - float(margin[i])) < 1e-4, f"SHAP additivity failed for the {label} order"
    top3 = np.argsort(-np.abs(shap_vals[i]))[:3]
    parts = [f"{describe(shap_names[j], i)} ({shap_vals[i][j]:+.3f})" for j in top3]
    oid = int(test["order_id"].iloc[i])
    ups = [describe(shap_names[j], i) for j in top3 if shap_vals[i][j] > 0]
    downs = [describe(shap_names[j], i) for j in top3 if shap_vals[i][j] < 0]
    sentence = f"Order {oid} has a predicted cancellation probability of {prob_x[i]:.2f}"
    if ups:
        sentence += f", pushed up mainly by {join_words(ups)}"
    if downs:
        sentence += f"{'; ' if ups else ', '}held down by {join_words(downs)}"
    sentence += ("; a confirmation call is worthwhile." if prob_x[i] >= 0.5 else
                 "; no special action is needed." if prob_x[i] < 0.15 else
                 "; it is borderline, so call it if rider capacity allows.")
    print(f"SHAP additivity OK for the {label} order (order_id {oid}): "
          f"{base_value:.4f} + {shap_vals[i].sum():+.4f} = {total:.4f} vs margin {float(margin[i]):.4f}")
    shap_report.append((label, oid, prob_x[i], total, float(margin[i]), parts, sentence))

report += [
    "## Explanation with SHAP (XGBoost, TreeExplainer)", "",
    "Values are on the log-odds scale. Global importance is the mean absolute SHAP value over the test set:", "",
] + table([[n, f"{v:.3f}"] for n, v in mean_abs.head(5).items()], ["Feature", "Mean |SHAP|"]) + [
    "", f"Base value (average log-odds): {base_value:.4f}. For each order below, base value plus the sum of "
    "its SHAP values was asserted to equal the model's raw margin "
    "(`predict(X, output_margin=True)`) to within 1e-4.", "",
]
for label, oid, pr, tot, mg, parts, sent in shap_report:
    report += [f"**{label.capitalize()}: order {oid}** (probability {pr:.3f}, base + SHAP sum = {tot:.4f}, "
               f"raw margin = {mg:.4f})", "", "Top three contributions: " + "; ".join(parts) + ".", "",
               f"> {sent}", ""]

# =====================================================================
# Save the final cancellation pipeline
# =====================================================================
ARTEFACT = "models/cancel_pipeline.joblib"
joblib.dump(chosen_pipe, ARTEFACT, compress=3)
size_mb = os.path.getsize(ARTEFACT) / 1e6
with open(ARTEFACT, "rb") as fh:
    art_hash = hashlib.sha256(fh.read()).hexdigest()
reloaded = joblib.load(ARTEFACT)
assert np.allclose(reloaded.predict_proba(test.head(5))[:, 1], p_test[:5]), "reloaded model differs"
assert size_mb < 25, "artefact too large"
print(f"Saved {ARTEFACT}: {size_mb:.3f} MB, SHA-256 {art_hash}")
report += [
    "## Saved artefacts", "",
    f"- `{ARTEFACT}`: {size_mb:.3f} MB (under 25 MB), SHA-256 `{art_hash}`. It is the chosen model "
    f"({chosen_name}) fitted on the whole training set, with `build_features` as its first step.",
    f"- `models/cancel_threshold.json`: the cost-optimal threshold {best_t:.2f}.",
    "- A model file is a pickle: never load one from an untrusted source.", "",
]

os.makedirs("reports", exist_ok=True)
with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report) + "\n")
print("Wrote reports/partB_cancel_risk.md")
