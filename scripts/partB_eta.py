import hashlib
import json
import os
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.base import clone
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor

from src.features import (build_features, make_preprocessor, split_eta_validation,
                          NUMERIC, CATEGORICAL)

train = pd.read_csv("data/train.csv")      # cleaned, missing values still present
test = pd.read_csv("data/test.csv")
y_train = train["delivery_time_min"]
y_test = test["delivery_time_min"]
report = ["# Part B, Stage 1: delivery-time (ETA) model", ""]

# =====================================================================
# Task 1: problem framing and the baseline
# =====================================================================
baseline_pred = y_train.mean()
baseline_rmse = float(np.sqrt(((y_test - baseline_pred) ** 2).mean()))
target_rmse = 0.70 * baseline_rmse
print(f"Training mean delivery time: {baseline_pred:.2f} min")
print(f"Baseline test RMSE: {baseline_rmse:.2f} min")
print(f"Success criterion: final test RMSE <= {target_rmse:.2f} min (at least 30% lower)")

report += [
    "## Problem framing",
    "",
    "- **Business brief:** show customers a delivery time they can trust.",
    "- **Target:** `delivery_time_min`, the minutes from order to delivery.",
    "- **Problem type:** supervised regression (predict a number).",
    "- **Success metric:** RMSE (root mean squared error), in minutes. "
    "It is the typical size of a prediction error and punishes big misses more than small ones.",
    f"- **Baseline:** predict the training-set mean ({baseline_pred:.2f} min) for every order. "
    f"Its test RMSE is **{baseline_rmse:.2f} min** (a reporting figure; nothing is chosen with it).",
    f"- **Success criterion:** the final model must reduce test RMSE by at least 30 percent, "
    f"that is to **{target_rmse:.2f} min or lower**.",
    "",
]

# =====================================================================
# Task 2: features, pipeline, rank check and leakage register
# =====================================================================
# Restaurant order counts from the training set (no target involved, so computing
# them once on the whole training set is acceptable).
freq_counts = train["restaurant_id"].value_counts().to_dict()


def make_pipeline(model, linear=True):
    """The single code path: build_features first, then preprocessing, then the model."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear=linear)),
        ("model", model),
    ])


# Full-rank check for the linear-family design matrix (drop="first" encoding)
linear_pipe = make_pipeline(LinearRegression(), linear=True).fit(train, y_train)
X = linear_pipe[:-1].transform(train)
with_intercept = np.column_stack([np.ones(len(X)), X])
rank = int(np.linalg.matrix_rank(with_intercept))
print(f"Design matrix columns + intercept: {X.shape[1] + 1}; rank: {rank}")
assert rank == X.shape[1] + 1, "design matrix is not full column rank"

report += [
    "## Features and preprocessing",
    "",
    "`build_features(df, freq_counts)` is the first step of every pipeline "
    "(`FunctionTransformer` with `kw_args`). It joins `restaurants.csv`, extracts the hour and a "
    "peak-hour flag (19 to 21), encodes the hour with sine and cosine, frequency-encodes "
    "`restaurant_id`, and creates an interaction (`distance_x_rain` = distance_km x rainy-weather "
    "indicator) and a binned feature (`value_band` from `order_value_inr`: low up to 400, "
    "medium up to 800, high up to 1,500, very_high above).",
    "",
    "The restaurant counts come from the training set only and use no target, so computing them "
    "once on the whole training set is acceptable; they travel inside the saved pipeline.",
    "",
    "Preprocessing is a column transformer fitted on training data only: median imputation and "
    "scaling for numeric columns, most-frequent imputation and one-hot encoding for categorical "
    "columns (unknown categories ignored). The linear-family models use `drop=\"first\"`, so each "
    "dummy is a difference from a baseline category (the alphabetically first category).",
    "",
    f"**Rank check:** the linear-family design matrix has {X.shape[1]} columns plus an intercept "
    f"= {X.shape[1] + 1}; `np.linalg.matrix_rank` returns **{rank}**, so it has full column rank.",
    "",
    f"Numeric features ({len(NUMERIC)}): " + ", ".join(NUMERIC) + ".",
    "",
    f"Categorical features ({len(CATEGORICAL)}): " + ", ".join(CATEGORICAL) + ".",
    "",
    "## Leakage register",
    "",
    "| Column | Decision | Reason |",
    "| --- | --- | --- |",
    "| order_id | Excluded | An identifier with no predictive meaning. |",
    "| customer_id | Excluded | An identifier; the ETA does not use customer history. |",
    "| restaurant_id | Replaced | Used only through `restaurant_freq` and the joined restaurant attributes. |",
    "| order_ts | Replaced | Used only through hour, peak-hour flag and sine/cosine of the hour. |",
    "| delivery_time_min | Excluded | This is the target. |",
    "| cancelled | Excluded | An outcome known only after the order ends. |",
    "| refund_issued | Excluded | Recorded after the order outcome, so unavailable when the estimate is shown. |",
    "| is_value_outlier | Excluded | Derived from `order_value_inr` with thresholds learned in Part A; redundant. |",
    "| prep_time_min | **Excluded** | The order's actual kitchen preparation time is only known once the kitchen has finished cooking, which is after the estimate is shown. The restaurant's typical `avg_prep_min`, known in advance, is used instead. |",
    "| rider_load | **Kept** | The number of orders already assigned to the rider is a live dispatch quantity that the system knows when the order is allocated, before the estimate is displayed. Part E must supply it at serving time. |",
    "",
]


# =====================================================================
# Experiment tracking helpers (every run goes into experiments/experiment_log.csv)
# =====================================================================
with open("data/train.csv", "rb") as fh:
    DATA_VERSION = hashlib.sha256(fh.read()).hexdigest()

CV = KFold(n_splits=5, shuffle=True, random_state=42)
ETA_TRAIN, ETA_VAL = split_eta_validation(train)     # the one ETA validation split
runs = []


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def run_experiment(run_id, model_name, estimator, params, notes=""):
    """Cross-validate on the training set, fit on the 80% part, score the ETA validation split."""
    cv = cross_validate(estimator, train, y_train, cv=CV,
                        scoring="neg_root_mean_squared_error")
    cv_scores = -cv["test_score"]
    fitted = clone(estimator)
    fitted.fit(ETA_TRAIN, ETA_TRAIN["delivery_time_min"])
    val = rmse(ETA_VAL["delivery_time_min"], fitted.predict(ETA_VAL))
    runs.append({
        "run_id": run_id, "model": model_name, "data_version": DATA_VERSION,
        "params_json": json.dumps(params, sort_keys=True),
        "cv_rmse_mean": float(cv_scores.mean()), "cv_rmse_std": float(cv_scores.std()),
        "val_rmse": val, "test_rmse": "", "test_mae": "", "test_r2": "", "notes": notes,
    })
    return float(cv_scores.mean()), val


# =====================================================================
# Task 3: linear regression and k-nearest neighbours
# =====================================================================
lin_cv, lin_val = run_experiment("lin_01", "LinearRegression",
                                 make_pipeline(LinearRegression(), linear=True), {},
                                 "drop=first dummies, scaled numerics")
print(f"Linear regression: CV RMSE {lin_cv:.3f}, validation RMSE {lin_val:.3f}")

knn_rows = []
for k in range(3, 32, 2):
    cv_mean, val = run_experiment(f"knn_k{k:02d}", "KNeighborsRegressor",
                                  make_pipeline(KNeighborsRegressor(n_neighbors=k), linear=False),
                                  {"n_neighbors": k}, "scaled features, full one-hot")
    knn_rows.append((k, cv_mean))
best_k, best_knn_cv = min(knn_rows, key=lambda r: r[1])
print(f"Best k = {best_k} (CV RMSE {best_knn_cv:.3f})")

# The linear model's three largest coefficients (fitted on the whole training set)
prep = linear_pipe.named_steps["prep"]
names = prep.get_feature_names_out()
coefs = linear_pipe.named_steps["model"].coef_
scaler = prep.named_transformers_["num"].named_steps["scale"]
sd = dict(zip(NUMERIC, scaler.scale_))
ohe = prep.named_transformers_["cat"].named_steps["onehot"]
baseline_cat = {c: cats[0] for c, cats in zip(CATEGORICAL, ohe.categories_)}
top = np.argsort(-np.abs(coefs))[:3]
coef_lines = []
for i in top:
    name = names[i]
    if name.startswith("num__"):
        col = name[5:]
        coef_lines.append(
            f"| {col} | {coefs[i]:+.2f} | A one-standard-deviation increase in {col} "
            f"(1 SD = {sd[col]:.2f}) changes the estimate by {coefs[i]:+.2f} minutes; "
            f"that is {coefs[i] / sd[col]:+.2f} minutes per original unit. |")
    else:
        col = next(c for c in CATEGORICAL if name.startswith(f"cat__{c}_"))
        level = name[len(f"cat__{col}_"):]
        coef_lines.append(
            f"| {col} = {level} | {coefs[i]:+.2f} | Compared with the baseline category "
            f"{col} = {baseline_cat[col]}, this category adds {coefs[i]:+.2f} minutes, other things equal. |")
for line in coef_lines:
    print(line)

report += [
    "## Linear and distance-based models",
    "",
    f"Linear regression: cross-validated RMSE **{lin_cv:.3f}** min, validation RMSE {lin_val:.3f} min.",
    "",
    "k-nearest neighbours (scaled features), 5-fold cross-validation on the training set "
    "(shuffle, seed 42). Mean cross-validated RMSE per k:",
    "",
    "| k | mean CV RMSE (min) |",
    "| --- | --- |",
] + [f"| {k} | {v:.3f} |" for k, v in knn_rows] + [
    "",
    f"The best k is **{best_k}** (CV RMSE {best_knn_cv:.3f} min).",
    "",
    "Three largest linear coefficients by absolute value (numeric features are standardised, "
    "so their coefficients are minutes per one standard deviation):",
    "",
    "| Feature | Coefficient (min) | Meaning |",
    "| --- | --- | --- |",
] + coef_lines + [""]

# =====================================================================
# Task 4: regularisation (Ridge, Lasso, ElasticNet) with a logarithmic penalty grid
# =====================================================================
grids = {
    "Ridge": (lambda a: Ridge(alpha=a), np.logspace(-3, 2, 11), "ridge"),
    "Lasso": (lambda a: Lasso(alpha=a, max_iter=20000), np.logspace(-4, 0, 9), "lasso"),
    "ElasticNet": (lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=20000),
                   np.logspace(-4, 0, 9), "enet"),
}
chosen = {}
reg_tables = {}
for model_name, (make_model, alphas, tag) in grids.items():
    rows = []
    for a in alphas:
        cv_mean, val = run_experiment(
            f"{tag}_a{a:.4g}", model_name, make_pipeline(make_model(a), linear=True),
            {"alpha": float(a)} if model_name != "ElasticNet" else {"alpha": float(a), "l1_ratio": 0.5},
            "log-spaced penalty grid")
        rows.append((float(a), cv_mean))
    best_alpha, best_cv = min(rows, key=lambda r: r[1])
    chosen[model_name] = (best_alpha, best_cv)
    reg_tables[model_name] = rows
    print(f"{model_name}: best alpha {best_alpha:.4g} (CV RMSE {best_cv:.3f})")

# Lasso at its chosen strength: which coefficients are exactly zero?
lasso_pipe = make_pipeline(Lasso(alpha=chosen["Lasso"][0], max_iter=20000), linear=True).fit(train, y_train)
lasso_coefs = lasso_pipe.named_steps["model"].coef_
zero_names = [str(n).replace("num__", "").replace("cat__", "")
              for n, c in zip(lasso_pipe.named_steps["prep"].get_feature_names_out(), lasso_coefs) if c == 0]
print(f"Lasso sets {len(zero_names)} of {len(lasso_coefs)} coefficients to exactly zero:", zero_names)

report += ["## Regularisation", "",
           "Each model's penalty strength (alpha) was chosen by 5-fold cross-validation on the "
           "training set over a logarithmic grid (ElasticNet uses l1_ratio = 0.5). Features are standardised.", ""]
for model_name, rows in reg_tables.items():
    report += [f"**{model_name}**", "", "| alpha | mean CV RMSE (min) |", "| --- | --- |"]
    report += [f"| {a:.4g} | {v:.3f} |" for a, v in rows]
    report += ["", f"Chosen alpha: **{chosen[model_name][0]:.4g}** (CV RMSE {chosen[model_name][1]:.3f} min).", ""]
zero_text = ", ".join(f"`{n}`" for n in zero_names) if zero_names else "none"
report += [
    f"At its chosen strength, Lasso sets **{len(zero_names)}** of {len(lasso_coefs)} coefficients "
    f"exactly to zero: {zero_text}. A zeroed dummy means that category is no different from its "
    "baseline category.",
    "",
    "**Why Lasso can zero a coefficient and Ridge cannot.** Ridge penalises the *square* of each "
    "coefficient, so as a coefficient shrinks the penalty on it shrinks even faster and there is "
    "no pressure to reach exactly zero. Lasso penalises the *absolute value*, which pushes with "
    "constant force all the way down, so a weak feature's coefficient is driven to exactly zero "
    "and Lasso performs feature selection.",
    "",
]

# ---- Write the experiment log ----
os.makedirs("experiments", exist_ok=True)
LOG_COLUMNS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
               "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]
pd.DataFrame(runs)[LOG_COLUMNS].to_csv("experiments/experiment_log.csv", index=False)
print(f"Wrote experiments/experiment_log.csv ({len(runs)} runs)")

os.makedirs("reports", exist_ok=True)
with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report) + "\n")
print("Wrote reports/partB_eta_model.md")
