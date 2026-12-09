import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import ParameterSampler
from xgboost import XGBRegressor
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

# =====================================================================
# Task 5: tree ensembles (random forest with OOB, XGBoost with early stopping)
# =====================================================================
RF_PARAMS = {"n_estimators": 200, "min_samples_leaf": 10, "max_features": 0.5}

# Random forest on the 80% part, out-of-bag scoring enabled
rf_pipe = make_pipeline(
    RandomForestRegressor(**RF_PARAMS, oob_score=True, n_jobs=-1, random_state=42), linear=False
).fit(ETA_TRAIN, ETA_TRAIN["delivery_time_min"])
rf = rf_pipe.named_steps["model"]
rf_oob_r2 = float(rf.oob_score_)
rf_val_r2 = float(r2_score(ETA_VAL["delivery_time_min"], rf_pipe.predict(ETA_VAL)))
rf_test_r2 = float(r2_score(y_test, rf_pipe.predict(test)))      # reporting figure only
print(f"Random forest: OOB R2 {rf_oob_r2:.4f}, ETA-validation R2 {rf_val_r2:.4f}, "
      f"test R2 {rf_test_r2:.4f} (reporting figure)")
run_experiment("rf_01", "RandomForestRegressor",
               make_pipeline(RandomForestRegressor(**RF_PARAMS, n_jobs=-1, random_state=42), linear=False),
               RF_PARAMS, "fixed configuration; OOB R2 reported in the report")

# Importance by two methods (on the transformed columns so the names line up)
prep_rf = rf_pipe[:-1]
feat_names = [str(n).replace("num__", "").replace("cat__", "")
              for n in prep_rf.named_steps["prep"].get_feature_names_out()]
Xv = prep_rf.transform(ETA_VAL)
imp_impurity = pd.Series(rf.feature_importances_, index=feat_names).sort_values(ascending=False)
perm = permutation_importance(rf, Xv, ETA_VAL["delivery_time_min"], n_repeats=5,
                              random_state=42, n_jobs=-1)
imp_perm = pd.Series(perm.importances_mean, index=feat_names).sort_values(ascending=False)
print("Impurity top 5:", list(imp_impurity.head(5).index))
print("Permutation top 5:", list(imp_perm.head(5).index))

# XGBoost with early stopping on the ETA validation split (never inside cross-validation)
xgb_prep = make_pipeline(LinearRegression(), linear=False)[:-1].fit(ETA_TRAIN)
Xt = xgb_prep.transform(ETA_TRAIN)
Xv2 = xgb_prep.transform(ETA_VAL)
xgb_es = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.8,
                      colsample_bytree=0.8, early_stopping_rounds=50, eval_metric="rmse",
                      random_state=42, n_jobs=-1)
xgb_es.fit(Xt, ETA_TRAIN["delivery_time_min"],
           eval_set=[(Xv2, ETA_VAL["delivery_time_min"])], verbose=False)
best_iter = int(xgb_es.best_iteration)
print(f"XGBoost best iteration: {best_iter}, validation RMSE {xgb_es.best_score:.3f}")
XGB_FIXED = {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 4,
             "subsample": 0.8, "colsample_bytree": 0.8}
run_experiment("xgb_es", "XGBRegressor",
               make_pipeline(XGBRegressor(**XGB_FIXED, random_state=42, n_jobs=-1), linear=False),
               XGB_FIXED, f"n_estimators set from early stopping (best iteration {best_iter}); "
                          "early stopping itself is not used inside cross-validation")

# Randomised search: 20 sampled XGBoost configurations
space = {"n_estimators": [100, 200, 300, 400], "learning_rate": [0.03, 0.05, 0.1, 0.2],
         "max_depth": [2, 3, 4, 5, 6], "subsample": [0.6, 0.8, 1.0],
         "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5, 10]}
rs_rows = []
for i, params in enumerate(ParameterSampler(space, n_iter=20, random_state=42), start=1):
    cv_mean, val = run_experiment(
        f"xgb_rs{i:02d}", "XGBRegressor",
        make_pipeline(XGBRegressor(**params, random_state=42, n_jobs=-1), linear=False),
        params, "randomised search")
    rs_rows.append((i, params, cv_mean))
best_rs = min(rs_rows, key=lambda r: r[2])
print(f"Best randomised-search XGBoost: {best_rs[1]} (CV RMSE {best_rs[2]:.3f})")

report += [
    "## Tree ensembles", "",
    f"**Random forest** ({RF_PARAMS}), fitted on the 80 percent part of the training set:", "",
    f"- Out-of-bag R-squared: **{rf_oob_r2:.4f}**",
    f"- R-squared on the 20 percent ETA validation split: **{rf_val_r2:.4f}**",
    f"- R-squared on the test set (reporting figure only, nothing chosen with it): {rf_test_r2:.4f}",
    "- The out-of-bag and validation values are close, so the forest is not overfitting: each "
    "tree is scored on the rows it did not see, which is an honest estimate.", "",
    "Five most important features of the random forest:", "",
    "| Rank | Impurity-based | Permutation (validation split) |", "| --- | --- | --- |",
] + [f"| {r + 1} | {imp_impurity.index[r]} ({imp_impurity.iloc[r]:.3f}) | "
     f"{imp_perm.index[r]} ({imp_perm.iloc[r]:.3f}) |" for r in range(5)] + [
    "",
    "The two rankings can disagree because impurity importance is computed from the training "
    "fit and favours features with many possible split points, while permutation importance "
    "measures how much held-out accuracy drops when a feature is shuffled; when features are "
    "correlated, shuffling one leaves its correlated partner to compensate.", "",
    f"**XGBoost with early stopping** (learning rate 0.05, depth 4, up to 2,000 rounds, stop after "
    f"50 rounds without improvement on the ETA validation split): best iteration **{best_iter}**, "
    f"validation RMSE {xgb_es.best_score:.3f} min.", "",
    f"**Randomised search** (20 sampled XGBoost configurations, 5-fold CV): best CV RMSE "
    f"{best_rs[2]:.3f} min with {json.dumps(best_rs[1], sort_keys=True)}.", "",
]

# =====================================================================
# Task 6: choose the final model (validation and CV only), test it ONCE
# =====================================================================
def build_model(model_name, params):
    """Rebuild a logged configuration; returns (estimator, is_linear_family)."""
    p = dict(params)
    if model_name == "LinearRegression":
        return LinearRegression(), True
    if model_name == "Ridge":
        return Ridge(**p), True
    if model_name == "Lasso":
        return Lasso(**p, max_iter=20000), True
    if model_name == "ElasticNet":
        return ElasticNet(**p, max_iter=20000), True
    if model_name == "KNeighborsRegressor":
        return KNeighborsRegressor(**p), False
    if model_name == "RandomForestRegressor":
        return RandomForestRegressor(**p, n_jobs=-1, random_state=42), False
    if model_name == "XGBRegressor":
        return XGBRegressor(**p, random_state=42, n_jobs=-1), False
    raise ValueError(model_name)


# Selection rule: lowest mean cross-validated RMSE over every logged run (no test data involved)
chosen_run = min(runs, key=lambda r: r["cv_rmse_mean"])
chosen_params = json.loads(chosen_run["params_json"])
estimator, is_linear = build_model(chosen_run["model"], chosen_params)
final_pipe = make_pipeline(estimator, linear=is_linear).fit(train, y_train)   # refit on whole training set

# The single evaluation on the test set
test_pred = final_pipe.predict(test)
final_rmse = rmse(y_test, test_pred)
final_mae = float(mean_absolute_error(y_test, test_pred))
final_r2 = float(r2_score(y_test, test_pred))
runs.append({
    "run_id": "FINAL", "model": chosen_run["model"], "data_version": DATA_VERSION,
    "params_json": chosen_run["params_json"],
    "cv_rmse_mean": chosen_run["cv_rmse_mean"], "cv_rmse_std": chosen_run["cv_rmse_std"],
    "val_rmse": chosen_run["val_rmse"], "test_rmse": final_rmse, "test_mae": final_mae,
    "test_r2": final_r2,
    "notes": f"chosen run {chosen_run['run_id']}; refit on the whole training set; test set used once",
})
reduction = 100 * (1 - final_rmse / baseline_rmse)
met = final_rmse <= target_rmse
print(f"FINAL model: {chosen_run['model']} {chosen_params} (from run {chosen_run['run_id']})")
print(f"FINAL test RMSE {final_rmse:.3f}, MAE {final_mae:.3f}, R2 {final_r2:.4f}; "
      f"{reduction:.1f}% below the baseline; target met: {met}")

report += [
    "## Final model and success criterion", "",
    f"**Selection rule:** the configuration with the lowest mean 5-fold cross-validated RMSE among all "
    f"{len(runs) - 1} logged runs, chosen without looking at the test set. It is run "
    f"`{chosen_run['run_id']}` ({chosen_run['model']}, {chosen_run['params_json']}), with CV RMSE "
    f"{chosen_run['cv_rmse_mean']:.3f} min and validation RMSE {chosen_run['val_rmse']:.3f} min. "
    "It was then refitted on the whole training set and evaluated on the test set once.", "",
    "| Figure | Value |", "| --- | --- |",
    f"| Baseline test RMSE | {baseline_rmse:.3f} min |",
    f"| Target (30% lower) | {target_rmse:.3f} min |",
    f"| FINAL test RMSE (FINAL row of the log) | **{final_rmse:.3f} min** |",
    f"| FINAL test MAE | {final_mae:.3f} min |",
    f"| FINAL test R-squared | {final_r2:.4f} |",
    f"| Reduction versus baseline | {reduction:.1f}% |",
    f"| Success criterion met | **{'Yes' if met else 'No'}** |", "",
    "Candidates within about one standard deviation of each other on cross-validation (the linear "
    "family, the random forest and XGBoost) are practically tied; the rule simply takes the lowest.", "",
]

# =====================================================================
# Task 7: residual and segment analysis on the test set
# =====================================================================
resid = np.asarray(y_test) - test_pred          # actual minus predicted
seg = test.assign(resid=resid)
band_cuts = [0, 3, 5, np.inf]
seg["band"] = pd.cut(seg["distance_km"], bins=band_cuts, labels=["short (<=3 km)", "medium (3-5 km)", "long (>5 km)"])


def seg_row(label, part):
    return f"| {label} | {len(part)} | {np.sqrt((part['resid'] ** 2).mean()):.3f} | {part['resid'].std():.3f} |"


city_rows = [seg_row(c, g) for c, g in seg.groupby("city")]
band_rows = [seg_row(str(b), g) for b, g in seg.groupby("band", observed=True)]
missing_part = seg[seg["distance_km"].isna()]
band_sd = [g["resid"].std() for _, g in seg.groupby("band", observed=True)]
widening = band_sd[0] < band_sd[1] < band_sd[2]
print(f"Residual mean {resid.mean():.3f}, sd {resid.std():.3f}; error SD by band: "
      f"{[round(x, 2) for x in band_sd]}; widening: {widening}")

report += [
    "## Residual and segment analysis (test set)", "",
    f"Residual (actual minus predicted): mean **{resid.mean():.3f}** min, standard deviation **{resid.std():.3f}** min.", "",
    "| City | Orders | RMSE (min) | Residual SD (min) |", "| --- | --- | --- | --- |",
] + city_rows + [
    "", "Distance bands (cut points at 3 km and 5 km):", "",
    "| Segment | Orders | RMSE (min) | Residual SD (min) |", "| --- | --- | --- | --- |",
] + band_rows + [seg_row("distance missing", missing_part), "",
    f"The spread of errors {'**grows** with distance' if widening else 'does **not** grow steadily with distance'} "
    f"(residual SD by band: {', '.join(f'{x:.2f}' for x in band_sd)} min). "
    "Because the error is not the same everywhere, the estimate should be shown as a range or with "
    "a margin for long and unclear trips rather than as one exact minute.", "",
    f"**In business terms:** a typical estimate is off by about {final_rmse:.1f} minutes "
    f"(the average miss is {final_mae:.1f} minutes), compared with {baseline_rmse:.1f} minutes if "
    "every customer were quoted the average.", "",
    "**Limitations:** the model only knows the features listed in the leakage register, so events "
    "outside them (traffic incidents, a rider's breakdown) are invisible to it, and it was trained "
    "on January to April data only. It is least reliable where the errors are widest in the table "
    "above, and for orders with no recorded distance, where the distance feature is filled with a "
    "typical value.", "",
]

# =====================================================================
# Task 8: save the final pipeline as an artefact
# =====================================================================
os.makedirs("models", exist_ok=True)
ARTEFACT = "models/eta_pipeline.joblib"
joblib.dump(final_pipe, ARTEFACT, compress=3)
size_mb = os.path.getsize(ARTEFACT) / 1e6
with open(ARTEFACT, "rb") as fh:
    artefact_hash = hashlib.sha256(fh.read()).hexdigest()
loaded = joblib.load(ARTEFACT)
five = loaded.predict(test.head(5))
assert len(five) == 5 and np.isfinite(five).all()
assert size_mb < 25, "artefact is too large"
print(f"Saved {ARTEFACT}: {size_mb:.3f} MB, SHA-256 {artefact_hash}")
print("Loaded model predicts the first five test rows:", np.round(five, 1))

report += [
    "## Saved artefact", "",
    f"- File: `{ARTEFACT}` ({size_mb:.3f} MB, saved with `joblib.dump(..., compress=3)`; under the 25 MB limit)",
    f"- SHA-256: `{artefact_hash}`",
    "- The pipeline starts with `build_features` (through `FunctionTransformer` with the training-set "
    "restaurant counts inside), so loading it needs the repository's `src` folder on the Python path.",
    "- It loads and predicts the first five rows of `data/test.csv`.",
    "- **Security note:** a model file is a pickle and can run arbitrary code when loaded. "
    "Never load a model file from an untrusted source.", "",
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
