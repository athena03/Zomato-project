import os
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LinearRegression

from src.features import build_features, make_preprocessor, NUMERIC, CATEGORICAL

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

os.makedirs("reports", exist_ok=True)
with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report) + "\n")
print("Wrote reports/partB_eta_model.md")
