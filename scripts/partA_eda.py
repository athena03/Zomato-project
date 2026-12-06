import os
import numpy as np
import pandas as pd
from src.cleaning import clean_orders


def to_markdown(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in row]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# ---------- Exploratory analysis: TRAINING set only ----------
train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv").drop(columns=["city"])
merged = train.merge(restaurants, on="restaurant_id", how="left") \
              .merge(customers, on="customer_id", how="left")

# 1. Skewness before and after a log transform
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    skew_rows.append({
        "column": col,
        "skewness_before": float(merged[col].skew()),
        "skewness_after_log": float(np.log(merged[col]).skew()),
    })
skew_table = pd.DataFrame(skew_rows)

# 2. The three numeric features most correlated with delivery_time_min
numeric = merged.select_dtypes("number").drop(
    columns=["order_id", "customer_id", "restaurant_id", "cancelled", "refund_issued"]
)
corr = numeric.corr()["delivery_time_min"].drop("delivery_time_min")
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
corr_table = pd.DataFrame({"feature": top3.index, "pearson_r": top3.to_numpy()})

# 3. Data-quality table (defects counted on the raw file after removing duplicates,
#    so the 400 duplicate rows are not counted twice)
raw_all = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
raw = raw_all.drop_duplicates()
cleaned = clean_orders(raw_all)
five_cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
ts = raw["order_ts"].astype(str).str.strip()
n_items0 = int((raw["items"] == 0).sum())
n_negdist = int((raw["distance_km"] < 0).sum())
n_missing = int(raw[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())
n_na_text = int((raw["weather"] == "NA").sum())
n_dayfirst = int((~ts.str.match(r"^\d{4}-")).sum())
n_city = int((~raw["city"].isin(five_cities)).sum())
n_text_value = int(raw["order_value_inr"].astype(str).str.contains("INR").sum())
window = cleaned["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59")
n_outside = int((~window).sum())

quality = pd.DataFrame([
    ["Accuracy", "Impossible values: items = 0 and negative distance_km",
     f"{n_items0} + {n_negdist} = {n_items0 + n_negdist}", "Cleaning step 4"],
    ["Completeness", "Empty cells in distance_km, prep_time_min, rider_load (left in place)",
     n_missing, "Not removed; imputed after the split"],
    ["Completeness", "Text NA in weather (not recognised as missing)", n_na_text, "Cleaning step 2"],
    ["Consistency", "Day-first date strings mixed with year-first strings", n_dayfirst, "Cleaning step 3"],
    ["Consistency", "City spelling and case (e.g. BENGALURU, Bangalore, padded spaces)", n_city, "Cleaning step 2"],
    ["Consistency", "order_value_inr stored as text such as INR 1,240", n_text_value, "Cleaning step 3"],
    ["Timeliness", "Timestamps outside 2026-01-01 to 2026-04-30, or in the future", n_outside, "None needed"],
], columns=["dimension", "defect_found", "rows_affected", "fixed_by"])

os.makedirs("reports", exist_ok=True)
lines = [
    "# Part A: exploratory analysis (training set only)",
    "",
    "## Skewness before and after a log transform",
    "",
    to_markdown(skew_table),
    "",
    "## Three features most correlated with delivery_time_min",
    "",
    "Numeric columns of the merged training set; ids and the outcome columns",
    "(cancelled, refund_issued) are excluded.",
    "",
    to_markdown(corr_table),
    "",
    "## Data-quality table",
    "",
    "Counts are on the raw file after removing the 400 exact duplicates (12,000 rows).",
    "",
    to_markdown(quality),
]
with open("reports/partA_eda.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
