import os
import pandas as pd
from src.cleaning import (
    clean_orders, check_cleaned, count_missing,
    split_orders, flag_outliers, impute_train_test,
)

raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

# ---- Cleaning steps 1 to 4 (each step is logged) ----
log = []
clean = clean_orders(raw, log)
check_cleaned(clean)          # stops with an error if anything is wrong
print("All cleaning assertions passed.")
print("Cleaned row count:", len(clean))

# ---- Split FIRST: everything learned from here on uses the training set only ----
train, test = split_orders(clean)
log.append(("Split: training set (80%)", len(train), count_missing(train)))
log.append(("Split: test set (20%)", len(test), count_missing(test)))

# ---- Outlier flag (IQR fences learned on train, applied to both) ----
train, test = flag_outliers(train, test)
log.append((f"Outlier flag: training set ({train['is_value_outlier'].sum()} rows flagged, kept)",
            len(train), count_missing(train)))
log.append((f"Outlier flag: test set ({test['is_value_outlier'].sum()} rows flagged, kept)",
            len(test), count_missing(test)))
train.to_csv("data/train.csv", index=False)     # still has its missing values
test.to_csv("data/test.csv", index=False)

# ---- Imputation (medians and mode learned on train only) ----
train_imp, test_imp = impute_train_test(train, test)
log.append(("Imputation: training set", len(train_imp), count_missing(train_imp)))
log.append(("Imputation: test set", len(test_imp), count_missing(test_imp)))
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
print("Saved train.csv, test.csv, train_imputed.csv, test_imputed.csv")

# ---- Write the audit table ----
os.makedirs("reports", exist_ok=True)
lines = [
    "# Part A: data audit",
    "",
    "## Cleaning-step log",
    "",
    "Split, outlier fences, medians and the weather mode are learned from the training set only.",
    "",
    "| Step | Rows | Missing cells |",
    "| --- | --- | --- |",
]
for step, rows, missing in log:
    lines.append(f"| {step} | {rows:,} | {missing:,} |")
with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("Wrote reports/partA_data_audit.md")