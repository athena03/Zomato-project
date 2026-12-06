import os
import pandas as pd
from src.cleaning import clean_orders, check_cleaned

raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

log = []
clean = clean_orders(raw, log)
check_cleaned(clean)          # stops with an error if anything is wrong
print("All cleaning assertions passed.")
print("Cleaned row count:", len(clean))

# Write the audit table to reports/partA_data_audit.md
os.makedirs("reports", exist_ok=True)
lines = [
    "# Part A: data audit",
    "",
    "## Cleaning-step log",
    "",
    "| Step | Rows | Missing cells |",
    "| --- | --- | --- |",
]
for step, rows, missing in log:
    lines.append(f"| {step} | {rows:,} | {missing:,} |")
with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("Wrote reports/partA_data_audit.md")