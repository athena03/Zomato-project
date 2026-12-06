import pandas as pd
from src.cleaning import clean_orders

raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

log = []
clean = clean_orders(raw, log)

print("Cleaned row count:", len(clean))
print()
print("| Step | Rows | Missing cells |")
print("| --- | --- | --- |")
for step, rows, missing in log:
    print(f"| {step} | {rows:,} | {missing:,} |")
print()
print(clean.dtypes)
print(clean["city"].value_counts())
