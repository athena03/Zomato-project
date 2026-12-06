import pandas as pd

# Load the raw file. The two extra settings are from the brief:
# they keep the text "NA" as text for now, and still treat empty cells as missing.
df = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

print("Shape (rows, columns):", df.shape)
print()
print(df.head())
print()
print("Column types:")
print(df.dtypes)
print()
print("Missing values per column:")
print(df.isna().sum())
print()
print("Cities as typed in the file:")
print(df["city"].value_counts())
print()
print("Exact duplicate rows:", df.duplicated().sum())