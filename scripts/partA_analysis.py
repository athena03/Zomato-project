import os
import numpy as np
import pandas as pd


def to_markdown(df, floatfmt="{:.2f}"):
    """Turn a small DataFrame into a Markdown table (no extra library needed)."""
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in row]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# ---- Task 5: merge the IMPUTED TRAINING set with restaurants and customers ----
train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv").drop(columns=["city"])  # orders already have city

merged = train.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer")
assert (merged["_merge_restaurant"] != "left_only").all(), "an order has no matching restaurant"
assert (merged["_merge_customer"] != "left_only").all(), "an order has no matching customer"
print("Merged table:", merged.shape)

# (a) mean delivery time, order count and cancellation rate by city and weather
city_weather = (
    merged.groupby(["city", "weather"])
    .agg(mean_delivery_min=("delivery_time_min", "mean"),
         orders=("order_id", "count"),
         cancel_rate=("cancelled", "mean"))
    .reset_index()
)
# (b) percentage of orders per city with delivery time above 60 minutes
over60 = (
    merged.assign(over60=merged["delivery_time_min"] > 60)
    .groupby("city")["over60"].mean().mul(100)
    .rename("pct_over_60_min").reset_index()
)
print(city_weather)
print(over60)

# ---- Task 6: the same two results with NumPy, no loops over rows ----
d = merged["delivery_time_min"].to_numpy()
city = merged["city"].to_numpy()
weather = merged["weather"].to_numpy()
cities = np.unique(city)        # sorted list of the 5 cities
weathers = np.unique(weather)   # sorted list of the weather labels

# (a) % over 60 per city: one Boolean mask per city, then average the True/False values
pct_np = np.array([(d[city == c] > 60).mean() * 100 for c in cities])

# (b) mean delivery time per (city, weather): build a 3-D True/False cube
#     axis 0 = orders, axis 1 = city, axis 2 = weather, then sum down the orders axis
cube = (city[:, None] == cities)[:, :, None] & (weather[:, None] == weathers)[:, None, :]
matrix_np = (cube * d[:, None, None]).sum(axis=0) / cube.sum(axis=0)   # shape (5, 3)
print(matrix_np.shape)

# Assert NumPy agrees with pandas to within 1e-6
pct_pd = over60.set_index("city").loc[cities, "pct_over_60_min"].to_numpy()
matrix_pd = city_weather.pivot(index="city", columns="weather", values="mean_delivery_min") \
                        .loc[cities, weathers].to_numpy()
assert np.allclose(pct_np, pct_pd, atol=1e-6), "NumPy % over 60 disagrees with pandas"
assert np.allclose(matrix_np, matrix_pd, atol=1e-6), "NumPy matrix disagrees with pandas"
print("NumPy results agree with pandas (tolerance 1e-6).")

# ---- Write the tables to a report ----
os.makedirs("reports", exist_ok=True)
lines = [
    "# Part A: analysis tables (training set only)",
    "",
    "## Delivery time, order count and cancellation rate by city and weather",
    "",
    to_markdown(city_weather, "{:.3f}"),
    "",
    "## Share of orders with delivery time above 60 minutes, by city",
    "",
    to_markdown(over60, "{:.2f}"),
    "",
    "## NumPy check",
    "",
    "Both tables were recomputed with Boolean masks and axis operations (no row loops)",
    "and match the pandas tables to within 1e-6.",
]
with open("reports/partA_analysis.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("Wrote reports/partA_analysis.md")
