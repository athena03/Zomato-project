"""Feature engineering and preprocessing for the Part B models."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RESTAURANTS_PATH = "data/restaurants.csv"
_restaurants_cache = None


def _restaurants():
    """Read restaurants.csv once and reuse it."""
    global _restaurants_cache
    if _restaurants_cache is None:
        _restaurants_cache = pd.read_csv(RESTAURANTS_PATH)
    return _restaurants_cache


def build_features(df, freq_counts):
    """Turn raw order rows into model-ready columns.

    freq_counts is {restaurant_id: number of training orders}; an id it does not
    contain gets 0. It uses no target, so it can be computed once on the training set.
    """
    out = df.copy()

    # (a) join restaurant details
    out = out.merge(_restaurants(), on="restaurant_id", how="left")

    # (b) hour of day and a peak-hour flag (19 to 21 inclusive)
    ts = pd.to_datetime(out["order_ts"])
    out["hour"] = ts.dt.hour
    out["is_peak_hour"] = out["hour"].between(19, 21).astype(int)

    # (c) cyclical encoding: 23:00 and 00:00 are close on the clock
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)

    # (d) frequency encoding of restaurant_id
    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0)

    # (e) an interaction feature and a binned feature
    out["is_rainy"] = out["weather"].isin(["rain", "heavy_rain"]).astype(int)
    out["distance_x_rain"] = out["distance_km"] * out["is_rainy"]
    out["value_band"] = pd.cut(
        out["order_value_inr"], bins=[0, 400, 800, 1500, np.inf],
        labels=["low", "medium", "high", "very_high"],
    ).astype(str)

    return out


# Columns that go into the models (everything else is excluded, see the leakage register)
NUMERIC = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used",
           "rating", "avg_prep_min", "price_tier", "hour_sin", "hour_cos",
           "is_peak_hour", "restaurant_freq", "distance_x_rain"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "value_band"]


def make_preprocessor(linear=True, scale=True, extra_numeric=None):
    """Imputation, scaling and one-hot encoding, all fitted on training data only.

    extra_numeric lets a caller add columns (used only for the leakage demonstration).
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first" if linear else None,
                                 handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC + list(extra_numeric or [])),
        ("cat", Pipeline(cat_steps), CATEGORICAL),
    ])


def split_eta_validation(train):
    """The ETA validation split, defined once: 80/20 random split of the training set."""
    return train_test_split(train, test_size=0.2, random_state=42)
