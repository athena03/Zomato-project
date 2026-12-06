"""Cleaning functions for the orders table (Part A)."""
import numpy as np
import pandas as pd

# The four columns whose missing cells we count after every cleaning step.
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def count_missing(df):
    """Total number of missing cells across the four tracked columns."""
    return int(df[MISSING_COLS].isna().sum().sum())


def clean_orders(df, log=None):
    """Apply the four cleaning steps in order.

    If you pass an empty list as `log`, one (step, rows, missing) entry is
    appended after each step, so the caller can write the audit table.
    """
    if log is None:
        log = []
    log.append(("Raw file", len(df), count_missing(df)))

    # Cleaning step 1: remove exact duplicate rows, keep the first copy.
    df = df.drop_duplicates(keep="first").copy()
    log.append(("Step 1: remove duplicates", len(df), count_missing(df)))

    # Cleaning step 2: standardise text.
    for col in ["city", "weather", "payment_mode"]:
        df[col] = df[col].str.strip()
    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    log.append(("Step 2: standardise strings", len(df), count_missing(df)))

    # Cleaning step 3: correct types.
    value_text = (
        df["order_value_inr"].astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["order_value_inr"] = value_text.astype(float)

    ts = df["order_ts"].astype(str).str.strip()
    year_first = ts.str.match(r"^\d{4}-")
    parsed_a = pd.to_datetime(ts[year_first], format="%Y-%m-%d %H:%M")
    parsed_b = pd.to_datetime(ts[~year_first], format="%d/%m/%Y %H:%M")
    df["order_ts"] = pd.concat([parsed_a, parsed_b]).reindex(df.index)
    log.append(("Step 3: correct types", len(df), count_missing(df)))

    # Cleaning step 4: remove impossible values.
    impossible = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df[~impossible].reset_index(drop=True)
    log.append(("Step 4: remove impossible values", len(df), count_missing(df)))

    return df


def check_cleaned(df):
    """Assertion checks that fail loudly if cleaning left anything wrong."""
    assert not df.duplicated().any(), "duplicate rows remain"
    cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
    assert set(df["city"].unique()) == cities, "unexpected city values"
    assert (df["items"] >= 1).all(), "an order has fewer than 1 item"
    assert (df["distance_km"].dropna() > 0).all(), "a distance is not positive"
    assert df["order_ts"].notna().all(), "an order_ts did not parse"
    assert df["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59").all(), \
        "an order_ts is outside the stated window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), \
        "order_value_inr is not numeric"


def split_orders(clean):
    """80/20 split, seed 42, stratified on cancelled so both sets have the same cancel rate."""
    from sklearn.model_selection import train_test_split
    train, test = train_test_split(
        clean, test_size=0.2, random_state=42, stratify=clean["cancelled"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def flag_outliers(train, test):
    """Add is_value_outlier using IQR fences learned from the TRAINING set only."""
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for part in (train, test):
        outside = (part["order_value_inr"] < low) | (part["order_value_inr"] > high)
        part["is_value_outlier"] = outside.astype(int)
    return train, test


def impute_train_test(train, test):
    """Fill gaps with medians (numbers) and the mode (weather), learned from TRAIN only."""
    train, test = train.copy(), test.copy()
    num_cols = ["distance_km", "prep_time_min", "rider_load"]
    medians = train[num_cols].median()
    weather_mode = train["weather"].mode()[0]
    for part in (train, test):
        part[num_cols] = part[num_cols].fillna(medians)
        part["weather"] = part["weather"].fillna(weather_mode)
    for part in (train, test):
        assert part[MISSING_COLS].isna().sum().sum() == 0, "missing values remain"
    return train, test
