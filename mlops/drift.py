"""Drift detection: two-sample KS test and Population Stability Index (PSI) against a reference data set."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import CATEGORICAL, NUMERIC

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def _psi(expected_share, actual_share):
    e = np.where(expected_share == 0, EPS, expected_share)     # 1e-4 for an empty bin
    a = np.where(actual_share == 0, EPS, actual_share)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_psi(reference, actual, n_bins=10):
    """PSI with up to 10 bins whose edges are the reference quantiles. Duplicate edges are dropped, so a column with
    few distinct values gets fewer bins. The outer edges are opened to -inf and +inf so shifted values still count.
    Returns (psi, bins_used)."""
    ref, act = pd.Series(reference).dropna().to_numpy(float), pd.Series(actual).dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    bins_used = max(len(edges) - 1, 1)
    if bins_used == 1:
        return 0.0, 1                                           # one bin: both shares are 1, PSI is 0 by definition
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref, bins=edges)[0] / len(ref)
    a = np.histogram(act, bins=edges)[0] / len(act)
    return _psi(e, a), bins_used


def weather_psi(reference, actual):
    """PSI over clear, rain, heavy_rain and 'missing' (a missing value is its own category)."""
    def shares(s):
        s = pd.Series(s).fillna("missing")
        return np.array([(s == c).mean() for c in WEATHER_CATEGORIES])
    return _psi(shares(reference), shares(actual)), len(WEATHER_CATEGORIES)


def drift_table(reference, current):
    """One row per input: model-feature marker, bins used, KS statistic and p-value, PSI and flag."""
    rows = []
    for col in NUMERIC_INPUTS:
        ks = ks_2samp(reference[col].dropna(), current[col].dropna())
        psi, bins = numeric_psi(reference[col], current[col])
        rows.append({"feature": col, "model_feature": "yes" if col in NUMERIC else "not a model feature",
                     "bins": bins, "ks_statistic": float(ks.statistic), "ks_p_value": float(ks.pvalue),
                     "psi": psi, "flag": flag(psi)})
    psi, bins = weather_psi(reference["weather"], current["weather"])
    rows.append({"feature": "weather", "model_feature": "yes" if "weather" in CATEGORICAL else "no", "bins": bins,
                 "ks_statistic": None, "ks_p_value": None, "psi": psi, "flag": flag(psi)})
    return pd.DataFrame(rows)


def make_shifted_copy(test, distance_shift=4.0, heavy_rain_share=0.25, seed=42):
    """Test copy with distance_km + 4 and enough other rows (clear, rain AND missing) relabelled heavy_rain, chosen
    at random with the given seed, until heavy_rain is exactly 25% of the rows (rounded to a whole row)."""
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + distance_shift
    target = int(round(heavy_rain_share * len(shifted)))
    current = int((shifted["weather"] == "heavy_rain").sum())
    candidates = np.flatnonzero((shifted["weather"] != "heavy_rain").to_numpy())     # NaN != 'heavy_rain' is True
    chosen = np.random.default_rng(seed).choice(candidates, size=target - current, replace=False)
    shifted.iloc[chosen, shifted.columns.get_loc("weather")] = "heavy_rain"
    assert int((shifted["weather"] == "heavy_rain").sum()) == target
    return shifted, current, target
