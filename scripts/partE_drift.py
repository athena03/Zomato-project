import pandas as pd

from app.reporting import write_section
from mlops.drift import NUMERIC_INPUTS, drift_table, make_shifted_copy

REPORT = "reports/partE_serving_and_responsible_ai.md"
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
print(f"Reference: data/train.csv ({len(train)} rows, {int(train['weather'].isna().sum())} missing weather); "
      f"test: {len(test)} rows, {int(test['weather'].isna().sum())} missing weather")
shifted, before, target = make_shifted_copy(test)
print(f"Shifted copy: distance_km + 4; heavy_rain rows {before} -> {target} ({target - before} relabelled, seed 42)")
plain, moved = drift_table(train, test), drift_table(train, shifted)

# Acceptance checks from the brief
assert len(plain) == 7 and set(NUMERIC_INPUTS) <= set(plain["feature"])
assert (plain["psi"] <= 0.2).all(), "the unshifted comparison must show no PSI above 0.2"
assert moved.set_index("feature").loc["distance_km", "psi"] > 0.2, "the shifted copy must show significant drift in distance_km"
assert int((shifted["weather"] == "heavy_rain").sum()) == 598 and before == 184
print(plain[["feature", "bins", "psi", "flag"]].round(4).to_string(index=False))
print(moved[["feature", "bins", "psi", "flag"]].round(4).to_string(index=False))


def md(table):
    rows = ["| Input | Model feature? | Bins used | KS statistic | KS p-value | PSI | Flag |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in table.itertuples():
        ks = "n/a" if r.ks_statistic is None or pd.isna(r.ks_statistic) else f"{r.ks_statistic:.4f}"
        p = "n/a" if r.ks_p_value is None or pd.isna(r.ks_p_value) else f"{r.ks_p_value:.4f}"
        rows.append(f"| {r.feature} | {r.model_feature} | {r.bins} | {ks} | {p} | {r.psi:.4f} | {r.flag} |")
    return "\n".join(rows)


worst = moved[moved["flag"] == "significant drift"]["feature"].tolist()
section = f"""## Drift detection

Reference: `data/train.csv` ({len(train):,} rows). Each input is compared with the reference by the two-sample Kolmogorov-Smirnov test and by the
**Population Stability Index**, PSI = sum over bins of (actual share - expected share) x ln(actual share / expected share), with up to 10 bins whose edges are the
reference quantiles (duplicate edges dropped, outer edges opened so shifted values still land in a bin, 1e-4 added to an empty bin). Missing values are ignored for the
numeric inputs. `weather` uses four categories, clear, rain, heavy_rain and **missing** (missing is its own category: 193 of {len(train):,} reference rows and
{int(test['weather'].isna().sum())} of {len(test):,} test rows). `prep_time_min` is monitored as a data input although the leakage register excluded it from the models.
Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. Items, rider_load and promo_used have few distinct values, so they use fewer than 10 bins;
promo_used collapses to one bin and its PSI is 0 by definition.

### (a) Reference against the test set

{md(plain)}

No input exceeds a PSI of 0.2: the test set was drawn from the same process as the training set, which is what an unshifted comparison should show.

### (b) Reference against a shifted copy of the test set

The copy adds 4 km to `distance_km` and relabels randomly chosen rows of every other weather value, including the {int(test['weather'].isna().sum())} rows with missing weather,
as heavy_rain (seed 42) until heavy_rain is exactly 25% of the rows: {before} to {target} rows, so {target - before} rows were relabelled.

{md(moved)}

Significant drift is flagged for: {', '.join(worst)}. `distance_km` is a model feature with a PSI far above 0.2, so ETA and cancel-risk predictions for such traffic would be extrapolating
beyond the distances the models were trained on.

### Retraining rule

Retrain and re-run all three release gates when a model feature shows a PSI above 0.2 in two consecutive weekly windows, or when a live accuracy check (ETA error or cancel-risk PR-AUC on orders with known outcomes) falls below its gate threshold.
A single week in the 0.1 to 0.2 band only triggers closer monitoring and a note in the decision log, because one noisy week should not cause a retrain.
"""
write_section(REPORT, "drift", section, title="Part E: serving, MLOps, monitoring and responsible AI")
print(f"Wrote the drift section of {REPORT}")
