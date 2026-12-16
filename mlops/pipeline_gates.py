"""Release gates. Run: PYTHONPATH=. python mlops/pipeline_gates.py [--train data/train.csv] [--min-minority-share 0.05]

Three gates (data quality, model quality, output sanity). Each returns (passed, reasons); the script prints every
result and exits with status 1 if ANY gate fails, so a pipeline can refuse to release.
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features, make_preprocessor

EXPECTED_FEATURES = 30                 # width of the ETA design matrix: 13 numeric + 17 one-hot columns (drop="first")
DEFAULT_MIN_MINORITY_SHARE = 0.05      # configurable: see the note printed with the data gate
ETA_PATH, CANCEL_PATH = "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"


def design_matrix(train):
    """Fit build_features + the ETA preprocessor on THIS training file and return (matrix, feature names)."""
    counts = train["restaurant_id"].value_counts().to_dict()
    pipe = Pipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": counts})),
                     ("prep", make_preprocessor(linear=True))])
    X = pipe.fit_transform(train)
    return np.asarray(X, dtype=float), list(pipe.named_steps["prep"].get_feature_names_out())


def data_quality_gate(train, min_minority_share=DEFAULT_MIN_MINORITY_SHARE, expected_features=EXPECTED_FEATURES):
    reasons = []
    X, names = design_matrix(train)
    missing = int(np.isnan(X).sum())
    if missing:
        reasons.append(f"{missing} missing values remain after the pipeline's imputation")
    if X.shape[1] != expected_features:
        reasons.append(f"feature count is {X.shape[1]}, expected exactly {expected_features}")
    target = train["cancelled"]
    if target.isna().any() or set(target.unique()) != {0, 1}:
        reasons.append(f"cancelled is not a binary 0/1 target (values: {sorted(map(str, target.unique()))})")
    constant = [n for n, s in zip(names, X.std(axis=0)) if s == 0]
    if constant:
        reasons.append(f"constant feature column(s): {', '.join(constant)}")
    share = float(min(target.mean(), 1 - target.mean()))
    if share < min_minority_share:
        reasons.append(f"minority-class share {share:.3f} is below the minimum {min_minority_share:.3f}")
    return not reasons, reasons


def model_quality_gate(train, test, eta, cancel):
    reasons = []
    y = test["delivery_time_min"].to_numpy()
    baseline = float(np.sqrt(((y - train["delivery_time_min"].mean()) ** 2).mean()))
    rmse = float(np.sqrt(((y - eta.predict(test)) ** 2).mean()))
    if rmse > 0.70 * baseline:
        reasons.append(f"ETA test RMSE {rmse:.3f} is not at least 30% below the baseline {baseline:.3f} (needs <= {0.70 * baseline:.3f})")
    proba = cancel.predict_proba(test)[:, 1]
    if np.isnan(proba).any():
        reasons.append("cancel-risk probabilities contain NaN")
    else:
        rate = float(test["cancelled"].mean())
        pr_auc = float(average_precision_score(test["cancelled"], proba))
        if pr_auc < 2 * rate:
            reasons.append(f"cancel-risk PR-AUC {pr_auc:.3f} is below twice the positive rate ({2 * rate:.3f})")
    return not reasons, reasons


def output_gate(test, eta, cancel, threshold):
    reasons = []
    eta_pred = eta.predict(test)
    if not np.isfinite(eta_pred).all() or not (eta_pred > 0).all():
        reasons.append(f"ETA predictions are not all positive and finite (minimum {np.nanmin(eta_pred):.2f})")
    labels = (cancel.predict_proba(test)[:, 1] >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append(f"cancel-risk labels contain values other than 0 and 1: {sorted(set(labels.tolist()))}")
    return not reasons, reasons


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--min-minority-share", type=float, default=DEFAULT_MIN_MINORITY_SHARE,
                        help="relax this for a naturally rare event (for example 0.01 for fraud)")
    args = parser.parse_args(argv)
    train, test = pd.read_csv(args.train), pd.read_csv(args.test)
    eta, cancel = joblib.load(ETA_PATH), joblib.load(CANCEL_PATH)
    threshold = json.load(open(THRESHOLD_PATH, encoding="utf-8"))["threshold"]
    results = [("data-quality gate", data_quality_gate(train, args.min_minority_share)),
               ("model gate", model_quality_gate(train, test, eta, cancel)),
               ("output gate", output_gate(test, eta, cancel, threshold))]
    print(f"Release gates (train file: {args.train}; minimum minority share: {args.min_minority_share:.2f})")
    for name, (passed, reasons) in results:
        print(f"  {name}: {'PASS' if passed else 'FAIL'}")
        for reason in reasons:
            print(f"      - {reason}")
    ok = all(passed for _, (passed, _) in results)
    print("RELEASE ALLOWED" if ok else "RELEASE BLOCKED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
