# Part B, Stage 2: cancellation-risk model

## Framing and imbalance diagnostics

- **Positive class:** `cancelled = 1` (the order is cancelled). The aim is to flag shaky orders at order time so operations can confirm them proactively.
- **Business costs:** a missed cancellation (false negative) costs INR 120; an unnecessary confirmation call (false positive) costs INR 15.

| Set | Cancelled (1) | Completed (0) | Positive rate |
| --- | --- | --- | --- |
| Training | 626 | 8942 | 0.0654 |
| Test | 157 | 2235 | 0.0656 |

- A dummy classifier that always predicts "never cancelled" scores **0.9344 accuracy** on the test set while catching no cancellation at all.
- A no-skill classifier has a precision-recall AUC equal to the positive rate: **0.0656**. (Precision-recall AUC is computed here with `average_precision_score`.)
- **Why not accuracy or ROC-AUC as the headline?** Accuracy rewards predicting the majority class, so a useless model looks excellent, and ROC-AUC is dominated by the huge number of true negatives so it can look strong even when most flagged orders are false alarms. Precision-recall AUC ignores true negatives and shows directly how well the rare cancellations are found and how many flags are right, which is what the operations team pays for.

## Leakage audit

A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` as features reaches a test ROC-AUC of **0.9979** (a reporting figure only). That is far too good to be real.

- `refund_issued` is recorded after the order has been cancelled or completed, so it effectively contains the answer. It does not exist at order time.
- `delivery_time_min` is only known once the order has finished (or been abandoned), so it cannot be known when the order is placed and the decision to confirm it has to be taken.

Both are removed. Everything that follows uses the leak-free feature set from Stage 1, with the same decisions about `prep_time_min` and `rider_load`.

Additions to the leakage register (extends the Stage 1 table):

| Column | Decision | Reason |
| --- | --- | --- |
| refund_issued | Excluded | Recorded after the outcome; carries the answer. |
| delivery_time_min | Excluded | Only known after the order finishes; was the Stage 1 target. |
| cancelled | Target | The label being predicted. |
| prep_time_min | Excluded (same as Stage 1) | The order's actual kitchen preparation time is only known after cooking; the restaurant's typical `avg_prep_min` is used instead. |
| rider_load | Kept (same as Stage 1) | A live dispatch quantity known when the order is allocated, before the confirmation decision. |

## Logistic regression at the default 0.5 threshold

Both models use `drop="first"` dummies and scaled numeric features. The default model uses the library default settings; the second uses `class_weight="balanced"` (weights inversely proportional to class frequency).

| Model | TN | FP | FN | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Default | 2223 | 12 | 143 | 14 | 0.538 | 0.089 | 0.153 |
| Class-weighted | 1679 | 556 | 39 | 118 | 0.175 | 0.752 | 0.284 |

Precision, recall and F1 were also computed by hand from the confusion-matrix cells (precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R)); assertions confirm they equal scikit-learn's values for both models.

**Class predictions versus probabilities.** The five highest-risk test orders that the default model still labels "not cancelled" at 0.5:

| order_id | Predicted probability of cancellation | Class at 0.5 | Actually cancelled |
| --- | --- | --- | --- |
| 103198 | 0.489 | 0 | 1 |
| 103999 | 0.482 | 0 | 1 |
| 104123 | 0.480 | 0 | 1 |
| 103573 | 0.477 | 0 | 1 |
| 104808 | 0.473 | 0 | 1 |

A class prediction is just the probability compared with a threshold. These five orders have predicted probabilities between 0.47 and 0.49, several times the average cancellation rate of 0.066, yet the 0.5 rule labels every one of them "not cancelled"; 5 of the five were in fact cancelled. The default model flags very few orders (low recall); class weights move the effective cut-off and trade many more false alarms for catching far more real cancellations.

## Five approaches compared (stratified 5-fold cross-validation on the training set)

Folds: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, identical for every approach. Precision, recall and F1 are at the default 0.5 threshold; PR-AUC is `average_precision_score`.

| Approach | Precision | Recall | F1 | PR-AUC (mean) | PR-AUC (fold SD) | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| (a) Logistic regression, default | 0.563 | 0.077 | 0.134 | 0.291 | 0.029 | 0.790 |
| (b) Logistic regression, class weights | 0.157 | 0.695 | 0.256 | 0.286 | 0.029 | 0.788 |
| (c) Logistic regression + SMOTE | 0.158 | 0.690 | 0.257 | 0.283 | 0.030 | 0.786 |
| (d) Random forest, class weights | 0.249 | 0.419 | 0.312 | 0.258 | 0.035 | 0.775 |
| (e) XGBoost, scale_pos_weight | 0.170 | 0.644 | 0.269 | 0.268 | 0.031 | 0.780 |

**How oversampling stays inside the training folds.** Approach (c) uses `imblearn.pipeline.Pipeline` (scikit-learn's own `Pipeline` rejects a sampler step). The SMOTE step runs only during `fit`, so in each cross-validation round it adds synthetic cancellations to the training part of that fold only; the validation fold, and the test set, are never oversampled. The structure is:

```
return ImbPipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear=True)),
        ("smote", SMOTE(random_state=42)),
        ("model", LogisticRegression()),
    ])
```

**Choice (criterion: highest mean cross-validated PR-AUC):** (a) Logistic regression, default (0.291).
The runner-up is only 0.005 behind, which is less than one fold standard deviation (0.029), so this is a **near-tie**; the stated criterion still picks (a) Logistic regression, default.

## Decision tree: unlimited versus pruned

| Tree | Size | Train PR-AUC | Test PR-AUC | Train minus test |
| --- | --- | --- | --- | --- |
| Unlimited depth | depth 21, 748 leaves | 1.000 | 0.083 | 0.917 |
| Pruned {'max_depth': 4, 'min_samples_leaf': 50} | depth 4, 14 leaves | 0.203 | 0.207 | -0.004 |

The unlimited tree memorises the training orders (near-perfect training score) and falls back on the test set; pruning gives up training accuracy but shrinks the gap, which is the sign of a model that generalises. The pruning settings were chosen by cross-validated PR-AUC on the training set.

**Root Gini impurity by hand:** 1 - (p0^2 + p1^2) with p1 = 0.0654 gives **0.122292**, equal to the library's root impurity 0.122292 to within 1e-9 (asserted).

Rules of the pruned tree (depth at most 4):

```
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- class: 0
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.16
|   |   |   |--- distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.16
|   |   |   |--- hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- hour_cos >  -1.08
|   |   |   |   |--- class: 0
```

## Threshold tuning by business cost

Model: (a) Logistic regression, default. Out-of-fold probabilities came from `cross_val_predict` on the training set with the same stratified folds. Cost per 1,000 orders = (120 x false negatives + 15 x false positives) / number of orders x 1,000. Thresholds 0.05 to 0.95 in steps of 0.01 were swept; the threshold with the lowest out-of-fold cost is **0.13** (INR 5495 per 1,000 orders; INR 7312 at 0.5). It is saved in `models/cancel_threshold.json`.

Cost at selected thresholds on the training out-of-fold predictions:

| Threshold | INR per 1,000 orders |
| --- | --- |
| 0.05 | 6649 |
| 0.13 | 5495 |
| 0.15 | 5537 |
| 0.25 | 6254 |
| 0.35 | 6699 |
| 0.45 | 7213 |
| 0.55 | 7522 |
| 0.65 | 7741 |
| 0.75 | 7757 |
| 0.85 | 7839 |
| 0.95 | 7851 |

That **fixed** threshold, applied to the test set (the test set was not used to choose it):

| Threshold | Test cost (INR per 1,000 orders) | Recall | Precision | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.13 | 5349 | 0.516 | 0.248 | 1990 | 245 | 76 | 81 |
| 0.50 | 7249 | 0.089 | 0.538 | 2223 | 12 | 143 | 14 |

Moving from 0.5 to 0.13 lowers the test cost by INR 1900 per 1,000 orders. A missed cancellation costs eight times as much as an unnecessary call, so the cost-optimal threshold sits far below 0.5: it is cheaper to make more calls than to miss cancellations.

## Explanation with SHAP (XGBoost, TreeExplainer)

Values are on the log-odds scale. Global importance is the mean absolute SHAP value over the test set:

| Feature | Mean |SHAP| |
| --- | --- |
| distance_km | 0.476 |
| rider_load | 0.472 |
| order_value_inr | 0.435 |
| payment_mode_cod | 0.418 |
| promo_used | 0.235 |

Base value (average log-odds): 0.0845. For each order below, base value plus the sum of its SHAP values was asserted to equal the model's raw margin (`predict(X, output_margin=True)`) to within 1e-4.

**Highest predicted risk: order 107570** (probability 0.950, base + SHAP sum = 2.9526, raw margin = 2.9526)

Top three contributions: a trip of 10.7 km (+1.045); heavy rain weather (+0.730); COD payment (+0.507).

> Order 107570 has a predicted cancellation probability of 0.95, pushed up mainly by a trip of 10.7 km, heavy rain weather and COD payment; a confirmation call is worthwhile.

**Near the median: order 103568** (probability 0.288, base + SHAP sum = -0.9033, raw margin = -0.9033)

Top three contributions: COD payment (-0.400); a trip of 3.3 km (-0.390); no promo code (+0.156).

> Order 103568 has a predicted cancellation probability of 0.29, pushed up mainly by no promo code; held down by COD payment and a trip of 3.3 km; it is borderline, so call it if rider capacity allows.

**Lowest predicted risk: order 104266** (probability 0.017, base + SHAP sum = -4.0495, raw margin = -4.0495)

Top three contributions: a rider who already carries 0 order(s) (-1.106); a restaurant that typically needs 31 minutes to prepare (-0.827); a promo code was used (-0.670).

> Order 104266 has a predicted cancellation probability of 0.02, held down by a rider who already carries 0 order(s), a restaurant that typically needs 31 minutes to prepare and a promo code was used; no special action is needed.

## Saved artefacts

- `models/cancel_pipeline.joblib`: 0.004 MB (under 25 MB), SHA-256 `53c7475c951e12f2016e1d9b286ac7fe33b138012611bf336fc3f7e34c3e022a`. It is the chosen model ((a) Logistic regression, default) fitted on the whole training set, with `build_features` as its first step.
- `models/cancel_threshold.json`: the cost-optimal threshold 0.13.
- A model file is a pickle: never load one from an untrusted source.

