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

