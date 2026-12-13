# Part C: customer intelligence, anomaly detection and recommendation

## 1. Choosing the number of segments

The four behavioural columns were standardised (zero mean, unit variance) and K-Means was run with 10 initialisations and seed 42 for K = 2 to 7. WCSS is the within-cluster sum of squares (`inertia_`). The Dunn index is computed from its definition: the smallest distance between two customers in different clusters divided by the largest distance between two customers in the same cluster.

| K | WCSS | Dunn index |
| --- | --- | --- |
| 2 | 3,587.0 | 0.1740 |
| 3 | 900.6 | 0.3342 |
| 4 | 811.8 | 0.0108 |
| 5 | 741.8 | 0.0138 |
| 6 | 702.1 | 0.0282 |
| 7 | 667.2 | 0.0282 |

**Elbow.** WCSS falls by 2,686 when K goes from 2 to 3, but then only by 89, 70, 40 and 35 for each further step, so the curve bends sharply at K = 3.
**Dunn index.** It peaks at K = 3 (0.334, about double K = 2's 0.174) and then collapses to about 0.01 for K = 4 and above: beyond three groups, the clusters start to touch, so the extra segments are not genuinely separate.
**Choice: K = 3.** Both columns point to the same answer: the elbow says that three groups capture almost all of the compactness gain, and the Dunn index says that three is where the groups are best separated.

## 2. Segment profiles (original, unscaled means)

| Segment | Customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | Recommended action |
| --- | --- | --- | --- | --- | --- | --- |
| Late-night big baskets | 338 | 5.08 | 647.27 | 0.150 | 0.402 | Run a late-night menu and free-delivery offer after 22:00 with premium restaurants, and keep riders available at night so these high-value orders are not delayed. |
| Occasional light users | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Send a win-back offer (a small first-order discount valid for 14 days) and recommend popular, fast-delivery restaurants to raise their order frequency. |
| Frequent deal hunters | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Move them from blanket promo codes to a loyalty tier (a free delivery after every fifth order) so that frequent ordering is rewarded without discounting every basket. |

### PCA on the four standardised features

| Component | Explained-variance ratio | Cumulative |
| --- | --- | --- |
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The ratios sum to 1.000000 (asserted equal to 1 within 1e-6). **3 components** are needed to keep 95 percent of the variance.

Cluster centroids in the two-dimensional PCA plane:

| Segment | PC1 | PC2 |
| --- | --- | --- |
| Late-night big baskets | +1.434 | +2.230 |
| Occasional light users | -1.511 | +0.040 |
| Frequent deal hunters | +1.270 | -1.270 |

**Limitation of PCA here.** PCA builds each component as a linear mix of all four features, so the components have no direct business meaning (PC1 is not 'spend' or 'frequency'), and with only four features two components still miss 6.1 percent of the variance. It also only captures straight-line structure, so any curved or non-linear separation between customer groups would be lost.

## 3. Anomaly detection against `anomaly_truth.csv`

Cleaned orders, training and test together (11,960 rows); missing values in the five numeric features were filled with the median. 120 of the 120 injected abnormal baskets are present (the truth set). The z-score uses the population standard deviation. IQR fences: -584 to 2,052 INR.

| Method | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| (a) z-score on order_value_inr (|z| > 3) | 120 | 120 | 1.000 | 1.000 | 1.000 |
| (b) IQR rule on order_value_inr | 156 | 120 | 0.769 | 1.000 | 0.870 |
| (c) Isolation forest (contamination 0.01) | 120 | 117 | 0.975 | 0.975 | 0.975 |

## 4. Sensitivity of the isolation forest and the deployment choice

| Contamination | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1.000 | 0.500 | 0.667 |
| 0.01 | 120 | 117 | 0.975 | 0.975 | 0.975 |
| 0.02 | 240 | 120 | 0.500 | 1.000 | 0.667 |

I would deploy the z-score rule on this data: it has the best F1 in my table (1.00, against 0.97 for the isolation forest at contamination 0.01 and 0.87 for the IQR rule, which also flags 36 legitimate large baskets). Z-scores fail when strong skew and many extreme values inflate the mean and standard deviation, pushing the 3-sigma cut-off up and masking extremes. Those conditions are partly present: skewness is 10.5, and the 120 extreme baskets raise the standard deviation to 2,721 INR (432 without them), lifting the cut-off to 9,183 INR. Here, though, every injected basket (at least 14,264 INR) is still far above it, so nothing is masked. The rule is fragile: monitor recall.

## 5. Item-based collaborative filtering

**Sparsity.** The rating matrix has 3,000 users and 80 restaurants, so 240,000 cells, of which 19,694 are filled: sparsity = 1 - 19,694/240,000 = **0.9179** (91.8 percent of cells are empty). A typical user has rated 6 restaurants and a typical restaurant has 246 ratings.

**Method.** 20 percent of the ratings (seed 42) were held out. On the 80 percent training ratings, each user's ratings were mean-centred by that user's training mean and the item-item cosine similarity was computed between the centred restaurant columns (unrated counts as 0). **Neighbour rule:** to predict user u's rating of restaurant i, take the restaurants u rated in training with positive similarity to i, keep the at most 10 with the highest similarity (ties: smaller restaurant_id), and predict u's mean plus the sum of (similarity x u's centred rating) divided by the sum of the absolute similarities. With no positive-similarity neighbour the prediction is u's mean; a user with no training rating gets the global training mean.

| Predictor | Test RMSE |
| --- | --- |
| (i) Global-mean predictor | 1.175 |
| (ii) Item-based predictor | 1.005 |

The item-based RMSE (1.005) is lower than the global-mean RMSE (1.175). Even at 92 percent sparsity each restaurant has about 246 ratings, so restaurant-to-restaurant similarities rest on many raters and can transfer a user's tastes to unseen restaurants; the global mean ignores both the user's own level and that signal. The sparsity still limits the method, because a user with few ratings has few neighbours and falls back to their own mean.

**Top-5 recommendations** (model refitted on all ratings; restaurants the user has already rated anywhere in `interactions.csv` are excluded; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):

**User 1** (7 ratings in the file)

| Rank | restaurant_id | Predicted rating |
| --- | --- | --- |
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

**User 2** (6 ratings in the file)

| Rank | restaurant_id | Predicted rating |
| --- | --- | --- |
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

**User 3** (3 ratings in the file)

| Rank | restaurant_id | Predicted rating |
| --- | --- | --- |
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

