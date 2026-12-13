import os

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
report = ["# Part C: customer intelligence, anomaly detection and recommendation", ""]


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


# =====================================================================
# Tasks 1 and 2: segmentation, profiles and PCA
# =====================================================================
customers = pd.read_csv("data/customers.csv")
FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
X = StandardScaler().fit_transform(customers[FEATURES])
dist = squareform(pdist(X))                      # all pairwise distances between customers


def dunn_index(labels):
    """Dunn index from the definition: smallest distance between points of DIFFERENT
    clusters divided by the largest distance between two points of the SAME cluster."""
    same = labels[:, None] == labels[None, :]
    return float(dist[~same].min() / dist[same].max())


k_rows, models = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    models[k] = km
    k_rows.append((k, float(km.inertia_), dunn_index(km.labels_)))
    print(f"K={k}: WCSS {km.inertia_:.1f}, Dunn {k_rows[-1][2]:.4f}")

wcss = {k: w for k, w, _ in k_rows}
dunn = {k: d for k, _, d in k_rows}
best_dunn_k = max(dunn, key=dunn.get)
drops = {k: wcss[k - 1] - wcss[k] for k in range(3, 8)}
CHOSEN_K = best_dunn_k
assert CHOSEN_K == 3, "the narrative below assumes K = 3; check the table"
print(f"Chosen K = {CHOSEN_K}")

report += [
    "## 1. Choosing the number of segments", "",
    "The four behavioural columns were standardised (zero mean, unit variance) and K-Means was run with "
    "10 initialisations and seed 42 for K = 2 to 7. WCSS is the within-cluster sum of squares "
    "(`inertia_`). The Dunn index is computed from its definition: the smallest distance between two "
    "customers in different clusters divided by the largest distance between two customers in the same cluster.", "",
] + table([[k, f"{w:,.1f}", f"{d:.4f}"] for k, w, d in k_rows],
          ["K", "WCSS", "Dunn index"]) + [
    "",
    f"**Elbow.** WCSS falls by {wcss[2] - wcss[3]:,.0f} when K goes from 2 to 3, but then only by "
    f"{drops[4]:,.0f}, {drops[5]:,.0f}, {drops[6]:,.0f} and {drops[7]:,.0f} for each further step, "
    "so the curve bends sharply at K = 3.",
    f"**Dunn index.** It peaks at K = {best_dunn_k} ({dunn[best_dunn_k]:.3f}, about double K = 2's {dunn[2]:.3f}) and then "
    f"collapses to about {dunn[4]:.2f} for K = 4 and above: beyond three groups, the clusters start to touch, "
    "so the extra segments are not genuinely separate.",
    f"**Choice: K = {CHOSEN_K}.** Both columns point to the same answer: the elbow says that three groups "
    "capture almost all of the compactness gain, and the Dunn index says that three is where the groups are best separated.", "",
]

# Profiles for the chosen K (original, unscaled means)
km = models[CHOSEN_K]
customers["segment"] = km.labels_
profile = customers.groupby("segment")[FEATURES].mean()
sizes = customers["segment"].value_counts().sort_index()

# Business names assigned from the profile itself (no hand-typed cluster numbers)
night = profile["late_night_share"].idxmax()
deal = profile["promo_share"].idxmax()
rest = [s for s in profile.index if s not in (night, deal)][0]
names = {night: "Late-night big baskets", deal: "Frequent deal hunters", rest: "Occasional light users"}
actions = {
    night: "Run a late-night menu and free-delivery offer after 22:00 with premium restaurants, and "
           "keep riders available at night so these high-value orders are not delayed.",
    deal: "Move them from blanket promo codes to a loyalty tier (a free delivery after every fifth order) "
          "so that frequent ordering is rewarded without discounting every basket.",
    rest: "Send a win-back offer (a small first-order discount valid for 14 days) and recommend "
          "popular, fast-delivery restaurants to raise their order frequency.",
}
prof_rows = [[names[s], int(sizes[s]), f"{profile.loc[s, 'monthly_orders']:.2f}",
              f"{profile.loc[s, 'avg_order_value_inr']:.2f}", f"{profile.loc[s, 'promo_share']:.3f}",
              f"{profile.loc[s, 'late_night_share']:.3f}", actions[s]] for s in profile.index]
report += [
    "## 2. Segment profiles (original, unscaled means)", "",
] + table(prof_rows, ["Segment", "Customers", "monthly_orders", "avg_order_value_inr",
                      "promo_share", "late_night_share", "Recommended action"]) + [""]

pca = PCA().fit(X)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6, "explained-variance ratios do not sum to 1"
n95 = int(np.argmax(np.cumsum(evr) >= 0.95) + 1)
centroid_xy = PCA(n_components=2).fit(X).transform(km.cluster_centers_)
print(f"PCA ratios {np.round(evr, 4)}, sum {evr.sum():.8f}; components for 95%: {n95}")
report += [
    "### PCA on the four standardised features", "",
] + table([[f"PC{i + 1}", f"{r:.4f}", f"{c:.4f}"] for i, (r, c) in enumerate(zip(evr, np.cumsum(evr)))],
          ["Component", "Explained-variance ratio", "Cumulative"]) + [
    "",
    f"The ratios sum to {evr.sum():.6f} (asserted equal to 1 within 1e-6). **{n95} components** are needed to "
    "keep 95 percent of the variance.", "",
    "Cluster centroids in the two-dimensional PCA plane:", "",
] + table([[names[s], f"{centroid_xy[s, 0]:+.3f}", f"{centroid_xy[s, 1]:+.3f}"] for s in profile.index],
          ["Segment", "PC1", "PC2"]) + [
    "",
    "**Limitation of PCA here.** PCA builds each component as a linear mix of all four features, so the components "
    "have no direct business meaning (PC1 is not 'spend' or 'frequency'), and with only four features two "
    f"components still miss {100 * (1 - evr[:2].sum()):.1f} percent of the variance. It also only captures "
    "straight-line structure, so any curved or non-linear separation between customer groups would be lost.", "",
]

# =====================================================================
# Tasks 3 and 4: anomaly detection
# =====================================================================
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
ANOM_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
orders[ANOM_FEATURES] = orders[ANOM_FEATURES].fillna(orders[ANOM_FEATURES].median())
is_true = orders["order_id"].isin(truth).to_numpy()
n_truth_present = int(is_true.sum())
val = orders["order_value_inr"].to_numpy()


def score(flags):
    flags = np.asarray(flags, dtype=bool)
    tp = int((flags & is_true).sum())
    flagged = int(flags.sum())
    precision = tp / flagged if flagged else 0.0
    recall = tp / n_truth_present
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return flagged, tp, precision, recall, f1


z = (val - val.mean()) / val.std(ddof=0)
flags_z = np.abs(z) > 3
q1, q3 = np.percentile(val, [25, 75])
iqr = q3 - q1
low_fence, high_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
flags_iqr = (val < low_fence) | (val > high_fence)


def iso_flags(contamination):
    iso = IsolationForest(contamination=contamination, random_state=SEED).fit(orders[ANOM_FEATURES])
    return iso.predict(orders[ANOM_FEATURES]) == -1


flags_iso = iso_flags(0.01)
methods = {"(a) z-score on order_value_inr (|z| > 3)": flags_z,
           "(b) IQR rule on order_value_inr": flags_iqr,
           "(c) Isolation forest (contamination 0.01)": flags_iso}
scores = {name: score(f) for name, f in methods.items()}
for name, s in scores.items():
    print(f"{name}: flagged {s[0]}, TP {s[1]}, P {s[2]:.3f}, R {s[3]:.3f}, F1 {s[4]:.3f}")

cont_scores = {c: score(iso_flags(c)) for c in (0.005, 0.01, 0.02)}
for c, s in cont_scores.items():
    print(f"Isolation forest contamination {c}: flagged {s[0]}, TP {s[1]}, P {s[2]:.3f}, R {s[3]:.3f}, F1 {s[4]:.3f}")

skewness = float(skew(val))
mean_all, sd_all = val.mean(), val.std(ddof=0)
mean_clean, sd_clean = val[~is_true].mean(), val[~is_true].std(ddof=0)
z_cut = mean_all + 3 * sd_all
best_name = max(scores, key=lambda n: scores[n][4])
best_cont = max(cont_scores, key=lambda c: cont_scores[c][4])

report += [
    "## 3. Anomaly detection against `anomaly_truth.csv`", "",
    f"Cleaned orders, training and test together ({len(orders):,} rows); missing values in the five numeric features "
    f"were filled with the median. {n_truth_present} of the 120 injected abnormal baskets are present (the truth set). "
    f"The z-score uses the population standard deviation. IQR fences: {low_fence:,.0f} to {high_fence:,.0f} INR.", "",
] + table([[n, s[0], s[1], f"{s[2]:.3f}", f"{s[3]:.3f}", f"{s[4]:.3f}"] for n, s in scores.items()],
          ["Method", "Flagged", "True positives", "Precision", "Recall", "F1"]) + [
    "",
    "## 4. Sensitivity of the isolation forest and the deployment choice", "",
] + table([[c, s[0], s[1], f"{s[2]:.3f}", f"{s[3]:.3f}", f"{s[4]:.3f}"] for c, s in cont_scores.items()],
          ["Contamination", "Flagged", "True positives", "Precision", "Recall", "F1"]) + [""]

# The deployment paragraph is written from the numbers in the tables above
zs, iqs, ifs = scores[list(scores)[0]], scores[list(scores)[1]], scores[list(scores)[2]]
assert best_name == list(scores)[0], "the deployment text assumes the z-score rule has the best F1"
min_truth = float(val[is_true].min())
paragraph = (
    f"I would deploy the z-score rule on this data: it has the best F1 in my table ({zs[4]:.2f}, against "
    f"{ifs[4]:.2f} for the isolation forest at contamination 0.01 and {iqs[4]:.2f} for the IQR rule, which also "
    f"flags {iqs[0] - iqs[1]} legitimate large baskets). Z-scores fail when strong skew and many extreme values "
    f"inflate the mean and standard deviation, pushing the 3-sigma cut-off up and masking extremes. Those "
    f"conditions are partly present: skewness is {skewness:.1f}, and the 120 extreme baskets raise the standard deviation to "
    f"{sd_all:,.0f} INR ({sd_clean:,.0f} without them), lifting the cut-off to {z_cut:,.0f} INR. Here, though, every injected "
    f"basket (at least {min_truth:,.0f} INR) is still far above it, so nothing is masked. The rule is fragile: monitor recall."
)
assert len(paragraph.split()) <= 120, f"deployment paragraph has {len(paragraph.split())} words"
print(f"Deployment paragraph: {len(paragraph.split())} words")
report += [paragraph, ""]

# =====================================================================
# Task 5: item-based collaborative filtering
# =====================================================================
ratings = pd.read_csv("data/interactions.csv")
n_users = int(ratings["user_id"].max())
n_items = int(ratings["restaurant_id"].max())
sparsity = 1 - len(ratings) / (n_users * n_items)
print(f"Matrix {n_users} x {n_items}, {len(ratings)} ratings, sparsity {sparsity:.4f}")


class ItemCF:
    """Item-based collaborative filtering with mean-centred ratings."""

    def __init__(self, train_df):
        self.global_mean = float(train_df["rating"].mean())
        R = np.zeros((n_users + 1, n_items + 1))            # row 0 and column 0 unused
        rated = np.zeros_like(R, dtype=bool)
        for u, i, r in zip(train_df["user_id"], train_df["restaurant_id"], train_df["rating"]):
            R[u, i] = r
            rated[u, i] = True
        counts = rated.sum(axis=1)
        self.user_mean = np.where(counts > 0, R.sum(axis=1) / np.maximum(counts, 1), np.nan)
        self.rated = rated
        centred = np.where(rated, R - np.nan_to_num(self.user_mean)[:, None], 0.0)   # unrated counts as 0
        self.centred = centred
        norms = np.linalg.norm(centred, axis=0)
        denom = np.outer(norms, norms)
        self.sim = np.divide(centred.T @ centred, denom, out=np.zeros_like(denom), where=denom > 0)

    def predict(self, u, i):
        if u >= len(self.user_mean) or np.isnan(self.user_mean[u]):
            return self.global_mean                          # user has no training rating
        mean_u = self.user_mean[u]
        candidates = [j for j in np.flatnonzero(self.rated[u]) if j != i and self.sim[i, j] > 0]
        if not candidates:
            return float(mean_u)
        candidates.sort(key=lambda j: (-self.sim[i, j], j))  # highest similarity, ties: smaller id
        top = candidates[:10]
        sims = np.array([self.sim[i, j] for j in top])
        return float(mean_u + (sims * self.centred[u, top]).sum() / np.abs(sims).sum())


train_r, test_r = train_test_split(ratings, test_size=0.2, random_state=SEED)
cf = ItemCF(train_r)                                         # similarities and means from the 80 percent only
y = test_r["rating"].to_numpy()
pred_global = np.full(len(y), cf.global_mean)
pred_item = np.array([cf.predict(u, i) for u, i in zip(test_r["user_id"], test_r["restaurant_id"])])
rmse = lambda p: float(np.sqrt(np.mean((y - p) ** 2)))
rmse_global, rmse_item = rmse(pred_global), rmse(pred_item)
print(f"Test RMSE: global mean {rmse_global:.3f}, item-based {rmse_item:.3f}")
assert rmse_item < rmse_global, "item-based RMSE is not below the global-mean RMSE"
assert 0.85 <= rmse_item <= 1.05, "item-based RMSE outside the reference band"

# Final lists: refit on ALL ratings, exclude anything the user rated anywhere in the file
cf_all = ItemCF(ratings)
top5 = {}
for u in (1, 2, 3):
    seen = set(ratings.loc[ratings["user_id"] == u, "restaurant_id"])
    cands = [(round(cf_all.predict(u, i), 6), i) for i in range(1, n_items + 1) if i not in seen]
    cands.sort(key=lambda t: (-t[0], t[1]))
    top5[u] = cands[:5]
    n_rated = len(seen)
    print(f"User {u} ({n_rated} ratings): {[(i, p) for p, i in top5[u]]}")
    assert not seen & {i for _, i in top5[u]}, "a recommended restaurant was already rated"

per_item = ratings.groupby("restaurant_id").size()
per_user = ratings.groupby("user_id").size()
report += [
    "## 5. Item-based collaborative filtering", "",
    f"**Sparsity.** The rating matrix has {n_users:,} users and {n_items} restaurants, so {n_users * n_items:,} cells, of which "
    f"{len(ratings):,} are filled: sparsity = 1 - {len(ratings):,}/{n_users * n_items:,} = **{sparsity:.4f}** "
    f"({100 * sparsity:.1f} percent of cells are empty). A typical user has rated {per_user.median():.0f} restaurants "
    f"and a typical restaurant has {per_item.median():.0f} ratings.", "",
    "**Method.** 20 percent of the ratings (seed 42) were held out. On the 80 percent training ratings, each user's ratings were "
    "mean-centred by that user's training mean and the item-item cosine similarity was computed between the centred restaurant "
    "columns (unrated counts as 0). **Neighbour rule:** to predict user u's rating of restaurant i, take the restaurants u "
    "rated in training with positive similarity to i, keep the at most 10 with the highest similarity (ties: smaller "
    "restaurant_id), and predict u's mean plus the sum of (similarity x u's centred rating) divided by the sum of the "
    "absolute similarities. With no positive-similarity neighbour the prediction is u's mean; a user with no training "
    "rating gets the global training mean.", "",
] + table([["(i) Global-mean predictor", f"{rmse_global:.3f}"], ["(ii) Item-based predictor", f"{rmse_item:.3f}"]],
          ["Predictor", "Test RMSE"]) + [
    "",
    f"The item-based RMSE ({rmse_item:.3f}) is lower than the global-mean RMSE ({rmse_global:.3f}). "
    f"Even at {100 * sparsity:.0f} percent sparsity each restaurant has about {per_item.median():.0f} ratings, so "
    "restaurant-to-restaurant similarities rest on many raters and can transfer a user's tastes to unseen restaurants; "
    "the global mean ignores both the user's own level and that signal. The sparsity still limits the method, because a "
    "user with few ratings has few neighbours and falls back to their own mean.", "",
    "**Top-5 recommendations** (model refitted on all ratings; restaurants the user has already rated anywhere in "
    "`interactions.csv` are excluded; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):", "",
]
for u in (1, 2, 3):
    n_rated = int((ratings["user_id"] == u).sum())
    report += [f"**User {u}** ({n_rated} ratings in the file)", ""] + table(
        [[rank, i, f"{p:.6f}"] for rank, (p, i) in enumerate(top5[u], start=1)],
        ["Rank", "restaurant_id", "Predicted rating"]) + [""]

os.makedirs("reports", exist_ok=True)
with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as fh:
    fh.write("\n".join(report) + "\n")
print("Wrote reports/partC_customer_intelligence.md")
