import os
import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
train = pd.read_csv("data/train_imputed.csv")    # imputed TRAINING set only
d = train["delivery_time_min"]
report = ["# Part A: hypothesis tests (imputed training set, significance level 0.05)", ""]


def pfmt(p):
    return f"{p:.3g}"


# ---- Test 1: clear vs rain ----
clear = train.loc[train["weather"] == "clear", "delivery_time_min"]
rain = train.loc[train["weather"] == "rain", "delivery_time_min"]
sample_clear = clear.sample(500, random_state=42)
sample_rain = rain.sample(500, random_state=42)
sw_clear = stats.shapiro(sample_clear)
sw_rain = stats.shapiro(sample_rain)
both_normal = sw_clear.pvalue > ALPHA and sw_rain.pvalue > ALPHA

if both_normal:
    name1 = "independent two-sample t-test (Welch)"
    res1 = stats.ttest_ind(clear, rain, equal_var=False)
    why1 = "Both samples look normal, so a t-test is appropriate."
else:
    name1 = "Mann-Whitney U test"
    res1 = stats.mannwhitneyu(clear, rain)
    why1 = ("At least one Shapiro-Wilk p-value is below 0.05, so the samples are not normal; "
            "the Mann-Whitney U test does not assume normality.")
reject1 = res1.pvalue < ALPHA
report += [
    "## Test 1: delivery time, clear weather vs rain",
    "",
    f"- Normality (Shapiro-Wilk, random sample of 500 per group, seed 42): "
    f"clear W={sw_clear.statistic:.4f}, p={pfmt(sw_clear.pvalue)}; "
    f"rain W={sw_rain.statistic:.4f}, p={pfmt(sw_rain.pvalue)}",
    f"- Choice of test: {why1}",
    f"- Test used on the full clear (n={len(clear)}) and rain (n={len(rain)}) groups: {name1}",
    "- H0: the typical delivery time is the same in clear weather and in rain.",
    "- H1: the typical delivery time differs between clear weather and rain.",
    f"- Test statistic: {res1.statistic:.2f}",
    f"- p-value: {pfmt(res1.pvalue)}",
    f"- Significance level: {ALPHA}",
    f"- Decision: {'Reject H0. Rain changes delivery times: the difference is far too large to be chance, so the delivery-time estimate should account for weather.' if reject1 else 'Do not reject H0. There is no evidence that rain changes delivery times.'}",
    "- Type I error for this test: concluding that rain changes delivery time when it really does not "
    "(a false alarm, which could lead the business to add a weather buffer it does not need).",
    "- Type II error for this test: concluding that rain makes no difference when it really does "
    "(a missed effect, which could leave customers with delivery estimates that are too optimistic in the rain).",
    "",
]

# ---- Test 2: five cities ----
city_groups = [g["delivery_time_min"].to_numpy() for _, g in train.groupby("city")]
if both_normal:
    name2, res2 = "one-way ANOVA", stats.f_oneway(*city_groups)
else:
    name2, res2 = "Kruskal-Wallis test", stats.kruskal(*city_groups)
reject2 = res2.pvalue < ALPHA
report += [
    "## Test 2: delivery time across the five cities",
    "",
    f"- Test used: {name2} (chosen because the normality check in test 1 "
    f"{'supports' if both_normal else 'argues against'} ANOVA)",
    "- H0: delivery time is the same in all five cities.",
    "- H1: at least one city has a different delivery time.",
    f"- Test statistic: {res2.statistic:.3f}",
    f"- p-value: {pfmt(res2.pvalue)}",
    f"- Significance level: {ALPHA}",
    f"- Decision: {'Reject H0. At least one city is slower or faster than the others, so city-level planning is justified.' if reject2 else 'Do not reject H0. The cities do not differ in delivery time, so one delivery-time model for all cities is reasonable and city-specific targets are not justified by delivery time alone.'}",
    "",
]

# ---- Test 3: payment_mode vs cancelled ----
observed = pd.crosstab(train["payment_mode"], train["cancelled"])
chi2, p3, dof, expected = stats.chi2_contingency(observed)
expected = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
reject3 = p3 < ALPHA


def table(df, fmt):
    rows = ["| payment_mode | cancelled = 0 | cancelled = 1 |", "| --- | --- | --- |"]
    for idx, r in df.iterrows():
        rows.append(f"| {idx} | {fmt.format(r[0])} | {fmt.format(r[1])} |")
    return rows


report += [
    "## Test 3: payment mode and cancellation (chi-square test of independence)",
    "",
    "- H0: payment mode and cancellation are independent.",
    "- H1: payment mode and cancellation are associated.",
    f"- Test statistic: chi-square = {chi2:.2f} with {dof} degrees of freedom",
    f"- p-value: {pfmt(p3)}",
    f"- Significance level: {ALPHA}",
    f"- Decision: {'Reject H0. Cancellation rates differ by payment mode, so payment mode is worth including when predicting cancellations.' if reject3 else 'Do not reject H0. There is no evidence that cancellation depends on payment mode.'}",
    "- Caution: a significant association does not prove that payment mode causes cancellation; "
    "other factors (for example order value, area or customer type) may drive both the payment choice and the cancellation.",
    "",
    "Observed frequencies:", ""] + table(observed, "{:d}") + [
    "", "Expected frequencies under independence:", ""] + table(expected, "{:.1f}") + [""]

# ---- Test 4: 95% confidence interval ----
n, mean, s = len(d), d.mean(), d.std(ddof=1)
half = 1.96 * s / np.sqrt(n)
report += [
    "## Test 4: 95 percent confidence interval for mean delivery_time_min",
    "",
    f"- n = {n}, mean = {mean:.2f}, s = {s:.2f}",
    f"- 95% CI = mean ± 1.96 × s / √n = [{mean - half:.2f}, {mean + half:.2f}] minutes",
    "- Interpretation: if we repeated the sampling many times and built an interval each time, "
    "about 95 percent of those intervals would contain the true mean delivery time; "
    "it does not mean there is a 95 percent chance that this one interval contains it.",
]

os.makedirs("reports", exist_ok=True)
with open("reports/partA_hypothesis_tests.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report) + "\n")
print("\n".join(report))
