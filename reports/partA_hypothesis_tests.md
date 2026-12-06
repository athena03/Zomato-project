# Part A: hypothesis tests (imputed training set, significance level 0.05)

## Test 1: delivery time, clear weather vs rain

- Normality (Shapiro-Wilk, random sample of 500 per group, seed 42): clear W=0.9658, p=2.17e-09; rain W=0.9823, p=9.23e-06
- Choice of test: At least one Shapiro-Wilk p-value is below 0.05, so the samples are not normal; the Mann-Whitney U test does not assume normality.
- Test used on the full clear (n=6759) and rain (n=2053) groups: Mann-Whitney U test
- H0: the typical delivery time is the same in clear weather and in rain.
- H1: the typical delivery time differs between clear weather and rain.
- Test statistic: 5216525.00
- p-value: 3.27e-65
- Significance level: 0.05
- Decision: Reject H0. Rain changes delivery times: the difference is far too large to be chance, so the delivery-time estimate should account for weather.
- Type I error for this test: concluding that rain changes delivery time when it really does not (a false alarm, which could lead the business to add a weather buffer it does not need).
- Type II error for this test: concluding that rain makes no difference when it really does (a missed effect, which could leave customers with delivery estimates that are too optimistic in the rain).

## Test 2: delivery time across the five cities

- Test used: Kruskal-Wallis test (chosen because the normality check in test 1 argues against ANOVA)
- H0: delivery time is the same in all five cities.
- H1: at least one city has a different delivery time.
- Test statistic: 2.994
- p-value: 0.559
- Significance level: 0.05
- Decision: Do not reject H0. The cities do not differ in delivery time, so one delivery-time model for all cities is reasonable and city-specific targets are not justified by delivery time alone.

## Test 3: payment mode and cancellation (chi-square test of independence)

- H0: payment mode and cancellation are independent.
- H1: payment mode and cancellation are associated.
- Test statistic: chi-square = 182.22 with 3 degrees of freedom
- p-value: 2.92e-39
- Significance level: 0.05
- Decision: Reject H0. Cancellation rates differ by payment mode, so payment mode is worth including when predicting cancellations.
- Caution: a significant association does not prove that payment mode causes cancellation; other factors (for example order value, area or customer type) may drive both the payment choice and the cancellation.

Observed frequencies:

| payment_mode | cancelled = 0 | cancelled = 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | cancelled = 0 | cancelled = 1 |
| --- | --- | --- |
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

## Test 4: 95 percent confidence interval for mean delivery_time_min

- n = 9568, mean = 53.92, s = 14.56
- 95% CI = mean ± 1.96 × s / √n = [53.62, 54.21] minutes
- Interpretation: if we repeated the sampling many times and built an interval each time, about 95 percent of those intervals would contain the true mean delivery time; it does not mean there is a 95 percent chance that this one interval contains it.
