# Part A: exploratory analysis (training set only)

## Skewness before and after a log transform

| column | skewness_before | skewness_after_log |
| --- | --- | --- |
| delivery_time_min | 0.717 | -0.089 |
| order_value_inr | 10.578 | 0.667 |

## Three features most correlated with delivery_time_min

Numeric columns of the merged training set; ids and the outcome columns
(cancelled, refund_issued) are excluded.

| feature | pearson_r |
| --- | --- |
| distance_km | 0.782 |
| prep_time_min | 0.370 |
| avg_prep_min | 0.331 |

## Data-quality table

Counts are on the raw file after removing the 400 exact duplicates (12,000 rows).

| dimension | defect_found | rows_affected | fixed_by |
| --- | --- | --- | --- |
| Accuracy | Impossible values: items = 0 and negative distance_km | 25 + 15 = 40 | Cleaning step 4 |
| Completeness | Empty cells in distance_km, prep_time_min, rider_load (left in place) | 1200 | Not removed; imputed after the split |
| Completeness | Text NA in weather (not recognised as missing) | 240 | Cleaning step 2 |
| Consistency | Day-first date strings mixed with year-first strings | 2400 | Cleaning step 3 |
| Consistency | City spelling and case (e.g. BENGALURU, Bangalore, padded spaces) | 1438 | Cleaning step 2 |
| Consistency | order_value_inr stored as text such as INR 1,240 | 1200 | Cleaning step 3 |
| Timeliness | Timestamps outside 2026-01-01 to 2026-04-30, or in the future | 0 | None needed |
