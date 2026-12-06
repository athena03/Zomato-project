# Part A: data audit

## Cleaning-step log

Split, outlier fences, medians and the weather mode are learned from the training set only.

| Step | Rows | Missing cells |
| --- | --- | --- |
| Raw file | 12,400 | 1,245 |
| Step 1: remove duplicates | 12,000 | 1,200 |
| Step 2: standardise strings | 12,000 | 1,440 |
| Step 3: correct types | 12,000 | 1,440 |
| Step 4: remove impossible values | 11,960 | 1,437 |
| Split: training set (80%) | 9,568 | 1,148 |
| Split: test set (20%) | 2,392 | 289 |
| Outlier flag: training set (124 rows flagged, kept) | 9,568 | 1,148 |
| Outlier flag: test set (30 rows flagged, kept) | 2,392 | 289 |
| Imputation: training set | 9,568 | 0 |
| Imputation: test set | 2,392 | 0 |
