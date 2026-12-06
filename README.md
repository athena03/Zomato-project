# Zomato Order Intelligence Platform

A food-delivery analytics project built on synthetic data. It cleans a deliberately messy order table, then (in later parts) predicts delivery time and order cancellation, segments customers, recommends restaurants, answers support questions and serves everything through an API.

**Status:** Part A (data foundation and statistical audit) is complete. Parts B to E are in progress.

## How to run

Run every command from the repository root, with Python 3.12 and the libraries in `requirements.txt` installed.

On Mac or Linux:

```
PYTHONPATH=. python scripts/<name>.py
```

On Windows PowerShell, set the path once per terminal and then run the script:

```
$env:PYTHONPATH = "."
python scripts/<name>.py
```

### Part A: reproduce in this order

| Order | Command | What it prints or writes |
| --- | --- | --- |
| 1 | `python data/generate_data.py` | Writes the eight data files. Prints: orders.csv 12,400 rows, 12,000 unique order_id, 400 duplicates; cancel rate 0.0653 |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | Runs the four cleaning steps and the assertions. Prints `Cleaned row count: 11960`. Writes `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, `data/test_imputed.csv` and `reports/partA_data_audit.md` |
| 3 | `PYTHONPATH=. python scripts/partA_analysis.py` | Merges the imputed training set with restaurants and customers, builds the group tables and checks them with NumPy. Prints `NumPy results agree with pandas (tolerance 1e-6).` Writes `reports/partA_analysis.md` |
| 4 | `PYTHONPATH=. python scripts/partA_eda.py` | Skewness, top correlations and the data-quality table. Writes `reports/partA_eda.md` |
| 5 | `PYTHONPATH=. python scripts/partA_hypothesis.py` | Four hypothesis tests and a confidence interval. Writes `reports/partA_hypothesis_tests.md` |

## Part A results in brief

- Raw orders: 12,400 rows. After the four cleaning steps: 11,960 rows (400 duplicates and 40 impossible rows removed).
- Split: 9,568 training and 2,392 test orders (80/20, seed 42, stratified on `cancelled`). Outlier fences, medians and the weather mode are learned from the training set only.
- Delivery time is clearly longer in rain than in clear weather; the five cities do not differ; cancellation depends on payment mode.

## Data dictionary

| **File** | **Columns and meaning** |
| --- | --- |
| orders.csv (raw, deliberately dirty) | order_id identifier; customer_id joins to customers.csv; restaurant_id joins to restaurants.csv; order_ts order time, stored as text in **two formats** (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM); city with inconsistent case, stray spaces and the spelling "Bangalore"; items number of items; order_value_inr basket value in Indian Rupees, some rows stored as text such as INR 1,240; distance_km restaurant-to-customer distance; prep_time_min kitchen preparation time; rider_load orders already assigned to the rider; weather (clear, rain, heavy_rain, or the text NA); payment_mode; promo_used (0/1); delivery_time_min **target of Part B, Stage 1 (ETA)**; cancelled (0/1) **target of Part B, Stage 2 (cancellation risk)**; refund_issued (0/1) recorded after the order outcome. |
| restaurants.csv | restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3). |
| customers.csv | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden behavioural segments; used in Part C). |
| interactions.csv | user_id, restaurant_id, rating (1 to 5). A separate rating panel: user_id is **not** the customer_id of customers.csv. |
| tickets.csv | ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account). |
| help_center.json, golden_set.json | 18 policy documents (doc_id, text) and 16 questions with the expected_doc_id that answers each. |
| anomaly_truth.csv | order_id of the 120 orders into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected. Used only to score anomaly detectors in Part C. |

### Files written by Part A

| File | Meaning |
| --- | --- |
| data/train.csv, data/test.csv | Cleaned 80/20 split with the `is_value_outlier` flag; missing values are kept. |
| data/train_imputed.csv, data/test_imputed.csv | The same split with missing values filled using training-set medians and the training-set mode of weather. |

## Repository layout

```
data/        generator, raw and generated files, Part A split files
src/         cleaning.py (and other importable modules in later parts)
scripts/     one runnable script per part
reports/     one report per part
```

More folders (`experiments/`, `models/`, `prompts/`, `app/`, `guardrails/`, `mlops/`, `tests/`, `docs/`) are added as the later parts are completed.
