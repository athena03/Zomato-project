# Zomato Order Intelligence Platform

A food-delivery analytics project built on **synthetic** data. It cleans a deliberately messy order table (Part A), predicts delivery time and order cancellation (Part B), segments customers, detects anomalies and recommends restaurants (Part C), answers customer-support questions with a guarded retrieval assistant and routes tickets (Part D), and serves the models behind a FastAPI service with release gates, monitoring, drift checks and responsible-AI documentation (Part E).

Graded from the `main` branch of this repository. Python 3.12; every dependency is free and runs on a CPU (the project was developed on an 8 GB Windows laptop with no GPU).

## Layout

```
app/          FastAPI service (main.py, schemas.py) and the support assistant (retrieval.py, assistant.py, llm.py, triage.py, judge.py)
guardrails/   input_guard.py (prompt injection, harmful content) and output_guard.py (masking, link removal)
src/          cleaning.py and features.py (build_features and the preprocessing used in training AND serving)
mlops/        pipeline_gates.py (release gates), monitoring.py (counter, gauge, latency), drift.py (KS and PSI)
scripts/      one script per task; each prints a result and writes a report
tests/        api_checks.py (plain Python with assert)
data/         generate_data.py and the generated files, including the cleaned train.csv and test.csv
models/       saved pipelines (eta_pipeline.joblib, cancel_pipeline.joblib), the cancel threshold and the Part D settings
prompts/      prompt templates (RAG answer, triage zero-shot and few-shot, judge rubric)
reports/      one report per part
docs/         model cards, decision records and the verification log
experiments/  the experiment log of the ETA model
Dockerfile  .dockerignore  .gitignore  requirements.txt  README.md
```

## Reproduce everything (run from the repository root)

Create the environment once, then install the pinned libraries:

```
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Set the import path once per terminal (Windows PowerShell: `$env:PYTHONPATH = "."`; Mac/Linux: `export PYTHONPATH=.`), then run in this order:

| # | Command | One-line result it prints |
| --- | --- | --- |
| 1 | `python data/generate_data.py` | Writes the eight data files; 12,400 order rows, 400 duplicates, cancel rate 0.0653 |
| 2 | `python scripts/partA_clean_and_audit.py` | `Cleaned row count: 11960`; writes train.csv (9,568) and test.csv (2,392) |
| 3 | `python scripts/partA_analysis.py` | `NumPy results agree with pandas (tolerance 1e-6).` |
| 4 | `python scripts/partA_eda.py` | Skewness, top correlations and the data-quality table |
| 5 | `python scripts/partA_hypothesis.py` | Four hypothesis tests and a confidence interval |
| 6 | `python scripts/partB_eta.py` | Final ETA model Lasso (alpha 0.01), test RMSE 5.58 min, 62% below the 14.75 min baseline; saves `models/eta_pipeline.joblib` |
| 7 | `python scripts/partB_cancel.py` | Cost-optimal threshold 0.13; INR 5,349 per 1,000 orders on the test set (INR 7,249 at 0.5); saves the pipeline and threshold |
| 8 | `python scripts/partB_neural.py` | The neural network does not beat the logistic regression (needs step 7 first) |
| 9 | `python scripts/partC_customer_intelligence.py` | K = 3 segments; z-score anomaly F1 1.000; item-based RMSE 1.005 vs 1.175 for the global mean |
| 10 | `python scripts/partD_build_index.py` | Builds the cosine Chroma collection `help_center` and prints the index assertions |
| 11 | `python scripts/partD_retrieval.py` | Hit Rate at 3 and MRR for dense, BM25, hybrid and re-ranked retrieval; saves the best |
| 12 | `python scripts/partD_rag.py` | Threshold sweep; saves the chosen similarity threshold |
| 13 | `python scripts/partD_guards.py` | Input-guard, harmful-content and output-guard tables |
| 14 | `python scripts/partD_triage.py` | Zero-shot and few-shot ticket triage on 100 tickets with confusion matrices |
| 15 | `python scripts/partD_evaluate.py` | Judge scores, component-wise failure table; fill `data/human_grades.json` and run it again for the human comparison |
| 16 | `python scripts/partE_drift.py` | KS and PSI tables; shifted copy shows significant drift in distance_km (PSI above 0.2), the unshifted test set none |
| 17 | `python scripts/partE_responsible_ai.py` | Fairness by city, privacy table and the human-oversight bands |
| 18 | `python scripts/partE_docs.py` | Writes the two model cards and `docs/decisions.md` |
| 19 | `python scripts/make_requirements.py` | Pins the installed versions in `requirements.txt` |
| 20 | `python scripts/partE_verify.py` | Runs `tests/api_checks.py`, the passing and failing gate runs and 200 timed requests; writes `docs/verification_log.md` |
| 21 | `python scripts/partE_docker_log.py` | Builds and runs the Docker image if Docker works and records `/health`; otherwise records the local run |

Reports are written to `reports/`; `reports/partD_support_assistant.md` and `reports/partE_serving_and_responsible_ai.md` are assembled from several scripts, each owning its own section.

## Run the API (for a new engineer)

```
python scripts/partB_eta.py        # once, if models/ is empty
python scripts/partB_cancel.py
uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000/docs for the interactive documentation. Endpoints: `GET /`, `GET /health`, `GET /info`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`. Example:

```
curl -X POST http://127.0.0.1:8000/predict/eta -H "Content-Type: application/json" -d "{\"restaurant_id\": 61, \"order_ts\": \"2026-01-22 18:56:00\", \"city\": \"Hyderabad\", \"items\": 3, \"order_value_inr\": 566, \"distance_km\": 3.63, \"rider_load\": 1, \"weather\": \"rain\", \"payment_mode\": \"card\", \"promo_used\": 0}"
```

Run the checks with `python tests/api_checks.py` (exit status 0 means every assertion passed) and the release gates with `python mlops/pipeline_gates.py` (exit status 1 blocks a release). Prediction logs are written to `logs/predictions.jsonl` (gitignored).
`/support/ask` needs the Chroma store from step 10; without it the endpoint refuses every question, which is by design.

Docker (optional): `docker build -t zomato-api .` then `docker run -p 8000:8000 zomato-api`.

## Free-path choices

- **Language model:** Qwen/Qwen2.5-0.5B-Instruct, run locally on the CPU with `transformers`, no account or API key. If it cannot be loaded, a deterministic stub (returns the top retrieved policy text; keyword rules for triage; word-overlap scores for the judge) takes over, and the reports say which one produced their numbers.
- **Embeddings and re-ranking:** `sentence-transformers/all-MiniLM-L6-v2` for dense retrieval and `cross-encoder/ms-marco-MiniLM-L-6-v2` for re-ranking, with TF-IDF as the fall-back; BM25 is `rank-bm25`.
- **Vector store:** a local, persistent Chroma collection (cosine distance) in `chroma_store/`, rebuilt by step 10.
- **Docker:** see `docs/verification_log.md`, section 4, for what was run on this machine.
- **Software stack:** exact versions are pinned in `requirements.txt`; torch is the CPU build.

## Data dictionary

| **File** | **Columns and meaning** |
| --- | --- |
| orders.csv (raw, deliberately dirty) | order_id; customer_id (joins customers.csv); restaurant_id (joins restaurants.csv); order_ts (text in two formats); city (inconsistent case, "Bangalore"); items; order_value_inr (some rows text such as INR 1,240); distance_km; prep_time_min; rider_load; weather (clear, rain, heavy_rain or the text NA); payment_mode; promo_used (0/1); delivery_time_min **(target of the ETA model)**; cancelled (0/1) **(target of the cancel-risk model)**; refund_issued (recorded after the outcome) |
| restaurants.csv | restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3) |
| customers.csv | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share |
| interactions.csv | user_id, restaurant_id, rating (1 to 5); user_id is not the customer_id of customers.csv |
| tickets.csv | ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account) |
| help_center.json, golden_set.json | 18 policy documents (doc_id, text); 16 questions with the expected_doc_id |
| anomaly_truth.csv | order_id of the 120 orders with an injected abnormal basket (used only to score Part C) |
| train.csv, test.csv | Cleaned 80/20 split (stratified on `cancelled`, seed 42); missing values kept |
| train_imputed.csv, test_imputed.csv | The same split with training-set medians and the training-set weather mode filled in |

## Key results

- ETA: Lasso, test RMSE 5.58 min against a 14.75 min baseline; 14.2 min when the distance is missing.
- Cancellation: logistic regression with a cost-based threshold of 0.13; the neural network lost and is not served.
- Support assistant: retrieval, similarity threshold, two-level injection guard and output guard; evaluated by a judge and by my own grades on 8 answers.
- Serving: API predictions equal the offline pipelines to within 1e-9 because `build_features` is the first step of both saved pipelines.

## Responsible use

All data are synthetic. Model files are pickles: load only files built by this repository. See `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md`.
