# Decision records and risk register

## Decision records

### D1. Serve the logistic regression, not the neural network
- **Context:** Part B Stage 3 trained a small PyTorch network to compete with the logistic regression on the same split and features.
- **Decision:** serve the logistic regression. In the Stage 3 comparison the network reached a lower PR-AUC (0.263 against 0.339) and a higher cost (INR 6,058 against INR 5,349 per 1,000 orders).
- **Consequence:** a simpler, faster model that can be explained coefficient by coefficient, a 4 KB artefact and no PyTorch needed at prediction time. We give up the chance that a larger network wins on richer data.

### D2. Use a cost-based threshold of 0.13, not 0.5
- **Context:** only about 6.5% of orders cancel, and a missed cancellation (INR 120) costs eight times an unnecessary contact (INR 15).
- **Decision:** choose the threshold on out-of-fold training predictions, then fix it for the test set and the service (`models/cancel_threshold.json`).
- **Consequence:** about 136 orders per 1,000 are flagged and 52% of the cancellations are caught, at INR 5,349 per 1,000 orders against INR 7,249 at 0.5. Support teams must handle many false alarms, so the oversight bands limit who gets a human call.

### D3. Build features inside the saved pipeline (`build_features` as the first step)
- **Context:** training-serving skew happens when serving code re-implements feature logic or recomputes statistics from live data.
- **Decision:** both pipelines start with `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, with the training restaurant counts stored inside; the API passes raw order rows to the pipeline and tests assert equality with the offline predictions to within 1e-9.
- **Consequence:** no second implementation to keep in step. The service needs the `src` package and `data/restaurants.csv`, and a saved pipeline can only be loaded where `src.features` is importable.

### D4. A small local model with layered guards for the support assistant
- **Context:** the assistant must answer only from help-centre policies, resist prompt injection and cost nothing to run.
- **Decision:** retrieval with a similarity-threshold guard (refuse when nothing relevant is found), a two-level injection guard, a harmful-content policy and an output guard that masks personal data and removes unknown links; a deterministic stub replaces the model if it cannot load.
- **Consequence:** answers are short and policy-grounded, and many borderline questions are refused. The small model cannot be fully trusted, so the guards are checked by tests that include a failure case and a miss, and the answers are evaluated with a judge compared with human grades.

### D5. Prediction logs contain no identifiers and no request bodies
- **Context:** logs are copied around and kept for a long time.
- **Decision:** log only timestamp, model version, endpoint, prediction, confidence and latency; not even pseudonymised identifiers (see the privacy section).
- **Consequence:** monitoring and drift checks work, but a single customer's request cannot be traced for debugging.

## Risk register
| # | Risk | Likelihood | Impact | Mitigation | Evidence |
| --- | --- | --- | --- | --- | --- |
| 1 | Input drift (distance, weather mix) makes predictions unreliable | Medium | High | PSI and KS monitoring, retraining rule, release gates before redeploying | drift section; `mlops/drift.py` |
| 2 | Training-serving skew | Low | High | `build_features` inside the pipeline; API-equals-offline test to 1e-9 | `tests/api_checks.py` |
| 3 | Unfair flagging of one city | Medium | Medium | Per-city metrics with intervals; per-city threshold documented as a mitigation | fairness section |
| 4 | Prompt injection or data leakage through the assistant | Medium | High | Two-level input guard, similarity threshold, output guard; refusal on doubt | Part D guard tables |
| 5 | Personal data in logs | Low | High | Fixed log schema, no body, no identifiers; asserted in code | `mlops/monitoring.py` |
| 6 | Over-trust in the automated flag | Medium | Medium | Human decides on high band; model only prioritises contacts | oversight section |
| 7 | Loading a tampered model file (pickle) | Low | High | Load only artefacts built by `scripts/partB_*.py`; hash recorded in the Part B reports | Part B reports |
| 8 | Synthetic data does not match real behaviour | High | High | Documented in the model cards; revalidate on real data before any real use | model cards |
