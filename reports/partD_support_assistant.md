# Part D: support assistant

<!-- BEGIN index -->
## 2. Retrieval index

Each document is indexed as the string `"<doc_id>: <text>"` (for example `ZPOL-GC-04: Gift cards are valid for 12 months ...`)
by every retriever and by the guardrail, because customers quote policy identifiers. Embedding model: **all-MiniLM-L6-v2**
(dimension 384), normalised embeddings, the same model for documents and queries.

- Assertion: every one of the 18 document vectors has dimension 384 and unit length (largest deviation 1.2e-07, tolerance 1e-6).
- Longest policy text: **130 characters**. Longest indexed string `"<doc_id>: <text>"`: **142 characters**.
- `RecursiveCharacterTextSplitter(chunk_size=300)` leaves all 18 documents as **single chunks**, for the text alone and for the indexed string (asserted).
- **Why not split:** each policy is one self-contained rule of at most 142 characters. Splitting it would separate a condition from its
  consequence (for example the 30-minute threshold from the INR 75 credit) and give the retriever fragments that are no longer a complete answer,
  so one document is one chunk.
- Persisted ChromaDB collection `help_center` in `chroma_store/`, created with **cosine distance** (Chroma's default is squared Euclidean);
  metadata `{"category": <two letters after ZPOL->}`. Chroma returns a distance, so similarity = 1 - distance.
- **Collection count: 18.**
- Rebuild with one command: `python scripts/partD_build_index.py` (the Chroma folder is in `.gitignore`).

Query restricted by metadata (`where={"category": "RF"}`, refund policies only) for "How do I get my money back for a cancelled order?":

| Rank | doc_id | Similarity (1 - distance) | Indexed string |
| --- | --- | --- | --- |
| 1 | ZPOL-RF-02 | 0.6030 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| 2 | ZPOL-RF-03 | 0.5399 | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |
| 3 | ZPOL-RF-01 | 0.4447 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |
<!-- END index -->

<!-- BEGIN retrieval -->
## 3. Retrieval strategies compared (16 golden questions)

Retrievers: (a) dense cosine retrieval from the Chroma collection; (b) BM25 over letter-and-digit tokens
(`re.findall(r"[a-z0-9]+", text.lower())`, so `ZPOL-GC-04` becomes `zpol`, `gc`, `04`), positive scores only; (c) hybrid reciprocal rank fusion of the
top 10 of each, score = 1/(60 + dense rank) + 1/(60 + BM25 rank); (d) the hybrid top 10 re-ordered by a cross-encoder
(`cross-encoder/ms-marco-MiniLM-L-6-v2`). Rank of the expected document in the top 10, or "miss".


| # | Question | Expected | Dense | BM25 | Hybrid (RRF, k=60) | Re-ranked (cross-encoder) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 9 | 6 |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

| Retriever | Hit Rate at 3 | MRR |
| --- | --- | --- |
| Dense | 0.8125 | 0.8104 |
| BM25 | 0.7500 | 0.6224 |
| Hybrid (RRF, k=60) | 0.8750 | 0.7439 |
| Re-ranked (cross-encoder) | 0.8750 | 0.8620 |

Hit Rate at 3 = share of questions whose expected document is in the top 3; MRR = mean of 1/rank (0 for a miss), both computed from the table above.

### Failure analyses

**Q13: "What does ZPOL-GC-04 say?" (expected ZPOL-GC-04).** Ranks: Dense 10, BM25 1, Hybrid (RRF, k=60) 2, Re-ranked (cross-encoder) 1. Shared content words with the policy: none. **Cause: missing exact term.** The question quotes a policy identifier or form code; a dense embedding blurs such strings, whereas BM25 over letters-and-digits tokens matches them exactly. **Fixed by:** BM25 (rank 1).

**Q5: "The delivery partner is not picking up calls" (expected ZPOL-DL-02).** Ranks: Dense 5, BM25 miss, Hybrid (RRF, k=60) 9, Re-ranked (cross-encoder) 6. Shared content words with the policy: none. **Cause: vocabulary mismatch.** The question and the policy share no content words, so keyword matching has nothing to match; only a semantic (dense) retriever can bridge the two wordings. **No retriever places it in the top 3.** What would fix it: a query rewrite or an alias list (for example mapping 'delivery partner' to 'rider', or 'coupon' to 'promo code').

### Retriever chosen for the assistant

**Re-ranked (cross-encoder)** (highest MRR; ties broken by Hit Rate at 3, then by simplicity). It is saved in `models/best_retriever.json` and used by `answer()`.
<!-- END retrieval -->
