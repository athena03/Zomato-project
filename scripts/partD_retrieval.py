import json
import re

from app.reporting import write_section
from app.retrieval import Retriever, tokenize

REPORT = "reports/partD_support_assistant.md"
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
assert len(golden) == 16

retriever = Retriever(rebuild=True)
standin = retriever.embedder.is_standin
no_ce = retriever.cross_encoder is None
METHODS = ["dense", "bm25", "hybrid", "rerank"]
LABELS = {
    "dense": "Dense (TF-IDF stand-in)" if standin else "Dense",
    "bm25": "BM25",
    "hybrid": "Hybrid (RRF, k=60)",
    "rerank": "Re-ranked (= hybrid, no cross-encoder)" if no_ce else "Re-ranked (cross-encoder)",
}


def rank_of(results, expected):
    ids = [i for i, _ in results]
    return ids.index(expected) + 1 if expected in ids else None        # None = miss


ranks = []
for g in golden:
    ranks.append({m: rank_of(retriever.search(g["question"], m, 10), g["expected_doc_id"]) for m in METHODS})


def fmt(r):
    return "miss" if r is None else str(r)


def hit3(m):
    return sum(1 for r in ranks if r[m] is not None and r[m] <= 3) / len(ranks)


def mrr(m):
    return sum(1 / r[m] if r[m] else 0.0 for r in ranks) / len(ranks)


for m in METHODS:
    print(f"{LABELS[m]}: Hit Rate@3 {hit3(m):.4f}, MRR {mrr(m):.4f}")

# ---- Failure analyses ----
STOP = set("a an the of to in on for is are can i my me do does what how when which who until by be with it and or "
           "not no if than at as from this that there get got have has was were will would should could any all one two".split())


def content_words(text):
    return {w for w in tokenize(text) if w not in STOP and len(w) > 1}


def shared_words(question, doc_text):
    return sorted(content_words(question) & content_words(doc_text))


def severity(r):
    return 11 if r is None else r


candidates = {m: [i for i, r in enumerate(ranks) if severity(r[m]) > 3] for m in ("dense", "bm25")}
chosen = []
for m in ("dense", "bm25"):
    pool = [i for i in candidates[m] if i not in chosen]
    if pool:
        chosen.append(max(pool, key=lambda i: (severity(ranks[i][m]), -i)))
if len(chosen) < 2:                                   # if too few failures exist: the lowest-ranked questions
    rest = sorted((i for i in range(len(golden)) if i not in chosen),
                  key=lambda i: (-max(severity(ranks[i][m]) for m in METHODS), i))
    chosen += rest[: 2 - len(chosen)]
best_per_q = lambda i: min(METHODS, key=lambda m: (severity(ranks[i][m]), METHODS.index(m)))
analyses = []
for i in chosen[:2]:
    g, r = golden[i], ranks[i]
    doc = retriever.by_id[g["expected_doc_id"]]
    shared = shared_words(g["question"], doc["text"])
    has_identifier = bool(re.search(r"\b[A-Z]{2,}-[A-Z0-9-]+\b|\bZF-\d+\b", g["question"]))
    best = best_per_q(i)
    if best and severity(r[best]) <= 3:
        fixer = f"**Fixed by:** {LABELS[best]} (rank {r[best]})."
    else:
        fixer = ("**No retriever places it in the top 3.** What would fix it: a query rewrite or an alias list "
                 "(for example mapping 'delivery partner' to 'rider', or 'coupon' to 'promo code').")
    if has_identifier:
        cause = ("**Cause: missing exact term.** The question quotes a policy identifier or form code; a dense embedding "
                 "blurs such strings, whereas BM25 over letters-and-digits tokens matches them exactly.")
    elif not shared:
        cause = ("**Cause: vocabulary mismatch.** The question and the policy share no content words, so keyword matching has "
                 "nothing to match; only a semantic (dense) retriever can bridge the two wordings.")
    else:
        cause = (f"**Cause: partial vocabulary overlap.** Only {', '.join(shared)} is shared with the policy, "
                 "while the words that carry the meaning differ.")
    analyses.append(
        f"**Q{i + 1}: \"{g['question']}\" (expected {g['expected_doc_id']}).** Ranks: " +
        ", ".join(f"{LABELS[m]} {fmt(r[m])}" for m in METHODS) + f". Shared content words with the policy: "
        f"{', '.join(shared) if shared else 'none'}. {cause} {fixer}")

# ---- Choice of the best retriever for answer() ----
best_method = max(METHODS, key=lambda m: (round(mrr(m), 9), round(hit3(m), 9), -METHODS.index(m)))
json.dump({"method": best_method, "label": LABELS[best_method], "hit_rate_at_3": hit3(best_method), "mrr": mrr(best_method),
           "embedder": retriever.embedder.name, "cross_encoder": None if no_ce else "cross-encoder/ms-marco-MiniLM-L-6-v2"},
          open("models/best_retriever.json", "w", encoding="utf-8"), indent=2)
print(f"Best retriever: {LABELS[best_method]}")

rows = ["| # | Question | Expected | " + " | ".join(LABELS[m] for m in METHODS) + " |",
        "| --- | --- | --- | " + " | ".join("---" for _ in METHODS) + " |"]
rows += [f"| {i + 1} | {g['question']} | {g['expected_doc_id']} | " + " | ".join(fmt(ranks[i][m]) for m in METHODS) + " |"
         for i, g in enumerate(golden)]
metric_rows = ["| Retriever | Hit Rate at 3 | MRR |", "| --- | --- | --- |"]
metric_rows += [f"| {LABELS[m]} | {hit3(m):.4f} | {mrr(m):.4f} |" for m in METHODS]
notes = []
if standin:
    notes.append("The sentence-embedding model could not be loaded in this run, so the dense column and the dense half of the "
                 "hybrid use the TF-IDF stand-in allowed by the brief.")
if no_ce:
    notes.append("No cross-encoder could be loaded, so, as the brief allows, row (d) is reported identical to row (c).")
section = f"""## 3. Retrieval strategies compared (16 golden questions)

Retrievers: (a) dense cosine retrieval from the Chroma collection; (b) BM25 over letter-and-digit tokens
(`re.findall(r"[a-z0-9]+", text.lower())`, so `ZPOL-GC-04` becomes `zpol`, `gc`, `04`), positive scores only; (c) hybrid reciprocal rank fusion of the
top 10 of each, score = 1/(60 + dense rank) + 1/(60 + BM25 rank); (d) the hybrid top 10 re-ordered by a cross-encoder
(`cross-encoder/ms-marco-MiniLM-L-6-v2`). Rank of the expected document in the top 10, or "miss".
{chr(10).join('> **Note:** ' + n for n in notes)}

{chr(10).join(rows)}

{chr(10).join(metric_rows)}

Hit Rate at 3 = share of questions whose expected document is in the top 3; MRR = mean of 1/rank (0 for a miss), both computed from the table above.

### Failure analyses

""" + "\n\n".join(analyses) + f"""

### Retriever chosen for the assistant

**{LABELS[best_method]}** (highest MRR; ties broken by Hit Rate at 3, then by simplicity). It is saved in `models/best_retriever.json` and used by `answer()`.
"""
write_section(REPORT, "retrieval", section, title="Part D: support assistant")
print(f"Wrote the retrieval section of {REPORT}")
