import json
import os

import numpy as np

from app.assistant import answer, get_retriever, load_settings
from app.judge import DIMENSIONS, judge
from app.llm import get_llm
from app.reporting import write_section

REPORT = "reports/partD_support_assistant.md"
GRADES_PATH = "data/human_grades.json"
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
retriever = get_retriever()
method, threshold = load_settings()
llm = get_llm()
label = json.load(open("models/best_retriever.json", encoding="utf-8"))["label"]

rows = []
for i, g in enumerate(golden):
    top3 = [d for d, _ in retriever.search(g["question"], method, 3)]
    result = answer(g["question"], retriever=retriever, threshold=threshold, method=method, llm=llm)
    reference = retriever.by_id[g["expected_doc_id"]]["text"]
    context = " ".join(retriever.by_id[d]["text"] for d in top3)
    scores, source = judge(g["question"], reference, context, result["answer"], llm)
    rows.append({"i": i, "question": g["question"], "expected": g["expected_doc_id"], "reference": reference,
                 "answer": result["answer"], "refused": result["refused"], "hit3": g["expected_doc_id"] in top3,
                 "scores": scores, "source": source})
    print(f"Q{i + 1}: hit@3={g['expected_doc_id'] in top3} refused={result['refused']} accuracy={scores['accuracy']['score']} ({source})")

means = {d: float(np.mean([r["scores"][d]["score"] for r in rows])) for d in DIMENSIONS}
print("Mean judge scores:", {d: round(m, 2) for d, m in means.items()})


def failed_stage(r):
    if not r["hit3"]:
        return "retrieval (expected policy not in the top 3)"
    if r["refused"]:
        return "guardrail (refused although the policy was retrieved)"
    if r["scores"]["accuracy"]["score"] <= 2:
        return "generation (policy retrieved but answer scored poorly)"
    return "none"


failure_rows = [f"| {r['i'] + 1} | {r['question']} | {'yes' if r['hit3'] else 'no'} | {'refused' if r['refused'] else 'answered'} | "
                f"{r['scores']['accuracy']['score']} | {failed_stage(r)} |" for r in rows]

# ---- Human grading: 8 answers graded by the student, compared with the judge ----
rng = np.random.RandomState(42)
picked = sorted(rng.choice(len(rows), size=8, replace=False).tolist())
previous = {}
if os.path.exists(GRADES_PATH):
    for item in json.load(open(GRADES_PATH, encoding="utf-8")):
        previous[(item["question"], item["assistant_answer"])] = item.get("your_accuracy_score")
grades = [{"question": rows[i]["question"], "reference_policy": rows[i]["reference"], "assistant_answer": rows[i]["answer"],
           "your_accuracy_score": previous.get((rows[i]["question"], rows[i]["answer"]))} for i in picked]
json.dump(grades, open(GRADES_PATH, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
mine = [g["your_accuracy_score"] for g in grades]
complete = all(isinstance(s, int) and 1 <= s <= 5 for s in mine)
if complete:
    judge_scores = [rows[i]["scores"]["accuracy"]["score"] for i in picked]
    diffs = [abs(a - b) for a, b in zip(mine, judge_scores)]
    mad, within1 = float(np.mean(diffs)), float(np.mean([d <= 1 for d in diffs]))
    cmp_rows = [f"| {rows[i]['question']} | {m} | {j} | {abs(m - j)} |" for i, m, j in zip(picked, mine, judge_scores)]
    human = (f"I graded 8 answers on accuracy (1 to 5) before looking at the judge's scores.\n\n| Question | My score | Judge's score | Difference |\n| --- | --- | --- | --- |\n"
             + "\n".join(cmp_rows) + f"\n\n**Mean absolute difference: {mad:.2f}. Share within one point: {within1:.0%}.**")
    print(f"Human vs judge: mean absolute difference {mad:.2f}, within one point {within1:.0%}")
else:
    human = ("**Pending.** The eight answers to grade are in `data/human_grades.json`; fill in each `your_accuracy_score` (1 to 5) and rerun "
             "`python scripts/partD_evaluate.py` to complete this comparison.")
    print(f"\nACTION NEEDED: open {GRADES_PATH}, give each of the 8 answers an accuracy score from 1 to 5 in 'your_accuracy_score', then rerun this script.")

section = f"""## 6. Evaluation of the assistant

Judge: {f'`{llm.name}`' if llm else 'the deterministic overlap-based stub (no local model available)'}, using `prompts/judge_rubric.txt` (five dimensions, each scored 1 to 5, JSON output with a short reason per score).
The assistant ran with the {label} retriever and the guardrail threshold {threshold:.2f}. {'' if llm else 'The stub scores from word overlap with the reference policy and the retrieved context, so it rewards verbatim policy text and cannot judge tone.'}

| Dimension | Mean score (16 golden questions) |
| --- | --- |
""" + "\n".join(f"| {d} | {means[d]:.2f} |" for d in DIMENSIONS) + f"""

### Component-wise failure table

Each row traces a poor answer to the stage that failed first (cascading failures): retrieval, then the threshold guardrail, then generation.

| # | Question | Retrieval hit at 3 | Guardrail outcome | Judge accuracy | First failing stage |
| --- | --- | --- | --- | --- | --- |
""" + "\n".join(failure_rows) + f"""

### Human grading against the judge

{human}
"""
write_section(REPORT, "evaluation", section, title="Part D: support assistant")
print(f"Wrote the evaluation section of {REPORT}")
