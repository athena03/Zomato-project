import json

import numpy as np
import pandas as pd

from app.llm import get_llm
from app.reporting import write_section
from app.triage import LABELS, classify_ticket

REPORT = "reports/partD_support_assistant.md"
tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)                  # exactly the 100 evaluation tickets
assert len(sample) == 100
eval_texts = set(sample["text"])

# ---- Few-shot prompt: six examples, one per category, whose TEXT is absent from the evaluation sample ----
rng = np.random.RandomState(42)
examples = []
for label in LABELS:
    unused = sorted(set(tickets.loc[tickets["category"] == label, "text"]) - eval_texts)
    assert len(unused) >= 11, f"fewer than 11 unused texts for {label}"
    examples.append((unused[rng.randint(len(unused))], label))
assert all(text not in eval_texts for text, _ in examples), "a few-shot example text occurs in the evaluation sample"
assert len({t for t, _ in examples}) == 6
zero = open("prompts/triage_zero_shot.txt", encoding="utf-8").read()
shots = "\n".join(f'Ticket: {t}\n{json.dumps({"category": c})}\n' for t, c in examples)
few = zero.replace("Ticket: {ticket}", f"Worked examples:\n\n{shots}\nNow classify this ticket.\n\nTicket: {{ticket}}")
assert few.count("{ticket}") == 1
open("prompts/triage_few_shot.txt", "w", encoding="utf-8").write(few)
print("Few-shot example texts are disjoint from the 100 evaluation tickets (checked by text).")

llm = get_llm()


def evaluate(template):
    preds, valid = [], []
    for text in sample["text"]:
        r = classify_ticket(text, template, llm)
        preds.append(r["label"])
        valid.append(r["valid"])
    return preds, valid


def metrics(preds, valid):
    y = sample["category"].tolist()
    acc = sum(p == t for p, t in zip(preds, y)) / len(y)          # an invalid output counts as an error
    invalid_rate = 1 - sum(valid) / len(valid)
    per_class = []
    for c in LABELS:
        tp = sum(1 for p, t in zip(preds, y) if p == c and t == c)
        predicted = sum(1 for p in preds if p == c)
        support = sum(1 for t in y if t == c)
        per_class.append((c, tp / predicted if predicted else 0.0, tp / support if support else 0.0, support))
    cm = pd.DataFrame(0, index=LABELS, columns=LABELS)
    for p, t in zip(preds, y):
        if p in LABELS:
            cm.loc[t, p] += 1
    return acc, invalid_rate, per_class, cm


results = {}
for name, template in (("zero-shot", zero), ("few-shot", few)):
    preds, valid = evaluate(template)
    results[name] = (preds, valid) + metrics(preds, valid)
    acc, inv = results[name][2], results[name][3]
    print(f"{name}: accuracy {acc:.2f}, invalid-output rate {inv:.2f}")


def cm_md(cm):
    rows = ["| actual \\ predicted | " + " | ".join(LABELS) + " |", "| --- | " + " | ".join("---" for _ in LABELS) + " |"]
    rows += [f"| **{a}** | " + " | ".join(str(int(cm.loc[a, p])) for p in LABELS) + " |" for a in LABELS]
    return "\n".join(rows)


def pc_md(pc):
    rows = ["| Category | Precision | Recall | Support |", "| --- | --- | --- | --- |"]
    rows += [f"| {c} | {p:.2f} | {r:.2f} | {s} |" for c, p, r, s in pc]
    return "\n".join(rows)


z, f = results["zero-shot"], results["few-shot"]
changed = sum(1 for a, b in zip(z[0], f[0]) if a != b)
recall_moves = [f"{c} ({zr:.2f} to {fr:.2f})" for (c, _, zr, _), (_, _, fr, _) in zip(z[4], f[4]) if abs(zr - fr) >= 0.05]
if llm is None:
    paragraph = ("No local model was available, so both prompts were answered by the same deterministic keyword stub, which ignores the "
                 f"prompt text. The two result sets are therefore identical ({changed} of 100 predictions differ) and say nothing about "
                 "what worked examples change; with a language model, the few-shot prompt is expected to reduce invalid outputs "
                 "and confusions between neighbouring categories.")
else:
    direction = "improved" if f[2] > z[2] else ("worsened" if f[2] < z[2] else "did not change")
    paragraph = (f"The six worked examples {direction} accuracy ({z[2]:.2f} to {f[2]:.2f}) and moved the invalid-output rate from "
                 f"{z[3]:.2f} to {f[3]:.2f}; {changed} of the 100 predictions differ between the prompts. "
                 + (f"Recall moved noticeably for: {', '.join(recall_moves)}. " if recall_moves else "No category's recall moved by 5 points or more. ") +
                 "The examples show the model the exact output format and what each label means in practice, which mainly helps "
                 "a small model keep to the JSON format and separate neighbouring categories such as refund and payment_failure.")

section = f"""## 1. Prompt-engineered ticket triage

Two prompt templates, `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt`, each contain an explicit **role**, the **task**, the six allowed **labels**,
**constraints** (exactly one label) and the **output format** (JSON with one key `category`); the few-shot prompt adds six worked examples, one per category.
The example texts were asserted to be **absent from the evaluation sample by text** (not by ticket_id). `classify_ticket(text, prompt)` runs the model
with greedy decoding (`do_sample=False`), parses the JSON and validates the label against the six allowed values; an unparsable or invalid output counts as an error.
Classifier: {f'`{llm.name}`' if llm else 'the deterministic keyword stub (no local model available)'}. Both prompts were evaluated on the same 100 tickets
(`tickets.sample(100, random_state=42)`).

| Prompt | Accuracy | Invalid-output rate |
| --- | --- | --- |
| Zero-shot | {z[2]:.2f} | {z[3]:.2f} |
| Few-shot | {f[2]:.2f} | {f[3]:.2f} |

**Per-class precision and recall, zero-shot**

{pc_md(z[4])}

**Per-class precision and recall, few-shot**

{pc_md(f[4])}

**Confusion matrix, zero-shot** (rows actual, columns predicted; invalid outputs are not in the matrix: {int(round(z[3] * 100))} of 100)

{cm_md(z[5])}

**Confusion matrix, few-shot** (invalid outputs: {int(round(f[3] * 100))} of 100)

{cm_md(f[5])}

**What the few-shot examples changed.** {paragraph}
"""
write_section(REPORT, "triage", section, title="Part D: support assistant")
print(f"Wrote the triage section of {REPORT}")
