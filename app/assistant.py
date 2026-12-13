"""Grounded answers: retrieve, check the similarity threshold, then generate from the retrieved context only."""
import json
import os

from app.llm import get_llm
from app.retrieval import Retriever

REFUSAL = "I don't have information about that. Please contact support."
PROMPT_PATH = "prompts/rag_answer.txt"
_state = {}


def get_retriever():
    if "retriever" not in _state:
        _state["retriever"] = Retriever()
    return _state["retriever"]


def load_settings():
    """Best retriever (from the retrieval comparison) and the guardrail threshold (from the sweep)."""
    method, threshold = "hybrid", 0.35
    if os.path.exists("models/best_retriever.json"):
        method = json.load(open("models/best_retriever.json", encoding="utf-8"))["method"]
    if os.path.exists("models/rag_threshold.json"):
        threshold = json.load(open("models/rag_threshold.json", encoding="utf-8"))["threshold"]
    return method, threshold


def top_similarity(question, retriever=None):
    """Top dense cosine similarity = 1 - distance from the cosine Chroma collection."""
    hits = (retriever or get_retriever()).dense(question, 1)
    return hits[0][1] if hits else 0.0


def build_prompt(question, docs):
    context = "\n".join(f"[{d['doc_id']}] {d['text']}" for d in docs)
    template = open(PROMPT_PATH, encoding="utf-8").read()
    return template.replace("{context}", context).replace("{question}", question)


def answer(question, retriever=None, llm="auto", threshold=None, method=None, k=3):
    """Returns {'answer', 'refused', 'top_similarity', 'sources', 'generated_by'}."""
    retriever = retriever or get_retriever()
    default_method, default_threshold = load_settings()
    method = method or default_method
    threshold = default_threshold if threshold is None else threshold
    sim = top_similarity(question, retriever)
    if sim < threshold:                                            # guardrail: no generation at all
        return {"answer": REFUSAL, "refused": True, "top_similarity": sim, "sources": [], "generated_by": "guardrail"}
    docs = [retriever.by_id[i] for i, _ in retriever.search(question, method, k)]
    llm = get_llm() if llm == "auto" else llm
    if llm is None:                                                # stub: the top policy text, verbatim
        text, by = docs[0]["text"], "stub (top retrieved policy text)"
    else:
        text, by = llm.chat(None, build_prompt(question, docs), max_new_tokens=100), llm.name
    return {"answer": text, "refused": False, "top_similarity": sim, "sources": [d["doc_id"] for d in docs],
            "generated_by": by}
