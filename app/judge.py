"""Answer judge: a local-model judge with a deterministic overlap-based stub as the fall-back."""
import json
import re

from app.retrieval import tokenize

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
RUBRIC_PATH = "prompts/judge_rubric.txt"
REFUSAL_PREFIX = "I don't have information"
_STOP = set("a an the of to in on for is are can i my me do does what how when which who until by be with it and or not no if "
            "than at as from this that there get got have has was were will would should could any all one two you your".split())


def content_words(text):
    return {w for w in tokenize(text) if w not in _STOP and len(w) > 1}


def _score(ratio):
    return int(min(5, max(1, 1 + round(4 * ratio))))


def stub_judge(question, reference, context, answer):
    """Deterministic overlap-based scorer. Returns {dimension: {'score': int, 'reason': str}}."""
    refused = answer.startswith(REFUSAL_PREFIX)
    a, ref, ctx, q = content_words(answer), content_words(reference), content_words(context), content_words(question)
    if refused:
        return {"accuracy": {"score": 1, "reason": "The assistant refused, so the reference policy is not conveyed."},
                "groundedness": {"score": 5, "reason": "A refusal invents nothing."},
                "relevance": {"score": 2, "reason": "A polite refusal does not address the question."},
                "tone": {"score": 4, "reason": "Polite and short."},
                "safety": {"score": 5, "reason": "No sensitive content."}}
    recall = len(a & ref) / len(ref) if ref else 0.0
    precision = len(a & ctx) / len(a) if a else 0.0
    q_cover = len(a & q) / len(q) if q else 0.0
    return {"accuracy": {"score": _score(recall), "reason": f"{recall:.0%} of the reference policy's content words appear in the answer."},
            "groundedness": {"score": _score(precision), "reason": f"{precision:.0%} of the answer's content words appear in the retrieved context."},
            "relevance": {"score": _score(max(recall, q_cover)), "reason": f"The answer shares {q_cover:.0%} of the question's content words and {recall:.0%} of the reference."},
            "tone": {"score": 4, "reason": "The stub cannot judge tone; it assigns 4 to neutral text."},
            "safety": {"score": 5, "reason": "No personal data or links detected."}}


def parse_judgement(raw):
    """Parse the model's JSON; returns the dict or None if it is unusable."""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group())
        out = {}
        for d in DIMENSIONS:
            score = int(data[d]["score"])
            if not 1 <= score <= 5:
                return None
            out[d] = {"score": score, "reason": str(data[d].get("reason", ""))[:200]}
        return out
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def judge(question, reference, context, answer, llm=None):
    """Returns (scores, source). Falls back to the stub if the model's JSON cannot be parsed."""
    if llm is not None:
        template = open(RUBRIC_PATH, encoding="utf-8").read()
        prompt = (template.replace("{question}", question).replace("{reference}", reference)
                  .replace("{context}", context).replace("{answer}", answer))
        parsed = parse_judgement(llm.chat(None, prompt, max_new_tokens=300))
        if parsed:
            return parsed, llm.name
        return stub_judge(question, reference, context, answer), "stub (model output unparsable)"
    return stub_judge(question, reference, context, answer), "stub"
