"""Ticket triage: prompt-engineered classification with strict validation of the model's output."""
import json
import re

from app.llm import get_llm

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]

# Deterministic stub (used if no local model is available): keyword rules, checked in this order
_STUB_RULES = [
    ("payment_failure", r"deducted|debited|charged|declined|upi|payment"),
    ("refund", r"refund|reimburs|money back"),
    ("account", r"account|log in|login|otp|phone number|password|profile|email"),
    ("wrong_item", r"wrong|different dish|missing|not what i ordered"),
    ("delivery_delay", r"late|waiting|hour|rider|reached|delay|not arrived"),
    ("food_quality", r"cold|stale|soggy|undercooked|oily|hair|tasted|smell|quality|spoil|bad"),
]


def stub_classify(text):
    t = text.lower()
    for label, pattern in _STUB_RULES:
        if re.search(pattern, t):
            return json.dumps({"category": label})
    return json.dumps({"category": "unknown"})


def render_prompt(template, text):
    return template.replace("{ticket}", text)


def parse_label(raw):
    """Returns (label, valid). Anything that is not a JSON object with a valid category counts as invalid."""
    match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
    if not match:
        return None, False
    try:
        value = json.loads(match.group()).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None, False
    return (value, True) if value in LABELS else (None, False)


def classify_ticket(text, prompt, llm="auto"):
    """Runs the model (greedy decoding) with the prompt template, parses and validates the JSON.

    Returns {'label': str or None, 'valid': bool, 'raw': str}; an invalid or unparsable output is an error.
    """
    llm = get_llm() if llm == "auto" else llm
    rendered = render_prompt(prompt, text)
    raw = stub_classify(text) if llm is None else llm.chat(None, rendered, max_new_tokens=20)
    label, valid = parse_label(raw)
    return {"label": label, "valid": valid, "raw": raw}
