"""Output guardrail: mask personal data and remove links whose domain is not on the allow-list."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"support.example.com", "help.example.com"}      # sample allow-list (subdomains also match)

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")               # sixteen digits, optional spaces or hyphens
_PHONE = re.compile(r"(?<!\d)(?:\d{10}|\d{5}[ -]\d{5})(?!\d)")      # ten digits, or 5+5 grouped
_URL = re.compile(r"(?:https?://|www\.)[^\s<>()\"']+", re.IGNORECASE)


def _domain_allowed(url):
    host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def _card_mask(match):
    digits = re.sub(r"\D", "", match.group())
    return "**** **** **** " + digits[-4:]


def mask_output(text):
    """Returns (cleaned_text, list_of_actions)."""
    actions = []

    def sub(pattern, repl, label, s):
        new, n = pattern.subn(repl, s)
        if n:
            actions.append(f"{label} x{n}")
        return new

    text = sub(_CARD, _card_mask, "card number masked", text)        # cards first, so a phone pattern cannot split them
    text = sub(_EMAIL, "[email masked]", "email masked", text)
    text = sub(_PHONE, "[phone masked]", "phone masked", text)

    def link(match):
        url = match.group().rstrip(".,;:!?")
        tail = match.group()[len(url):]
        if _domain_allowed(url):
            return match.group()
        actions.append("link removed")
        return "[link removed]" + tail

    text = _URL.sub(link, text)
    return text, actions
