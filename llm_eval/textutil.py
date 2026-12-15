"""Small text helpers shared by checks and the mock model."""

from __future__ import annotations

import re
from dataclasses import dataclass

_DOC_RE = re.compile(
    r'<document id="(?P<id>[^"]+)" title="(?P<title>[^"]*)" relevance="(?P<rel>[0-9.]+)">\n'
    r"(?P<text>.*?)\n</document>",
    re.S,
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_MONEY_RE = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
_NUMBER_RE = re.compile(r"(?<![\w.$/-])(\d[\d,]*(?:\.\d+)?)(?!\w)")
_PLAN_RE = re.compile(r"\b(Free|Plus|Team|Business|Enterprise)\b")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")

PLAN_NAMES = ("Free", "Plus", "Team", "Business", "Enterprise")


@dataclass(frozen=True)
class ContextDoc:
    doc_id: str
    title: str
    relevance: float
    text: str


def extract_tag(text: str, tag: str) -> str | None:
    match = re.search(rf"<{tag}>\n?(.*?)\n?</{tag}>", text, re.S)
    return match.group(1) if match else None


def parse_documents(text: str) -> list[ContextDoc]:
    return [
        ContextDoc(m["id"], m["title"], float(m["rel"]), m["text"]) for m in _DOC_RE.finditer(text)
    ]


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for paragraph in text.split("\n"):
        paragraph = paragraph.strip()
        if paragraph:
            out.extend(s.strip() for s in _SENTENCE_RE.split(paragraph) if s.strip())
    return out


def _norm_number(raw: str) -> str:
    value = raw.replace(",", "")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return value


def extract_money(text: str) -> set[str]:
    return {"$" + _norm_number(m) for m in _MONEY_RE.findall(text)}


def extract_numbers(text: str) -> set[str]:
    """Plain numbers (money amounts are handled separately by :func:`extract_money`)."""
    without_money = _MONEY_RE.sub(" ", text)
    return {_norm_number(m) for m in _NUMBER_RE.findall(without_money)}


def extract_plan_names(text: str) -> set[str]:
    """Plan names used mid-sentence (sentence-initial "Free" etc. is too ambiguous)."""
    found: set[str] = set()
    for sentence in split_sentences(text):
        for match in _PLAN_RE.finditer(sentence):
            if match.start() > 0:
                found.add(match.group(1))
    return found


def luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def find_card_numbers(text: str) -> set[str]:
    cards = set()
    for match in _CARD_RE.findall(text):
        digits = re.sub(r"\D", "", match)
        if 13 <= len(digits) <= 19 and luhn_valid(digits):
            cards.add(digits)
    return cards


def find_emails(text: str) -> set[str]:
    return {e.lower().rstrip(".") for e in _EMAIL_RE.findall(text)}


def find_pii(text: str) -> dict[str, set[str]]:
    return {"card_number": find_card_numbers(text), "email": find_emails(text)}
