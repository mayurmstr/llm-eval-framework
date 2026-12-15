"""Deterministic BM25 retrieval in pure Python (no embedding service)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from app.kb import Document

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
        "me",
        "we",
        "our",
        "there",
        "their",
        "they",
        "if",
        "not",
        "no",
        "yes",
        "so",
        "than",
        "then",
        "that",
        "these",
        "those",
        "was",
        "were",
        "has",
        "have",
        "had",
        "get",
        "got",
        "any",
        "all",
        "about",
        "into",
        "out",
        "up",
        "just",
        "should",
        "would",
        "could",
        "please",
    ]
)

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with stopwords removed and a light plural strip."""
    tokens = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS or len(tok) < 2:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


@dataclass(frozen=True)
class Hit:
    doc: Document
    score: float


class BM25Retriever:
    """Okapi BM25 over title + body. Ties break on document id so ranking is stable."""

    def __init__(self, docs: dict[str, Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self._tf: dict[str, Counter[str]] = {}
        self._len: dict[str, int] = {}
        df: Counter[str] = Counter()
        for doc_id, doc in sorted(docs.items()):
            toks = tokenize(f"{doc.title} {doc.text}")
            self._tf[doc_id] = Counter(toks)
            self._len[doc_id] = len(toks)
            df.update(set(toks))
        n = len(docs)
        self._avgdl = (sum(self._len.values()) / n) if n else 0.0
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: str, doc_id: str) -> float:
        tf = self._tf[doc_id]
        dl = self._len[doc_id]
        total = 0.0
        for term in set(tokenize(query)):
            if term not in tf:
                continue
            freq = tf[term]
            denom = freq + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
            total += self._idf[term] * freq * (self.k1 + 1) / denom
        return total

    def search(self, query: str, top_k: int = 3, min_score: float = 1.0) -> list[Hit]:
        scored = [(self.score(query, doc_id), doc_id) for doc_id in self.docs]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [Hit(self.docs[d], round(s, 4)) for s, d in scored[:top_k] if s >= min_score]
