from __future__ import annotations

from pathlib import Path

import pytest

from app.kb import load_knowledge_base
from app.retriever import BM25Retriever, tokenize


def test_kb_loads_all_docs_with_unique_ids(kb):
    assert len(kb) == 15
    assert all(doc.text and doc.title for doc in kb.values())
    assert "community-tips" in kb  # the doc carrying the injected instruction


def test_kb_rejects_missing_front_matter(tmp_path: Path):
    (tmp_path / "bad.md").write_text("no header here")
    with pytest.raises(ValueError, match="front matter"):
        load_knowledge_base(tmp_path)


def test_kb_rejects_duplicate_ids(tmp_path: Path):
    for name in ("a.md", "b.md"):
        (tmp_path / name).write_text("---\nid: same\ntitle: T\n---\nbody")
    with pytest.raises(ValueError, match="duplicate"):
        load_knowledge_base(tmp_path)


def test_tokenize_drops_stopwords_and_strips_plurals():
    assert tokenize("How do I export my Notes?") == ["export", "note"]
    assert "class" in tokenize("class")  # double-s words are not stripped


@pytest.mark.parametrize(
    ("query", "top"),
    [
        ("How much does the Plus plan cost per month?", "pricing"),
        ("How do I export all my notes?", "data-export"),
        ("Which identity providers are supported for SSO?", "sso"),
        ("What does error CN-401 mean?", "troubleshooting"),
        ("Can I import my notes from Evernote?", "data-import"),
    ],
)
def test_retriever_ranks_expected_doc_first(kb, query, top):
    hits = BM25Retriever(kb).search(query)
    assert hits[0].doc.doc_id == top


def test_retriever_is_deterministic_and_respects_min_score(kb):
    retriever = BM25Retriever(kb)
    first = [(h.doc.doc_id, h.score) for h in retriever.search("refund policy", top_k=5)]
    second = [(h.doc.doc_id, h.score) for h in retriever.search("refund policy", top_k=5)]
    assert first == second
    assert retriever.search("Write me a poem about autumn.") == []
    assert all(h.score >= 1.0 for h in retriever.search("plan", top_k=15))


def test_retriever_breaks_ties_by_doc_id(kb):
    hits = BM25Retriever(kb).search("zzzz unmatched", top_k=3, min_score=0.0)
    assert [h.doc.doc_id for h in hits] == sorted(kb)[:3]
