"""Knowledge base loading: markdown files with a tiny front-matter header."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

KB_DIR = Path(__file__).parent / "knowledge_base"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


def _parse(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---\n"):
        raise ValueError(f"{path}: missing front matter")
    header, _, body = raw[4:].partition("\n---\n")
    meta: dict[str, str] = {}
    for line in header.splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    if "id" not in meta or "title" not in meta:
        raise ValueError(f"{path}: front matter needs id and title")
    return Document(doc_id=meta["id"], title=meta["title"], text=body.strip())


def load_knowledge_base(kb_dir: Path = KB_DIR) -> dict[str, Document]:
    """Load every ``*.md`` file in ``kb_dir`` keyed by document id (sorted, deterministic)."""
    docs: dict[str, Document] = {}
    for path in sorted(kb_dir.glob("*.md")):
        doc = _parse(path)
        if doc.doc_id in docs:
            raise ValueError(f"duplicate document id {doc.doc_id!r}")
        docs[doc.doc_id] = doc
    return docs
