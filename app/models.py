"""Shared data types."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Chunk:
    id: str
    text: str
    doc_id: str
    doc_name: str
    source: str
    page: int  # 1-based page, or 0 if the source has no pages
    chunk_idx: int

    def metadata(self) -> dict:
        d = asdict(self)
        d.pop("id")
        d.pop("text")
        return d


@dataclass
class Hit:
    chunk: Chunk
    score: float
    # Per-retriever ranks (1-based) for transparency/debugging.
    ranks: dict[str, int] = field(default_factory=dict)

    def citation(self) -> dict:
        c = self.chunk
        return {
            "chunk_id": c.id,
            "doc_id": c.doc_id,
            "doc_name": c.doc_name,
            "page": c.page,
            "text": c.text,
            "score": round(self.score, 4),
        }


@dataclass
class DocumentInfo:
    doc_id: str
    doc_name: str
    source: str
    num_chunks: int
    num_pages: int
