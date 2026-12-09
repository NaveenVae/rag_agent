"""BM25 keyword index.

Chroma is the single source of truth for chunks; this index is rebuilt in
memory from it on startup and after every ingest/delete. That keeps the two
retrievers consistent without a second persistence layer. It's fine for a
personal document set (tens of thousands of chunks).
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from app.models import Chunk, Hit

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be but by for from has have he her his i if in into is it its "
    "me my not of on or our she so that the their them then there these they this to "
    "was we were what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[Chunk] | None = None):
        self.build(chunks or [])

    def build(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        corpus = [tokenize(c.text) for c in chunks]
        # BM25Okapi divides by corpus size, so it can't be built empty.
        self._bm25 = BM25Okapi(corpus) if chunks else None

    def search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        tokens = tokenize(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        allowed = set(doc_ids) if doc_ids else None
        ranked = sorted(
            (
                (s, c)
                for s, c in zip(scores, self._chunks)
                if s > 0 and (allowed is None or c.doc_id in allowed)
            ),
            key=lambda x: x[0],
            reverse=True,
        )[:k]
        return [Hit(c, score=float(s), ranks={"bm25": i + 1}) for i, (s, c) in enumerate(ranked)]
