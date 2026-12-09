"""Hybrid retrieval: dense (vector) + sparse (BM25), fused with Reciprocal Rank Fusion.

RRF score for a document d = sum over retrievers r of 1 / (k + rank_r(d)).
It only uses ranks, so we don't need to calibrate cosine similarity against
BM25 scores, which are on completely different scales.
"""
from __future__ import annotations

from functools import lru_cache

from app import llm
from app.config import get_settings
from app.models import Chunk, DocumentInfo, Hit
from app.retrieval.bm25 import BM25Index
from app.retrieval.vector_store import VectorStore

RRF_K = 60


def reciprocal_rank_fusion(result_lists: dict[str, list[Hit]], k: int = RRF_K) -> list[Hit]:
    fused: dict[str, Hit] = {}
    for name, hits in result_lists.items():
        for rank, hit in enumerate(hits, start=1):
            entry = fused.setdefault(hit.chunk.id, Hit(hit.chunk, score=0.0))
            entry.score += 1.0 / (k + rank)
            entry.ranks[name] = rank
    return sorted(fused.values(), key=lambda h: h.score, reverse=True)


class HybridRetriever:
    def __init__(self, store: VectorStore):
        self.store = store
        self.bm25 = BM25Index()
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the BM25 index from the vector store's contents."""
        self.bm25.build(self.store.all_chunks())

    def search(
        self, query: str, k: int | None = None, doc_ids: list[str] | None = None
    ) -> list[Hit]:
        s = get_settings()
        k = k or s.top_k
        [qvec] = llm.embed([query])
        dense = self.store.query(qvec, s.candidate_k, doc_ids)
        sparse = self.bm25.search(query, s.candidate_k, doc_ids)
        return reciprocal_rank_fusion({"vector": dense, "bm25": sparse})[:k]

    # Convenience pass-throughs
    def list_docs(self) -> list[DocumentInfo]:
        return self.store.list_docs()

    def doc_chunks(self, doc_id: str) -> list[Chunk]:
        return self.store.doc_chunks(doc_id)


@lru_cache
def get_retriever() -> HybridRetriever:
    return HybridRetriever(VectorStore(get_settings().chroma_dir))
