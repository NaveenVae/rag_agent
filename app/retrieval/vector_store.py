"""ChromaDB wrapper. We compute embeddings ourselves (OpenAI) and pass them in."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import chromadb

from app.models import Chunk, DocumentInfo, Hit

COLLECTION = "chunks"


def _to_chunk(chunk_id: str, text: str, meta: dict) -> Chunk:
    return Chunk(
        id=chunk_id,
        text=text,
        doc_id=meta["doc_id"],
        doc_name=meta["doc_name"],
        source=meta["source"],
        page=int(meta["page"]),
        chunk_idx=int(meta["chunk_idx"]),
    )


class VectorStore:
    def __init__(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path), settings=chromadb.Settings(anonymized_telemetry=False)
        )
        self._col = self._client.get_or_create_collection(
            COLLECTION, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
        )

    def count(self) -> int:
        return self._col.count()

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self._col.upsert(
            ids=[c.id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[c.metadata() for c in chunks],
        )

    def query(
        self, embedding: list[float], k: int, doc_ids: list[str] | None = None
    ) -> list[Hit]:
        n = min(k, self.count())
        if n == 0:
            return []
        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        res = self._col.query(
            query_embeddings=[embedding],
            n_results=n,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for i, (cid, text, meta, dist) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ):
            # cosine distance -> similarity
            hits.append(Hit(_to_chunk(cid, text, meta), score=1 - dist, ranks={"vector": i + 1}))
        return hits

    def all_chunks(self) -> list[Chunk]:
        res = self._col.get(include=["documents", "metadatas"])
        return [_to_chunk(i, t, m) for i, t, m in zip(res["ids"], res["documents"], res["metadatas"])]

    def doc_chunks(self, doc_id: str) -> list[Chunk]:
        res = self._col.get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
        chunks = [_to_chunk(i, t, m) for i, t, m in zip(res["ids"], res["documents"], res["metadatas"])]
        return sorted(chunks, key=lambda c: (c.page, c.chunk_idx))

    def delete_doc(self, doc_id: str) -> None:
        self._col.delete(where={"doc_id": doc_id})

    def list_docs(self) -> list[DocumentInfo]:
        res = self._col.get(include=["metadatas"])
        groups: dict[str, list[dict]] = defaultdict(list)
        for m in res["metadatas"]:
            groups[m["doc_id"]].append(m)
        docs = []
        for doc_id, metas in groups.items():
            docs.append(
                DocumentInfo(
                    doc_id=doc_id,
                    doc_name=metas[0]["doc_name"],
                    source=metas[0]["source"],
                    num_chunks=len(metas),
                    num_pages=max(int(m["page"]) for m in metas),
                )
            )
        return sorted(docs, key=lambda d: d.doc_name.lower())
