"""Ingestion pipeline: load -> chunk -> embed -> store (Chroma) -> refresh BM25.

CLI usage:
    uv run python -m app.ingestion.pipeline samples/*.md
    uv run python -m app.ingestion.pipeline --url https://example.com/article
    uv run python -m app.ingestion.pipeline --query "what is X?"
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from app import llm
from app.config import get_settings
from app.ingestion.chunker import split_text
from app.ingestion.loaders import Page, load_file, load_url
from app.models import Chunk, DocumentInfo
from app.retrieval.hybrid import HybridRetriever, get_retriever


def make_doc_id(content: bytes) -> str:
    return hashlib.sha1(content).hexdigest()[:12]


def chunk_pages(pages: list[Page], doc_id: str, doc_name: str, source: str) -> list[Chunk]:
    s = get_settings()
    chunks: list[Chunk] = []
    for page_no, text in pages:
        # Chunk within a page so every chunk maps to exactly one page for citations.
        for piece in split_text(text, s.chunk_size, s.chunk_overlap):
            idx = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{doc_id}:{idx}",
                    text=piece,
                    doc_id=doc_id,
                    doc_name=doc_name,
                    source=source,
                    page=page_no,
                    chunk_idx=idx,
                )
            )
    return chunks


def _store(chunks: list[Chunk], retriever: HybridRetriever) -> DocumentInfo:
    if not chunks:
        raise ValueError("No text could be extracted from this document.")
    doc_id = chunks[0].doc_id
    embeddings = llm.embed([f"{c.doc_name}\n{c.text}" for c in chunks])
    retriever.store.delete_doc(doc_id)  # re-ingesting the same content replaces it
    retriever.store.add(chunks, embeddings)
    retriever.refresh()
    return DocumentInfo(
        doc_id=doc_id,
        doc_name=chunks[0].doc_name,
        source=chunks[0].source,
        num_chunks=len(chunks),
        num_pages=max(c.page for c in chunks),
    )


def ingest_file(
    path: Path, display_name: str | None = None, retriever: HybridRetriever | None = None
) -> DocumentInfo:
    path = Path(path)
    doc_id = make_doc_id(path.read_bytes())
    name = display_name or path.name
    pages = load_file(path)
    return _store(chunk_pages(pages, doc_id, name, str(path)), retriever or get_retriever())


def ingest_url(url: str, retriever: HybridRetriever | None = None) -> DocumentInfo:
    title, pages = load_url(url)
    doc_id = make_doc_id(url.encode())
    return _store(chunk_pages(pages, doc_id, title, url), retriever or get_retriever())


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents or run a test query.")
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--url", action="append", default=[])
    parser.add_argument("--query", help="Run a hybrid search and print the top hits")
    args = parser.parse_args()

    for f in args.files:
        info = ingest_file(f)
        print(f"ingested {info.doc_name}: {info.num_chunks} chunks (doc_id={info.doc_id})")
    for u in args.url:
        info = ingest_url(u)
        print(f"ingested {info.doc_name}: {info.num_chunks} chunks (doc_id={info.doc_id})")
    if args.query:
        for i, hit in enumerate(get_retriever().search(args.query), 1):
            c = hit.chunk
            page = f" p.{c.page}" if c.page else ""
            print(f"\n[{i}] {c.doc_name}{page}  score={hit.score:.4f} ranks={hit.ranks}")
            print("    " + c.text[:300].replace("\n", " "))


if __name__ == "__main__":
    main()
