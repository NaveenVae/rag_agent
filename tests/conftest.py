"""Shared fixtures. OpenAI is never called in tests: embeddings are faked with a
deterministic hashed bag-of-words, which is enough for retrieval to be meaningful."""
from __future__ import annotations

import hashlib
import math
import re

import pytest

from app import llm
from app.config import get_settings

DIM = 256


def fake_embed(texts: list[str]) -> list[list[float]]:
    out = []
    for t in texts:
        v = [0.0] * DIM
        for tok in re.findall(r"[a-z0-9]+", t.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / norm for x in v])
    return out


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Every test gets its own data dir and the fake embedder."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    get_settings.cache_clear()
    from app.retrieval import hybrid

    hybrid.get_retriever.cache_clear()
    monkeypatch.setattr(llm, "embed", fake_embed)
    yield
    get_settings.cache_clear()
    hybrid.get_retriever.cache_clear()


@pytest.fixture
def retriever():
    from pathlib import Path

    from app.ingestion.pipeline import ingest_file
    from app.retrieval.hybrid import get_retriever

    r = get_retriever()
    for f in sorted(Path("samples").glob("*.md")):
        ingest_file(f, retriever=r)
    return r
