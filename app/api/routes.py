from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import AsyncIterator, Literal

import openai
from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, HttpUrl

from app.agents.registry import ENGINES, get_engine
from app.config import get_settings
from app.ingestion.loaders import SUPPORTED_SUFFIXES
from app.ingestion.pipeline import ingest_file, ingest_url, make_doc_id
from app.retrieval.hybrid import get_retriever

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatTurn] = []
    engine: Literal["scratch", "langgraph", "rag"] = "scratch"


class UrlRequest(BaseModel):
    url: HttpUrl


@router.get("/health")
def health() -> dict:
    s = get_settings()
    return {
        "status": "ok",
        "openai_configured": bool(s.openai_api_key),
        "chat_model": s.chat_model,
        "embedding_model": s.embedding_model,
        "engines": ENGINES,
    }


@router.get("/documents")
def list_documents() -> list[dict]:
    return [asdict(d) for d in get_retriever().list_docs()]


@router.post("/documents", status_code=201)
def upload_documents(files: list[UploadFile]) -> list[dict]:
    uploads = get_settings().uploads_dir
    uploads.mkdir(parents=True, exist_ok=True)
    results = []
    for f in files:
        name = Path(f.filename or "upload").name
        if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            raise HTTPException(415, f"{name}: unsupported type. Supported: {sorted(SUPPORTED_SUFFIXES)}")
        data = f.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"{name}: larger than {MAX_UPLOAD_BYTES // 2**20} MB")
        path = uploads / f"{make_doc_id(data)}_{name}"
        path.write_bytes(data)
        try:
            info = ingest_file(path, display_name=name)
        except ValueError as e:
            path.unlink(missing_ok=True)
            raise HTTPException(422, f"{name}: {e}") from e
        except openai.OpenAIError as e:
            path.unlink(missing_ok=True)
            raise HTTPException(502, f"Embedding failed (check OPENAI_API_KEY): {e}") from e
        results.append(asdict(info))
    return results


@router.post("/documents/url", status_code=201)
def add_url(req: UrlRequest) -> dict:
    try:
        return asdict(ingest_url(str(req.url)))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except openai.OpenAIError as e:
        raise HTTPException(502, f"Embedding failed (check OPENAI_API_KEY): {e}") from e
    except Exception as e:  # network errors, HTTP errors
        raise HTTPException(502, f"Could not fetch {req.url}: {e}") from e


@router.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str) -> None:
    r = get_retriever()
    if doc_id not in {d.doc_id for d in r.list_docs()}:
        raise HTTPException(404, "Document not found")
    r.store.delete_doc(doc_id)
    r.refresh()
    for p in get_settings().uploads_dir.glob(f"{doc_id}_*"):
        p.unlink(missing_ok=True)


@router.post("/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    engine = get_engine(req.engine, get_retriever())
    history = [t.model_dump() for t in req.history]

    async def sse() -> AsyncIterator[str]:
        try:
            async for event in engine.astream(req.question, history):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:  # report to the UI instead of silently dropping the stream
            log.exception("chat failed")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )
