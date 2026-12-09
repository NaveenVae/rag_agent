"""FastAPI entrypoint.  Run with:  uv run uvicorn app.api.main:app --reload"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router

logging.basicConfig(level=logging.INFO)

WEB_DIR = Path(__file__).resolve().parents[2] / "web"

app = FastAPI(title="DocChat", description="Agentic RAG over your documents")
app.include_router(router)
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
