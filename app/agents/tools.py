"""Tools shared by both agent engines.

Each tool is a plain Python function with a pydantic argument model. From that
single definition we derive:
  - OpenAI function-calling JSON schemas (used by the from-scratch agent)
  - LangChain StructuredTools (used by the LangGraph agent)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, Field

from app import llm
from app.agents.citations import CitationRegistry, format_hits
from app.agents.prompts import SUMMARIZE_PROMPT
from app.config import get_settings
from app.models import Hit
from app.retrieval.hybrid import HybridRetriever

SUMMARY_GROUP_CHARS = 12_000


class SearchArgs(BaseModel):
    query: str = Field(description="A focused search query. Use keywords and phrases likely to appear in the text.")
    doc_ids: list[str] | None = Field(
        default=None, description="Optional: only search these documents (ids from list_documents)."
    )


class ListArgs(BaseModel):
    pass


class SummarizeArgs(BaseModel):
    doc_id: str = Field(description="Id of the document to summarize (from list_documents).")
    focus: str | None = Field(default=None, description="Optional topic to focus the summary on.")


@dataclass
class ToolContext:
    retriever: HybridRetriever
    registry: CitationRegistry = field(default_factory=CitationRegistry)


# ---------------------------------------------------------------- implementations


def search_documents(ctx: ToolContext, query: str, doc_ids: list[str] | None = None) -> str:
    hits = ctx.retriever.search(query, doc_ids=doc_ids or None)
    return format_hits(hits, ctx.registry)


def list_documents(ctx: ToolContext) -> str:
    docs = ctx.retriever.list_docs()
    if not docs:
        return "No documents have been uploaded yet."
    lines = []
    for d in docs:
        pages = f", {d.num_pages} pages" if d.num_pages else ""
        lines.append(f"- {d.doc_name} (doc_id={d.doc_id}{pages}, {d.num_chunks} chunks)")
    return "\n".join(lines)


def summarize_document(ctx: ToolContext, doc_id: str, focus: str | None = None) -> str:
    """Map-reduce summary: summarize groups of chunks, then summarize the summaries."""
    chunks = ctx.retriever.doc_chunks(doc_id)
    if not chunks:
        return f"No document with doc_id={doc_id}. Call list_documents to see valid ids."
    focus_txt = f", focusing on: {focus}" if focus else ""

    groups: list[str] = []
    current = ""
    for c in chunks:
        if current and len(current) + len(c.text) > SUMMARY_GROUP_CHARS:
            groups.append(current)
            current = ""
        current += c.text + "\n\n"
    groups.append(current)

    def summarize(text: str, words: int) -> str:
        prompt = SUMMARIZE_PROMPT.format(focus=focus_txt, words=words, text=text)
        return llm.chat([{"role": "user", "content": prompt}], **llm.sampling())

    if len(groups) == 1:
        summary = summarize(groups[0], 250)
    else:
        partials = [summarize(g, 150) for g in groups]
        summary = summarize("\n\n".join(partials), 300)

    n = ctx.registry.register(Hit(chunks[0], score=1.0))
    return f"Summary of {chunks[0].doc_name} (cite as [{n}]):\n{summary}"


# ---------------------------------------------------------------- registry

@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[..., str]


TOOLS: list[ToolSpec] = [
    ToolSpec(
        "search_documents",
        "Hybrid (semantic + keyword) search over the user's documents. Returns numbered passages to cite.",
        SearchArgs,
        search_documents,
    ),
    ToolSpec(
        "list_documents",
        "List all uploaded documents with their doc_id, name, and size.",
        ListArgs,
        list_documents,
    ),
    ToolSpec(
        "summarize_document",
        "Summarize a whole document (optionally focused on a topic). Use for overview questions.",
        SummarizeArgs,
        summarize_document,
    ),
]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def openai_tool_schemas() -> list[dict[str, Any]]:
    schemas = []
    for t in TOOLS:
        params = t.args_model.model_json_schema()
        params.pop("title", None)
        schemas.append(
            {
                "type": "function",
                "function": {"name": t.name, "description": t.description, "parameters": params},
            }
        )
    return schemas


def run_tool(ctx: ToolContext, name: str, arguments: str | dict) -> str:
    """Validate arguments and execute a tool. Errors are returned to the model as text
    so it can recover (e.g. retry with a valid doc_id) instead of crashing the turn."""
    spec = TOOLS_BY_NAME.get(name)
    if spec is None:
        return f"Error: unknown tool '{name}'."
    try:
        raw = json.loads(arguments or "{}") if isinstance(arguments, str) else arguments
        args = spec.args_model.model_validate(raw)
        return spec.fn(ctx, **args.model_dump())
    except Exception as e:  # noqa: BLE001 - surfaced to the model on purpose
        return f"Error running {name}: {e}"


def summarize_result(name: str, result: str) -> str:
    """Short human-readable description of a tool result for the UI's step trace."""
    if result.startswith("Error"):
        return result[:200]
    if name == "search_documents":
        n = result.count("\n[") + (1 if result.startswith("[") else 0)
        return f"{n} passages" if result.startswith("[") else "no matches"
    if name == "list_documents":
        return f"{result.count('- ')} documents"
    return result.split("\n", 1)[0][:120]
