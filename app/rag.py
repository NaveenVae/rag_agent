"""Baseline (non-agentic) RAG: retrieve once, stuff the context, answer.

This is the reference point the agents are compared against in eval/.
"""
from __future__ import annotations

from typing import AsyncIterator

from app import llm
from app.agents.base import Event, history_messages
from app.agents.citations import CitationRegistry, format_hits
from app.agents.prompts import RAG_SYSTEM_PROMPT
from app.retrieval.hybrid import HybridRetriever


class BasicRAG:
    name = "rag"

    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever

    async def astream(self, question: str, history: list[dict] | None = None) -> AsyncIterator[Event]:
        registry = CitationRegistry()
        yield {"type": "tool_call", "name": "search_documents", "args": {"query": question}}
        hits = self.retriever.search(question)
        context = format_hits(hits, registry)
        yield {"type": "tool_result", "name": "search_documents", "summary": f"{len(hits)} passages"}

        messages = [
            {"role": "system", "content": RAG_SYSTEM_PROMPT.format(context=context)},
            *history_messages(history),
            {"role": "user", "content": question},
        ]
        answer = ""
        async for chunk in llm.achat_stream(messages, **llm.sampling()):
            if chunk.choices and (delta := chunk.choices[0].delta.content):
                answer += delta
                yield {"type": "token", "text": delta}
        yield {"type": "citations", "citations": registry.cited_in(answer)}
        yield {"type": "done"}
