"""The interface every engine (baseline RAG, scratch agent, LangGraph agent) implements.

Engines stream a sequence of events:
  {"type": "tool_call",   "name": str, "args": dict}
  {"type": "tool_result", "name": str, "summary": str}
  {"type": "token",       "text": str}
  {"type": "citations",   "citations": [ {n, doc_id, doc_name, page, text, ...} ]}
  {"type": "error",       "message": str}
  {"type": "done"}
"""
from __future__ import annotations

from typing import Any, AsyncIterator, Protocol

from app.agents.citations import strip_citations

Event = dict[str, Any]


class AgentEngine(Protocol):
    name: str

    def astream(self, question: str, history: list[dict] | None = None) -> AsyncIterator[Event]: ...


def history_messages(history: list[dict] | None, max_turns: int = 6) -> list[dict]:
    """Prior user/assistant text turns, most recent last. Citation markers are
    stripped because [n] numbers are only meaningful within their own turn."""
    out = []
    for m in (history or [])[-max_turns * 2 :]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            out.append({"role": m["role"], "content": strip_citations(m["content"])})
    return out
