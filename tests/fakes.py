"""A scripted stand-in for the OpenAI streaming chat API."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS


def _chunk(content=None, tool_calls=None):
    return NS(choices=[NS(delta=NS(content=content, tool_calls=tool_calls))])


def tool_call_turn(*calls: tuple[str, dict]) -> list:
    """Stream for an assistant turn that calls tools. Arguments are split into
    fragments to exercise the agent's reassembly logic."""
    chunks = []
    for i, (name, args) in enumerate(calls):
        raw = json.dumps(args)
        mid = len(raw) // 2
        chunks.append(_chunk(tool_calls=[NS(index=i, id=f"call_{i}", function=NS(name=name, arguments=""))]))
        chunks.append(_chunk(tool_calls=[NS(index=i, id=None, function=NS(name=None, arguments=raw[:mid]))]))
        chunks.append(_chunk(tool_calls=[NS(index=i, id=None, function=NS(name=None, arguments=raw[mid:]))]))
    return chunks


def text_turn(text: str) -> list:
    return [_chunk(content=w + " ") for w in text.split(" ")]


class ScriptedLLM:
    """Replays one scripted turn per call and records the requests it received."""

    def __init__(self, *turns: list):
        self.turns = list(turns)
        self.requests: list[dict] = []

    async def __call__(self, messages, **kwargs):
        self.requests.append({"messages": [dict(m) for m in messages], **kwargs})
        for chunk in self.turns.pop(0):
            yield chunk
