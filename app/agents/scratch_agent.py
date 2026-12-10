"""A tool-calling agent written from scratch on top of the raw OpenAI API.

The whole "agent" is this loop:

    messages = [system, ...history, user]
    repeat up to max_steps:
        response = model(messages, tools)           # streamed
        if response has no tool calls: done          # it's the final answer
        messages += [response]                       # assistant turn with tool_calls
        for each tool call:
            messages += [tool result]                # role="tool", tool_call_id=...

On the last allowed step we pass tool_choice="none", which forces the model to
answer with what it has instead of looping forever.
"""
from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator

from app import llm
from app.agents.base import Event, history_messages
from app.agents.prompts import AGENT_SYSTEM_PROMPT
from app.agents.tools import ToolContext, openai_tool_schemas, run_tool, summarize_result
from app.config import get_settings
from app.retrieval.hybrid import HybridRetriever


class ScratchAgent:
    name = "scratch"

    def __init__(self, retriever: HybridRetriever, max_steps: int | None = None):
        self.retriever = retriever
        self.max_steps = max_steps or get_settings().agent_max_steps

    async def astream(self, question: str, history: list[dict] | None = None) -> AsyncIterator[Event]:
        ctx = ToolContext(self.retriever)
        tools = openai_tool_schemas()
        messages: list[dict] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            *history_messages(history),
            {"role": "user", "content": question},
        ]
        answer = ""

        for step in range(self.max_steps):
            last_step = step == self.max_steps - 1
            content = ""
            # Tool calls arrive as fragments spread over many chunks, keyed by index.
            calls: dict[int, dict] = {}

            async for chunk in llm.achat_stream(
                messages,
                tools=tools,
                tool_choice="none" if last_step else "auto",
                **llm.sampling(),
            ):
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    content += delta.content
                    yield {"type": "token", "text": delta.content}
                for tc in delta.tool_calls or []:
                    call = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        call["id"] = tc.id
                    if tc.function and tc.function.name:
                        call["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        call["arguments"] += tc.function.arguments

            answer += content
            if not calls:
                break  # no tool calls -> this was the final answer

            ordered = [calls[i] for i in sorted(calls)]
            messages.append(
                {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"]},
                        }
                        for c in ordered
                    ],
                }
            )
            for c in ordered:
                yield {"type": "tool_call", "name": c["name"], "args": _parse_args(c["arguments"])}
                # Tools do blocking I/O (embeddings, Chroma) -> run off the event loop.
                result = await asyncio.to_thread(run_tool, ctx, c["name"], c["arguments"])
                yield {"type": "tool_result", "name": c["name"], "summary": summarize_result(c["name"], result)}
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})

        yield {"type": "citations", "citations": ctx.registry.cited_in(answer)}
        yield {"type": "done"}


def _parse_args(arguments: str) -> dict:
    try:
        return json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {"_raw": arguments}
