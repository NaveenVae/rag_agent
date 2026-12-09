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


# ---------------------------------------------------------------- LangChain fake

from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, AIMessageChunk  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult  # noqa: E402


class ScriptedChatModel(BaseChatModel):
    """Replays scripted AIMessages; records tool_choice used for each call."""

    responses: list
    tool_choices: list = []
    pending_choice: str | None = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, tool_choice=None, **kwargs):
        model = self

        class Bound:
            async def ainvoke(self, messages, config=None):
                model.tool_choices.append(tool_choice or "auto")
                return await model.ainvoke(messages, config)

        return Bound()

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        msg: AIMessage = self.responses.pop(0)
        if msg.tool_calls:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[
                {"name": tc["name"], "args": json.dumps(tc["args"]), "id": tc["id"], "index": i}
                for i, tc in enumerate(msg.tool_calls)
            ]))
            return
        for word in msg.content.split(" "):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=word + " "))
            if run_manager:
                run_manager.on_llm_new_token(word + " ", chunk=chunk)
            yield chunk
