"""Thin wrapper around the OpenAI SDK: chat, streaming chat, and embeddings."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, AsyncIterator

from openai import AsyncOpenAI, OpenAI

from app.config import get_settings

EMBED_BATCH = 128


@lru_cache
def client() -> OpenAI:
    return OpenAI(api_key=get_settings().openai_api_key or None)


@lru_cache
def async_client() -> AsyncOpenAI:
    return AsyncOpenAI(api_key=get_settings().openai_api_key or None)


def embed(texts: list[str]) -> list[list[float]]:
    """Embed texts in batches. Returns one vector per input, in order."""
    model = get_settings().embedding_model
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = [t.replace("\n", " ") for t in texts[i : i + EMBED_BATCH]]
        resp = client().embeddings.create(model=model, input=batch)
        vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
    return vectors


def chat(messages: list[dict[str, Any]], **kwargs: Any) -> str:
    """Single non-streaming completion; returns the text content."""
    resp = client().chat.completions.create(
        model=kwargs.pop("model", get_settings().chat_model), messages=messages, **kwargs
    )
    return resp.choices[0].message.content or ""


async def achat_stream(messages: list[dict[str, Any]], **kwargs: Any) -> AsyncIterator[Any]:
    """Raw streaming chunks from the chat completions API (used by the scratch agent)."""
    stream = await async_client().chat.completions.create(
        model=kwargs.pop("model", get_settings().chat_model),
        messages=messages,
        stream=True,
        **kwargs,
    )
    async for chunk in stream:
        yield chunk
