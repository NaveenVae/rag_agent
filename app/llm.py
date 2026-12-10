"""Thin wrapper around the OpenAI SDK: chat, streaming chat, and embeddings."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, AsyncIterator

from openai import AsyncOpenAI, OpenAI

from app.config import get_settings

EMBED_BATCH = 128


@lru_cache
def client() -> OpenAI:
    s = get_settings()
    return OpenAI(api_key=s.openai_api_key or None, base_url=s.openai_base_url or None)


@lru_cache
def async_client() -> AsyncOpenAI:
    s = get_settings()
    return AsyncOpenAI(api_key=s.openai_api_key or None, base_url=s.openai_base_url or None)


@lru_cache
def embed_client() -> OpenAI:
    """Embeddings may live on a different endpoint than chat (e.g. chat on Azure,
    embeddings on OpenAI). Falls back to the chat client's settings."""
    s = get_settings()
    if not s.embedding_api_key and not s.embedding_base_url:
        return client()
    return OpenAI(
        api_key=s.embedding_api_key or s.openai_api_key or None,
        base_url=s.embedding_base_url or (None if s.embedding_api_key else s.openai_base_url) or None,
    )


def sampling() -> dict[str, Any]:
    """Sampling kwargs for chat calls. Unset settings are omitted so the model's defaults apply."""
    s = get_settings()
    kwargs: dict[str, Any] = {}
    if s.chat_temperature is not None:
        kwargs["temperature"] = s.chat_temperature
    if s.chat_reasoning_effort is not None:
        kwargs["reasoning_effort"] = s.chat_reasoning_effort
    return kwargs


def embed(texts: list[str]) -> list[list[float]]:
    """Embed texts in batches. Returns one vector per input, in order."""
    model = get_settings().embedding_model
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = [t.replace("\n", " ") for t in texts[i : i + EMBED_BATCH]]
        resp = embed_client().embeddings.create(model=model, input=batch)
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
