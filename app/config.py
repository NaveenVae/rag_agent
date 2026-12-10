"""Application settings, loaded from environment variables / .env."""
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    # Any OpenAI-compatible endpoint, e.g. Azure: https://<resource>.services.ai.azure.com/openai/v1
    openai_base_url: str | None = None
    chat_model: str = "gpt-4o-mini"  # on Azure, the deployment name
    # 0 keeps answers repeatable. Some models (e.g. reasoning models) only accept
    # their default; set CHAT_TEMPERATURE=default to omit the parameter.
    chat_temperature: float | None = 0.0
    # Reasoning models only. Some (e.g. on Azure) reject tool calls on
    # /chat/completions unless this is "none". Unset means don't send it.
    chat_reasoning_effort: str | None = None
    embedding_model: str = "text-embedding-3-small"
    # Optional separate endpoint for embeddings; empty means reuse the chat key / URL.
    embedding_api_key: str = ""
    embedding_base_url: str | None = None

    chunk_size: int = 800  # characters
    chunk_overlap: int = 120
    top_k: int = 5
    candidate_k: int = 20  # candidates fetched from each retriever before fusion
    agent_max_steps: int = 6

    data_dir: Path = Path("data")

    @field_validator("chat_temperature", mode="before")
    @classmethod
    def _default_temperature(cls, v: object) -> object:
        return None if isinstance(v, str) and v.strip().lower() in ("", "default", "none") else v

    @field_validator("chat_reasoning_effort", mode="before")
    @classmethod
    def _default_effort(cls, v: object) -> object:
        # "none" is a real value here (no reasoning), so only blank/"default" mean unset.
        return None if isinstance(v, str) and v.strip().lower() in ("", "default") else v

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def bm25_path(self) -> Path:
        return self.data_dir / "bm25.json"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"


@lru_cache
def get_settings() -> Settings:
    return Settings()
