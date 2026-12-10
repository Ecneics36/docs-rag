from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings, read from RAG_* environment variables or a .env file."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    ollama_url: str = "http://localhost:11434"
    # Default chat model: an id from the models file, or else an Ollama model name.
    chat_model: str = "llama3.2"
    models_file: Path = Path("models.toml")
    embed_model: str = "nomic-embed-text"
    embed_document_prefix: str = "search_document: "
    embed_query_prefix: str = "search_query: "

    data_dir: Path = Path("data")

    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=150, ge=0)
    top_k: int = Field(default=5, ge=1, le=50)
    # Context window requested from Ollama chat models, in tokens. It must hold top_k
    # chunks plus the answer; larger values cost memory.
    num_ctx: int = Field(default=8192, ge=2048)

    max_upload_mb: int = Field(default=50, ge=1)
    request_timeout_s: float = Field(default=300, gt=0)

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE")
        return self

    @property
    def db_path(self) -> Path:
        return self.data_dir / "index.sqlite3"
