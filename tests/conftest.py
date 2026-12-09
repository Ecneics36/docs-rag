import hashlib
import re
from collections.abc import Iterator

import numpy as np
import pytest

from docs_rag.config import Settings
from docs_rag.service import RagService
from docs_rag.store import Store


class FakeLLM:
    """Deterministic stand-in for Ollama: bag-of-words embeddings, canned chat."""

    DIM = 256

    def __init__(self, embed_model: str = "fake-embed"):
        self.embed_model = embed_model
        self.chat_calls: list[list[dict]] = []
        self.embedded: list[str] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.embedded.extend(texts)
        out = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1
        return out

    def chat(self, messages: list[dict]) -> str:
        self.chat_calls.append(messages)
        return "The answer is 42 [1]."

    def chat_stream(self, messages: list[dict]) -> Iterator[str]:
        self.chat_calls.append(messages)
        yield from ["The answer ", "is 42 [1]."]

    def status(self) -> dict:
        return {"reachable": True, "missing_models": []}


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        chunk_size=200,
        chunk_overlap=40,
        top_k=3,
        max_upload_mb=1,
        embed_document_prefix="",
        embed_query_prefix="",
    )


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def service(settings, llm) -> Iterator[RagService]:
    store = Store(settings.db_path)
    yield RagService(settings, store, llm)
    store.close()
