import hashlib
import re
from collections.abc import Iterator

import numpy as np
import pytest

from docs_rag.config import Settings
from docs_rag.models import ModelRegistry, ModelSpec
from docs_rag.ollama import ChatEvent
from docs_rag.service import RagService
from docs_rag.store import Store

HOSTED_KEY_ENV = "DOCS_RAG_TEST_HOSTED_KEY"


class FakeEmbedder:
    """Deterministic stand-in for Ollama embeddings: hashed bag of words."""

    DIM = 256

    def __init__(self, embed_model: str = "fake-embed"):
        self.embed_model = embed_model
        self.embedded: list[str] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.embedded.extend(texts)
        out = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1
        return out

    def status(self, models: list[str]) -> dict:
        self.status_models = models
        return {"reachable": True, "missing_models": []}

    def close(self) -> None:
        pass


class FakeChat:
    def __init__(self, reply: str = "The answer is 42 [1].", plan: dict | Exception | None = None):
        self.reply = reply
        self.plan = {"about_files": False} if plan is None else plan
        self.calls: list[list[dict]] = []
        self.plan_calls: list[list[dict]] = []
        self.thoughts: list[str] = []
        self.think_calls: list[bool | None] = []

    def structured(self, messages: list[dict], schema: dict) -> dict:
        self.plan_calls.append(messages)
        assert schema["properties"]["about_files"]["type"] == "boolean"
        if isinstance(self.plan, Exception):
            raise self.plan
        return self.plan

    def can_think(self) -> bool:
        return bool(self.thoughts)

    def chat_events(self, messages: list[dict], think: bool | None = None) -> Iterator[ChatEvent]:
        self.calls.append(messages)
        self.think_calls.append(think)
        if think:
            yield from (ChatEvent("thinking", t, 0.5) for t in self.thoughts)
        half = len(self.reply) // 2
        yield ChatEvent("text", self.reply[:half], 0.9)
        yield ChatEvent("text", self.reply[half:], 0.25)
        yield ChatEvent("stats", stats={"prompt_tokens": 100, "output_tokens": 2})


SPECS = [
    ModelSpec(
        id="small",
        label="Small",
        provider="ollama",
        model="small",
        base_url="http://localhost:11434",
    ),
    ModelSpec(
        id="hosted",
        label="Hosted",
        provider="openai",
        model="big",
        base_url="https://api.example.com/v1",
        api_key_env=HOSTED_KEY_ENV,
    ),
]


def make_registry(chats: dict[str, FakeChat]) -> ModelRegistry:
    return ModelRegistry(SPECS, "small", lambda spec: chats[spec.id])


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
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def chats() -> dict[str, FakeChat]:
    return {"small": FakeChat(), "hosted": FakeChat("Hosted says 42 [1].")}


@pytest.fixture
def service(settings, embedder, chats) -> Iterator[RagService]:
    store = Store(settings.db_path)
    yield RagService(settings, store, embedder, make_registry(chats))
    store.close()
