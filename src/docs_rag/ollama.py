"""Client for a local Ollama server: embeddings and chat."""

import json
from collections.abc import Iterator
from typing import Protocol

import httpx
import numpy as np

Message = dict[str, str]


class LLMError(RuntimeError):
    """The model backend is unreachable or refused the request."""


class LLM(Protocol):
    """What the RAG service needs from a model backend."""

    embed_model: str

    def embed(self, texts: list[str]) -> np.ndarray: ...

    def chat(self, messages: list[Message]) -> str: ...

    def chat_stream(self, messages: list[Message]) -> Iterator[str]: ...

    def status(self) -> dict: ...


class OllamaClient:
    _EMBED_BATCH = 32

    def __init__(self, base_url: str, chat_model: str, embed_model: str, timeout_s: float = 300):
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.embed_model = embed_model
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout_s)

    def close(self) -> None:
        self._http.close()

    def _fail(self, exc: Exception, model: str) -> LLMError:
        if isinstance(exc, httpx.HTTPStatusError):
            if exc.response.status_code == 404:
                return LLMError(
                    f"Ollama does not have the model '{model}'. Run: ollama pull {model}"
                )
            return LLMError(f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}")
        if isinstance(exc, httpx.TimeoutException):
            return LLMError(f"Ollama at {self.base_url} timed out")
        return LLMError(f"Cannot reach Ollama at {self.base_url}. Is it running? ({exc})")

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._EMBED_BATCH):
            batch = texts[start : start + self._EMBED_BATCH]
            try:
                response = self._http.post(
                    "/api/embed", json={"model": self.embed_model, "input": batch}
                )
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise self._fail(exc, self.embed_model) from exc
            embeddings = response.json().get("embeddings") or []
            if len(embeddings) != len(batch):
                raise LLMError(
                    f"Ollama returned {len(embeddings)} embeddings for {len(batch)} texts"
                )
            vectors.extend(embeddings)
        return np.asarray(vectors, dtype=np.float32)

    def _chat_body(self, messages: list[Message], stream: bool) -> dict:
        return {
            "model": self.chat_model,
            "messages": messages,
            "stream": stream,
            "options": {"temperature": 0.2},
        }

    def chat(self, messages: list[Message]) -> str:
        try:
            response = self._http.post("/api/chat", json=self._chat_body(messages, stream=False))
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise self._fail(exc, self.chat_model) from exc
        return response.json()["message"]["content"]

    def chat_stream(self, messages: list[Message]) -> Iterator[str]:
        try:
            with self._http.stream(
                "POST", "/api/chat", json=self._chat_body(messages, stream=True)
            ) as response:
                if response.is_error:
                    response.read()
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if event.get("error"):
                        raise LLMError(f"Ollama error: {event['error']}")
                    text = event.get("message", {}).get("content", "")
                    if text:
                        yield text
        except httpx.HTTPError as exc:
            raise self._fail(exc, self.chat_model) from exc

    def status(self) -> dict:
        """Whether Ollama is reachable and which of the two configured models are missing."""
        try:
            response = self._http.get("/api/tags", timeout=5)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            return {"reachable": False, "error": str(self._fail(exc, "")), "missing_models": []}
        installed = {m.get("name", "") for m in response.json().get("models", [])}

        def has(model: str) -> bool:
            return model in installed or (":" not in model and f"{model}:latest" in installed)

        missing = [m for m in (self.chat_model, self.embed_model) if not has(m)]
        return {"reachable": True, "missing_models": missing}
