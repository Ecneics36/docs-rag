"""Client for an Ollama server: embeddings, chat, and model status."""

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import httpx
import numpy as np

Message = dict[str, str]


class LLMError(RuntimeError):
    """A model backend is unreachable, misconfigured, or refused the request."""


@dataclass(frozen=True)
class ChatEvent:
    """One piece of a streamed reply.

    kind "thinking": text of the model's own reasoning, for models that expose it.
    kind "text":     text of the answer.
    kind "stats":    final counts from the backend (`stats`).
    `probability` is how likely the model rated the token it just produced, when the
    backend reports it.
    """

    kind: str
    text: str = ""
    probability: float | None = None
    stats: dict | None = None


class Embedder(Protocol):
    """What the RAG service needs to turn text into vectors."""

    embed_model: str

    def embed(self, texts: list[str]) -> np.ndarray: ...

    def status(self, models: list[str]) -> dict: ...

    def close(self) -> None: ...


class OllamaClient:
    _EMBED_BATCH = 32

    def __init__(
        self, base_url: str, embed_model: str, timeout_s: float = 300, num_ctx: int = 8192
    ):
        self.base_url = base_url.rstrip("/")
        self.embed_model = embed_model
        self.num_ctx = num_ctx
        self._capabilities: dict[str, frozenset[str]] = {}
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout_s)

    def close(self) -> None:
        self._http.close()

    def _fail(self, exc: Exception, model: str) -> LLMError:
        if isinstance(exc, httpx.HTTPStatusError):
            if exc.response.status_code == 404:
                return LLMError(
                    f"Ollama does not have the model '{model}'. Run: ollama pull {model}"
                )
            if exc.response.status_code == 401:
                return LLMError(
                    f"Ollama is not signed in for the cloud model '{model}'. Run: ollama signin"
                )
            return LLMError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text[:300]}"
            )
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

    @staticmethod
    def _same_model(a: str, b: str) -> bool:
        return a == b or f"{a}:latest" == b or a == f"{b}:latest"

    def unload_others(self, keep: str, candidates: list[str]) -> list[str]:
        """Unload any of `candidates` that is in memory, except `keep`.

        Ollama keeps a model loaded for minutes after use. Switching between large
        chat models would otherwise hold several in memory at once and push the
        machine into swap. Best effort: a failure here never blocks the question.
        """
        unloaded: list[str] = []
        try:
            response = self._http.get("/api/ps", timeout=5)
            response.raise_for_status()
            loaded = [m.get("name", "") for m in response.json().get("models", [])]
            for name in loaded:
                if self._same_model(name, keep):
                    continue
                if any(self._same_model(name, c) for c in candidates):
                    self._http.post(
                        "/api/generate", json={"model": name, "keep_alive": 0}, timeout=30
                    ).raise_for_status()
                    unloaded.append(name)
        except httpx.HTTPError:
            pass
        return unloaded

    def _chat_body(self, model: str, messages: list[Message], stream: bool, think: bool) -> dict:
        return {
            "model": model,
            "messages": messages,
            "stream": stream,
            # Reasoning models think by default; the hidden reasoning can take minutes
            # for an answer that is a lookup in the excerpts.
            "think": think,
            # A context sized for the prompt (a handful of excerpts), not the server's
            # default, which can cost several GB of memory per loaded model.
            "options": {"temperature": 0.2, "num_ctx": self.num_ctx},
        }

    def chat_json(self, model: str, messages: list[Message], schema: dict) -> dict:
        """One reply constrained to `schema` (Ollama structured output), parsed."""
        body = self._chat_body(model, messages, stream=False, think=False)
        body["format"] = schema
        body["options"] = {**body["options"], "temperature": 0}
        try:
            response = self._http.post("/api/chat", json=body)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise self._fail(exc, model) from exc
        return json.loads(response.json()["message"]["content"])

    def can_think(self, model: str) -> bool:
        """Whether Ollama lists `model` as able to stream its reasoning."""
        if model not in self._capabilities:
            try:
                response = self._http.post("/api/show", json={"model": model}, timeout=10)
                response.raise_for_status()
            except httpx.HTTPError:
                return False  # not cached: Ollama may just not be up yet
            self._capabilities[model] = frozenset(response.json().get("capabilities") or [])
        return "thinking" in self._capabilities[model]

    @staticmethod
    def _probability(event: dict) -> float | None:
        logprobs = event.get("logprobs") or []
        logprob = logprobs[0].get("logprob") if logprobs else None
        return None if logprob is None else round(math.exp(min(0.0, logprob)), 3)

    def chat_events(
        self, model: str, messages: list[Message], think: bool = False
    ) -> Iterator[ChatEvent]:
        body = self._chat_body(model, messages, True, think) | {"logprobs": True}
        try:
            with self._http.stream("POST", "/api/chat", json=body) as response:
                if response.is_error:
                    response.read()
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if event.get("error"):
                        raise LLMError(f"Ollama error: {event['error']}")
                    message = event.get("message", {})
                    probability = self._probability(event)
                    if message.get("thinking"):
                        yield ChatEvent("thinking", message["thinking"], probability)
                    if message.get("content"):
                        yield ChatEvent("text", message["content"], probability)
                    if event.get("done"):
                        seconds = event.get("eval_duration", 0) / 1e9
                        yield ChatEvent(
                            "stats",
                            stats={
                                "prompt_tokens": event.get("prompt_eval_count"),
                                "output_tokens": event.get("eval_count"),
                                "generation_seconds": round(seconds, 2) if seconds else None,
                                "load_seconds": round(event.get("load_duration", 0) / 1e9, 2),
                            },
                        )
        except httpx.HTTPError as exc:
            raise self._fail(exc, model) from exc

    def status(self, models: list[str]) -> dict:
        """Whether Ollama is reachable and which of `models` are not pulled."""
        try:
            response = self._http.get("/api/tags", timeout=5)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            return {"reachable": False, "error": str(self._fail(exc, "")), "missing_models": []}
        installed = {m.get("name", "") for m in response.json().get("models", [])}

        def has(model: str) -> bool:
            return model in installed or (":" not in model and f"{model}:latest" in installed)

        return {"reachable": True, "missing_models": [m for m in models if not has(m)]}
