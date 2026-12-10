"""The chat models a question can be answered with, and how to reach each one.

Two providers cover everything: `ollama` (models run by the local Ollama server,
including its `:cloud` models, which Ollama forwards to ollama.com) and `openai`
(any OpenAI-compatible chat API, local or hosted). Embeddings are not selectable
here: the index is tied to the embedding model that built it.
"""

import json
import os
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal, Protocol
from urllib.parse import urlsplit

import httpx
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from .ollama import ChatEvent, LLMError, Message, OllamaClient

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
_OLLAMA_CLOUD_SUFFIXES = (":cloud", "-cloud")


class UnknownModel(ValueError):
    """No chat model with that id is configured."""


class ModelsFileError(ValueError):
    """The models file is malformed."""


class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    provider: Literal["ollama", "openai"]
    model: str
    label: str | None = None
    base_url: str | None = None  # required for `openai`; for `ollama` the server's URL
    api_key_env: str | None = None  # name of the variable holding the key, never the key
    think: bool = False  # `ollama` only: let a reasoning model think before answering

    @model_validator(mode="after")
    def _openai_needs_base_url(self) -> "ModelSpec":
        if self.provider == "openai" and not self.base_url:
            raise ValueError(f"model '{self.id}': provider 'openai' needs a base_url")
        return self

    @property
    def is_ollama_cloud(self) -> bool:
        return self.provider == "ollama" and self.model.endswith(_OLLAMA_CLOUD_SUFFIXES)

    @property
    def destination(self) -> str | None:
        """The outside host that receives the question and document excerpts, or None
        when the model runs on this machine. Derived from the configuration, so a
        hosted model cannot be mislabelled as local."""
        if self.is_ollama_cloud:
            return "ollama.com"
        host = urlsplit(self.base_url or "").hostname
        return None if host is None or host in _LOCAL_HOSTS else host

    def unavailable_reason(self) -> str | None:
        if self.api_key_env and not read_secret(self.api_key_env):
            return f"Set {self.api_key_env} in .env to use this model"
        return None


def read_secret(name: str) -> str | None:
    """An API key from the environment, or from .env in the working directory."""
    return os.environ.get(name) or dotenv_values(".env").get(name) or None


class ChatBackend(Protocol):
    def structured(self, messages: list[Message], schema: dict) -> dict:
        """A reply constrained to a JSON schema, parsed. Raises ValueError if it is not JSON."""
        ...

    def chat_events(
        self, messages: list[Message], think: bool | None = None
    ) -> Iterator[ChatEvent]:
        """Stream the reply. `think` asks a reasoning model to think first (None means
        the model's configured default); it is ignored by models that cannot."""
        ...

    def can_think(self) -> bool: ...


class OllamaChat:
    def __init__(
        self, client: OllamaClient, model: str, think: bool = False, siblings: list[str] = ()
    ):
        self._client = client
        self._model = model
        self._think = think
        self._siblings = list(siblings)  # the other local chat models, unloaded before use

    def structured(self, messages: list[Message], schema: dict) -> dict:
        self._client.unload_others(self._model, self._siblings)
        return self._client.chat_json(self._model, messages, schema)

    def can_think(self) -> bool:
        return self._client.can_think(self._model)

    def chat_events(
        self, messages: list[Message], think: bool | None = None
    ) -> Iterator[ChatEvent]:
        self._client.unload_others(self._model, self._siblings)
        wanted = self._think if think is None else think
        return self._client.chat_events(self._model, messages, wanted and self.can_think())


class OpenAIChat:
    """Chat over the OpenAI-compatible `/chat/completions` API."""

    def __init__(
        self,
        spec: ModelSpec,
        timeout_s: float = 300,
        transport: httpx.BaseTransport | None = None,
    ):
        self._spec = spec
        self._host = urlsplit(spec.base_url or "").hostname or spec.base_url
        self._http = httpx.Client(
            base_url=(spec.base_url or "").rstrip("/"), timeout=timeout_s, transport=transport
        )

    def close(self) -> None:
        self._http.close()

    def _headers(self) -> dict[str, str]:
        if not self._spec.api_key_env:
            return {}
        key = read_secret(self._spec.api_key_env)
        if not key:
            raise LLMError(f"{self._spec.unavailable_reason()}.")
        return {"Authorization": f"Bearer {key}"}

    def _body(self, messages: list[Message], stream: bool) -> dict:
        return {
            "model": self._spec.model,
            "messages": messages,
            "stream": stream,
            "temperature": 0.2,
        }

    def _fail(self, exc: Exception) -> LLMError:
        if isinstance(exc, httpx.HTTPStatusError):
            code = exc.response.status_code
            if code in (401, 403):
                return LLMError(
                    f"{self._host} rejected the API key in {self._spec.api_key_env or 'use'}."
                )
            if code == 404:
                return LLMError(
                    f"{self._host} has no model '{self._spec.model}' at {self._spec.base_url}."
                )
            return LLMError(f"{self._host} returned HTTP {code}: {exc.response.text[:300]}")
        if isinstance(exc, httpx.TimeoutException):
            return LLMError(f"{self._host} timed out")
        return LLMError(f"Cannot reach {self._host}. ({exc})")

    def structured(self, messages: list[Message], schema: dict) -> dict:
        headers = self._headers()
        body = self._body(messages, False) | {
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": schema},
            },
        }
        try:
            response = self._http.post("/chat/completions", json=body, headers=headers)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise self._fail(exc) from exc
        return json.loads(response.json()["choices"][0]["message"]["content"] or "")

    def can_think(self) -> bool:
        return False  # not controllable over this API; reasoning is shown if it is sent

    def chat_events(
        self, messages: list[Message], think: bool | None = None
    ) -> Iterator[ChatEvent]:
        headers = self._headers()
        try:
            with self._http.stream(
                "POST", "/chat/completions", json=self._body(messages, True), headers=headers
            ) as response:
                if response.is_error:
                    response.read()
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise LLMError(f"{self._host} error: {event['error']}")
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("reasoning_content"):
                            yield ChatEvent("thinking", delta["reasoning_content"])
                        if delta.get("content"):
                            yield ChatEvent("text", delta["content"])
        except httpx.HTTPError as exc:
            raise self._fail(exc) from exc


BackendFactory = Callable[[ModelSpec], ChatBackend]


class ModelRegistry:
    def __init__(self, specs: list[ModelSpec], default: str, factory: BackendFactory):
        self._specs = {spec.id: spec for spec in specs}
        if len(self._specs) != len(specs):
            raise ModelsFileError("two chat models share the same id")
        if default not in self._specs:
            raise ModelsFileError(f"default chat model '{default}' is not configured")
        self.default = default
        self._factory = factory
        self._backends: dict[str, ChatBackend] = {}

    def spec(self, model_id: str | None = None) -> ModelSpec:
        model_id = model_id or self.default
        try:
            return self._specs[model_id]
        except KeyError:
            known = ", ".join(self._specs)
            raise UnknownModel(f"unknown model '{model_id}' (configured: {known})") from None

    def get(self, model_id: str | None = None) -> tuple[ModelSpec, ChatBackend]:
        spec = self.spec(model_id)
        if spec.id not in self._backends:
            self._backends[spec.id] = self._factory(spec)
        return spec, self._backends[spec.id]

    def describe(self) -> list[dict]:
        return [
            {
                "id": spec.id,
                "label": spec.label or spec.id,
                "default": spec.id == self.default,
                "destination": spec.destination,
                "unavailable_reason": spec.unavailable_reason(),
                "can_think": self.get(spec.id)[1].can_think(),
            }
            for spec in self._specs.values()
        ]

    def close(self) -> None:
        for backend in self._backends.values():
            close = getattr(backend, "close", None)
            if close:
                close()


def load_specs(models_file: Path, chat_model: str, ollama_url: str) -> tuple[list[ModelSpec], str]:
    """Chat models from the models file, plus the default one's id.

    `chat_model` (RAG_CHAT_MODEL) names the default: an id from the file, or, when
    it matches none, an Ollama model that is added to the list.
    """
    specs: list[ModelSpec] = []
    if models_file.is_file():
        try:
            entries = tomllib.loads(models_file.read_text()).get("model", [])
            specs = [ModelSpec(**entry) for entry in entries]
        except (tomllib.TOMLDecodeError, ValidationError, TypeError) as exc:
            raise ModelsFileError(f"{models_file}: {exc}") from exc
    if chat_model not in {spec.id for spec in specs}:
        specs.insert(0, ModelSpec(id=chat_model, provider="ollama", model=chat_model))
    specs = [
        spec.model_copy(update={"base_url": ollama_url}) if spec.provider == "ollama" else spec
        for spec in specs
    ]
    return specs, chat_model


def build_registry(
    models_file: Path, chat_model: str, ollama: OllamaClient, timeout_s: float
) -> ModelRegistry:
    specs, default = load_specs(models_file, chat_model, ollama.base_url)
    local_ollama = [s.model for s in specs if s.provider == "ollama" and not s.is_ollama_cloud]

    def factory(spec: ModelSpec) -> ChatBackend:
        if spec.provider == "ollama":
            siblings = [m for m in local_ollama if m != spec.model]
            return OllamaChat(ollama, spec.model, spec.think, siblings)
        return OpenAIChat(spec, timeout_s)

    return ModelRegistry(specs, default, factory)
