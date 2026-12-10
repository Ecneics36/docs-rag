import json

import httpx
import pytest

from docs_rag.models import (
    ModelsFileError,
    ModelSpec,
    OpenAIChat,
    UnknownModel,
    build_registry,
    load_specs,
)
from docs_rag.ollama import LLMError, OllamaClient

KEY_ENV = "DOCS_RAG_TEST_KEY"
MESSAGES = [{"role": "user", "content": "hi"}]


def _spec(**overrides) -> ModelSpec:
    values = {
        "id": "q",
        "provider": "openai",
        "model": "qwen",
        "api_key_env": KEY_ENV,
        "base_url": "https://api.example.com/v1/",
    }
    return ModelSpec(**{**values, **overrides})


def _chat(handler, **overrides) -> OpenAIChat:
    return OpenAIChat(_spec(**overrides), transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(
    "spec,destination",
    [
        (_spec(), "api.example.com"),
        (_spec(base_url="http://localhost:1234/v1"), None),
        (_spec(base_url="http://127.0.0.1:8080/v1"), None),
        (
            ModelSpec(
                id="a", provider="ollama", model="llama3.2", base_url="http://localhost:11434"
            ),
            None,
        ),
        (
            ModelSpec(
                id="b",
                provider="ollama",
                model="minimax-m3:cloud",
                base_url="http://localhost:11434",
            ),
            "ollama.com",
        ),
        (
            ModelSpec(
                id="c", provider="ollama", model="llama3.2", base_url="http://gpu-box.lan:11434"
            ),
            "gpu-box.lan",
        ),
    ],
)
def test_destination_is_derived_from_where_the_model_runs(spec, destination):
    assert spec.destination == destination


def test_openai_chat_sends_key_model_and_messages(monkeypatch):
    monkeypatch.setenv(KEY_ENV, "secret")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    assert _chat(handler).chat(MESSAGES) == "hello"
    assert seen["url"] == "https://api.example.com/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["model"] == "qwen" and seen["body"]["messages"] == MESSAGES
    assert seen["body"]["stream"] is False


def test_openai_stream_yields_answer_text_only(monkeypatch):
    monkeypatch.setenv(KEY_ENV, "secret")
    events = [
        {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
        {"choices": [{"delta": {"reasoning_content": "thinking...", "content": None}}]},
        {"choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
        {"choices": [], "usage": {"total_tokens": 3}},
    ]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    assert list(_chat(handler).chat_stream(MESSAGES)) == ["Hel", "lo"]


def test_missing_key_fails_without_calling_the_api(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)

    def handler(request):
        raise AssertionError("must not be called")

    chat = _chat(handler)
    with pytest.raises(LLMError, match=KEY_ENV):
        chat.chat(MESSAGES)
    with pytest.raises(LLMError, match=KEY_ENV):
        list(chat.chat_stream(MESSAGES))


def test_local_openai_server_needs_no_key():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    chat = _chat(handler, api_key_env=None, base_url="http://localhost:1234/v1")
    assert chat.chat(MESSAGES) == "ok"


@pytest.mark.parametrize(
    "status,expected",
    [(401, "rejected the API key"), (404, "has no model 'qwen'"), (500, "HTTP 500")],
)
def test_api_errors_are_explained(monkeypatch, status, expected):
    monkeypatch.setenv(KEY_ENV, "secret")
    chat = _chat(lambda request: httpx.Response(status, text="boom"))
    with pytest.raises(LLMError, match=expected):
        chat.chat(MESSAGES)
    with pytest.raises(LLMError, match=expected):
        list(chat.chat_stream(MESSAGES))


MODELS_TOML = """
[[model]]
id = "llama3.2"
provider = "ollama"
model = "llama3.2"

[[model]]
id = "qwen"
label = "Qwen"
provider = "openai"
base_url = "https://api.example.com/v1"
model = "qwen-x"
api_key_env = "K"
"""


def test_load_specs_from_file(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text(MODELS_TOML)

    specs, default = load_specs(path, "qwen", "http://localhost:11434")
    assert default == "qwen"
    assert [(s.id, s.provider, s.base_url) for s in specs] == [
        ("llama3.2", "ollama", "http://localhost:11434"),
        ("qwen", "openai", "https://api.example.com/v1"),
    ]

    # A default that is not an id in the file is taken as an Ollama model name.
    specs, default = load_specs(path, "mistral", "http://localhost:11434")
    assert default == "mistral"
    assert [(s.id, s.provider, s.model) for s in specs][0] == ("mistral", "ollama", "mistral")
    assert len(specs) == 3


def test_no_models_file_means_just_the_default(tmp_path):
    specs, default = load_specs(tmp_path / "missing.toml", "llama3.2", "http://localhost:11434")
    assert [(s.id, s.provider) for s in specs] == [("llama3.2", "ollama")] and default == "llama3.2"


@pytest.mark.parametrize(
    "content",
    [
        "[[model]]\nid = 'x'\nprovider = 'openai'\nmodel = 'm'\n",  # no base_url
        "[[model]]\nid = 'x'\nprovider = 'bedrock'\nmodel = 'm'\n",
        "[[model]]\nid = 'x'\nprovider = 'ollama'\nmodel = 'm'\napi_key = 'sk-secret'\n",
        "[[model]\n",
    ],
)
def test_bad_models_file_is_reported(tmp_path, content):
    path = tmp_path / "models.toml"
    path.write_text(content)
    with pytest.raises(ModelsFileError, match="models.toml"):
        load_specs(path, "llama3.2", "http://localhost:11434")


def test_registry_rejects_duplicates_and_unknown_ids(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text(MODELS_TOML + MODELS_TOML)
    ollama = OllamaClient("http://localhost:11434", "embed")
    with pytest.raises(ModelsFileError, match="same id"):
        build_registry(path, "qwen", ollama, 10)

    path.write_text(MODELS_TOML)
    registry = build_registry(path, "llama3.2", ollama, 10)
    assert registry.spec().id == "llama3.2"
    with pytest.raises(UnknownModel, match="llama3.2, qwen"):
        registry.get("nope")
    registry.close()
    ollama.close()


def test_shipped_models_file_is_valid():
    from pathlib import Path

    path = Path(__file__).parent.parent / "models.toml"
    specs, _ = load_specs(path, "llama3.2", "http://localhost:11434")
    assert specs
    # The shipped list is local-only: nothing in it sends excerpts off this machine.
    assert [s.id for s in specs if s.destination] == []


@pytest.mark.parametrize("think", [False, True])
def test_ollama_thinking_is_off_unless_the_model_asks_for_it(tmp_path, think):
    path = tmp_path / "models.toml"
    path.write_text(
        f"[[model]]\nid = 'q'\nprovider = 'ollama'\nmodel = 'qwen'\nthink = {str(think).lower()}\n"
    )
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        bodies.append(json.loads(request.content))
        line = json.dumps({"message": {"content": "ok"}, "done": True})
        return httpx.Response(200, text=line + "\n")

    ollama = OllamaClient("http://localhost:11434", "embed")
    ollama._http = httpx.Client(base_url=ollama.base_url, transport=httpx.MockTransport(handler))
    _, backend = build_registry(path, "q", ollama, 10).get()

    assert backend.chat(MESSAGES) == "ok"
    assert list(backend.chat_stream(MESSAGES)) == ["ok"]
    assert [b["options"]["num_ctx"] for b in bodies] == [8192, 8192]
    assert [(b["model"], b["think"], b["stream"]) for b in bodies] == [
        ("qwen", think, False),
        ("qwen", think, True),
    ]


def test_switching_chat_models_unloads_the_other_ones_but_not_the_embedder(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text(
        "".join(
            f"[[model]]\nid = '{m}'\nprovider = 'ollama'\nmodel = '{m}'\n"
            for m in ("small", "big", "huge:27b")
        )
    )
    unloaded = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            names = ["big:latest", "huge:27b", "embed:latest", "someone-elses:latest"]
            return httpx.Response(200, json={"models": [{"name": n} for n in names]})
        body = json.loads(request.content)
        if request.url.path == "/api/generate":
            assert body["keep_alive"] == 0
            unloaded.append(body["model"])
            return httpx.Response(200, json={"done": True})
        return httpx.Response(200, json={"message": {"content": "ok"}})

    ollama = OllamaClient("http://localhost:11434", "embed")
    ollama._http = httpx.Client(base_url=ollama.base_url, transport=httpx.MockTransport(handler))
    registry = build_registry(path, "small", ollama, 10)

    assert registry.get("big")[1].chat(MESSAGES) == "ok"
    assert unloaded == ["huge:27b"]  # not itself, the embedder, or a model that is not ours


def test_unload_failure_does_not_block_the_answer():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(500)
        return httpx.Response(200, json={"message": {"content": "ok"}})

    ollama = OllamaClient("http://localhost:11434", "embed")
    ollama._http = httpx.Client(base_url=ollama.base_url, transport=httpx.MockTransport(handler))
    assert ollama.unload_others("a", ["b"]) == []
    assert ollama.chat("a", MESSAGES) == "ok"


def test_structured_output_requests_a_schema_from_both_providers(monkeypatch):
    monkeypatch.setenv(KEY_ENV, "secret")
    schema = {"type": "object", "properties": {"about_files": {"type": "boolean"}}}
    seen = {}

    def openai(request: httpx.Request) -> httpx.Response:
        seen["openai"] = json.loads(request.content)
        content = json.dumps({"about_files": True})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    assert _chat(openai).structured(MESSAGES, schema) == {"about_files": True}
    assert seen["openai"]["response_format"]["json_schema"]["schema"] == schema
    assert seen["openai"]["temperature"] == 0

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        seen["ollama"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": '{"about_files": false}'}})

    ollama = OllamaClient("http://localhost:11434", "embed")
    ollama._http = httpx.Client(
        base_url=ollama.base_url, transport=httpx.MockTransport(ollama_handler)
    )
    assert ollama.chat_json("m", MESSAGES, schema) == {"about_files": False}
    assert seen["ollama"]["format"] == schema and seen["ollama"]["think"] is False
    assert seen["ollama"]["stream"] is False and seen["ollama"]["options"]["temperature"] == 0
