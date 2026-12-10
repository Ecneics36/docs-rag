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


def _text(backend) -> str:
    return "".join(e.text for e in backend.chat_events(MESSAGES) if e.kind == "text")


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
        return httpx.Response(200, text='data: {"choices": [{"delta": {"content": "hello"}}]}\n\n')

    assert _text(_chat(handler)) == "hello"
    assert seen["url"] == "https://api.example.com/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["model"] == "qwen" and seen["body"]["messages"] == MESSAGES
    assert seen["body"]["stream"] is True


def test_openai_stream_separates_reasoning_from_the_answer(monkeypatch):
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

    events = list(_chat(handler).chat_events(MESSAGES))
    assert [(e.kind, e.text) for e in events] == [
        ("thinking", "thinking..."),
        ("text", "Hel"),
        ("text", "lo"),
    ]


def test_missing_key_fails_without_calling_the_api(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)

    def handler(request):
        raise AssertionError("must not be called")

    chat = _chat(handler)
    with pytest.raises(LLMError, match=KEY_ENV):
        chat.structured(MESSAGES, {})
    with pytest.raises(LLMError, match=KEY_ENV):
        _text(chat)


def test_local_openai_server_needs_no_key():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        return httpx.Response(200, text='data: {"choices": [{"delta": {"content": "ok"}}]}\n\n')

    chat = _chat(handler, api_key_env=None, base_url="http://localhost:1234/v1")
    assert _text(chat) == "ok"


@pytest.mark.parametrize(
    "status,expected",
    [(401, "rejected the API key"), (404, "has no model 'qwen'"), (500, "HTTP 500")],
)
def test_api_errors_are_explained(monkeypatch, status, expected):
    monkeypatch.setenv(KEY_ENV, "secret")
    chat = _chat(lambda request: httpx.Response(status, text="boom"))
    with pytest.raises(LLMError, match=expected):
        chat.structured(MESSAGES, {})
    with pytest.raises(LLMError, match=expected):
        _text(chat)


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


def _ollama_backend(tmp_path, think: bool, capabilities: list[str], lines: list[dict]):
    path = tmp_path / "models.toml"
    path.write_text(
        f"[[model]]\nid = 'q'\nprovider = 'ollama'\nmodel = 'qwen'\nthink = {str(think).lower()}\n"
    )
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": capabilities})
        bodies.append(json.loads(request.content))
        return httpx.Response(200, text="".join(json.dumps(line) + "\n" for line in lines))

    ollama = OllamaClient("http://localhost:11434", "embed")
    ollama._http = httpx.Client(base_url=ollama.base_url, transport=httpx.MockTransport(handler))
    _, backend = build_registry(path, "q", ollama, 10).get()
    return backend, bodies


@pytest.mark.parametrize(
    "configured,asked,capable,sent",
    [
        (False, None, True, False),  # off unless the model or the request asks for it
        (True, None, True, True),
        (False, True, True, True),
        (True, False, True, False),
        (True, True, False, False),  # never asked of a model that cannot reason
    ],
)
def test_ollama_thinks_only_when_asked_and_able(tmp_path, configured, asked, capable, sent):
    capabilities = ["completion", "thinking"] if capable else ["completion"]
    done = {"message": {"content": "ok"}, "done": True}
    backend, bodies = _ollama_backend(tmp_path, configured, capabilities, [done])

    assert backend.can_think() is capable
    assert [e.text for e in backend.chat_events(MESSAGES, asked) if e.kind == "text"] == ["ok"]
    body = bodies[0]
    assert (body["model"], body["think"], body["stream"]) == ("qwen", sent, True)
    assert body["options"]["num_ctx"] == 8192 and body["logprobs"] is True


def test_ollama_stream_carries_reasoning_confidence_and_stats(tmp_path):
    lines = [
        {"message": {"content": ""}, "logprobs": [{"token": "<|channel>", "logprob": -0.1}]},
        {"message": {"thinking": "Let me see"}, "logprobs": [{"token": "x", "logprob": -0.6931}]},
        {"message": {"content": "Yes"}, "logprobs": [{"token": "Yes", "logprob": 0.0}]},
        {"message": {"content": "."}},
        {
            "message": {"content": ""},
            "done": True,
            "prompt_eval_count": 120,
            "eval_count": 40,
            "eval_duration": 2_000_000_000,
            "load_duration": 500_000_000,
        },
    ]
    backend, _ = _ollama_backend(tmp_path, True, ["thinking"], lines)

    events = list(backend.chat_events(MESSAGES))
    assert [(e.kind, e.text, e.probability) for e in events[:3]] == [
        ("thinking", "Let me see", 0.5),
        ("text", "Yes", 1.0),
        ("text", ".", None),
    ]
    assert events[3].kind == "stats" and events[3].stats == {
        "prompt_tokens": 120,
        "output_tokens": 40,
        "generation_seconds": 2.0,
        "load_seconds": 0.5,
    }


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
