import json

import pytest
from fastapi.testclient import TestClient

from conftest import HOSTED_KEY_ENV, FakeChat, FakeEmbedder, make_registry
from docs_rag.api import create_app
from docs_rag.ollama import LLMError
from docs_rag.service import NO_DOCUMENTS_ANSWER, RagService
from docs_rag.store import Store
from samples import make_docx, make_pdf

DOCS = {
    "llamas.txt": b"Llamas are domesticated South American camelids. They hum when content.",
    "tides.md": b"# Tides\n\nTides are caused by the gravitational pull of the moon and the sun.",
    "bread.html": b"<html><body><h1>Bread</h1><p>Sourdough bread needs a starter of wild yeast."
    b"</p></body></html>",
}


@pytest.fixture
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


def _upload(client, files: dict[str, bytes]):
    return client.post("/documents", files=[("files", (n, d)) for n, d in files.items()])


def test_upload_search_and_ask(client, chats):
    files = {
        **DOCS,
        "volcano.pdf": make_pdf(["Nothing relevant.", "Volcanoes erupt molten magma."]),
        "piano.docx": make_docx(["A piano has eighty-eight keys."]),
    }
    response = _upload(client, files)
    assert response.status_code == 200
    assert [(r["source"], r["status"]) for r in response.json()] == [
        (name, "added") for name in files
    ]
    assert len(client.get("/documents").json()) == 5

    for query, source in [
        ("what causes tides", "tides.md"),
        ("sourdough starter", "bread.html"),
        ("how many keys does a piano have", "piano.docx"),
        ("llamas hum", "llamas.txt"),
    ]:
        top = client.post("/search", json={"query": query, "top_k": 1}).json()[0]
        assert top["source"] == source, query

    top = client.post("/search", json={"query": "volcanoes magma", "top_k": 1}).json()[0]
    assert (top["source"], top["location"], top["n"]) == ("volcano.pdf", "page 2", 1)

    answer = client.post("/ask", json={"question": "What causes tides?"}).json()
    assert answer["answer"] == "The answer is 42 [1]."
    assert answer["sources"][0]["source"] == "tides.md"
    assert len(answer["sources"]) == 3  # settings.top_k
    assert answer["model"] == "small"
    prompt = chats["small"].calls[-1][-1]["content"]
    assert "[1] tides.md" in prompt and "gravitational pull" in prompt
    assert "Question: What causes tides?" in prompt


def test_reupload_is_unchanged_then_updated(client, embedder):
    assert _upload(client, {"a.txt": b"first version"}).json()[0]["status"] == "added"
    embedded = len(embedder.embedded)

    assert _upload(client, {"a.txt": b"first version"}).json()[0]["status"] == "unchanged"
    assert len(embedder.embedded) == embedded  # no re-embedding for an unchanged file

    assert _upload(client, {"a.txt": b"second version zebra"}).json()[0]["status"] == "updated"
    documents = client.get("/documents").json()
    assert len(documents) == 1
    hits = client.post("/search", json={"query": "zebra"}).json()
    assert [h["text"] for h in hits] == ["second version zebra"]


def test_partial_and_total_upload_failures(client):
    mixed = _upload(client, {"ok.txt": b"fine", "photo.png": b"\x89PNG"})
    assert mixed.status_code == 200
    assert [r["status"] for r in mixed.json()] == ["added", "failed"]
    assert "unsupported" in mixed.json()[1]["error"]

    assert _upload(client, {"photo.png": b"\x89PNG"}).status_code == 422
    too_big = _upload(client, {"big.txt": b"a" * (1024 * 1024 + 1)})
    assert too_big.status_code == 422
    assert "larger than 1 MB" in too_big.json()["detail"][0]["error"]


def test_upload_name_is_reduced_to_its_base_name(client):
    assert _upload(client, {"../../etc/passwd.txt": b"x"}).json()[0]["source"] == "passwd.txt"


def test_delete(client):
    doc_id = _upload(client, {"a.txt": b"hello"}).json()[0]["document_id"]
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.delete(f"/documents/{doc_id}").status_code == 404
    assert client.get("/documents").json() == []


def test_ask_with_empty_index_does_not_call_the_model(client, chats, embedder):
    body = client.post("/ask", json={"question": "anything?"}).json()
    assert body == {"answer": NO_DOCUMENTS_ANSWER, "model": "small", "files": [], "sources": []}
    assert chats["small"].plan_calls == []
    assert chats["small"].calls == [] and embedder.embedded == []
    assert client.post("/search", json={"query": "anything"}).json() == []


def test_ask_stream(client):
    _upload(client, DOCS)
    response = client.post("/ask", json={"question": "tides?", "stream": True})
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.splitlines()]
    assert [e["type"] for e in events] == ["sources", "token", "token", "done"]
    assert "".join(e["text"] for e in events if e["type"] == "token") == "The answer is 42 [1]."
    assert events[0]["sources"][0]["n"] == 1


def test_validation(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/search", json={"query": "x", "top_k": 0}).status_code == 422
    assert client.post("/documents/url", json={"url": "file:///etc/passwd"}).status_code == 422


def test_ollama_down_is_503_and_health_reports_it(settings, tmp_path):
    class Down(FakeEmbedder):
        def embed(self, texts):
            raise LLMError("Cannot reach Ollama at http://localhost:11434. Is it running?")

        def status(self, models):
            return {"reachable": False, "error": "down", "missing_models": []}

    store = Store(settings.db_path)
    models = make_registry({"small": FakeChat()})
    with TestClient(create_app(RagService(settings, store, Down(), models))) as client:
        response = _upload(client, {"a.txt": b"hello"})
        assert response.status_code == 503
        assert "Is it running?" in response.json()["detail"]
        assert client.get("/health").json()["status"] == "degraded"
    store.close()


def test_changing_embedding_model_is_409(settings):
    store = Store(settings.db_path)
    models = make_registry({"small": FakeChat()})
    with TestClient(
        create_app(RagService(settings, store, FakeEmbedder("model-a"), models))
    ) as client:
        _upload(client, {"a.txt": b"hello"})
    with TestClient(
        create_app(RagService(settings, store, FakeEmbedder("model-b"), models))
    ) as client:
        assert client.post("/search", json={"query": "hello"}).status_code == 409
        assert _upload(client, {"b.txt": b"world"}).status_code == 409
    store.close()


def test_models_are_listed_with_where_excerpts_go(client, monkeypatch):
    monkeypatch.delenv(HOSTED_KEY_ENV, raising=False)
    assert client.get("/models").json() == [
        {
            "id": "small",
            "label": "Small",
            "default": True,
            "destination": None,
            "unavailable_reason": None,
        },
        {
            "id": "hosted",
            "label": "Hosted",
            "default": False,
            "destination": "api.example.com",
            "unavailable_reason": f"Set {HOSTED_KEY_ENV} in .env to use this model",
        },
    ]
    monkeypatch.setenv(HOSTED_KEY_ENV, "k")
    assert client.get("/models").json()[1]["unavailable_reason"] is None


def test_ask_with_a_chosen_model(client, chats):
    _upload(client, DOCS)
    body = client.post("/ask", json={"question": "tides?", "model": "hosted"}).json()
    assert (body["answer"], body["model"]) == ("Hosted says 42 [1].", "hosted")
    assert len(chats["hosted"].calls) == 1 and chats["small"].calls == []

    response = client.post("/ask", json={"question": "tides?", "model": "hosted", "stream": True})
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[0]["model"] == "hosted"
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Hosted says 42 [1]."


def test_file_question_returns_the_files_that_were_looked_up(client, chats):
    _upload(client, {"small.txt": b"tiny", "big.txt": b"x" * 5000, "notes.md": b"# hi there"})
    chats["small"].plan = {
        "about_files": True,
        "sort_by": "size",
        "descending": True,
        "limit": 2,
    }

    body = client.post("/ask", json={"question": "Which is the largest file?"}).json()
    assert [(f["name"], f["size_bytes"], f["type"]) for f in body["files"]] == [
        ("big.txt", 5000, "txt"),
        ("notes.md", 10, "md"),
    ]
    prompt = chats["small"].calls[-1][-1]["content"]
    assert "The library has 3 files: 2 txt, 1 md." in prompt
    assert "File lookup (all files): 3 files match" in prompt
    assert "- big.txt | txt | 4.9 KB" in prompt
    assert prompt.index("File facts:") < prompt.index("Excerpts:") < prompt.index("Question:")

    response = client.post("/ask", json={"question": "largest?", "stream": True})
    opening = json.loads(response.text.splitlines()[0])
    assert [f["name"] for f in opening["files"]] == ["big.txt", "notes.md"]

    documents = {d["source"]: d for d in client.get("/documents").json()}
    assert documents["big.txt"]["size_bytes"] == 5000
    assert documents["big.txt"]["modified_at"] is None  # uploads carry no file date


def test_content_question_gets_the_overview_but_no_lookup(client, chats):
    _upload(client, DOCS)
    body = client.post("/ask", json={"question": "What causes tides?"}).json()
    assert body["files"] == []
    prompt = chats["small"].calls[-1][-1]["content"]
    assert "The library has 3 files" in prompt and "File lookup" not in prompt


def test_unknown_model_is_rejected_before_any_work(client, chats, embedder):
    _upload(client, DOCS)
    embedded = len(embedder.embedded)
    for stream in (False, True):
        response = client.post("/ask", json={"question": "x", "model": "nope", "stream": stream})
        assert response.status_code == 422
        assert "small, hosted" in response.json()["detail"]
    assert len(embedder.embedded) == embedded


def test_health_checks_embedding_and_local_default_model(client, embedder):
    client.get("/health")
    assert embedder.status_models == ["fake-embed", "small"]


def test_web_ui_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Ask your documents" in response.text


def test_health_ok(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "ollama": {"reachable": True, "missing_models": []},
        "documents": 0,
    }
