import numpy as np
import pytest

from docs_rag.store import ChunkInput, Store, StoreError


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "nested" / "index.sqlite3")
    yield s
    s.close()


def _put(store, source, vectors, model="m", sha="sha"):
    chunks = [ChunkInput(f"{source} chunk {i}", f"page {i + 1}") for i in range(len(vectors))]
    return store.put_document(source, sha, chunks, np.array(vectors, dtype=np.float32), model)


def test_search_ranks_by_cosine_similarity(store):
    _put(store, "a", [[1, 0, 0], [0, 1, 0]])
    _put(store, "b", [[0.9, 0.1, 0], [0, 0, 5]])

    hits = store.search(np.array([10, 0, 0], dtype=np.float32), k=3)

    assert [h.text for h in hits] == ["a chunk 0", "b chunk 0", "a chunk 1"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].location == "page 1"
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_k_larger_than_index_and_empty_index(store):
    assert store.search(np.ones(3, dtype=np.float32), k=5) == []
    _put(store, "a", [[1, 0, 0]])
    assert len(store.search(np.ones(3, dtype=np.float32), k=5)) == 1


def test_same_source_replaces_and_search_sees_the_change(store):
    first, replaced = _put(store, "a", [[1, 0, 0], [0, 1, 0]], sha="one")
    assert not replaced
    second, replaced = _put(store, "a", [[0, 0, 1]], sha="two")
    assert replaced

    documents = store.list_documents()
    assert [(d.source, d.sha256, d.chunk_count) for d in documents] == [("a", "two", 1)]
    assert [h.text for h in store.search(np.array([1, 1, 1], dtype=np.float32), 10)] == [
        "a chunk 0"
    ]


def test_delete_removes_chunks(store):
    doc, _ = _put(store, "a", [[1, 0, 0]])
    _put(store, "b", [[0, 1, 0]])
    assert store.delete_document(doc.id)
    assert not store.delete_document(doc.id)
    assert [h.source for h in store.search(np.ones(3, dtype=np.float32), 10)] == ["b"]


def test_index_survives_reopen(tmp_path):
    path = tmp_path / "index.sqlite3"
    s = Store(path)
    _put(s, "a", [[1, 0, 0]])
    s.close()
    s = Store(path)
    assert [h.source for h in s.search(np.array([1, 0, 0], dtype=np.float32), 1)] == ["a"]
    s.close()


def test_search_sees_writes_from_another_process(tmp_path):
    path = tmp_path / "index.sqlite3"
    server, cli = Store(path), Store(path)
    _put(server, "a", [[1, 0, 0]])
    query = np.array([0, 1, 0], dtype=np.float32)
    assert [h.source for h in server.search(query, 1)] == ["a"]  # warms the cache

    _put(cli, "b", [[0, 1, 0]])
    assert [h.source for h in server.search(query, 1)] == ["b"]

    cli.delete_document(cli.get_by_source("b").id)
    assert [h.source for h in server.search(query, 1)] == ["a"]
    server.close()
    cli.close()


def test_refuses_to_mix_embedding_models(store):
    _put(store, "a", [[1, 0, 0]], model="m1")
    with pytest.raises(StoreError, match="m1"):
        _put(store, "b", [[1, 0, 0]], model="m2")
    with pytest.raises(StoreError):
        store.search(np.ones(4, dtype=np.float32), 1)


def test_empty_index_accepts_a_new_model(store):
    doc, _ = _put(store, "a", [[1, 0, 0]], model="m1")
    store.delete_document(doc.id)
    _put(store, "b", [[1, 0, 0, 0]], model="m2")
    assert store.embed_model() == "m2"

    store.reset()
    assert store.embed_model() is None
    assert store.list_documents() == []
