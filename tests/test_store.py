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


def test_file_facts_and_page_count(store):
    chunks = [ChunkInput("a", "page 1"), ChunkInput("b", "page 2"), ChunkInput("c", "page 12")]
    doc, _ = store.put_document(
        "a.pdf",
        "sha",
        chunks,
        np.eye(3, dtype=np.float32),
        "m",
        size_bytes=1234,
        modified_at="2024-01-02T03:04:05+00:00",
    )
    assert (doc.size_bytes, doc.modified_at, doc.pages) == (1234, "2024-01-02T03:04:05+00:00", 12)

    plain, _ = _put(store, "b.txt", [[1, 0, 0]])
    store.put_document("c.txt", "sha", [ChunkInput("x")], np.eye(1, 3, dtype=np.float32), "m")
    assert (plain.size_bytes, plain.modified_at) == (None, None)
    assert store.get_by_source("c.txt").pages is None

    store.set_file_facts(plain.id, 9, "2025-05-05T00:00:00+00:00")
    assert store.get_by_source("b.txt").size_bytes == 9
    assert store.count_documents() == 3


def test_index_created_before_file_facts_is_upgraded(tmp_path):
    import sqlite3

    path = tmp_path / "index.sqlite3"
    old = sqlite3.connect(path)
    old.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE documents (id INTEGER PRIMARY KEY, source TEXT NOT NULL UNIQUE,
            sha256 TEXT NOT NULL, chunk_count INTEGER NOT NULL, added_at TEXT NOT NULL);
        CREATE TABLE chunks (id INTEGER PRIMARY KEY,
            document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            ordinal INTEGER NOT NULL, location TEXT, text TEXT NOT NULL, embedding BLOB NOT NULL);
        INSERT INTO documents VALUES (1, 'old.pdf', 'sha', 1, '2026-01-01T00:00:00+00:00');
    """)
    old.execute(
        "INSERT INTO chunks VALUES (1, 1, 0, 'page 3', 'text', ?)",
        (np.array([1, 0, 0], dtype=np.float32).tobytes(),),
    )
    old.commit()
    old.close()

    for _ in range(2):  # opening twice must not fail on the already-added columns
        s = Store(path)
        doc = s.list_documents()[0]
        assert (doc.source, doc.size_bytes, doc.modified_at, doc.pages) == (
            "old.pdf",
            None,
            None,
            3,
        )
        assert [h.source for h in s.search(np.array([1, 0, 0], dtype=np.float32), 1)] == ["old.pdf"]
        s.close()


def test_projection_maps_similar_passages_close_together(store):
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=16), rng.normal(size=16)
    vectors = [a + rng.normal(scale=0.05, size=16) for _ in range(5)]
    vectors += [b + rng.normal(scale=0.05, size=16) for _ in range(5)]
    assert store.projection() is None  # nothing to map yet
    _put(store, "a.txt", vectors[:5])
    _put(store, "b.txt", vectors[5:])

    projection = store.projection()
    assert projection.coords.shape == (10, 2) and float(np.abs(projection.coords).max()) == 1.0
    assert len(set(projection.document_ids[:5])) == 1
    first, second = projection.coords[:5], projection.coords[5:]
    spread = max(np.linalg.norm(first - first.mean(0), axis=1).max(), 1e-9)
    assert np.linalg.norm(first.mean(0) - second.mean(0)) > 5 * spread

    # A query lands where its neighbours are, and a stored chunk lands on itself.
    near_a = np.array(projection.place(a))
    assert np.linalg.norm(near_a - first.mean(0)) < np.linalg.norm(near_a - second.mean(0))
    chunk = projection.chunk_ids[0]
    assert np.allclose(projection.position(chunk), projection.place(vectors[0]), atol=1e-4)
    assert projection.position(999_999) is None

    assert store.projection() is projection  # cached until the index changes
    _put(store, "c.txt", [rng.normal(size=16)])
    assert len(store.projection().chunk_ids) == 11
