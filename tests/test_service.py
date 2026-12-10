from pathlib import Path

from docs_rag.service import RagService


def test_discover_walks_folders_and_skips_hidden_and_unsupported(tmp_path: Path):
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.MD").write_text("b")
    (tmp_path / "sub" / "image.png").write_bytes(b"x")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "c.txt").write_text("c")
    (tmp_path / ".hidden.txt").write_text("d")

    found = [p.relative_to(tmp_path.resolve()).as_posix() for p in RagService.discover(tmp_path)]
    assert found == ["a.txt", "sub/b.MD"]
    assert RagService.discover(tmp_path / "a.txt") == [(tmp_path / "a.txt").resolve()]


def test_ingest_folder_then_reingest(service: RagService, tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "one.txt").write_text("Otters hold hands while sleeping.")
    (docs / "two.md").write_text("Octopuses have three hearts.")

    results = [service.ingest_file(p) for p in service.discover(docs)]
    assert [r.status for r in results] == ["added", "added"]
    assert results[0].source == str((docs / "one.txt").resolve())

    (docs / "two.md").write_text("Octopuses have three hearts and blue blood.")
    results = [service.ingest_file(p) for p in service.discover(docs)]
    assert [r.status for r in results] == ["unchanged", "updated"]

    assert service.search("blue blood", 1)[0].text.endswith("blue blood.")


def test_embedding_prefixes_are_applied(settings, embedder, chats, tmp_path):
    from conftest import make_registry
    from docs_rag.store import Store

    prefixed = settings.model_copy(
        update={"embed_document_prefix": "doc: ", "embed_query_prefix": "query: "}
    )
    store = Store(tmp_path / "p.sqlite3")
    service = RagService(prefixed, store, embedder, make_registry(chats))
    service.ingest("a.txt", b"hello world")
    service.search("hello")
    assert embedder.embedded == ["doc: hello world", "query: hello"]
    store.close()
