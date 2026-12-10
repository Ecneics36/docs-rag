"""SQLite-backed document and vector store.

Embeddings are stored unit-normalised as float32 blobs and searched by exact
cosine similarity over an in-memory matrix. That is fast into the hundreds of
thousands of chunks, which is well past a personal document collection.
"""

import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL UNIQUE,
    sha256 TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    added_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    location TEXT,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_chunks_document ON chunks(document_id);
"""


class StoreError(RuntimeError):
    """The index cannot serve the request as it stands (e.g. built with another model)."""


@dataclass(frozen=True)
class ChunkInput:
    text: str
    location: str | None = None


@dataclass(frozen=True)
class Document:
    id: int
    source: str
    sha256: str
    chunk_count: int
    added_at: str
    size_bytes: int | None = None  # original file; None if indexed before sizes were recorded
    modified_at: str | None = None  # ISO instant the file was last modified, when known
    pages: int | None = None  # highest page number that has text (PDFs)


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    document_id: int
    source: str
    location: str | None
    text: str
    score: float


@dataclass(frozen=True)
class Projection:
    """A flat map of the index: every chunk's embedding reduced to two dimensions
    (its two principal components), scaled into [-1, 1]."""

    chunk_ids: list[int]
    document_ids: list[int]
    coords: np.ndarray  # (chunks, 2)
    mean: np.ndarray
    basis: np.ndarray  # (2, dim)
    scale: float

    def place(self, vector: np.ndarray) -> tuple[float, float]:
        """Where an embedding (e.g. a question) falls on the same map."""
        unit = _normalize(np.asarray(vector, dtype=np.float32).reshape(1, -1))[0]
        x, y = np.clip((unit - self.mean) @ self.basis.T / self.scale, -1.5, 1.5)
        return float(x), float(y)

    def position(self, chunk_id: int) -> tuple[float, float] | None:
        try:
            x, y = self.coords[self.chunk_ids.index(chunk_id)]
        except ValueError:
            return None
        return float(x), float(y)


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class Store:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        self._migrate()
        self._lock = threading.RLock()
        self._cache: tuple[list[int], np.ndarray] | None = None
        self._cache_version = -1
        self._projection: tuple[np.ndarray, Projection] | None = None

    def _migrate(self) -> None:
        """Add columns introduced after an index was first created."""
        existing = {row["name"] for row in self._conn.execute("PRAGMA table_info(documents)")}
        for column, kind in (("size_bytes", "INTEGER"), ("modified_at", "TEXT")):
            if column not in existing:
                with self._conn:
                    self._conn.execute(f"ALTER TABLE documents ADD COLUMN {column} {kind}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- metadata ---------------------------------------------------------

    def _meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def embed_model(self) -> str | None:
        """The embedding model the index was built with, or None while it is empty."""
        with self._lock:
            return self._meta("embed_model")

    def check_model(self, embed_model: str) -> None:
        built_with = self.embed_model()
        if built_with is not None and built_with != embed_model:
            raise StoreError(
                f"The index was built with embedding model '{built_with}' but "
                f"'{embed_model}' is configured. Vectors from different models are not "
                "comparable: run `docs-rag reset` and ingest again, or switch the model back."
            )

    # -- documents --------------------------------------------------------

    @staticmethod
    def _document(row: sqlite3.Row) -> Document:
        return Document(
            id=row["id"],
            source=row["source"],
            sha256=row["sha256"],
            chunk_count=row["chunk_count"],
            added_at=row["added_at"],
            size_bytes=row["size_bytes"],
            modified_at=row["modified_at"],
            pages=row["pages"],
        )

    # Page count comes from the chunks' "page N" locations, so it needs no column and
    # is right for documents indexed before file facts were recorded.
    _SELECT_DOCUMENTS = """
        SELECT d.*, (
            SELECT MAX(CAST(substr(c.location, 6) AS INTEGER)) FROM chunks c
            WHERE c.document_id = d.id AND c.location LIKE 'page %'
        ) AS pages
        FROM documents d
    """

    def list_documents(self) -> list[Document]:
        with self._lock:
            rows = self._conn.execute(self._SELECT_DOCUMENTS + "ORDER BY d.source").fetchall()
        return [self._document(r) for r in rows]

    def count_documents(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

    def get_by_source(self, source: str) -> Document | None:
        with self._lock:
            row = self._conn.execute(
                self._SELECT_DOCUMENTS + "WHERE d.source = ?", (source,)
            ).fetchone()
        return self._document(row) if row else None

    def set_file_facts(
        self, document_id: int, size_bytes: int | None, modified_at: str | None
    ) -> None:
        """Record a file's size and modified time without re-indexing its text."""
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE documents SET size_bytes = ?, modified_at = ? WHERE id = ?",
                (size_bytes, modified_at, document_id),
            )

    def put_document(
        self,
        source: str,
        sha256: str,
        chunks: list[ChunkInput],
        embeddings: np.ndarray,
        embed_model: str,
        size_bytes: int | None = None,
        modified_at: str | None = None,
    ) -> tuple[Document, bool]:
        """Insert a document, replacing any existing one with the same source.

        Returns the stored document and whether it replaced an earlier version.
        """
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks) or not chunks:
            raise ValueError("need one embedding row per chunk, and at least one chunk")
        self.check_model(embed_model)
        vectors = _normalize(embeddings)

        with self._lock, self._conn:
            dim = self._meta("embed_dim")
            if dim is not None and int(dim) != vectors.shape[1]:
                raise StoreError(
                    f"Embedding size changed from {dim} to {vectors.shape[1]}; "
                    "run `docs-rag reset` and ingest again."
                )
            self._conn.executemany(
                "INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)",
                [("embed_model", embed_model), ("embed_dim", str(vectors.shape[1]))],
            )
            replaced = (
                self._conn.execute("DELETE FROM documents WHERE source = ?", (source,)).rowcount > 0
            )
            added_at = datetime.now(UTC).isoformat(timespec="seconds")
            document_id = self._conn.execute(
                "INSERT INTO documents "
                "(source, sha256, chunk_count, added_at, size_bytes, modified_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (source, sha256, len(chunks), added_at, size_bytes, modified_at),
            ).lastrowid
            self._conn.executemany(
                "INSERT INTO chunks (document_id, ordinal, location, text, embedding) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (document_id, i, chunk.location, chunk.text, vectors[i].tobytes())
                    for i, chunk in enumerate(chunks)
                ],
            )
            self._cache = None
        stored = self.get_by_source(source)
        assert stored is not None
        return stored, replaced

    def delete_document(self, document_id: int) -> bool:
        with self._lock, self._conn:
            deleted = (
                self._conn.execute("DELETE FROM documents WHERE id = ?", (document_id,)).rowcount
                > 0
            )
            self._forget_model_if_empty()
            self._cache = None
        return deleted

    def reset(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM documents")
            self._forget_model_if_empty()
            self._cache = None

    def _forget_model_if_empty(self) -> None:
        # An empty index is not tied to any model, so the next ingest may use a new one.
        if self._conn.execute("SELECT 1 FROM documents LIMIT 1").fetchone() is None:
            self._conn.execute("DELETE FROM meta WHERE key IN ('embed_model', 'embed_dim')")

    # -- search -----------------------------------------------------------

    def _matrix(self) -> tuple[list[int], np.ndarray]:
        # data_version moves when another connection commits, e.g. `docs-rag ingest`
        # run from a terminal while the server is up.
        version = self._conn.execute("PRAGMA data_version").fetchone()[0]
        if self._cache is None or version != self._cache_version:
            self._cache_version = version
            rows = self._conn.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
            ids = [r["id"] for r in rows]
            matrix = (
                np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                if rows
                else np.empty((0, 0), dtype=np.float32)
            )
            self._cache = (ids, matrix)
        return self._cache

    def projection(self) -> Projection | None:
        """The 2D map of the current index, or None when it is too small to map.
        Recomputed only when the index changes."""
        with self._lock:
            ids, matrix = self._matrix()
            if len(ids) < 3:
                return None
            if self._projection is None or self._projection[0] is not matrix:
                mean = matrix.mean(axis=0)
                centered = matrix - mean
                # Principal components from the (dim x dim) covariance: cheap even for
                # hundreds of thousands of chunks.
                _, vectors = np.linalg.eigh(centered.T @ centered)
                basis = vectors[:, -2:][:, ::-1].T.astype(np.float32)
                basis *= np.where(basis.sum(axis=1, keepdims=True) < 0, -1, 1)  # stable signs
                coords = centered @ basis.T
                scale = float(np.abs(coords).max()) or 1.0
                rows = self._conn.execute("SELECT id, document_id FROM chunks").fetchall()
                document_of = {r["id"]: r["document_id"] for r in rows}
                projection = Projection(
                    chunk_ids=ids,
                    document_ids=[document_of[i] for i in ids],
                    coords=(coords / scale).astype(np.float32),
                    mean=mean,
                    basis=basis,
                    scale=scale,
                )
                self._projection = (matrix, projection)
            return self._projection[1]

    def search(self, query: np.ndarray, k: int) -> list[Hit]:
        """The `k` chunks most similar to the query vector, best first."""
        with self._lock:
            ids, matrix = self._matrix()
            if not ids:
                return []
            vector = _normalize(np.asarray(query, dtype=np.float32).reshape(1, -1))[0]
            if vector.shape[0] != matrix.shape[1]:
                raise StoreError(
                    f"Query embedding has {vector.shape[0]} dimensions but the index has "
                    f"{matrix.shape[1]}; run `docs-rag reset` and ingest again."
                )
            scores = matrix @ vector
            k = min(k, len(ids))
            top = np.argpartition(-scores, k - 1)[:k]
            top = top[np.argsort(-scores[top])]
            chunk_ids = [ids[i] for i in top]
            placeholders = ",".join("?" * len(chunk_ids))
            rows = self._conn.execute(
                "SELECT c.id, c.document_id, d.source, c.location, c.text "
                "FROM chunks c JOIN documents d ON d.id = c.document_id "
                f"WHERE c.id IN ({placeholders})",
                chunk_ids,
            ).fetchall()
        by_id = {r["id"]: r for r in rows}
        return [
            Hit(
                chunk_id=cid,
                document_id=by_id[cid]["document_id"],
                source=by_id[cid]["source"],
                location=by_id[cid]["location"],
                text=by_id[cid]["text"],
                score=float(scores[i]),
            )
            for cid, i in zip(chunk_ids, top, strict=True)
        ]
