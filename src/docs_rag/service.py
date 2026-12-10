"""The RAG pipeline: ingest documents, retrieve chunks, answer questions."""

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .chunking import chunk_text
from .config import Settings
from .models import ModelRegistry, ModelSpec
from .ollama import Embedder, Message
from .parsers import ParseError, is_supported, parse, suffix_for_content_type
from .store import ChunkInput, Hit, Store

_SYSTEM_PROMPT = (
    "You answer questions using only the numbered excerpts from the user's own documents. "
    "Cite the excerpts you rely on inline, like [1] or [2]. "
    "The excerpts may word things differently from the question (an 'IP address' may appear "
    "as just an 'address'); use the information if it answers what was meant. "
    "If the excerpts do not contain the answer, say so plainly instead of guessing."
)

NO_DOCUMENTS_ANSWER = "No documents are indexed yet. Add some first, then ask again."


@dataclass(frozen=True)
class IngestResult:
    source: str
    status: str  # "added" | "updated" | "unchanged"
    document_id: int
    chunks: int


@dataclass(frozen=True)
class Answer:
    answer: str
    sources: list[Hit]
    model: ModelSpec


class RagService:
    def __init__(
        self, settings: Settings, store: Store, embedder: Embedder, models: ModelRegistry
    ):
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.models = models

    def close(self) -> None:
        self.store.close()
        self.embedder.close()
        self.models.close()

    # -- ingestion --------------------------------------------------------

    def ingest(self, source: str, data: bytes, suffix: str | None = None) -> IngestResult:
        """Index one document. Re-ingesting an unchanged source is a no-op; a changed
        one replaces the earlier version."""
        self.store.check_model(self.embedder.embed_model)
        digest = hashlib.sha256(data).hexdigest()
        existing = self.store.get_by_source(source)
        if existing and existing.sha256 == digest:
            return IngestResult(source, "unchanged", existing.id, existing.chunk_count)

        chunks = [
            ChunkInput(text, section.location)
            for section in parse(source, data, suffix)
            for text in chunk_text(
                section.text, self.settings.chunk_size, self.settings.chunk_overlap
            )
        ]
        if not chunks:
            raise ParseError("no extractable text")

        prefix = self.settings.embed_document_prefix
        embeddings = self.embedder.embed([prefix + c.text for c in chunks])
        document, replaced = self.store.put_document(
            source, digest, chunks, embeddings, self.embedder.embed_model
        )
        return IngestResult(
            source, "updated" if replaced else "added", document.id, document.chunk_count
        )

    def ingest_file(self, path: Path) -> IngestResult:
        path = path.expanduser().resolve()
        return self.ingest(str(path), path.read_bytes())

    @staticmethod
    def discover(path: Path) -> list[Path]:
        """Supported files at `path`: the file itself, or everything under a folder
        (hidden files and folders skipped)."""
        path = path.expanduser().resolve()
        if path.is_file():
            return [path]
        return sorted(
            p
            for p in path.rglob("*")
            if p.is_file()
            and is_supported(p.name)
            and not any(part.startswith(".") for part in p.relative_to(path).parts)
        )

    def ingest_url(self, url: str) -> IngestResult:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ParseError("only http and https URLs can be ingested")
        try:
            response = httpx.get(url, follow_redirects=True, timeout=30)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ParseError(f"could not fetch {url}: {exc}") from exc
        if len(response.content) > self.settings.max_upload_mb * 1024 * 1024:
            raise ParseError(f"page is larger than {self.settings.max_upload_mb} MB")
        suffix = suffix_for_content_type(response.headers.get("content-type"))
        if suffix is None and not is_supported(parts.path):
            suffix = ".html"
        return self.ingest(url, response.content, suffix)

    # -- retrieval and answering ------------------------------------------

    def search(self, query: str, top_k: int | None = None) -> list[Hit]:
        if not self.store.list_documents():
            return []
        self.store.check_model(self.embedder.embed_model)
        vector = self.embedder.embed([self.settings.embed_query_prefix + query])[0]
        return self.store.search(vector, top_k or self.settings.top_k)

    @staticmethod
    def _messages(question: str, hits: list[Hit]) -> list[Message]:
        excerpts = "\n\n".join(
            f"[{n}] {hit.source}" + (f" ({hit.location})" if hit.location else "") + f"\n{hit.text}"
            for n, hit in enumerate(hits, start=1)
        )
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"Excerpts:\n\n{excerpts}\n\nQuestion: {question}"},
        ]

    def ask(self, question: str, top_k: int | None = None, model: str | None = None) -> Answer:
        spec, backend = self.models.get(model)  # before retrieval: a bad model id fails fast
        hits = self.search(question, top_k)
        if not hits:
            return Answer(NO_DOCUMENTS_ANSWER, [], spec)
        return Answer(backend.chat(self._messages(question, hits)), hits, spec)

    def ask_stream(
        self, question: str, top_k: int | None = None, model: str | None = None
    ) -> tuple[ModelSpec, list[Hit], Iterator[str]]:
        """Retrieve first (so retrieval errors surface before any output), then stream."""
        spec, backend = self.models.get(model)
        hits = self.search(question, top_k)
        if not hits:
            return spec, [], iter([NO_DOCUMENTS_ANSWER])
        return spec, hits, backend.chat_stream(self._messages(question, hits))

    def health(self) -> dict:
        """Ollama's state for what always runs on it: embeddings, and the default
        chat model when that one is local."""
        needed = [self.embedder.embed_model]
        default = self.models.spec()
        if default.provider == "ollama" and not default.is_ollama_cloud:
            needed.append(default.model)
        return self.embedder.status(needed)
