"""The RAG pipeline: ingest documents, retrieve chunks, answer questions."""

import hashlib
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .chunking import chunk_text
from .config import Settings
from .files import (
    PLAN_SYSTEM_PROMPT,
    FileInfo,
    FileQuery,
    describe_files,
    render_listing,
    render_overview,
    select,
)
from .models import ChatBackend, ModelRegistry, ModelSpec
from .ollama import ChatEvent, Embedder, LLMError
from .parsers import ParseError, is_supported, parse, suffix_for_content_type
from .store import ChunkInput, Hit, Store

_SYSTEM_PROMPT = (
    "You answer questions about the user's own documents. You are given facts about the "
    "files themselves, then numbered excerpts of their text. "
    "For a question about what the documents say, use only the excerpts and cite the ones "
    "you rely on inline, like [1] or [2]. The excerpts may word things differently from "
    "the question (an 'IP address' may appear as just an 'address'); use the information "
    "if it answers what was meant. "
    "For a question about the files (how many, which is largest or newest, names, types, "
    "folders, sizes, dates), answer from the file facts, name the files, and do not cite "
    "excerpts. The file facts are computed and exact; never estimate a count or size "
    "yourself. "
    "If neither the file facts nor the excerpts contain the answer, say so plainly "
    "instead of guessing."
)

NO_DOCUMENTS_ANSWER = "No documents are indexed yet. Add some first, then ask again."


@dataclass(frozen=True)
class IngestResult:
    source: str
    status: str  # "added" | "updated" | "unchanged"
    document_id: int
    chunks: int


@dataclass(frozen=True)
class Step:
    """Progress through one stage of answering, with how long it took."""

    name: str  # "embed" | "search" | "plan" | "generate"
    state: str  # "start" | "done"
    ms: int | None = None
    detail: str = ""


@dataclass(frozen=True)
class Context:
    """What the answer is built from. Sent once, before the model starts writing."""

    model: ModelSpec
    sources: list[Hit]
    files: list[FileInfo]  # from a file lookup, if one ran
    # Positions on the library map (see Store.projection): the question, then each source.
    question_xy: tuple[float, float] | None = None
    source_xy: list[tuple[float, float] | None] = field(default_factory=list)


AskEvent = Step | Context | ChatEvent


@dataclass(frozen=True)
class Answer:
    answer: str
    sources: list[Hit]
    model: ModelSpec
    files: list[FileInfo] = field(default_factory=list)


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

    def ingest(
        self,
        source: str,
        data: bytes,
        suffix: str | None = None,
        modified_at: str | None = None,
    ) -> IngestResult:
        """Index one document. Re-ingesting an unchanged source is a no-op; a changed
        one replaces the earlier version."""
        self.store.check_model(self.embedder.embed_model)
        digest = hashlib.sha256(data).hexdigest()
        existing = self.store.get_by_source(source)
        if existing and existing.sha256 == digest:
            # Same content: keep the index, but record file facts that are missing
            # (documents indexed before they were tracked) or have changed.
            if (existing.size_bytes, existing.modified_at) != (len(data), modified_at):
                self.store.set_file_facts(existing.id, len(data), modified_at)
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
            source,
            digest,
            chunks,
            embeddings,
            self.embedder.embed_model,
            size_bytes=len(data),
            modified_at=modified_at,
        )
        return IngestResult(
            source, "updated" if replaced else "added", document.id, document.chunk_count
        )

    def ingest_file(self, path: Path) -> IngestResult:
        path = path.expanduser().resolve()
        modified = datetime.fromtimestamp(os.path.getmtime(path), UTC).isoformat(timespec="seconds")
        return self.ingest(str(path), path.read_bytes(), modified_at=modified)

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
        if not self.store.count_documents():
            return []
        self.store.check_model(self.embedder.embed_model)
        vector = self.embedder.embed([self.settings.embed_query_prefix + query])[0]
        return self.store.search(vector, top_k or self.settings.top_k)

    def _plan(self, backend: ChatBackend, question: str) -> FileQuery | None:
        """Ask the model, as structured output, whether this is a question about the
        files and what to look up. Planning is an aid: if it fails, the answer still
        gets the library overview and the excerpts."""
        messages = [
            {"role": "system", "content": PLAN_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        try:
            query = FileQuery.model_validate(
                backend.structured(messages, FileQuery.model_json_schema())
            )
        except (LLMError, ValueError, KeyError, TypeError):
            return None
        return query if query.about_files else None

    def ask_events(
        self,
        question: str,
        top_k: int | None = None,
        model: str | None = None,
        think: bool | None = None,
    ) -> Iterator[AskEvent]:
        """Answer a question as a stream of what is actually happening: each stage
        with its timing, the context that was gathered, then the model's reasoning
        (if it exposes any) and answer, piece by piece, and final statistics."""
        spec, backend = self.models.get(model)
        documents = self.store.list_documents()
        if not documents:
            yield Context(spec, [], [])
            yield ChatEvent("text", NO_DOCUMENTS_ANSWER)
            return

        def timed(name: str, started: float, detail: str) -> Step:
            return Step(name, "done", round((time.perf_counter() - started) * 1000), detail)

        yield Step("embed", "start")
        started = time.perf_counter()
        self.store.check_model(self.embedder.embed_model)
        vector = self.embedder.embed([self.settings.embed_query_prefix + question])[0]
        yield timed("embed", started, f"Turned the question into {len(vector)} numbers")

        yield Step("search", "start")
        started = time.perf_counter()
        hits = self.store.search(vector, top_k or self.settings.top_k)
        projection = self.store.projection()
        passages = sum(d.chunk_count for d in documents)
        yield timed(
            "search",
            started,
            f"Compared it with {passages:,} passages from {len(documents):,} files",
        )

        yield Step("plan", "start")
        started = time.perf_counter()
        root, files = describe_files(documents)
        facts = render_overview(root, files)
        listed: list[FileInfo] = []
        detail = "Not a question about the files themselves"
        if query := self._plan(backend, question):
            listing = select(files, query)
            listed = listing.items
            facts += "\n\n" + render_listing(listing)
            detail = f"Looked up files: {listing.matches:,} match"
        yield timed("plan", started, detail)

        yield Context(
            model=spec,
            sources=hits,
            files=listed,
            question_xy=projection.place(vector) if projection else None,
            source_xy=[projection.position(h.chunk_id) if projection else None for h in hits],
        )

        excerpts = "\n\n".join(
            f"[{n}] {hit.source}" + (f" ({hit.location})" if hit.location else "") + f"\n{hit.text}"
            for n, hit in enumerate(hits, start=1)
        )
        content = f"File facts:\n{facts}\n\nExcerpts:\n\n{excerpts}\n\nQuestion: {question}"
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]
        yield Step("generate", "start")
        started = time.perf_counter()
        yield from backend.chat_events(messages, think)
        yield timed("generate", started, "")

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        model: str | None = None,
        think: bool | None = None,
    ) -> Answer:
        context: Context | None = None
        text: list[str] = []
        for event in self.ask_events(question, top_k, model, think):
            if isinstance(event, Context):
                context = event
            elif isinstance(event, ChatEvent) and event.kind == "text":
                text.append(event.text)
        assert context is not None
        return Answer("".join(text), context.sources, context.model, context.files)

    def health(self) -> dict:
        """Ollama's state for what always runs on it: embeddings, and the default
        chat model when that one is local."""
        needed = [self.embedder.embed_model]
        default = self.models.spec()
        if default.provider == "ollama" and not default.is_ollama_cloud:
            needed.append(default.model)
        return self.embedder.status(needed)
