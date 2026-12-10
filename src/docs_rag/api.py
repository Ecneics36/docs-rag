"""HTTP API."""

import json
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path, PurePath
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import Settings
from .files import FileInfo, describe_files
from .models import UnknownModel, build_registry
from .ollama import ChatEvent, LLMError, OllamaClient
from .parsers import ParseError
from .service import Context, RagService, Step
from .store import Hit, Store, StoreError

_INDEX_HTML = Path(__file__).parent / "static" / "index.html"


class DocumentOut(BaseModel):
    id: int
    source: str
    chunks: int
    added_at: str
    size_bytes: int | None
    modified_at: str | None
    pages: int | None


class IngestOut(BaseModel):
    source: str
    status: str  # added | updated | unchanged | failed
    document_id: int | None = None
    chunks: int = 0
    error: str | None = None


class UrlIn(BaseModel):
    url: str = Field(min_length=1, max_length=2000)


class QueryIn(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=50)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    model: str | None = Field(default=None, max_length=200)  # an id from GET /models
    # Let a reasoning model think first and stream that reasoning. None: the model's default.
    think: bool | None = None
    stream: bool = False


class SourceOut(BaseModel):
    n: int  # the citation number used in the answer, e.g. [1]
    document_id: int
    source: str
    location: str | None
    score: float
    text: str


class ModelOut(BaseModel):
    id: str
    label: str
    default: bool
    # Outside host that receives the question and excerpts; null when the model is local.
    destination: str | None
    unavailable_reason: str | None
    can_think: bool  # can stream its reasoning when asked to


class FileOut(BaseModel):
    document_id: int
    name: str
    folder: str
    type: str
    size_bytes: int | None
    modified_at: str | None
    pages: int | None


class AnswerOut(BaseModel):
    answer: str
    model: str
    files: list[FileOut]  # the files a lookup listed, when the question was about files
    sources: list[SourceOut]


def _files(files: list[FileInfo]) -> list[FileOut]:
    return [
        FileOut(
            document_id=f.document_id,
            name=f.name,
            folder=f.folder,
            type=f.type,
            size_bytes=f.size_bytes,
            modified_at=f.modified_at,
            pages=f.pages,
        )
        for f in files
    ]


def _sources(hits: list[Hit]) -> list[SourceOut]:
    return [
        SourceOut(
            n=n,
            document_id=h.document_id,
            source=h.source,
            location=h.location,
            score=round(h.score, 4),
            text=h.text,
        )
        for n, h in enumerate(hits, start=1)
    ]


def build_service(settings: Settings | None = None) -> RagService:
    settings = settings or Settings()
    ollama = OllamaClient(
        settings.ollama_url, settings.embed_model, settings.request_timeout_s, settings.num_ctx
    )
    models = build_registry(
        settings.models_file, settings.chat_model, ollama, settings.request_timeout_s
    )
    return RagService(settings, Store(settings.db_path), ollama, models)


def create_app(service: RagService | None = None) -> FastAPI:
    """Build the app. Pass a service to inject one (tests); otherwise it is built from settings."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or build_service()
        yield
        if service is None:
            app.state.service.close()

    app = FastAPI(title="docs-rag", version="0.1.0", lifespan=lifespan)

    def svc(request: Request) -> RagService:
        return request.app.state.service

    @app.exception_handler(LLMError)
    async def _llm_error(_: Request, exc: LLMError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(UnknownModel)
    async def _unknown_model(_: Request, exc: UnknownModel):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(StoreError)
    async def _store_error(_: Request, exc: StoreError):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/", include_in_schema=False)
    def web_ui() -> FileResponse:
        return FileResponse(_INDEX_HTML, media_type="text/html")

    @app.get("/health")
    def health(request: Request) -> dict:
        service = svc(request)
        ollama = service.health()
        ok = ollama["reachable"] and not ollama["missing_models"]
        return {
            "status": "ok" if ok else "degraded",
            "ollama": ollama,
            "documents": service.store.count_documents(),
        }

    @app.get("/models", response_model=list[ModelOut])
    def list_models(request: Request):
        """The chat models a question can be answered with."""
        return svc(request).models.describe()

    @app.get("/documents", response_model=list[DocumentOut])
    def list_documents(request: Request):
        return [
            DocumentOut(
                id=d.id,
                source=d.source,
                chunks=d.chunk_count,
                added_at=d.added_at,
                size_bytes=d.size_bytes,
                modified_at=d.modified_at,
                pages=d.pages,
            )
            for d in svc(request).store.list_documents()
        ]

    @app.post("/documents", response_model=list[IngestOut])
    async def upload_documents(request: Request, files: Annotated[list[UploadFile], File()]):
        """Upload one or more files. A file with the same name as an earlier upload replaces it."""
        service = svc(request)
        limit = service.settings.max_upload_mb * 1024 * 1024
        results: list[IngestOut] = []
        for upload in files:
            # Only the base name is used, as a label; nothing is written to disk by name.
            name = PurePath(upload.filename or "").name or "upload"
            data = await upload.read(limit + 1)
            if len(data) > limit:
                results.append(
                    IngestOut(
                        source=name,
                        status="failed",
                        error=f"file is larger than {service.settings.max_upload_mb} MB",
                    )
                )
                continue
            try:
                r = await run_in_threadpool(service.ingest, name, data)
                results.append(
                    IngestOut(
                        source=name, status=r.status, document_id=r.document_id, chunks=r.chunks
                    )
                )
            except ParseError as exc:
                results.append(IngestOut(source=name, status="failed", error=str(exc)))
        if all(r.status == "failed" for r in results):
            raise HTTPException(status_code=422, detail=[r.model_dump() for r in results])
        return results

    @app.post("/documents/url", response_model=IngestOut)
    def ingest_url(request: Request, body: UrlIn):
        """Fetch a web page (or a PDF/text file at a URL) and index it."""
        try:
            r = svc(request).ingest_url(body.url)
        except ParseError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return IngestOut(
            source=r.source, status=r.status, document_id=r.document_id, chunks=r.chunks
        )

    @app.delete("/documents/{document_id}", status_code=204)
    def delete_document(request: Request, document_id: int):
        if not svc(request).store.delete_document(document_id):
            raise HTTPException(status_code=404, detail="document not found")

    @app.post("/search", response_model=list[SourceOut])
    def search(request: Request, body: QueryIn):
        """Retrieval only: the chunks most similar to the query, without an answer."""
        return _sources(svc(request).search(body.query, body.top_k))

    @app.post("/ask", response_model=AnswerOut)
    def ask(request: Request, body: AskIn):
        """Answer a question from the indexed documents.

        With `"stream": true` the response is newline-delimited JSON, in order: `step`
        events (each stage starting and finishing, with timings), one `sources` event,
        `thinking` events (a reasoning model's own reasoning, when `think` is on),
        `token` events (the answer; `p` is the model's confidence in that token),
        `stats`, then `done`. An `error` event ends the stream early.
        """
        service = svc(request)
        if not body.stream:
            answer = service.ask(body.question, body.top_k, body.model, body.think)
            return AnswerOut(
                answer=answer.answer,
                model=answer.model.id,
                files=_files(answer.files),
                sources=_sources(answer.sources),
            )

        service.models.spec(body.model)  # an unknown model is a 422, not a stream

        def describe(event) -> dict:
            if isinstance(event, Step):
                return {
                    "type": "step",
                    "step": event.name,
                    "state": event.state,
                    "ms": event.ms,
                    "detail": event.detail,
                }
            if isinstance(event, Context):
                return {
                    "type": "sources",
                    "model": event.model.id,
                    "files": [f.model_dump() for f in _files(event.files)],
                    "sources": [s.model_dump() for s in _sources(event.sources)],
                    "map": {"question": event.question_xy, "sources": event.source_xy},
                }
            assert isinstance(event, ChatEvent)
            if event.kind == "stats":
                return {"type": "stats", **(event.stats or {})}
            kind = "token" if event.kind == "text" else "thinking"
            return {"type": kind, "text": event.text, "p": event.probability}

        def events() -> Iterator[str]:
            try:
                for event in service.ask_events(body.question, body.top_k, body.model, body.think):
                    yield json.dumps(describe(event)) + "\n"
            except (LLMError, StoreError) as exc:
                yield json.dumps({"type": "error", "message": str(exc)}) + "\n"
                return
            yield json.dumps({"type": "done"}) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.get("/map")
    def library_map(request: Request) -> dict:
        """Every indexed passage as a point on a 2D map of the library: passages about
        similar things sit close together. `points` rows are [x, y, group index]."""
        service = svc(request)
        projection = service.store.projection()
        if projection is None:
            return {"groups": [], "points": []}
        _, files = describe_files(service.store.list_documents())
        group_of = {f.document_id: f.folder.split("/")[0] or "(top level)" for f in files}
        groups = sorted(set(group_of.values()))
        index = {name: i for i, name in enumerate(groups)}
        points = [
            [round(float(x), 3), round(float(y), 3), index[group_of[document_id]]]
            for (x, y), document_id in zip(
                projection.coords, projection.document_ids, strict=True
            )
        ]
        return {"groups": groups, "points": points}

    return app


def app_factory() -> FastAPI:
    """Entry point for `uvicorn docs_rag.api:app_factory --factory`."""
    return create_app()
