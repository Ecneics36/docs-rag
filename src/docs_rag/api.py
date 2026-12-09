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
from .ollama import LLMError, OllamaClient
from .parsers import ParseError
from .service import RagService
from .store import Hit, Store, StoreError

_INDEX_HTML = Path(__file__).parent / "static" / "index.html"


class DocumentOut(BaseModel):
    id: int
    source: str
    chunks: int
    added_at: str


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
    stream: bool = False


class SourceOut(BaseModel):
    n: int  # the citation number used in the answer, e.g. [1]
    document_id: int
    source: str
    location: str | None
    score: float
    text: str


class AnswerOut(BaseModel):
    answer: str
    sources: list[SourceOut]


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
    llm = OllamaClient(
        settings.ollama_url, settings.chat_model, settings.embed_model, settings.request_timeout_s
    )
    return RagService(settings, Store(settings.db_path), llm)


def create_app(service: RagService | None = None) -> FastAPI:
    """Build the app. Pass a service to inject one (tests); otherwise it is built from settings."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or build_service()
        yield
        if service is None:
            app.state.service.store.close()
            app.state.service.llm.close()

    app = FastAPI(title="docs-rag", version="0.1.0", lifespan=lifespan)

    def svc(request: Request) -> RagService:
        return request.app.state.service

    @app.exception_handler(LLMError)
    async def _llm_error(_: Request, exc: LLMError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(StoreError)
    async def _store_error(_: Request, exc: StoreError):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/", include_in_schema=False)
    def web_ui() -> FileResponse:
        return FileResponse(_INDEX_HTML, media_type="text/html")

    @app.get("/health")
    def health(request: Request) -> dict:
        service = svc(request)
        ollama = service.llm.status()
        ok = ollama["reachable"] and not ollama["missing_models"]
        return {
            "status": "ok" if ok else "degraded",
            "ollama": ollama,
            "documents": len(service.store.list_documents()),
        }

    @app.get("/documents", response_model=list[DocumentOut])
    def list_documents(request: Request):
        return [
            DocumentOut(id=d.id, source=d.source, chunks=d.chunk_count, added_at=d.added_at)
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

        With `"stream": true` the response is newline-delimited JSON: one
        `sources` event, then `token` events, then `done` (or `error`).
        """
        service = svc(request)
        if not body.stream:
            answer = service.ask(body.question, body.top_k)
            return AnswerOut(answer=answer.answer, sources=_sources(answer.sources))

        hits, tokens = service.ask_stream(body.question, body.top_k)

        def events() -> Iterator[str]:
            sources = [s.model_dump() for s in _sources(hits)]
            yield json.dumps({"type": "sources", "sources": sources}) + "\n"
            try:
                for token in tokens:
                    yield json.dumps({"type": "token", "text": token}) + "\n"
            except LLMError as exc:
                yield json.dumps({"type": "error", "message": str(exc)}) + "\n"
                return
            yield json.dumps({"type": "done"}) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    return app


def app_factory() -> FastAPI:
    """Entry point for `uvicorn docs_rag.api:app_factory --factory`."""
    return create_app()
