"""Command line: serve the API, index files and folders, ask questions."""

import argparse
import sys
from pathlib import Path

from .api import build_service
from .files import format_size
from .models import ModelsFileError, UnknownModel
from .ollama import ChatEvent, LLMError
from .parsers import ParseError
from .service import Context, RagService
from .store import StoreError


def _ingest(service: RagService, paths: list[str]) -> int:
    failures = 0
    for raw in paths:
        if raw.startswith(("http://", "https://")):
            targets: list[Path | str] = [raw]
        else:
            path = Path(raw)
            if not path.expanduser().exists():
                print(f"failed     {raw}: no such file or folder", file=sys.stderr)
                failures += 1
                continue
            targets = list(service.discover(path))
            if not targets:
                print(f"           {raw}: no supported documents found")
        for target in targets:
            try:
                if isinstance(target, str):
                    result = service.ingest_url(target)
                else:
                    result = service.ingest_file(target)
                print(f"{result.status:<10} {result.source} ({result.chunks} chunks)")
            except ParseError as exc:
                print(f"failed     {target}: {exc}", file=sys.stderr)
                failures += 1
    return 1 if failures else 0


def _ask(
    service: RagService, question: str, top_k: int | None, model: str | None, think: bool
) -> int:
    context: Context | None = None
    thinking = False
    for event in service.ask_events(question, top_k, model, think or None):
        if isinstance(event, Context):
            context = event
            if event.model.destination:
                label = event.model.label or event.model.id
                print(f"[{label}: excerpts are sent to {event.model.destination}]\n")
        elif isinstance(event, ChatEvent) and event.kind == "thinking":
            if not thinking:
                print("Reasoning:\n", end="")
                thinking = True
            print(event.text, end="", flush=True)
        elif isinstance(event, ChatEvent) and event.kind == "text":
            if thinking:
                print("\n\nAnswer:")
                thinking = False
            print(event.text, end="", flush=True)
    print()
    if context and context.files:
        print("\nFiles looked up:")
        for f in context.files:
            where = f"  ({f.folder})" if f.folder else ""
            print(f"  {f.name}{where}  {format_size(f.size_bytes)}")
    if context and context.sources:
        print("\nSources:")
        for n, hit in enumerate(context.sources, start=1):
            where = f" ({hit.location})" if hit.location else ""
            print(f"  [{n}] {hit.source}{where}  score {hit.score:.2f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docs-rag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true", help="restart on code changes")

    ingest = sub.add_parser("ingest", help="index files, folders (recursively) or URLs")
    ingest.add_argument("paths", nargs="+")

    ask = sub.add_parser("ask", help="ask a question about the indexed documents")
    ask.add_argument("question")
    ask.add_argument("-k", "--top-k", type=int, default=None)
    ask.add_argument("-m", "--model", default=None, help="chat model id (see `docs-rag models`)")

    ask.add_argument(
        "--think", action="store_true", help="show the model's reasoning, if it has any"
    )

    sub.add_parser("models", help="list the chat models you can switch between")

    sub.add_parser("list", help="list indexed documents")

    remove = sub.add_parser("remove", help="remove a document by id")
    remove.add_argument("document_id", type=int)

    sub.add_parser("reset", help="delete the whole index")

    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "docs_rag.api:app_factory",
            factory=True,
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    try:
        service = build_service()
    except ModelsFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        if args.command == "ingest":
            return _ingest(service, args.paths)
        if args.command == "ask":
            return _ask(service, args.question, args.top_k, args.model, args.think)
        if args.command == "models":
            for m in service.models.describe():
                where = f"hosted at {m['destination']}" if m["destination"] else "local"
                note = f"  ({m['unavailable_reason']})" if m["unavailable_reason"] else ""
                mark = "*" if m["default"] else " "
                print(f"{mark} {m['id']:<16} {m['label']:<18} {where}{note}")
            return 0
        if args.command == "list":
            documents = service.store.list_documents()
            for d in documents:
                size = format_size(d.size_bytes)
                print(f"{d.id:>5}  {d.chunk_count:>5} chunks  {size:>12}  {d.source}")
            if not documents:
                print("No documents indexed.")
            return 0
        if args.command == "remove":
            if not service.store.delete_document(args.document_id):
                print(f"No document with id {args.document_id}.", file=sys.stderr)
                return 1
            return 0
        if args.command == "reset":
            service.store.reset()
            print("Index cleared.")
            return 0
    except (LLMError, StoreError, UnknownModel) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        service.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
