"""Facts about the indexed files themselves: names, folders, types, sizes, dates.

Retrieval only ever sees document text, so a question like "which file is the
largest?" cannot be answered from excerpts. Two things fix that:

- an overview of the whole library, included with every question;
- a `FileQuery` (filter, sort, limit) that the chat model fills in as structured
  output when the question is about the files, and which is run here in code. The
  model picks the query; the counting, sorting and sizes are computed, not guessed.
"""

import json
import os
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .store import Document

FileType = Literal["pdf", "docx", "md", "txt", "html"]
_TYPE_BY_SUFFIX: dict[str, FileType] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".md": "md",
    ".markdown": "md",
    ".txt": "txt",
    ".html": "html",
    ".htm": "html",
}
MAX_LISTED = 50


@dataclass(frozen=True)
class FileInfo:
    document_id: int
    source: str
    name: str
    folder: str  # relative to the library's common root; "" for uploads and URLs
    type: str
    size_bytes: int | None
    modified_at: str | None  # ISO instant the file was last modified, when known
    added_at: str
    pages: int | None
    chunks: int


def _is_path(source: str) -> bool:
    return source.startswith("/")


def describe_files(documents: list[Document]) -> tuple[str, list[FileInfo]]:
    """The library's common root folder, and one FileInfo per document."""
    folders = [os.path.dirname(d.source) for d in documents if _is_path(d.source)]
    root = os.path.commonpath(folders) if folders else ""
    files = []
    for d in documents:
        on_disk = _is_path(d.source)
        folder = os.path.relpath(os.path.dirname(d.source), root) if on_disk else ""
        suffix = PurePosixPath(d.source).suffix.lower()
        files.append(
            FileInfo(
                document_id=d.id,
                source=d.source,
                name=os.path.basename(d.source) if on_disk else d.source,
                folder="" if folder == "." else folder,
                type=_TYPE_BY_SUFFIX.get(suffix, "html" if "://" in d.source else "other"),
                size_bytes=d.size_bytes,
                modified_at=d.modified_at,
                added_at=d.added_at,
                pages=d.pages,
                chunks=d.chunk_count,
            )
        )
    return root, files


class FileQuery(BaseModel):
    """What the chat model returns when asked to plan a question about the files."""

    about_files: bool = Field(
        description="True if the question is about the files themselves (how many, which, "
        "names, sizes, dates, types, folders) rather than about what a document says."
    )
    name_contains: str | None = Field(
        default=None, description="Only files whose name contains this text."
    )
    folder_contains: str | None = Field(
        default=None, description="Only files whose folder path contains this text."
    )
    file_type: Literal["any", "pdf", "docx", "md", "txt", "html"] = "any"
    sort_by: Literal["size", "modified", "added", "pages", "name"] = "name"
    descending: bool = Field(
        default=False, description="True for largest, newest or longest first."
    )
    limit: int = Field(default=10, description="How many files to list, 1 to 50.")

    @field_validator("name_contains", "folder_contains", mode="before")
    @classmethod
    def _blank_is_none(cls, value):
        return value.strip() or None if isinstance(value, str) else value

    @field_validator("limit", mode="after")
    @classmethod
    def _clamp(cls, value: int) -> int:
        return max(1, min(MAX_LISTED, value))


_PLAN_EXAMPLES: list[tuple[str, dict]] = [
    (
        "Which is the largest file?",
        {"about_files": True, "sort_by": "size", "descending": True, "limit": 5},
    ),
    ("How many PDFs do I have?", {"about_files": True, "file_type": "pdf", "limit": 5}),
    (
        "What are my newest documents?",
        {"about_files": True, "sort_by": "modified", "descending": True, "limit": 10},
    ),
    (
        "What files are in the Taxes folder?",
        {"about_files": True, "folder_contains": "Taxes", "limit": 50},
    ),
    (
        "Do I have a file called resume?",
        {"about_files": True, "name_contains": "resume", "limit": 10},
    ),
    (
        "Which Word document has the most pages?",
        {
            "about_files": True,
            "file_type": "docx",
            "sort_by": "pages",
            "descending": True,
            "limit": 5,
        },
    ),
    ("What does my lease say about pets?", {"about_files": False}),
    ("When is the rent due?", {"about_files": False}),
]

PLAN_SYSTEM_PROMPT = (
    "You plan a lookup over the user's indexed files. Decide whether the question is "
    "about the files themselves (how many, which is largest/newest/longest, file names, "
    "types, folders, dates) or about what the documents say. Reply with JSON only.\n\n"
    "Examples:\n" + "\n".join(f'"{q}" -> {json.dumps(plan)}' for q, plan in _PLAN_EXAMPLES)
)


@dataclass(frozen=True)
class Listing:
    query: FileQuery
    matches: int  # files matching the filter, before the limit
    total_size: int  # bytes, over the matches whose size is known
    unknown_sizes: int
    items: list[FileInfo]


def _sort_key(sort_by: str):
    return {
        "size": lambda f: f.size_bytes,
        "modified": lambda f: f.modified_at,
        "added": lambda f: f.added_at,
        "pages": lambda f: f.pages,
        "name": lambda f: f.name.lower(),
    }[sort_by]


def select(files: list[FileInfo], query: FileQuery) -> Listing:
    """Run a file query. Files missing the sort value go last, whatever the direction."""
    matches = [
        f
        for f in files
        if (query.file_type == "any" or f.type == query.file_type)
        and (not query.name_contains or query.name_contains.lower() in f.name.lower())
        and (not query.folder_contains or query.folder_contains.lower() in f.folder.lower())
    ]
    key = _sort_key(query.sort_by)
    known = sorted((f for f in matches if key(f) is not None), key=key, reverse=query.descending)
    unknown = sorted((f for f in matches if key(f) is None), key=lambda f: f.name.lower())
    return Listing(
        query=query,
        matches=len(matches),
        total_size=sum(f.size_bytes or 0 for f in matches),
        unknown_sizes=sum(f.size_bytes is None for f in matches),
        items=(known + unknown)[: query.limit],
    )


def format_size(size: int | None) -> str:
    if size is None:
        return "size unknown"
    value = float(size)
    for unit in ("bytes", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{int(value)} {unit}" if unit == "bytes" else f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def _local_date(instant: str | None) -> str | None:
    if not instant:
        return None
    return datetime.fromisoformat(instant).astimezone().date().isoformat()


def _line(f: FileInfo) -> str:
    parts = [f.name]
    if f.folder:
        parts.append(f"folder: {f.folder}")
    parts += [f.type, format_size(f.size_bytes)]
    if modified := _local_date(f.modified_at):
        parts.append(f"modified {modified}")
    if f.pages:
        parts.append(f"{f.pages} pages")
    parts.append(f"indexed {_local_date(f.added_at)}")
    return "- " + " | ".join(parts)


def _size_summary(total: int, unknown: int) -> str:
    text = f"{format_size(total)} in total"
    return text + (f" (not counting {unknown} whose size is not recorded)" if unknown else "")


def render_overview(root: str, files: list[FileInfo]) -> str:
    by_type = Counter(f.type for f in files)
    types = ", ".join(f"{count} {kind}" for kind, count in by_type.most_common())
    unknown = sum(f.size_bytes is None for f in files)
    lines = [
        f"The library has {len(files)} files: {types}.",
        "Together they are " + _size_summary(sum(f.size_bytes or 0 for f in files), unknown) + ".",
    ]
    if root:
        lines.append(f"Folder paths below are relative to {root}.")
    for title, sort_by in (("Largest files", "size"), ("Most recently modified", "modified")):
        top = select(files, FileQuery(about_files=True, sort_by=sort_by, descending=True, limit=3))
        ranked = [f for f in top.items if _sort_key(sort_by)(f) is not None]
        if ranked:
            lines.append(f"{title}:")
            lines += [_line(f) for f in ranked]
    return "\n".join(lines)


def render_listing(listing: Listing) -> str:
    q = listing.query
    filters = [
        f"type {q.file_type}" if q.file_type != "any" else "",
        f'name containing "{q.name_contains}"' if q.name_contains else "",
        f'folder containing "{q.folder_contains}"' if q.folder_contains else "",
    ]
    scope = ", ".join(f for f in filters if f) or "all files"
    order = f"sorted by {q.sort_by}, " + ("descending" if q.descending else "ascending")
    header = (
        f"File lookup ({scope}): {listing.matches} files match, "
        f"{_size_summary(listing.total_size, listing.unknown_sizes)}."
    )
    if not listing.items:
        return header
    shown = (
        f"All {listing.matches} listed"
        if listing.matches == len(listing.items)
        else f"The first {len(listing.items)} listed"
    )
    return "\n".join([header, f"{shown}, {order}:"] + [_line(f) for f in listing.items])
