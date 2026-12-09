"""Turn a document's bytes into plain-text sections."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePath


class ParseError(ValueError):
    """The document cannot be read, or holds no text."""


@dataclass(frozen=True)
class Section:
    text: str
    location: str | None = None  # e.g. "page 3"; shown with the source in citations


def _parse_text(data: bytes) -> list[Section]:
    return [Section(data.decode("utf-8-sig", errors="replace"))]


def _parse_pdf(data: bytes) -> list[Section]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ParseError("PDF is password-protected")
        return [
            Section(page.extract_text() or "", f"page {number}")
            for number, page in enumerate(reader.pages, start=1)
        ]
    except PyPdfError as exc:
        raise ParseError(f"could not read PDF: {exc}") from exc


def _parse_docx(data: bytes) -> list[Section]:
    from zipfile import BadZipFile

    from docx import Document
    from docx.opc.exceptions import PackageNotFoundError

    try:
        document = Document(BytesIO(data))
    except (PackageNotFoundError, BadZipFile, KeyError, ValueError) as exc:
        raise ParseError(f"could not read Word document: {exc}") from exc

    blocks = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            blocks.append(" | ".join(cell.text.strip() for cell in row.cells))
    return [Section("\n\n".join(blocks))]


def _parse_html(data: bytes) -> list[Section]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(["script", "style", "noscript", "template", "svg", "nav", "footer"]):
        tag.decompose()
    lines = (line.strip() for line in soup.get_text("\n").splitlines())
    return [Section("\n\n".join(line for line in lines if line))]


_PARSERS = {
    ".txt": _parse_text,
    ".md": _parse_text,
    ".markdown": _parse_text,
    ".pdf": _parse_pdf,
    ".docx": _parse_docx,
    ".html": _parse_html,
    ".htm": _parse_html,
}

SUPPORTED_SUFFIXES = frozenset(_PARSERS)

_CONTENT_TYPE_SUFFIX = {
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "application/pdf": ".pdf",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
}


def suffix_for_content_type(content_type: str | None) -> str | None:
    if not content_type:
        return None
    return _CONTENT_TYPE_SUFFIX.get(content_type.split(";")[0].strip().lower())


def is_supported(name: str) -> bool:
    return PurePath(name).suffix.lower() in SUPPORTED_SUFFIXES


def parse(name: str, data: bytes, suffix: str | None = None) -> list[Section]:
    """Parse by file suffix (or an explicit one). Returns only sections that hold text."""
    suffix = (suffix or PurePath(name).suffix).lower()
    parser = _PARSERS.get(suffix)
    if parser is None:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise ParseError(f"unsupported file type '{suffix or name}' (supported: {supported})")

    sections = [s for s in parser(data) if s.text.strip()]
    if not sections:
        raise ParseError("no extractable text (a scanned PDF needs OCR first)")
    return sections
