"""Split text into overlapping chunks that respect paragraph and sentence boundaries."""

import re
from dataclasses import dataclass

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class _Piece:
    text: str
    starts_paragraph: bool


def _pieces(text: str, size: int) -> list[_Piece]:
    """Paragraphs, with any paragraph longer than `size` broken into sentences or hard cuts."""
    pieces: list[_Piece] = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        if len(paragraph) <= size:
            pieces.append(_Piece(paragraph, True))
            continue
        first = True
        for sentence in _SENTENCE_BREAK.split(paragraph):
            for start in range(0, len(sentence), size):
                part = sentence[start : start + size].strip()
                if part:
                    pieces.append(_Piece(part, first))
                    first = False
    return pieces


def _join(pieces: list[_Piece]) -> str:
    out = ""
    for i, piece in enumerate(pieces):
        if i:
            out += "\n\n" if piece.starts_paragraph else " "
        out += piece.text
    return out


def _joined_length(pieces: list[_Piece]) -> int:
    return len(_join(pieces))


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Pack text into chunks of at most `size` characters.

    Each chunk after the first starts with the tail of the previous one (up to
    `overlap` characters of whole pieces) so a fact that straddles a boundary
    is still retrievable.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    chunks: list[str] = []
    current: list[_Piece] = []
    fresh = 0  # pieces in `current` that are not carried-over overlap

    for piece in _pieces(text, size):
        if current and _joined_length([*current, piece]) > size:
            if fresh:
                chunks.append(_join(current))
            tail: list[_Piece] = []
            for previous in reversed(current):
                if _joined_length([previous, *tail, piece]) > size:
                    break
                if _joined_length([previous, *tail]) > overlap:
                    break
                tail.insert(0, previous)
            current = tail
            fresh = 0
        current.append(piece)
        fresh += 1

    if fresh:
        chunks.append(_join(current))
    return chunks
