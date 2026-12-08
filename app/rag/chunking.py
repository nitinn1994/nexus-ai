"""Recursive character splitter with overlap.

Text is split at the coarsest boundary that yields pieces no longer than ``chunk_size``
(paragraphs, then lines, then sentences, then words, then characters), and the pieces are packed
into chunks of up to ``chunk_size`` characters. Each chunk starts with up to ``overlap``
characters of whole pieces from the end of the previous chunk, so a sentence cut at a chunk
boundary still appears whole in one of the two chunks. PDF pages are chunked separately, so
every chunk has one page number to cite.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.rag.extraction import ExtractedDocument

SEPARATORS = ("\n\n", "\n", ". ", " ", "")


@dataclass(frozen=True)
class Chunk:
    index: int  # position in the document, from 0
    text: str
    page: int | None


def chunk_document(document: ExtractedDocument, *, chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in document.pages:
        for text in split_text(page.text, chunk_size=chunk_size, overlap=overlap):
            chunks.append(Chunk(index=len(chunks), text=text, page=page.number))
    return chunks


def split_text(text: str, *, chunk_size: int, overlap: int) -> list[str]:
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")
    return _merge(_pieces(text, SEPARATORS, chunk_size), chunk_size, overlap)


def _pieces(text: str, separators: tuple[str, ...], size: int) -> list[str]:
    """Split into pieces of at most ``size`` characters; separators stay attached."""
    if len(text) <= size:
        return [text]
    separator, rest = separators[0], separators[1:]
    if separator == "":
        return [text[i : i + size] for i in range(0, len(text), size)]
    parts = text.split(separator)
    if len(parts) == 1:
        return _pieces(text, rest, size)
    out: list[str] = []
    for i, part in enumerate(parts):
        piece = part + separator if i < len(parts) - 1 else part
        if not piece:
            continue
        out.extend([piece] if len(piece) <= size else _pieces(piece, rest, size))
    return out


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    window: list[str] = []
    length = 0
    for piece in pieces:
        if window and length + len(piece) > size:
            chunks.append("".join(window))
            # Keep the tail of this chunk as the start of the next one, as long as it is
            # within the overlap and leaves room for the new piece.
            while window and (length > overlap or length + len(piece) > size):
                length -= len(window.pop(0))
        window.append(piece)
        length += len(piece)
    if window:
        chunks.append("".join(window))
    return [c.strip() for c in chunks if c.strip()]
