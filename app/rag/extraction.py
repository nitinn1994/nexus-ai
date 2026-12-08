"""Text extraction from uploaded files: plain text, Markdown and PDF (text layer only).

Synchronous and CPU-bound for PDFs; callers run it in a worker thread. Scanned PDFs without a
text layer are rejected, because OCR is not supported.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import PurePath

from pypdf import PasswordType, PdfReader
from pypdf.errors import PyPdfError

from app.core.exceptions import (
    DocumentUnreadableError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)

PDF = "application/pdf"
TEXT = "text/plain"
MARKDOWN = "text/markdown"

_BY_EXTENSION = {".txt": TEXT, ".text": TEXT, ".md": MARKDOWN, ".markdown": MARKDOWN, ".pdf": PDF}
SUPPORTED_EXTENSIONS = sorted(_BY_EXTENSION)


@dataclass(frozen=True)
class Page:
    number: int | None  # 1-based PDF page; None for text files
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    content_type: str
    pages: list[Page]
    page_count: int | None  # PDFs only

    @property
    def char_count(self) -> int:
        return sum(len(p.text) for p in self.pages)


def detect_content_type(filename: str, declared: str | None) -> str:
    """Decide the type from the file extension, or the declared type if there is none.

    The extension wins because browsers and HTTP clients often send a generic declared type
    (``application/octet-stream``) or ``text/plain`` for Markdown.
    """
    suffix = PurePath(filename).suffix.lower()
    if suffix in _BY_EXTENSION:
        return _BY_EXTENSION[suffix]
    base = (declared or "").split(";")[0].strip().lower()
    # The declared type is trusted only for names without an extension: "report.docx"
    # declared as application/pdf is not a PDF.
    if not suffix and base in _BY_EXTENSION.values():
        return base
    raise UnsupportedMediaTypeError(
        "Unsupported file type",
        details={"supported_extensions": SUPPORTED_EXTENSIONS},
    )


def extract(data: bytes, content_type: str, *, max_pdf_pages: int) -> ExtractedDocument:
    if content_type == PDF:
        return _extract_pdf(data, max_pdf_pages)
    if content_type in (TEXT, MARKDOWN):
        return _extract_text(data, content_type)
    raise UnsupportedMediaTypeError(f"Unsupported content type '{content_type}'")


def _extract_text(data: bytes, content_type: str) -> ExtractedDocument:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DocumentUnreadableError("Text files must be UTF-8 encoded") from None
    text = _clean(text)
    if not text:
        raise DocumentUnreadableError("The document contains no text")
    return ExtractedDocument(content_type=content_type, pages=[Page(None, text)], page_count=None)


def _extract_pdf(data: bytes, max_pages: int) -> ExtractedDocument:
    # The header may be preceded by junk; PDF readers accept it within the first 1024 bytes.
    if b"%PDF-" not in data[:1024]:
        raise DocumentUnreadableError("The file is not a PDF")
    try:
        reader = PdfReader(io.BytesIO(data))
        # Many PDFs are encrypted with only an owner password (an empty user password);
        # those can be read. Anything needing a password cannot.
        if reader.is_encrypted and reader.decrypt("") == PasswordType.NOT_DECRYPTED:
            raise DocumentUnreadableError("Password-protected PDFs are not supported")
        page_count = len(reader.pages)
        if page_count > max_pages:
            raise PayloadTooLargeError(
                f"The PDF has {page_count} pages; at most {max_pages} are allowed"
            )
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = _clean(page.extract_text() or "")
            if text:
                pages.append(Page(number, text))
    except (DocumentUnreadableError, PayloadTooLargeError):
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        # pypdf raises a mix of its own and builtin errors on malformed files.
        raise DocumentUnreadableError(
            "The PDF could not be read", details={"reason": type(exc).__name__}
        ) from None
    if not pages:
        raise DocumentUnreadableError(
            "The PDF has no extractable text (scanned PDFs need OCR, which is not supported)"
        )
    return ExtractedDocument(content_type=PDF, pages=pages, page_count=page_count)


_TRAILING_SPACE = re.compile(r"[ \t]+\n")
_BLANK_LINES = re.compile(r"\n{3,}")


def _clean(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _TRAILING_SPACE.sub("\n", text)
    return _BLANK_LINES.sub("\n\n", text).strip()
