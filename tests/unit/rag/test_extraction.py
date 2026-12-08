from __future__ import annotations

import io

import pytest
from pypdf import PdfReader, PdfWriter

from app.core.exceptions import (
    DocumentUnreadableError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from app.rag.extraction import MARKDOWN, PDF, TEXT, detect_content_type, extract
from tests.pdf import make_pdf


@pytest.mark.parametrize(
    ("filename", "declared", "expected"),
    [
        ("notes.txt", "application/octet-stream", TEXT),
        ("README.MD", "text/plain", MARKDOWN),  # the extension wins over a generic type
        ("report.pdf", None, PDF),
        ("upload", "application/pdf", PDF),  # no extension: the declared type is used
        ("upload", "text/plain; charset=utf-8", TEXT),
    ],
)
def test_detect_content_type(filename: str, declared: str | None, expected: str) -> None:
    assert detect_content_type(filename, declared) == expected


@pytest.mark.parametrize(
    ("filename", "declared"),
    [("photo.png", "image/png"), ("upload", None), ("doc.docx", "application/pdf")],
)
def test_unsupported_types(filename: str, declared: str | None) -> None:
    with pytest.raises(UnsupportedMediaTypeError) as info:
        detect_content_type(filename, declared)
    assert info.value.details == {
        "supported_extensions": [".markdown", ".md", ".pdf", ".text", ".txt"]
    }


def test_text_is_cleaned() -> None:
    raw = "﻿Title  \r\n\r\n\r\n\r\nBody\x00 text\t\n".encode()
    document = extract(raw, TEXT, max_pdf_pages=10)
    assert document.pages[0].text == "Title\n\nBody text"
    assert document.pages[0].number is None and document.page_count is None
    assert document.char_count == len("Title\n\nBody text")


def test_text_must_be_utf8() -> None:
    with pytest.raises(DocumentUnreadableError, match="UTF-8"):
        extract("café".encode("latin-1"), TEXT, max_pdf_pages=10)


def test_blank_text_is_rejected() -> None:
    with pytest.raises(DocumentUnreadableError, match="no text"):
        extract(b" \n\t\n", MARKDOWN, max_pdf_pages=10)


def test_pdf_pages_keep_their_numbers() -> None:
    data = make_pdf(["Returns are accepted within 30 days.", "", "Shipping takes 3 days."])
    document = extract(data, PDF, max_pdf_pages=10)
    assert document.page_count == 3
    assert [(p.number, p.text) for p in document.pages] == [
        (1, "Returns are accepted within 30 days."),
        (3, "Shipping takes 3 days."),  # the empty page 2 is skipped
    ]


def test_pdf_page_limit() -> None:
    with pytest.raises(PayloadTooLargeError, match="3 pages"):
        extract(make_pdf(["a", "b", "c"]), PDF, max_pdf_pages=2)


def test_pdf_without_text_layer() -> None:
    with pytest.raises(DocumentUnreadableError, match="OCR"):
        extract(make_pdf(["", ""]), PDF, max_pdf_pages=10)


@pytest.mark.parametrize("data", [b"just text", b"%PDF-1.4\nnot really a pdf", b"%PDF-"])
def test_broken_pdf(data: bytes) -> None:
    with pytest.raises(DocumentUnreadableError):
        extract(data, PDF, max_pdf_pages=10)


def _encrypted(user_password: str, owner_password: str | None) -> bytes:
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf(["Secret plan."]))))
    writer.encrypt(user_password, owner_password=owner_password, algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_password_protected_pdf_is_rejected() -> None:
    with pytest.raises(DocumentUnreadableError, match="Password"):
        extract(_encrypted("secret", None), PDF, max_pdf_pages=10)


def test_pdf_with_only_an_owner_password_is_read() -> None:
    document = extract(_encrypted("", "owner"), PDF, max_pdf_pages=10)
    assert document.pages[0].text == "Secret plan."
