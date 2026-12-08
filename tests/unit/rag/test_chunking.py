from __future__ import annotations

from itertools import pairwise

import pytest

from app.rag.chunking import chunk_document, split_text
from app.rag.extraction import ExtractedDocument, Page


def test_short_text_is_one_chunk() -> None:
    assert split_text("  Hello world.  ", chunk_size=100, overlap=10) == ["Hello world."]


def test_chunks_respect_size_and_prefer_paragraphs() -> None:
    paragraphs = [f"Paragraph {i} " + "word " * 30 for i in range(6)]  # ~170 chars each
    chunks = split_text("\n\n".join(paragraphs), chunk_size=400, overlap=0)
    assert all(len(c) <= 400 for c in chunks)
    # Paragraph boundaries are kept: every chunk starts at a paragraph start.
    assert all(c.startswith("Paragraph") for c in chunks)
    assert "".join(chunks).count("Paragraph") == 6  # nothing lost or duplicated without overlap


def test_overlap_repeats_the_tail_of_the_previous_chunk() -> None:
    sentences = [f"Sentence number {i} is here. " for i in range(40)]  # 29-30 chars each
    chunks = split_text("".join(sentences), chunk_size=200, overlap=60)
    assert len(chunks) > 3
    for previous, current in pairwise(chunks):
        first_sentence = current.split(". ")[0]
        assert first_sentence in previous  # the next chunk starts inside the previous one
    assert all(len(c) <= 200 for c in chunks)


def test_every_sentence_survives_whole_in_some_chunk() -> None:
    sentences = [f"Fact {i} says the value is {i * 7}." for i in range(60)]
    chunks = split_text(" ".join(sentences), chunk_size=150, overlap=40)
    for sentence in sentences:
        assert any(sentence in c for c in chunks), sentence


def test_unbroken_text_is_split_hard() -> None:
    chunks = split_text("x" * 250, chunk_size=100, overlap=20)
    assert [len(c) for c in chunks] == [100, 100, 50]


def test_long_line_falls_back_to_words() -> None:
    text = " ".join(["alpha"] * 100)  # one 599-char line
    chunks = split_text(text, chunk_size=100, overlap=0)
    assert all(len(c) <= 100 for c in chunks)
    assert all(set(c.split()) == {"alpha"} for c in chunks)


@pytest.mark.parametrize(("size", "overlap"), [(100, 100), (100, -1)])
def test_invalid_overlap(size: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="overlap"):
        split_text("text", chunk_size=size, overlap=overlap)


def test_pdf_pages_are_chunked_separately_with_page_numbers() -> None:
    document = ExtractedDocument(
        content_type="application/pdf",
        pages=[Page(1, "First page. " * 20), Page(3, "Third page.")],
        page_count=3,
    )
    chunks = chunk_document(document, chunk_size=100, overlap=0)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert {c.page for c in chunks[:-1]} == {1}
    assert (chunks[-1].page, chunks[-1].text) == (3, "Third page.")
