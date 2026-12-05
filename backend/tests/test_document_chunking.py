
import pytest

from app.services.document_chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    TextChunk,
    chunk_extracted_pages,
)
from app.services.document_extraction import ExtractedPage


def test_chunk_short_document():
    pages = [
        ExtractedPage(
            page_number=1,
            content="Hello NEXA",
        )
    ]

    result = chunk_extracted_pages(pages)

    assert len(result) == 1
    assert result[0].chunk_index == 0
    assert result[0].content == "Hello NEXA"
    assert result[0].page_number == 1


def test_large_document_is_split():
    content = "word " * 500

    pages = [
        ExtractedPage(
            page_number=1,
            content=content,
        )
    ]

    result = chunk_extracted_pages(
        pages,
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(result) > 1

    assert all(
        len(chunk.content) <= 100
        for chunk in result
    )


def test_chunk_indexes_are_sequential():
    pages = [
        ExtractedPage(1, "word " * 100),
        ExtractedPage(2, "another " * 100),
    ]

    result = chunk_extracted_pages(
        pages,
        chunk_size=100,
        chunk_overlap=20,
    )

    indexes = [
        chunk.chunk_index
        for chunk in result
    ]

    assert indexes == list(range(len(result)))


def test_page_numbers_are_preserved():
    pages = [
        ExtractedPage(1, "first " * 100),
        ExtractedPage(2, "second " * 100),
    ]

    result = chunk_extracted_pages(
        pages,
        chunk_size=100,
        chunk_overlap=20,
    )

    assert any(chunk.page_number == 1 for chunk in result)
    assert any(chunk.page_number == 2 for chunk in result)


def test_empty_pages_are_ignored():
    pages = [
        ExtractedPage(1, ""),
        ExtractedPage(2, "   "),
        ExtractedPage(3, "Actual content"),
    ]

    result = chunk_extracted_pages(pages)

    assert len(result) == 1
    assert result[0].content == "Actual content"
    assert result[0].page_number == 3


def test_chunks_have_overlapping_content():
    content = " ".join(
        f"word{i}" for i in range(100)
    )

    pages = [
        ExtractedPage(1, content)
    ]

    result = chunk_extracted_pages(
        pages,
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(result) > 1

    assert any(
        first.content.split()[-1]
        in second.content.split()
        for first, second in zip(result, result[1:])
    )


def test_default_chunk_configuration():
    assert DEFAULT_CHUNK_SIZE == 1000
    assert DEFAULT_CHUNK_OVERLAP == 150


@pytest.mark.parametrize(
    "chunk_size, overlap",
    [
        (0, 0),
        (-1, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_invalid_chunk_configuration(
    chunk_size,
    overlap,
):
    pages = [
        ExtractedPage(1, "Some document content")
    ]

    with pytest.raises(ValueError):
        chunk_extracted_pages(
            pages,
            chunk_size=chunk_size,
            chunk_overlap=overlap,
        )


def test_empty_document_returns_no_chunks():
    result = chunk_extracted_pages([])

    assert result == []


def test_chunk_results_are_immutable():
    result = chunk_extracted_pages(
        [ExtractedPage(1, "NEXA document")]
    )

    assert isinstance(result[0], TextChunk)

    with pytest.raises(AttributeError):
        result[0].content = "Changed"
