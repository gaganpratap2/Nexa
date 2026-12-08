
from uuid import uuid4

import pytest

from app.services.context_builder import build_context
from app.services.retrieval_service import SearchResult


def make_result(
    document_id=None,
    filename="architecture.pdf",
    chunk_index=0,
    content="Authentication uses JWT tokens.",
    page_number=1,
    similarity=0.95,
):
    return SearchResult(
        document_id=document_id or uuid4(),
        filename=filename,
        chunk_index=chunk_index,
        content=content,
        page_number=page_number,
        similarity=similarity,
    )


def test_build_context_includes_retrieved_chunks():
    results = [
        make_result(chunk_index=0, content="JWT authentication."),
        make_result(chunk_index=1, content="Refresh token rotation."),
    ]

    built = build_context(results)

    assert built.included_chunks == 2
    assert built.skipped_chunks == 0
    assert "[S1]" in built.context
    assert "[S2]" in built.context
    assert "JWT authentication." in built.context
    assert "Refresh token rotation." in built.context


def test_build_context_preserves_source_metadata():
    document_id = uuid4()
    result = make_result(
        document_id=document_id,
        filename="security.pdf",
        chunk_index=4,
        page_number=7,
        similarity=0.91,
    )

    built = build_context([result])

    assert len(built.sources) == 1

    source = built.sources[0]
    assert source.source_id == "S1"
    assert source.document_id == document_id
    assert source.filename == "security.pdf"
    assert source.chunk_index == 4
    assert source.page_number == 7
    assert source.similarity == 0.91


def test_build_context_removes_duplicate_chunks():
    document_id = uuid4()

    results = [
        make_result(document_id=document_id, chunk_index=2),
        make_result(document_id=document_id, chunk_index=2),
        make_result(document_id=document_id, chunk_index=3),
    ]

    built = build_context(results)

    assert built.included_chunks == 2
    assert len(built.sources) == 2


def test_build_context_respects_character_limit():
    results = [
        make_result(content="A" * 100),
        make_result(content="B" * 100),
    ]

    built = build_context(results, max_chars=180)

    assert len(built.context) <= 180
    assert built.included_chunks == 1
    assert built.skipped_chunks == 1


def test_build_context_skips_oversized_chunk():
    results = [
        make_result(content="X" * 500),
    ]

    built = build_context(results, max_chars=100)

    assert built.context == ""
    assert built.included_chunks == 0
    assert built.skipped_chunks == 1


def test_build_context_handles_empty_results():
    built = build_context([])

    assert built.context == ""
    assert built.sources == []
    assert built.included_chunks == 0
    assert built.skipped_chunks == 0


@pytest.mark.parametrize("max_chars", [0, -1])
def test_build_context_rejects_invalid_character_limit(max_chars):
    with pytest.raises(ValueError):
        build_context([], max_chars=max_chars)


@pytest.mark.parametrize("max_chars", [True, 1.5, "100"])
def test_build_context_rejects_non_integer_character_limit(max_chars):
    with pytest.raises(ValueError):
        build_context([], max_chars=max_chars)
