
from uuid import uuid4

import pytest

from app.services.context_builder import ContextSource
from app.services.citation_validator import validate_citations


def make_source(source_id):
    return ContextSource(
        source_id=source_id,
        document_id=uuid4(),
        filename="security.pdf",
        chunk_index=0,
        page_number=1,
        similarity=0.95,
    )


def test_valid_citations_are_accepted():
    sources = [
        make_source("S1"),
        make_source("S2"),
    ]

    result = validate_citations(
        answer="JWT authentication is used [S1]. Refresh tokens rotate [S2].",
        sources=sources,
    )

    assert result.is_valid is True
    assert result.cited_source_ids == ["S1", "S2"]
    assert result.invalid_source_ids == []
    assert result.missing_citations is False


def test_unknown_citation_is_rejected():
    sources = [make_source("S1")]

    result = validate_citations(
        answer="Authentication uses JWT [S1]. Authorization uses roles [S5].",
        sources=sources,
    )

    assert result.is_valid is False
    assert result.cited_source_ids == ["S1", "S5"]
    assert result.invalid_source_ids == ["S5"]


def test_answer_without_citations_is_rejected_when_sources_exist():
    sources = [make_source("S1")]

    result = validate_citations(
        answer="Authentication uses JWT tokens.",
        sources=sources,
    )

    assert result.is_valid is False
    assert result.cited_source_ids == []
    assert result.missing_citations is True


def test_no_sources_does_not_require_citations():
    result = validate_citations(
        answer="The available documents do not contain enough information.",
        sources=[],
    )

    assert result.is_valid is True
    assert result.cited_source_ids == []
    assert result.invalid_source_ids == []
    assert result.missing_citations is False


def test_citations_without_available_sources_are_rejected():
    result = validate_citations(
        answer="Authentication uses JWT [S1].",
        sources=[],
    )

    assert result.is_valid is False
    assert result.invalid_source_ids == ["S1"]


def test_duplicate_citations_are_returned_once():
    sources = [make_source("S1")]

    result = validate_citations(
        answer="JWT is used [S1]. Authentication is secure [S1].",
        sources=sources,
    )

    assert result.is_valid is True
    assert result.cited_source_ids == ["S1"]


def test_duplicate_source_ids_are_rejected():
    sources = [
        make_source("S1"),
        make_source("S1"),
    ]

    with pytest.raises(ValueError, match="Duplicate source ID"):
        validate_citations(
            answer="JWT authentication [S1].",
            sources=sources,
        )


@pytest.mark.parametrize("answer", ["", "   ", None, 123])
def test_invalid_answer_is_rejected(answer):
    with pytest.raises(ValueError, match="Answer must not be empty"):
        validate_citations(answer, [])


def test_invalid_sources_argument_is_rejected():
    with pytest.raises(ValueError, match="Sources must be a list"):
        validate_citations("Some answer", None)


def test_citation_like_text_without_valid_format_is_not_recognized():
    sources = [make_source("S1")]

    result = validate_citations(
        answer="Authentication uses JWT [source S1].",
        sources=sources,
    )

    assert result.is_valid is False
    assert result.missing_citations is True
