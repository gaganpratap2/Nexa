
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from app.services.context_builder import ContextSource
from app.services.retrieval_service import SearchResult
from app.services import rag_service


def make_search_result(
    document_id=None,
    chunk_index=0,
    content="JWT authentication uses access tokens.",
):
    return SearchResult(
        document_id=document_id or uuid4(),
        filename="security.pdf",
        chunk_index=chunk_index,
        content=content,
        page_number=3,
        similarity=0.92,
    )


def test_rag_pipeline_combines_retrieval_and_context(
    monkeypatch,
):
    organization_id = uuid4()
    db = MagicMock()

    results = [
        make_search_result(chunk_index=0),
        make_search_result(
            chunk_index=1,
            content="Refresh tokens are rotated.",
        ),
    ]

    mock_search = MagicMock(return_value=results)

    monkeypatch.setattr(
        rag_service,
        "semantic_search",
        mock_search,
    )

    response = rag_service.retrieve_context(
        db=db,
        organization_id=organization_id,
        query="  How does authentication work?  ",
        top_k=5,
        min_similarity=0.75,
    )

    assert response.query == "How does authentication work?"
    assert response.retrieved_chunks == 2
    assert response.included_chunks == 2
    assert response.skipped_chunks == 0

    assert "JWT authentication" in response.context
    assert "Refresh tokens" in response.context

    assert len(response.sources) == 2

    mock_search.assert_called_once_with(
        db=db,
        organization_id=organization_id,
        query="How does authentication work?",
        top_k=5,
        embedding_service=None,
        min_similarity=0.75,
    )


def test_rag_pipeline_returns_empty_context_when_no_results(
    monkeypatch,
):
    monkeypatch.setattr(
        rag_service,
        "semantic_search",
        MagicMock(return_value=[]),
    )

    response = rag_service.retrieve_context(
        db=MagicMock(),
        organization_id=uuid4(),
        query="Unknown topic",
    )

    assert response.context == ""
    assert response.sources == []
    assert response.retrieved_chunks == 0
    assert response.included_chunks == 0
    assert response.skipped_chunks == 0


def test_rag_pipeline_respects_context_limit(monkeypatch):
    results = [
        make_search_result(content="A" * 100),
        make_search_result(content="B" * 100),
    ]

    monkeypatch.setattr(
        rag_service,
        "semantic_search",
        MagicMock(return_value=results),
    )

    response = rag_service.retrieve_context(
        db=MagicMock(),
        organization_id=uuid4(),
        query="Explain authentication",
        max_context_chars=180,
    )

    assert len(response.context) <= 180
    assert response.included_chunks == 1
    assert response.skipped_chunks == 1
    assert response.retrieved_chunks == 2


def test_rag_pipeline_passes_embedding_service(monkeypatch):
    embedding_service = MagicMock()
    mock_search = MagicMock(return_value=[])

    monkeypatch.setattr(
        rag_service,
        "semantic_search",
        mock_search,
    )

    rag_service.retrieve_context(
        db=MagicMock(),
        organization_id=uuid4(),
        query="authentication",
        embedding_service=embedding_service,
    )

    assert (
        mock_search.call_args.kwargs["embedding_service"]
        is embedding_service
    )


def test_rag_pipeline_rejects_empty_query():
    with pytest.raises(ValueError, match="must not be empty"):
        rag_service.retrieve_context(
            db=MagicMock(),
            organization_id=uuid4(),
            query="   ",
        )


def test_rag_pipeline_propagates_retrieval_errors(monkeypatch):
    mock_search = MagicMock(
        side_effect=RuntimeError("Database unavailable")
    )

    monkeypatch.setattr(
        rag_service,
        "semantic_search",
        mock_search,
    )

    with pytest.raises(RuntimeError, match="Database unavailable"):
        rag_service.retrieve_context(
            db=MagicMock(),
            organization_id=uuid4(),
            query="authentication",
        )
