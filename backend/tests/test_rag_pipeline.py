
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from app.services.context_builder import ContextSource
from app.services.rag_service import RAGPipelineResult
from app.services import rag_pipeline


def make_source(source_id="S1"):
    return ContextSource(
        source_id=source_id,
        document_id=uuid4(),
        filename="security.pdf",
        chunk_index=0,
        page_number=2,
        similarity=0.94,
    )


def make_retrieved_result(sources=None):
    sources = sources if sources is not None else [make_source()]

    return RAGPipelineResult(
        query="How does authentication work?",
        context="[S1] Authentication uses JWT tokens.",
        sources=sources,
        retrieved_chunks=len(sources),
        included_chunks=len(sources),
        skipped_chunks=0,
    )


def test_rag_pipeline_returns_answer_with_valid_citations(monkeypatch):
    source = make_source("S1")
    retrieved = make_retrieved_result([source])

    mock_retrieval = MagicMock(return_value=retrieved)
    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_context",
        mock_retrieval,
    )

    def fake_generator(system_message, user_message):
        assert "untrusted data" in system_message
        assert "How does authentication work?" in user_message
        assert "security.pdf" in user_message
        return "Authentication uses JWT tokens [S1]."

    response = rag_pipeline.run_rag_pipeline(
        db=MagicMock(),
        organization_id=uuid4(),
        query="How does authentication work?",
        answer_generator=fake_generator,
    )

    assert response.answer == "Authentication uses JWT tokens [S1]."
    assert response.query == "How does authentication work?"
    assert response.sources == [source]
    assert response.retrieved_chunks == 1
    assert response.included_chunks == 1
    assert response.skipped_chunks == 0
    assert response.citation_validation.is_valid is True
    assert response.citation_validation.cited_source_ids == ["S1"]

    mock_retrieval.assert_called_once()


def test_rag_pipeline_reports_invalid_citations(monkeypatch):
    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_context",
        MagicMock(return_value=make_retrieved_result()),
    )

    response = rag_pipeline.run_rag_pipeline(
        db=MagicMock(),
        organization_id=uuid4(),
        query="How does authentication work?",
        answer_generator=lambda system, user: (
            "Authentication uses JWT tokens [S5]."
        ),
    )

    assert response.answer.endswith("[S5].")
    assert response.citation_validation.is_valid is False
    assert response.citation_validation.invalid_source_ids == ["S5"]


def test_rag_pipeline_passes_retrieval_options(monkeypatch):
    mock_retrieval = MagicMock(
        return_value=make_retrieved_result()
    )
    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_context",
        mock_retrieval,
    )

    embedding_service = MagicMock()

    rag_pipeline.run_rag_pipeline(
        db=MagicMock(),
        organization_id=uuid4(),
        query="authentication",
        answer_generator=lambda system, user: "JWT authentication [S1].",
        top_k=10,
        min_similarity=0.8,
        max_context_chars=5000,
        embedding_service=embedding_service,
    )

    kwargs = mock_retrieval.call_args.kwargs

    assert kwargs["query"] == "authentication"
    assert kwargs["top_k"] == 10
    assert kwargs["min_similarity"] == 0.8
    assert kwargs["max_context_chars"] == 5000
    assert kwargs["embedding_service"] is embedding_service



def test_rag_pipeline_handles_no_retrieved_sources(monkeypatch):
    retrieved = RAGPipelineResult(
        query="Unknown topic",
        context="",
        sources=[],
        retrieved_chunks=0,
        included_chunks=0,
        skipped_chunks=0,
    )

    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_context",
        MagicMock(return_value=retrieved),
    )

    mock_generator = MagicMock()

    response = rag_pipeline.run_rag_pipeline(
        db=MagicMock(),
        organization_id=uuid4(),
        query="Unknown topic",
        answer_generator=mock_generator,
    )

    assert response.answer == (
        rag_pipeline.INSUFFICIENT_EVIDENCE_ANSWER
    )
    assert response.sources == []
    assert response.retrieved_chunks == 0
    assert response.included_chunks == 0
    assert response.skipped_chunks == 0

    assert response.citation_validation.is_valid is True
    assert response.citation_validation.missing_citations is False

    # Critical: no LLM call without evidence.
    mock_generator.assert_not_called()


def test_rag_pipeline_skips_llm_when_all_chunks_exceed_context_budget(
    monkeypatch,
):
    retrieved = RAGPipelineResult(
        query="Unknown topic",
        context="",
        sources=[],
        retrieved_chunks=3,
        included_chunks=0,
        skipped_chunks=3,
    )

    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_context",
        MagicMock(return_value=retrieved),
    )

    mock_generator = MagicMock()

    response = rag_pipeline.run_rag_pipeline(
        db=MagicMock(),
        organization_id=uuid4(),
        query="Unknown topic",
        answer_generator=mock_generator,
    )

    assert response.answer == (
        rag_pipeline.INSUFFICIENT_EVIDENCE_ANSWER
    )
    assert response.retrieved_chunks == 3
    assert response.included_chunks == 0
    assert response.skipped_chunks == 3
    assert response.sources == []

    mock_generator.assert_not_called()



def test_rag_pipeline_rejects_non_callable_generator():
    with pytest.raises(ValueError, match="must be callable"):
        rag_pipeline.run_rag_pipeline(
            db=MagicMock(),
            organization_id=uuid4(),
            query="authentication",
            answer_generator=None,
        )


def test_rag_pipeline_propagates_retrieval_errors(monkeypatch):
    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_context",
        MagicMock(side_effect=RuntimeError("Retrieval failed")),
    )

    with pytest.raises(RuntimeError, match="Retrieval failed"):
        rag_pipeline.run_rag_pipeline(
            db=MagicMock(),
            organization_id=uuid4(),
            query="authentication",
            answer_generator=lambda system, user: "Answer [S1].",
        )


def test_rag_pipeline_propagates_generator_errors(monkeypatch):
    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_context",
        MagicMock(return_value=make_retrieved_result()),
    )

    def failing_generator(system_message, user_message):
        raise RuntimeError("LLM provider unavailable")

    with pytest.raises(RuntimeError, match="LLM provider unavailable"):
        rag_pipeline.run_rag_pipeline(
            db=MagicMock(),
            organization_id=uuid4(),
            query="authentication",
            answer_generator=failing_generator,
        )
