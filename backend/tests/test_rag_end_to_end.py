
from uuid import uuid4

import pytest

import app.services.rag_service as rag_service_module
from app.services.llm_provider import (
    LLMAnswerGenerator,
    LLMResponse,
)
from app.services.rag_pipeline import run_rag_pipeline
from app.services.retrieval_service import SearchResult


class FakeLLMProvider:
    """Deterministic provider for integration tests."""

    def __init__(self, answer: str):
        self.answer = answer
        self.last_request = None

    def generate(self, request):
        self.last_request = request

        return LLMResponse(
            content=self.answer,
            provider="fake",
            model="fake-test-model",
            input_tokens=100,
            output_tokens=20,
            finish_reason="stop",
        )


@pytest.fixture
def rag_test_data(monkeypatch):
    organization_id = uuid4()
    document_id = uuid4()

    search_results = [
        SearchResult(
            document_id=document_id,
            filename="authentication.pdf",
            chunk_index=0,
            content=(
                "NEXA uses access tokens to authenticate "
                "requests. Refresh tokens are used to obtain "
                "new access tokens."
            ),
            page_number=2,
            similarity=0.91,
        ),
        SearchResult(
            document_id=document_id,
            filename="authentication.pdf",
            chunk_index=1,
            content=(
                "Access tokens have a limited lifetime. "
                "Refresh tokens have a longer lifetime."
            ),
            page_number=3,
            similarity=0.87,
        ),
    ]

    retrieval_calls = []

    def fake_semantic_search(
        db,
        organization_id,
        query,
        top_k=5,
        min_similarity=None,
        embedding_service=None,
    ):
        retrieval_calls.append(
            {
                "organization_id": organization_id,
                "query": query,
                "top_k": top_k,
                "min_similarity": min_similarity,
            }
        )
        return search_results[:top_k]

    monkeypatch.setattr(
        rag_service_module,
        "semantic_search",
        fake_semantic_search,
    )

    return {
        "organization_id": organization_id,
        "document_id": document_id,
        "search_results": search_results,
        "retrieval_calls": retrieval_calls,
    }


def test_complete_rag_pipeline_with_fake_llm(rag_test_data):
    organization_id = rag_test_data["organization_id"]

    provider = FakeLLMProvider(
        answer=(
            "NEXA uses access tokens to authenticate requests. "
            "Refresh tokens obtain new access tokens [S1]."
        )
    )

    answer_generator = LLMAnswerGenerator(provider=provider)

    result = run_rag_pipeline(
        db=None,
        organization_id=organization_id,
        query="How does authentication work in NEXA?",
        answer_generator=answer_generator,
        top_k=5,
        min_similarity=0.5,
        max_context_chars=12000,
    )

    # Retrieval was scoped to the requested organization.
    assert len(rag_test_data["retrieval_calls"]) == 1

    retrieval_call = rag_test_data["retrieval_calls"][0]

    assert retrieval_call["organization_id"] == organization_id
    assert retrieval_call["query"] == (
        "How does authentication work in NEXA?"
    )
    assert retrieval_call["top_k"] == 5
    assert retrieval_call["min_similarity"] == 0.5

    # The retrieved chunks were converted into grounded sources.
    assert result.retrieved_chunks == 2
    assert result.included_chunks == 2
    assert result.skipped_chunks == 0
    assert len(result.sources) == 2

    assert result.sources[0].source_id == "S1"
    assert result.sources[1].source_id == "S2"

    assert result.sources[0].filename == "authentication.pdf"
    assert result.sources[0].page_number == 2

    # The fake provider received a grounded prompt.
    assert provider.last_request is not None

    assert "How does authentication work in NEXA?" in (
        provider.last_request.user_message
    )
    assert "authentication.pdf" in (
        provider.last_request.user_message
    )
    assert "[S1]" in provider.last_request.user_message
    assert "[S2]" in provider.last_request.user_message

    # The generated answer is returned.
    assert "access tokens" in result.answer
    assert result.answer.endswith("[S1].")

    # Citation validation succeeds.
    assert result.citation_validation.is_valid is True
    assert result.citation_validation.cited_source_ids == ["S1"]
    assert result.citation_validation.invalid_source_ids == []
    assert result.citation_validation.missing_citations is False


def test_rag_pipeline_reports_invalid_llm_citations(rag_test_data):
    provider = FakeLLMProvider(
        answer="The system uses access tokens [S99]."
    )

    answer_generator = LLMAnswerGenerator(provider=provider)

    result = run_rag_pipeline(
        db=None,
        organization_id=rag_test_data["organization_id"],
        query="How does authentication work?",
        answer_generator=answer_generator,
    )

    assert result.answer == (
        "The system uses access tokens [S99]."
    )

    assert result.citation_validation.is_valid is False
    assert result.citation_validation.invalid_source_ids == ["S99"]


def test_rag_pipeline_reports_missing_citations(rag_test_data):
    provider = FakeLLMProvider(
        answer="NEXA uses access tokens to authenticate requests."
    )

    answer_generator = LLMAnswerGenerator(provider=provider)

    result = run_rag_pipeline(
        db=None,
        organization_id=rag_test_data["organization_id"],
        query="How does authentication work?",
        answer_generator=answer_generator,
    )

    assert result.citation_validation.is_valid is False
    assert result.citation_validation.missing_citations is True
    assert result.citation_validation.cited_source_ids == []
