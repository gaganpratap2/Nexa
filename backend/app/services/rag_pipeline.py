
from dataclasses import dataclass
from typing import Callable
from uuid import UUID

from sqlalchemy.orm import Session

from app.services.context_builder import ContextSource
from app.services.citation_validator import (
    CitationValidation,
    validate_citations,
)
from app.services.embedding_service import EmbeddingService
from app.services.prompt_builder import build_rag_prompt
from app.services.rag_service import retrieve_context


AnswerGenerator = Callable[[str, str], str]

INSUFFICIENT_EVIDENCE_ANSWER = (
    "The available organization documents do not contain "
    "enough information to answer this question."
)


@dataclass(frozen=True)
class RAGResponse:
    query: str
    answer: str
    sources: list[ContextSource]
    retrieved_chunks: int
    included_chunks: int
    skipped_chunks: int
    citation_validation: CitationValidation


def run_rag_pipeline(
    db: Session,
    organization_id: UUID,
    query: str,
    answer_generator: AnswerGenerator,
    top_k: int = 5,
    min_similarity: float | None = None,
    max_context_chars: int = 12_000,
    embedding_service: EmbeddingService | None = None,
) -> RAGResponse:
    """
    Execute the complete retrieval-augmented generation workflow.

    The answer generator receives:
        1. system_message
        2. user_message

    It must return the generated answer as a string.

    When no usable evidence is available, the pipeline returns
    a deterministic insufficient-evidence response without
    invoking the LLM provider.

    Citation validation checks source IDs but does not
    independently verify semantic support for each claim.
    """

    if not callable(answer_generator):
        raise ValueError("answer_generator must be callable.")

    retrieved = retrieve_context(
        db=db,
        organization_id=organization_id,
        query=query,
        top_k=top_k,
        min_similarity=min_similarity,
        max_context_chars=max_context_chars,
        embedding_service=embedding_service,
    )

    # No usable sources means there is no evidence to give
    # the LLM. Avoid unnecessary generation and unsupported answers.
    if not retrieved.sources:
        answer = INSUFFICIENT_EVIDENCE_ANSWER

        citation_validation = validate_citations(
            answer=answer,
            sources=[],
        )

        return RAGResponse(
            query=retrieved.query,
            answer=answer,
            sources=retrieved.sources,
            retrieved_chunks=retrieved.retrieved_chunks,
            included_chunks=retrieved.included_chunks,
            skipped_chunks=retrieved.skipped_chunks,
            citation_validation=citation_validation,
        )

    prompt = build_rag_prompt(
        query=retrieved.query,
        context=retrieved.context,
        sources=retrieved.sources,
    )

    answer = answer_generator(
        prompt.system_message,
        prompt.user_message,
    )

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(
            "Answer generator must return a non-empty string."
        )

    answer = answer.strip()

    citation_validation = validate_citations(
        answer=answer,
        sources=retrieved.sources,
    )

    return RAGResponse(
        query=retrieved.query,
        answer=answer,
        sources=retrieved.sources,
        retrieved_chunks=retrieved.retrieved_chunks,
        included_chunks=retrieved.included_chunks,
        skipped_chunks=retrieved.skipped_chunks,
        citation_validation=citation_validation,
    )
