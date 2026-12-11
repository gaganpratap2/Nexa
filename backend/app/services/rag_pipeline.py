
from dataclasses import dataclass
from typing import Callable
from uuid import UUID

from sqlalchemy.orm import Session
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from app.services.context_builder import ContextSource
from app.services.citation_validator import (
    CitationValidation,
    validate_citations,
)
from app.services.embedding_service import EmbeddingService
from app.services.prompt_builder import build_rag_prompt
from app.services.rag_service import retrieve_context


AnswerGenerator = Callable[[str, str], str]

tracer = trace.get_tracer("nexa.rag")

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

    Trace attributes contain operational metadata only.
    Query text, prompts, answers and document contents are never recorded.
    """

    if not callable(answer_generator):
        raise ValueError("answer_generator must be callable.")

    with tracer.start_as_current_span("nexa.rag.pipeline") as pipeline_span:
        pipeline_span.set_attribute("rag.top_k", top_k)
        pipeline_span.set_attribute(
            "rag.has_min_similarity",
            min_similarity is not None,
        )

        try:
            # Retrieval
            with tracer.start_as_current_span(
                "nexa.rag.retrieval"
            ) as retrieval_span:
                retrieved = retrieve_context(
                    db=db,
                    organization_id=organization_id,
                    query=query,
                    top_k=top_k,
                    min_similarity=min_similarity,
                    max_context_chars=max_context_chars,
                    embedding_service=embedding_service,
                )

                retrieval_span.set_attribute(
                    "rag.retrieved_chunks",
                    retrieved.retrieved_chunks,
                )
                retrieval_span.set_attribute(
                    "rag.included_chunks",
                    retrieved.included_chunks,
                )
                retrieval_span.set_attribute(
                    "rag.skipped_chunks",
                    retrieved.skipped_chunks,
                )

            pipeline_span.set_attribute(
                "rag.retrieved_chunks",
                retrieved.retrieved_chunks,
            )
            pipeline_span.set_attribute(
                "rag.included_chunks",
                retrieved.included_chunks,
            )

            # Deterministic response when no evidence exists.
            if not retrieved.sources:
                pipeline_span.set_attribute(
                    "rag.insufficient_evidence",
                    True,
                )

                answer = INSUFFICIENT_EVIDENCE_ANSWER

                with tracer.start_as_current_span(
                    "nexa.rag.citation_validation"
                ):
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

            pipeline_span.set_attribute(
                "rag.insufficient_evidence",
                False,
            )

            # Prompt construction
            with tracer.start_as_current_span(
                "nexa.rag.prompt_building"
            ):
                prompt = build_rag_prompt(
                    query=retrieved.query,
                    context=retrieved.context,
                    sources=retrieved.sources,
                )

            # LLM generation. The LLM span is created inside
            # LLMAnswerGenerator and becomes a child of this span.
            answer = answer_generator(
                prompt.system_message,
                prompt.user_message,
            )

            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(
                    "Answer generator must return a non-empty string."
                )

            answer = answer.strip()

            # Citation validation
            with tracer.start_as_current_span(
                "nexa.rag.citation_validation"
            ) as citation_span:
                citation_validation = validate_citations(
                    answer=answer,
                    sources=retrieved.sources,
                )

                citation_span.set_attribute(
                    "rag.citations_valid",
                    citation_validation.is_valid,
                )
                citation_span.set_attribute(
                    "rag.invalid_citation_count",
                    len(citation_validation.invalid_source_ids),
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

        except Exception as exc:
            pipeline_span.set_attribute(
                "error.type",
                type(exc).__name__,
            )
            pipeline_span.set_status(
                Status(StatusCode.ERROR)
            )
            raise
