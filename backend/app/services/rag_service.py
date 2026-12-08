from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.orm import Session

from app.services.context_builder import (
    ContextSource,
    build_context,
)
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import (
    SearchResult,
    semantic_search,
)


@dataclass(frozen=True)
class RAGPipelineResult:
    query: str
    context: str
    sources: list[ContextSource]
    retrieved_chunks: int
    included_chunks: int
    skipped_chunks: int


def retrieve_context(
    db: Session,
    organization_id: UUID,
    query: str,
    top_k: int = 5,
    min_similarity: float | None = None,
    max_context_chars: int = 12_000,
    embedding_service: EmbeddingService | None = None,
) -> RAGPipelineResult:
    """
    Retrieve relevant document chunks and build bounded RAG context.
    This function does not generate an answer. It prepares the retrieved evidence for a downstream LLM.
    """

    if not query or not query.strip():
        raise ValueError("Search query must not be empty.")

    search_results: list[SearchResult] = semantic_search(
        db=db,
        organization_id=organization_id,
        query=query.strip(),
        top_k=top_k,
        embedding_service=embedding_service,
        min_similarity=min_similarity,
    )

    built_context = build_context(
        results=search_results,
        max_chars=max_context_chars,
    )

    return RAGPipelineResult(
        query=query.strip(),
        context=built_context.context,
        sources=built_context.sources,
        retrieved_chunks=len(search_results),
        included_chunks=built_context.included_chunks,
        skipped_chunks=built_context.skipped_chunks,
    )


