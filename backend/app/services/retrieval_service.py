
import math
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import and_
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.embedding_service import EmbeddingService

from app.services.retrieval_filters import apply_document_metadata_filters


@dataclass(frozen=True)
class SearchResult:
    document_id: UUID
    filename: str
    chunk_index: int
    content: str
    page_number: int | None
    similarity: float


def semantic_search(
    db: Session,
    organization_id: UUID,
    query: str,
    top_k: int = 5,
    metadata_filters: dict[str, str] | None = None,
    embedding_service: EmbeddingService | None = None,
    min_similarity: float | None = None,
) -> list[SearchResult]:
    """
    Search completed documents in one organization using cosine similarity.

    Results are ordered from most similar to least similar.
    An optional minimum similarity threshold filters weak matches.
    """

    if not query or not query.strip():
        raise ValueError("Search query must not be empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise ValueError("top_k must be an integer.")

    if top_k < 1 or top_k > 50:
        raise ValueError("top_k must be between 1 and 50.")

    if min_similarity is not None:
        if (
            isinstance(min_similarity, bool)
            or not isinstance(min_similarity, (int, float))
            or not math.isfinite(min_similarity)
        ):
            raise ValueError(
                "min_similarity must be a finite number."
            )

        if min_similarity < -1.0 or min_similarity > 1.0:
            raise ValueError(
                "min_similarity must be between -1 and 1."
            )

    if embedding_service is None:
        embedding_service = EmbeddingService()

    query_vector = embedding_service.embed_text(query.strip())

    if len(query_vector) != 384:
        raise ValueError(
            "Query embedding must contain exactly 384 dimensions."
        )

    distance = DocumentChunk.embedding.cosine_distance(query_vector)
    # Smaller distance means greater similarity.

    search_query = (
        db.query(
            DocumentChunk,
            Document.filename,
            distance.label("distance"),
        )
        .join(
            Document,
            and_(
                Document.id == DocumentChunk.document_id,
                Document.organization_id == DocumentChunk.organization_id,
            ),
        )
        .filter(
            DocumentChunk.organization_id == organization_id,
            Document.organization_id == organization_id,
            Document.status == "completed",
            DocumentChunk.embedding.is_not(None),
        )
    )

    search_query = apply_document_metadata_filters(
        search_query,
        metadata_filters,
    )

    # Convert minimum similarity into maximum cosine distance.
    # similarity = 1 - distance
    if min_similarity is not None:
        search_query = search_query.filter(
            distance <= (1.0 - float(min_similarity))
        )

    rows = (
        search_query
        .order_by(distance.asc())
        .limit(top_k)
        .all()
    )

    results = []

    for chunk, filename, cosine_distance in rows:
        similarity = 1.0 - float(cosine_distance)
        similarity = max(-1.0, min(1.0, similarity))

        results.append(
            SearchResult(
                document_id=chunk.document_id,
                filename=filename,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page_number=chunk.page_number,
                similarity=similarity,
            )
        )

    return results
