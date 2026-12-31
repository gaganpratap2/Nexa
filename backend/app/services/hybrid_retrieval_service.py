
from __future__ import annotations

from uuid import UUID

from sqlalchemy.orm import Session

from app.services import retrieval_service, sparse_retrieval_service
from app.services.embedding_service import EmbeddingService
from app.services.hybrid_retrieval_contracts import (
    HybridRetrievalResult,
    HybridSearchCandidate,
)

from app.services.retrieval_filters import validate_metadata_filters

def hybrid_search(
    db: Session,
    organization_id: UUID,
    query: str,
    dense_top_k: int = 10,
    sparse_top_k: int = 10,
    min_similarity: float | None = None,
    embedding_service: EmbeddingService | None = None,
    metadata_filters: dict[str, str] | None = None,
) -> HybridRetrievalResult:
    """
    Execute dense and sparse retrieval and merge candidates by chunk identity.

    Dense and sparse scores are preserved independently. Score fusion is
    intentionally deferred to the RRF implementation.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    _validate_top_k("dense_top_k", dense_top_k)
    _validate_top_k("sparse_top_k", sparse_top_k)
    validated_filters = validate_metadata_filters(metadata_filters)

    dense_results = retrieval_service.semantic_search(
        db=db,
        organization_id=organization_id,
        query=query.strip(),
        top_k=dense_top_k,
        embedding_service=embedding_service,
        min_similarity=min_similarity,
        metadata_filters=validated_filters,
    )

    sparse_results = sparse_retrieval_service.sparse_search(
        db=db,
        organization_id=organization_id,
        query=query.strip(),
        top_k=sparse_top_k,
        metadata_filters=validated_filters,
    )

    # Intermediate representation keyed by the stable chunk identity.
    merged: dict[tuple[UUID, int], dict] = {}

    # Dense results are enumerated to preserve their original ranking.
    for dense_rank, result in enumerate(dense_results, start=1):
        key = (result.document_id, result.chunk_index)

        merged[key] = {
            "document_id": result.document_id,
            "filename": result.filename,
            "chunk_index": result.chunk_index,
            "content": result.content,
            "page_number": result.page_number,
            "dense_rank": dense_rank,
            "dense_score": float(result.similarity),
            "sparse_rank": None,
            "sparse_score": None,
        }

    # Sparse results update existing candidates or add sparse-only chunks.
    for result in sparse_results:
        key = (result.document_id, result.chunk_index)

        if key not in merged:
            merged[key] = {
                "document_id": result.document_id,
                "filename": result.filename,
                "chunk_index": result.chunk_index,
                "content": result.content,
                "page_number": result.page_number,
                "dense_rank": None,
                "dense_score": None,
                "sparse_rank": result.rank,
                "sparse_score": float(result.score),
            }
            continue

        candidate = merged[key]

        # Both retrieval methods query the same persisted chunk. A mismatch
        # indicates inconsistent retrieval data and should not be hidden.
        if (
            candidate["content"] != result.content
            or candidate["filename"] != result.filename
            or candidate["page_number"] != result.page_number
        ):
            raise RuntimeError(
                "Dense and sparse retrieval returned inconsistent metadata "
                "for the same document chunk"
            )

        candidate["sparse_rank"] = result.rank
        candidate["sparse_score"] = float(result.score)

    candidates = tuple(
        HybridSearchCandidate(**candidate_data)
        for candidate_data in merged.values()
    )

    return HybridRetrievalResult(
        candidates=candidates,
        dense_count=len(dense_results),
        sparse_count=len(sparse_results),
    )


def _validate_top_k(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")

    if not 1 <= value <= 50:
        raise ValueError(f"{name} must be between 1 and 50")
