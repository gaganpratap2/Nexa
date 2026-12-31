
from __future__ import annotations

import math
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import and_, func
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_chunk import DocumentChunk

from app.services.retrieval_filters import (
    apply_document_metadata_filters,
)


@dataclass(frozen=True)
class SparseSearchResult:
    document_id: UUID
    filename: str
    chunk_index: int
    content: str
    page_number: int | None
    rank: int
    score: float


def sparse_search(
    db: Session,
    organization_id: UUID,
    query: str,
    metadata_filters: dict[str, str] | None = None,
    top_k: int = 5,
) -> list[SparseSearchResult]:
    """
    Search completed organization documents using PostgreSQL full-text search.

    Uses the English text-search configuration. Results are ranked by
    ts_rank_cd, with deterministic document/chunk tie-breakers.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k must be an integer")

    if not 1 <= top_k <= 50:
        raise ValueError("top_k must be between 1 and 50")

    normalized_query = query.strip()

    search_vector = func.to_tsvector(
        "english",
        DocumentChunk.content,
    )

    search_query = func.websearch_to_tsquery(
        "english",
        normalized_query,
    )

    rank_expression = func.ts_rank_cd(
        search_vector,
        search_query,
    )

    search_query_builder = (
        db.query(
            DocumentChunk,
            Document.filename,
            rank_expression.label("rank_score"),
        )
        .join(
            Document,
            and_(
                Document.id == DocumentChunk.document_id,
                Document.organization_id
                == DocumentChunk.organization_id,
            ),
        )
        .filter(
            DocumentChunk.organization_id == organization_id,
            Document.organization_id == organization_id,
            Document.status == "completed",
            DocumentChunk.embedding.isnot(None),
            search_vector.op("@@")(search_query),
        )
    )

    # Apply metadata filters before ordering and limiting.
    search_query_builder = apply_document_metadata_filters(
        search_query_builder,
        metadata_filters,
    )

    rows = (
        search_query_builder
        .order_by(
            rank_expression.desc(),
            DocumentChunk.document_id.asc(),
            DocumentChunk.chunk_index.asc(),
        )
        .limit(top_k)
        .all()
    )

    results: list[SparseSearchResult] = []

    for position, row in enumerate(rows, start=1):
        chunk, filename, score = row

        numeric_score = float(score)

        if not math.isfinite(numeric_score):
            continue

        results.append(
            SparseSearchResult(
                document_id=chunk.document_id,
                filename=filename,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page_number=chunk.page_number,
                rank=position,
                score=numeric_score,
            )
        )

    return results
