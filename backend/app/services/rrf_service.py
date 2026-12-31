
from __future__ import annotations

import math
from dataclasses import dataclass

from app.services.hybrid_retrieval_contracts import (
    HybridRetrievalResult,
    HybridSearchCandidate,
)


@dataclass(frozen=True)
class FusedSearchResult:
    candidate: HybridSearchCandidate
    final_rank: int
    rrf_score: float


def reciprocal_rank_fusion(
    retrieval_result: HybridRetrievalResult,
    k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> list[FusedSearchResult]:
    """
    Combine dense and sparse rankings using weighted Reciprocal Rank Fusion.

    Raw retrieval scores are deliberately ignored. Only their ranks
    contribute to the fused score.
    """

    if not isinstance(retrieval_result, HybridRetrievalResult):
        raise ValueError(
            "retrieval_result must be a HybridRetrievalResult"
        )

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")

    _validate_weight("dense_weight", dense_weight)
    _validate_weight("sparse_weight", sparse_weight)

    fused: list[tuple[HybridSearchCandidate, float]] = []

    for candidate in retrieval_result.candidates:
        score = 0.0

        if candidate.dense_rank is not None:
            score += dense_weight / (k + candidate.dense_rank)

        if candidate.sparse_rank is not None:
            score += sparse_weight / (k + candidate.sparse_rank)

        if not math.isfinite(score):
            raise ValueError("calculated RRF score is not finite")

        fused.append((candidate, score))

    # Deterministic tie-breaking:
    # 1. Higher RRF score.
    # 2. Better best individual rank.
    # 3. Document ID.
    # 4. Chunk index.
    fused.sort(
        key=lambda item: (
            -item[1],
            min(
                rank
                for rank in (
                    item[0].dense_rank,
                    item[0].sparse_rank,
                )
                if rank is not None
            ),
            str(item[0].document_id),
            item[0].chunk_index,
        )
    )

    return [
        FusedSearchResult(
            candidate=candidate,
            final_rank=position,
            rrf_score=score,
        )
        for position, (candidate, score) in enumerate(
            fused,
            start=1,
        )
    ]


def _validate_weight(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")

    if not math.isfinite(float(value)) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
