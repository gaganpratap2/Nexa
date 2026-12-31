
from uuid import uuid4

import pytest

from app.services.hybrid_retrieval_contracts import (
    HybridRetrievalResult,
    HybridSearchCandidate,
)
from app.services.rrf_service import reciprocal_rank_fusion


def candidate(
    chunk_index,
    dense_rank=None,
    sparse_rank=None,
    dense_score=None,
    sparse_score=None,
):
    return HybridSearchCandidate(
        document_id=uuid4(),
        filename="engineering.pdf",
        chunk_index=chunk_index,
        content=f"Chunk {chunk_index}",
        page_number=chunk_index + 1,
        dense_rank=dense_rank,
        dense_score=dense_score,
        sparse_rank=sparse_rank,
        sparse_score=sparse_score,
    )


def test_rrf_combines_dense_and_sparse_rankings():
    first = candidate(
        0,
        dense_rank=1,
        sparse_rank=2,
        dense_score=0.95,
        sparse_score=0.4,
    )

    second = candidate(
        1,
        dense_rank=2,
        sparse_rank=1,
        dense_score=0.9,
        sparse_score=0.5,
    )

    result = HybridRetrievalResult(
        candidates=(first, second),
        dense_count=2,
        sparse_count=2,
    )

    fused = reciprocal_rank_fusion(result, k=60)

    assert len(fused) == 2
    assert fused[0].rrf_score == pytest.approx(
        1 / 61 + 1 / 62
    )
    assert fused[1].rrf_score == pytest.approx(
        1 / 62 + 1 / 61
    )

    # Equal scores are resolved deterministically.
    assert fused[0].final_rank == 1
    assert fused[1].final_rank == 2


def test_rrf_rewards_candidates_found_by_both_retrievers():
    both = candidate(
        0,
        dense_rank=3,
        sparse_rank=3,
        dense_score=0.8,
        sparse_score=0.3,
    )

    dense_only = candidate(
        1,
        dense_rank=1,
        dense_score=0.99,
    )

    result = HybridRetrievalResult(
        candidates=(dense_only, both),
        dense_count=2,
        sparse_count=1,
    )

    fused = reciprocal_rank_fusion(result)

    assert fused[0].candidate is both
    assert fused[0].rrf_score == pytest.approx(
        2 / 63
    )


def test_rrf_supports_dense_only_candidates():
    item = candidate(
        0,
        dense_rank=1,
        dense_score=0.9,
    )

    result = HybridRetrievalResult(
        candidates=(item,),
        dense_count=1,
        sparse_count=0,
    )

    fused = reciprocal_rank_fusion(result)

    assert fused[0].rrf_score == pytest.approx(1 / 61)


def test_rrf_supports_sparse_only_candidates():
    item = candidate(
        0,
        sparse_rank=2,
        sparse_score=0.4,
    )

    result = HybridRetrievalResult(
        candidates=(item,),
        dense_count=0,
        sparse_count=1,
    )

    fused = reciprocal_rank_fusion(result)

    assert fused[0].rrf_score == pytest.approx(1 / 62)


def test_rrf_handles_empty_candidates():
    result = HybridRetrievalResult(
        candidates=(),
        dense_count=0,
        sparse_count=0,
    )

    assert reciprocal_rank_fusion(result) == []


def test_rrf_supports_weighted_retrieval():
    item = candidate(
        0,
        dense_rank=1,
        sparse_rank=1,
        dense_score=0.9,
        sparse_score=0.4,
    )

    result = HybridRetrievalResult(
        candidates=(item,),
        dense_count=1,
        sparse_count=1,
    )

    fused = reciprocal_rank_fusion(
        result,
        k=60,
        dense_weight=2.0,
        sparse_weight=1.0,
    )

    expected = 2 / 61 + 1 / 61

    assert fused[0].rrf_score == pytest.approx(expected)


@pytest.mark.parametrize(
    "k",
    [0, -1, True, False, 1.5, "60"],
)
def test_rrf_rejects_invalid_k(k):
    result = HybridRetrievalResult(
        candidates=(),
        dense_count=0,
        sparse_count=0,
    )

    with pytest.raises(ValueError):
        reciprocal_rank_fusion(result, k=k)


@pytest.mark.parametrize(
    "weight",
    [0, -1, True, float("nan"), float("inf"), "1"],
)
def test_rrf_rejects_invalid_dense_weight(weight):
    result = HybridRetrievalResult(
        candidates=(),
        dense_count=0,
        sparse_count=0,
    )

    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            result,
            dense_weight=weight,
        )


def test_rrf_rejects_invalid_sparse_weight():
    result = HybridRetrievalResult(
        candidates=(),
        dense_count=0,
        sparse_count=0,
    )

    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            result,
            sparse_weight=-1,
        )


def test_rrf_is_independent_of_raw_retrieval_scores():
    first = candidate(
        0,
        dense_rank=1,
        sparse_rank=3,
        dense_score=0.99,
        sparse_score=0.01,
    )

    second = candidate(
        1,
        dense_rank=1,
        sparse_rank=3,
        dense_score=0.2,
        sparse_score=0.95,
    )

    result = HybridRetrievalResult(
        candidates=(first, second),
        dense_count=2,
        sparse_count=2,
    )

    fused = reciprocal_rank_fusion(result)

    assert fused[0].rrf_score == pytest.approx(
        fused[1].rrf_score
    )
