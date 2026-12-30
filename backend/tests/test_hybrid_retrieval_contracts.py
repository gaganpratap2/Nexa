
from uuid import uuid4

import pytest

from app.services.hybrid_retrieval_contracts import (
    HybridRetrievalResult,
    HybridSearchCandidate,
)


def make_candidate(**overrides):
    values = {
        "document_id": uuid4(),
        "filename": "engineering.pdf",
        "chunk_index": 0,
        "content": "Database indexing improves retrieval.",
        "page_number": 1,
        "dense_rank": 1,
        "dense_score": 0.92,
        "sparse_rank": 2,
        "sparse_score": 0.35,
    }
    values.update(overrides)
    return HybridSearchCandidate(**values)


def test_candidate_found_by_both_retrievers():
    candidate = make_candidate()

    assert candidate.retrieval_source == "both"
    assert candidate.dense_rank == 1
    assert candidate.sparse_rank == 2


def test_candidate_found_only_by_dense_retriever():
    candidate = make_candidate(
        dense_rank=1,
        dense_score=0.91,
        sparse_rank=None,
        sparse_score=None,
    )

    assert candidate.retrieval_source == "dense"


def test_candidate_found_only_by_sparse_retriever():
    candidate = make_candidate(
        dense_rank=None,
        dense_score=None,
        sparse_rank=3,
        sparse_score=0.42,
    )

    assert candidate.retrieval_source == "sparse"


@pytest.mark.parametrize(
    "overrides",
    [
        {"dense_rank": 0},
        {"dense_rank": True},
        {"sparse_rank": -1},
        {"dense_score": float("nan")},
        {"sparse_score": float("inf")},
        {"dense_rank": 1, "dense_score": None},
        {"dense_rank": None, "dense_score": 0.8},
        {"sparse_rank": 1, "sparse_score": None},
        {"sparse_rank": None, "sparse_score": 0.2},
        {"dense_score": 1.5},
        {"dense_score": -1.5},
        {"sparse_score": -0.1},
    ],
)
def test_candidate_rejects_invalid_rank_or_score(overrides):
    with pytest.raises(ValueError):
        make_candidate(**overrides)


def test_candidate_requires_at_least_one_retrieval_source():
    with pytest.raises(ValueError, match="must originate"):
        make_candidate(
            dense_rank=None,
            dense_score=None,
            sparse_rank=None,
            sparse_score=None,
        )


def test_candidate_rejects_invalid_chunk_index():
    with pytest.raises(ValueError):
        make_candidate(chunk_index=-1)


def test_candidate_rejects_invalid_page_number():
    with pytest.raises(ValueError):
        make_candidate(page_number=0)


def test_hybrid_result_contains_unique_candidates():
    first = make_candidate(chunk_index=0)
    second = make_candidate(chunk_index=1)

    result = HybridRetrievalResult(
        candidates=(first, second),
        dense_count=2,
        sparse_count=1,
    )

    assert result.candidate_count == 2
    assert result.dense_count == 2
    assert result.sparse_count == 1


def test_hybrid_result_rejects_duplicate_chunks():
    document_id = uuid4()

    first = make_candidate(document_id=document_id, chunk_index=0)
    second = make_candidate(document_id=document_id, chunk_index=0)

    with pytest.raises(ValueError, match="must be unique"):
        HybridRetrievalResult(
            candidates=(first, second),
            dense_count=2,
            sparse_count=2,
        )


@pytest.mark.parametrize(
    "value",
    [-1, True, 1.5],
)
def test_hybrid_result_rejects_invalid_counts(value):
    with pytest.raises(ValueError):
        HybridRetrievalResult(
            candidates=(),
            dense_count=value,
            sparse_count=0,
        )
