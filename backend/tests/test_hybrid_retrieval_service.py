
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.services import hybrid_retrieval_service


def dense_result(document_id, chunk_index, similarity=0.9):
    return SimpleNamespace(
        document_id=document_id,
        filename="engineering.pdf",
        chunk_index=chunk_index,
        content=f"Chunk content {chunk_index}",
        page_number=chunk_index + 1,
        similarity=similarity,
    )


def sparse_result(document_id, chunk_index, rank, score=0.4):
    return SimpleNamespace(
        document_id=document_id,
        filename="engineering.pdf",
        chunk_index=chunk_index,
        content=f"Chunk content {chunk_index}",
        page_number=chunk_index + 1,
        rank=rank,
        score=score,
    )


@pytest.fixture
def retrieval_mocks(monkeypatch):
    state = {
        "dense": [],
        "sparse": [],
        "dense_calls": [],
        "sparse_calls": [],
    }

    def fake_dense(**kwargs):
        state["dense_calls"].append(kwargs)
        return state["dense"]

    def fake_sparse(**kwargs):
        state["sparse_calls"].append(kwargs)
        return state["sparse"]

    monkeypatch.setattr(
        hybrid_retrieval_service.retrieval_service,
        "semantic_search",
        fake_dense,
    )
    monkeypatch.setattr(
        hybrid_retrieval_service.sparse_retrieval_service,
        "sparse_search",
        fake_sparse,
    )

    return state


def test_hybrid_search_merges_matching_chunks(retrieval_mocks):
    organization_id = uuid4()
    document_id = uuid4()

    retrieval_mocks["dense"] = [
        dense_result(document_id, 0, 0.95),
        dense_result(document_id, 1, 0.85),
    ]

    retrieval_mocks["sparse"] = [
        sparse_result(document_id, 1, 1, 0.65),
        sparse_result(document_id, 2, 2, 0.40),
    ]

    result = hybrid_retrieval_service.hybrid_search(
        db=object(),
        organization_id=organization_id,
        query="database optimization",
        dense_top_k=10,
        sparse_top_k=10,
    )

    assert result.dense_count == 2
    assert result.sparse_count == 2
    assert result.candidate_count == 3

    first, second, third = result.candidates

    assert first.chunk_index == 0
    assert first.retrieval_source == "dense"
    assert first.dense_rank == 1

    assert second.chunk_index == 1
    assert second.retrieval_source == "both"
    assert second.dense_rank == 2
    assert second.sparse_rank == 1
    assert second.dense_score == pytest.approx(0.85)
    assert second.sparse_score == pytest.approx(0.65)

    assert third.chunk_index == 2
    assert third.retrieval_source == "sparse"
    assert third.sparse_rank == 2


def test_hybrid_search_handles_empty_dense_results(retrieval_mocks):
    document_id = uuid4()

    retrieval_mocks["sparse"] = [
        sparse_result(document_id, 0, 1),
    ]

    result = hybrid_retrieval_service.hybrid_search(
        db=object(),
        organization_id=uuid4(),
        query="database",
    )

    assert result.dense_count == 0
    assert result.sparse_count == 1
    assert result.candidate_count == 1
    assert result.candidates[0].retrieval_source == "sparse"


def test_hybrid_search_handles_empty_sparse_results(retrieval_mocks):
    document_id = uuid4()

    retrieval_mocks["dense"] = [
        dense_result(document_id, 0),
    ]

    result = hybrid_retrieval_service.hybrid_search(
        db=object(),
        organization_id=uuid4(),
        query="database",
    )

    assert result.dense_count == 1
    assert result.sparse_count == 0
    assert result.candidate_count == 1
    assert result.candidates[0].retrieval_source == "dense"


def test_hybrid_search_handles_no_results(retrieval_mocks):
    result = hybrid_retrieval_service.hybrid_search(
        db=object(),
        organization_id=uuid4(),
        query="unknown information",
    )

    assert result.candidates == ()
    assert result.candidate_count == 0


def test_hybrid_search_passes_retrieval_configuration(retrieval_mocks):
    organization_id = uuid4()
    embedding_service = object()

    hybrid_retrieval_service.hybrid_search(
        db="test-db",
        organization_id=organization_id,
        query="  database indexing  ",
        dense_top_k=12,
        sparse_top_k=15,
        min_similarity=0.35,
        embedding_service=embedding_service,
    )

    dense_call = retrieval_mocks["dense_calls"][0]
    sparse_call = retrieval_mocks["sparse_calls"][0]

    assert dense_call["query"] == "database indexing"
    assert dense_call["top_k"] == 12
    assert dense_call["min_similarity"] == 0.35
    assert dense_call["embedding_service"] is embedding_service

    assert sparse_call["query"] == "database indexing"
    assert sparse_call["top_k"] == 15

    assert dense_call["organization_id"] == organization_id
    assert sparse_call["organization_id"] == organization_id


@pytest.mark.parametrize(
    "query",
    ["", "   ", None, 123],
)
def test_hybrid_search_rejects_invalid_query(retrieval_mocks, query):
    with pytest.raises(ValueError):
        hybrid_retrieval_service.hybrid_search(
            db=object(),
            organization_id=uuid4(),
            query=query,
        )

    assert retrieval_mocks["dense_calls"] == []
    assert retrieval_mocks["sparse_calls"] == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("dense_top_k", 0),
        ("dense_top_k", 51),
        ("dense_top_k", True),
        ("dense_top_k", 1.5),
        ("sparse_top_k", 0),
        ("sparse_top_k", 51),
        ("sparse_top_k", False),
        ("sparse_top_k", "5"),
    ],
)
def test_hybrid_search_rejects_invalid_top_k(
    retrieval_mocks,
    field,
    value,
):
    kwargs = {
        "db": object(),
        "organization_id": uuid4(),
        "query": "database",
    }
    kwargs[field] = value

    with pytest.raises(ValueError):
        hybrid_retrieval_service.hybrid_search(**kwargs)

    assert retrieval_mocks["dense_calls"] == []
    assert retrieval_mocks["sparse_calls"] == []


def test_hybrid_search_rejects_inconsistent_chunk_metadata(retrieval_mocks):
    document_id = uuid4()

    retrieval_mocks["dense"] = [
        dense_result(document_id, 0),
    ]

    sparse = sparse_result(document_id, 0, 1)
    sparse.content = "Different content"

    retrieval_mocks["sparse"] = [sparse]

    with pytest.raises(RuntimeError, match="inconsistent metadata"):
        hybrid_retrieval_service.hybrid_search(
            db=object(),
            organization_id=uuid4(),
            query="database",
        )


def test_hybrid_search_assigns_dense_rank_from_result_order(retrieval_mocks):
    document_id = uuid4()

    retrieval_mocks["dense"] = [
        dense_result(document_id, 5, 0.91),
        dense_result(document_id, 3, 0.88),
        dense_result(document_id, 1, 0.80),
    ]

    result = hybrid_retrieval_service.hybrid_search(
        db=object(),
        organization_id=uuid4(),
        query="database",
    )

    assert [item.dense_rank for item in result.candidates] == [1, 2, 3]
