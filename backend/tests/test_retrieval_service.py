
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from app.services.retrieval_service import (
    semantic_search,
)


class FakeEmbeddingService:
    def embed_text(self, text):
        assert text == "How does authentication work?"
        return [0.01] * 384


def make_database(rows):
    db = MagicMock()
    query = MagicMock()

    query.join.return_value = query
    query.filter.return_value = query
    query.order_by.return_value = query
    query.limit.return_value = query
    query.all.return_value = rows

    db.query.return_value = query

    return db, query


def test_semantic_search_returns_ranked_results():
    organization_id = uuid4()
    document_id = uuid4()

    chunk = SimpleNamespace(
        document_id=document_id,
        chunk_index=2,
        content="Authentication uses access and refresh tokens.",
        page_number=3,
    )

    db, query = make_database([
        (chunk, "authentication.pdf", 0.15),
    ])

    results = semantic_search(
        db=db,
        organization_id=organization_id,
        query="How does authentication work?",
        top_k=5,
        embedding_service=FakeEmbeddingService(),
    )

    assert len(results) == 1
    assert results[0].document_id == document_id
    assert results[0].filename == "authentication.pdf"
    assert results[0].chunk_index == 2
    assert results[0].page_number == 3
    assert results[0].content == (
        "Authentication uses access and refresh tokens."
    )
    assert results[0].similarity == pytest.approx(0.85)

    query.limit.assert_called_once_with(5)


def test_semantic_search_returns_empty_list_when_no_matches():
    db, _ = make_database([])

    results = semantic_search(
        db=db,
        organization_id=uuid4(),
        query="How does authentication work?",
        embedding_service=FakeEmbeddingService(),
    )

    assert results == []


@pytest.mark.parametrize(
    "query_text",
    ["", " ", "\n"],
)
def test_semantic_search_rejects_empty_query(query_text):
    db = MagicMock()

    with pytest.raises(ValueError, match="must not be empty"):
        semantic_search(
            db=db,
            organization_id=uuid4(),
            query=query_text,
            embedding_service=FakeEmbeddingService(),
        )

    db.query.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1, 51])
def test_semantic_search_rejects_invalid_top_k(top_k):
    db = MagicMock()

    with pytest.raises(ValueError):
        semantic_search(
            db=db,
            organization_id=uuid4(),
            query="authentication",
            top_k=top_k,
            embedding_service=FakeEmbeddingService(),
        )

    db.query.assert_not_called()


@pytest.mark.parametrize("top_k", [True, 5.5, "5"])
def test_semantic_search_rejects_non_integer_top_k(top_k):
    db = MagicMock()

    with pytest.raises(ValueError):
        semantic_search(
            db=db,
            organization_id=uuid4(),
            query="authentication",
            top_k=top_k,
            embedding_service=FakeEmbeddingService(),
        )

    db.query.assert_not_called()






@pytest.mark.parametrize(
    "min_similarity",
    [-1.1, 1.1],
)
def test_semantic_search_rejects_out_of_range_similarity(
    min_similarity,
):
    db = MagicMock()

    with pytest.raises(
        ValueError,
        match="between -1 and 1",
    ):
        semantic_search(
            db=db,
            organization_id=uuid4(),
            query="authentication",
            min_similarity=min_similarity,
            embedding_service=FakeEmbeddingService(),
        )

    db.query.assert_not_called()


@pytest.mark.parametrize(
    "min_similarity",
    [True, float("nan"), float("inf"), float("-inf"), "0.5"],
)
def test_semantic_search_rejects_invalid_similarity(
    min_similarity,
):
    db = MagicMock()

    with pytest.raises(ValueError):
        semantic_search(
            db=db,
            organization_id=uuid4(),
            query="authentication",
            min_similarity=min_similarity,
            embedding_service=FakeEmbeddingService(),
        )

    db.query.assert_not_called()


def test_semantic_search_accepts_similarity_threshold():
    db, query = make_database([])

    results = semantic_search(
        db=db,
        organization_id=uuid4(),
        query="How does authentication work?",
        min_similarity=0.75,
        embedding_service=FakeEmbeddingService(),
    )

    assert results == []

    # The threshold must be applied as a database filter.
    filter_arguments = query.filter.call_args_list

    assert len(filter_arguments) == 2
