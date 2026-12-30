
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from app.services.sparse_retrieval_service import sparse_search


def test_sparse_search_returns_ranked_results():
    organization_id = uuid4()
    document_id = uuid4()

    chunk = SimpleNamespace(
        document_id=document_id,
        chunk_index=2,
        content="PostgreSQL indexing and database optimization",
        page_number=3,
    )

    db = MagicMock()
    query = db.query.return_value

    query.join.return_value = query
    query.filter.return_value = query
    query.order_by.return_value = query
    query.limit.return_value = query
    query.all.return_value = [
        (chunk, "database-guide.pdf", 0.85),
    ]

    results = sparse_search(
        db=db,
        organization_id=organization_id,
        query="PostgreSQL database indexing",
        top_k=5,
    )

    assert len(results) == 1

    result = results[0]
    assert result.document_id == document_id
    assert result.filename == "database-guide.pdf"
    assert result.chunk_index == 2
    assert result.page_number == 3
    assert result.rank == 1
    assert result.score == pytest.approx(0.85)

    query.limit.assert_called_once_with(5)


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_sparse_search_rejects_invalid_query(query):
    db = MagicMock()

    with pytest.raises(ValueError):
        sparse_search(
            db=db,
            organization_id=uuid4(),
            query=query,
        )

    db.query.assert_not_called()


@pytest.mark.parametrize(
    "top_k",
    [
        0,
        -1,
        51,
        True,
        False,
        1.5,
        "5",
    ],
)
def test_sparse_search_rejects_invalid_top_k(top_k):
    db = MagicMock()

    with pytest.raises(ValueError):
        sparse_search(
            db=db,
            organization_id=uuid4(),
            query="database indexing",
            top_k=top_k,
        )

    db.query.assert_not_called()


def test_sparse_search_returns_empty_list_when_no_match():
    db = MagicMock()
    query = db.query.return_value

    query.join.return_value = query
    query.filter.return_value = query
    query.order_by.return_value = query
    query.limit.return_value = query
    query.all.return_value = []

    results = sparse_search(
        db=db,
        organization_id=uuid4(),
        query="a term with no matching document",
    )

    assert results == []
