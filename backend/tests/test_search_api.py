
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import app.api.v1.search as search_module
from app.api.authorization import get_current_organization_member
from app.core.database import get_db


@pytest.fixture
def search_test_setup():
    organization_id = uuid4()

    role_holder = {
        "role": "viewer",
        "is_member": True,
    }

    membership = SimpleNamespace(
        organization_id=organization_id,
        user_id=uuid4(),
        role="viewer",
    )

    db = MagicMock()

    app = FastAPI()
    app.include_router(
        search_module.router,
        prefix="/api/v1",
    )

    def override_membership():
        if not role_holder["is_member"]:
            raise HTTPException(
                status_code=404,
                detail="Organization not found",
            )

        membership.role = role_holder["role"]
        return membership

    def override_db():
        yield db

    app.dependency_overrides[
        get_current_organization_member
    ] = override_membership

    app.dependency_overrides[get_db] = override_db

    client = TestClient(app)

    yield {
        "client": client,
        "app": app,
        "db": db,
        "organization_id": organization_id,
        "membership": membership,
        "role_holder": role_holder,
    }

    app.dependency_overrides.clear()


def search_url(organization_id):
    return (
        f"/api/v1/organizations/{organization_id}/search"
    )


def make_search_result():
    return SimpleNamespace(
        document_id=uuid4(),
        filename="authentication.pdf",
        chunk_index=2,
        content="Authentication uses access and refresh tokens.",
        page_number=3,
        similarity=0.85,
    )


def test_viewer_can_search_documents(
    search_test_setup,
    monkeypatch,
):
    setup = search_test_setup
    expected_result = make_search_result()

    mock_search = MagicMock(
        return_value=[expected_result]
    )

    monkeypatch.setattr(
        search_module,
        "semantic_search",
        mock_search,
    )

    response = setup["client"].post(
        search_url(setup["organization_id"]),
        json={
            "query": "How does authentication work?",
            "top_k": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["query"] == "How does authentication work?"
    assert len(data["results"]) == 1

    result = data["results"][0]

    assert result["document_id"] == str(
        expected_result.document_id
    )
    assert result["filename"] == "authentication.pdf"
    assert result["chunk_index"] == 2
    assert result["content"] == (
        "Authentication uses access and refresh tokens."
    )
    assert result["page_number"] == 3
    assert result["similarity"] == pytest.approx(0.85)

    mock_search.assert_called_once_with(
        db=setup["db"],
        organization_id=setup["membership"].organization_id,
        query="How does authentication work?",
        top_k=5,
        min_similarity=None,
    )


@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst", "viewer"],
)
def test_all_organization_roles_can_search(
    search_test_setup,
    monkeypatch,
    role,
):
    setup = search_test_setup
    setup["role_holder"]["role"] = role

    mock_search = MagicMock(return_value=[])

    monkeypatch.setattr(
        search_module,
        "semantic_search",
        mock_search,
    )

    response = setup["client"].post(
        search_url(setup["organization_id"]),
        json={
            "query": "Find authentication documentation",
        },
    )

    assert response.status_code == 200
    assert response.json()["results"] == []

    mock_search.assert_called_once()


def test_non_member_cannot_search_documents(
    search_test_setup,
    monkeypatch,
):
    setup = search_test_setup
    setup["role_holder"]["is_member"] = False

    mock_search = MagicMock()

    monkeypatch.setattr(
        search_module,
        "semantic_search",
        mock_search,
    )

    response = setup["client"].post(
        search_url(setup["organization_id"]),
        json={
            "query": "authentication",
        },
    )

    assert response.status_code == 404

    mock_search.assert_not_called()


@pytest.mark.parametrize(
    "query",
    ["", " ", "   ", "\n"],
)
def test_empty_search_query_is_rejected(
    search_test_setup,
    monkeypatch,
    query,
):
    setup = search_test_setup

    mock_search = MagicMock()

    monkeypatch.setattr(
        search_module,
        "semantic_search",
        mock_search,
    )

    response = setup["client"].post(
        search_url(setup["organization_id"]),
        json={
            "query": query,
        },
    )

    assert response.status_code == 422

    mock_search.assert_not_called()


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 51],
)
def test_invalid_top_k_is_rejected(
    search_test_setup,
    monkeypatch,
    top_k,
):
    setup = search_test_setup

    mock_search = MagicMock()

    monkeypatch.setattr(
        search_module,
        "semantic_search",
        mock_search,
    )

    response = setup["client"].post(
        search_url(setup["organization_id"]),
        json={
            "query": "authentication",
            "top_k": top_k,
        },
    )

    assert response.status_code == 422

    mock_search.assert_not_called()


def test_missing_query_is_rejected(
    search_test_setup,
    monkeypatch,
):
    setup = search_test_setup

    mock_search = MagicMock()

    monkeypatch.setattr(
        search_module,
        "semantic_search",
        mock_search,
    )

    response = setup["client"].post(
        search_url(setup["organization_id"]),
        json={
            "top_k": 5,
        },
    )

    assert response.status_code == 422

    mock_search.assert_not_called()


def test_search_query_is_trimmed(
    search_test_setup,
    monkeypatch,
    min_similarity=None,
):
    setup = search_test_setup

    mock_search = MagicMock(return_value=[])

    monkeypatch.setattr(
        search_module,
        "semantic_search",
        mock_search,
    )

    response = setup["client"].post(
        search_url(setup["organization_id"]),
        json={
            "query": "   authentication   ",
        },
    )

    assert response.status_code == 200

    assert response.json()["query"] == "authentication"

    mock_search.assert_called_once_with(
        db=setup["db"],
        organization_id=setup["membership"].organization_id,
        query="authentication",
        top_k=5,
        min_similarity=None,
    )





def test_search_api_passes_similarity_threshold(
    search_test_setup,
    monkeypatch,
):
    setup = search_test_setup

    mock_search = MagicMock(return_value=[])

    monkeypatch.setattr(
        search_module,
        "semantic_search",
        mock_search,
    )

    response = setup["client"].post(
        search_url(setup["organization_id"]),
        json={
            "query": "authentication",
            "top_k": 5,
            "min_similarity": 0.75,
        },
    )

    assert response.status_code == 200

    mock_search.assert_called_once_with(
        db=setup["db"],
        organization_id=setup["membership"].organization_id,
        query="authentication",
        top_k=5,
        min_similarity=0.75,
    )


@pytest.mark.parametrize(
    "threshold",
    [-1.1, 1.1],
)
def test_search_api_rejects_invalid_similarity_threshold(
    search_test_setup,
    monkeypatch,
    threshold,
):
    setup = search_test_setup

    mock_search = MagicMock()

    monkeypatch.setattr(
        search_module,
        "semantic_search",
        mock_search,
    )

    response = setup["client"].post(
        search_url(setup["organization_id"]),
        json={
            "query": "authentication",
            "min_similarity": threshold,
        },
    )

    assert response.status_code == 422
    mock_search.assert_not_called()
