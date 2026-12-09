
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import app.api.v1.ask as ask_module
from app.api.authorization import get_current_organization_member
from app.core.database import get_db
from app.services.openai_provider import LLMProviderError


@pytest.fixture
def ask_test_setup():
    organization_id = uuid4()

    membership = SimpleNamespace(
        organization_id=organization_id,
        user_id=uuid4(),
        role="viewer",
    )

    role_holder = {
        "role": "viewer",
        "is_member": True,
    }

    db = MagicMock()

    app = FastAPI()
    app.include_router(
        ask_module.router,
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


def ask_url(organization_id):
    return f"/api/v1/organizations/{organization_id}/ask"


def make_rag_result():
    source = SimpleNamespace(
        source_id="S1",
        document_id=uuid4(),
        filename="authentication.pdf",
        chunk_index=2,
        page_number=3,
        similarity=0.85,
    )

    citation_validation = SimpleNamespace(
        is_valid=True,
        cited_source_ids=["S1"],
        invalid_source_ids=[],
        missing_citations=False,
    )

    return SimpleNamespace(
        query="How does authentication work?",
        answer="Authentication uses signed tokens [S1].",
        sources=[source],
        retrieved_chunks=2,
        included_chunks=1,
        skipped_chunks=1,
        citation_validation=citation_validation,
    )


def configure_successful_pipeline(monkeypatch):
    mock_generator = MagicMock()

    mock_factory = MagicMock(
        return_value=mock_generator
    )

    mock_pipeline = MagicMock(
        return_value=make_rag_result()
    )

    monkeypatch.setattr(
        ask_module,
        "create_answer_generator",
        mock_factory,
    )

    monkeypatch.setattr(
        ask_module,
        "run_rag_pipeline",
        mock_pipeline,
    )

    return mock_factory, mock_pipeline, mock_generator


def test_viewer_can_ask_questions(
    ask_test_setup,
    monkeypatch,
):
    setup = ask_test_setup

    mock_factory, mock_pipeline, mock_generator = (
        configure_successful_pipeline(monkeypatch)
    )

    response = setup["client"].post(
        ask_url(setup["organization_id"]),
        json={
            "query": "How does authentication work?",
            "top_k": 5,
            "min_similarity": 0.5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["query"] == "How does authentication work?"
    assert data["answer"] == (
        "Authentication uses signed tokens [S1]."
    )

    assert data["retrieved_chunks"] == 2
    assert data["included_chunks"] == 1
    assert data["skipped_chunks"] == 1

    assert len(data["sources"]) == 1
    assert data["sources"][0]["source_id"] == "S1"
    assert data["sources"][0]["filename"] == "authentication.pdf"

    assert data["citation_validation"]["is_valid"] is True
    assert data["citation_validation"]["cited_source_ids"] == ["S1"]

    mock_factory.assert_called_once()

    mock_pipeline.assert_called_once_with(
        db=setup["db"],
        organization_id=setup["membership"].organization_id,
        query="How does authentication work?",
        answer_generator=mock_generator,
        top_k=5,
        min_similarity=0.5,
        max_context_chars=12000,
    )


@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst", "viewer"],
)
def test_all_organization_roles_can_ask(
    ask_test_setup,
    monkeypatch,
    role,
):
    setup = ask_test_setup
    setup["role_holder"]["role"] = role

    configure_successful_pipeline(monkeypatch)

    response = setup["client"].post(
        ask_url(setup["organization_id"]),
        json={
            "query": "Explain authentication.",
        },
    )

    assert response.status_code == 200


def test_non_member_cannot_ask(
    ask_test_setup,
    monkeypatch,
):
    setup = ask_test_setup
    setup["role_holder"]["is_member"] = False

    mock_factory = MagicMock()
    mock_pipeline = MagicMock()

    monkeypatch.setattr(
        ask_module,
        "create_answer_generator",
        mock_factory,
    )

    monkeypatch.setattr(
        ask_module,
        "run_rag_pipeline",
        mock_pipeline,
    )

    response = setup["client"].post(
        ask_url(setup["organization_id"]),
        json={
            "query": "authentication",
        },
    )

    assert response.status_code == 404
    mock_factory.assert_not_called()
    mock_pipeline.assert_not_called()


@pytest.mark.parametrize(
    "query",
    ["", " ", "   ", "\n"],
)
def test_empty_question_is_rejected(
    ask_test_setup,
    monkeypatch,
    query,
):
    setup = ask_test_setup

    mock_factory = MagicMock()
    mock_pipeline = MagicMock()

    monkeypatch.setattr(
        ask_module,
        "create_answer_generator",
        mock_factory,
    )

    monkeypatch.setattr(
        ask_module,
        "run_rag_pipeline",
        mock_pipeline,
    )

    response = setup["client"].post(
        ask_url(setup["organization_id"]),
        json={"query": query},
    )

    assert response.status_code == 422
    mock_factory.assert_not_called()
    mock_pipeline.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": "authentication", "top_k": 0},
        {"query": "authentication", "top_k": 51},
        {"query": "authentication", "min_similarity": 1.1},
        {"query": "authentication", "min_similarity": -1.1},
        {"query": "authentication", "max_context_chars": 0},
        {"query": "authentication", "max_context_chars": 50001},
    ],
)
def test_invalid_request_is_rejected(
    ask_test_setup,
    monkeypatch,
    payload,
):
    setup = ask_test_setup

    mock_factory = MagicMock()
    mock_pipeline = MagicMock()

    monkeypatch.setattr(
        ask_module,
        "create_answer_generator",
        mock_factory,
    )

    monkeypatch.setattr(
        ask_module,
        "run_rag_pipeline",
        mock_pipeline,
    )

    response = setup["client"].post(
        ask_url(setup["organization_id"]),
        json=payload,
    )

    assert response.status_code == 422
    mock_factory.assert_not_called()
    mock_pipeline.assert_not_called()


def test_question_is_trimmed(
    ask_test_setup,
    monkeypatch,
):
    setup = ask_test_setup

    _, mock_pipeline, _ = configure_successful_pipeline(monkeypatch)

    response = setup["client"].post(
        ask_url(setup["organization_id"]),
        json={
            "query": "   How does authentication work?   ",
        },
    )

    assert response.status_code == 200

    assert mock_pipeline.call_args.kwargs["query"] == (
        "How does authentication work?"
    )


def test_llm_configuration_error_returns_503(
    ask_test_setup,
    monkeypatch,
):
    setup = ask_test_setup

    mock_factory = MagicMock(
        side_effect=ValueError("Missing API key")
    )

    mock_pipeline = MagicMock()

    monkeypatch.setattr(
        ask_module,
        "create_answer_generator",
        mock_factory,
    )

    monkeypatch.setattr(
        ask_module,
        "run_rag_pipeline",
        mock_pipeline,
    )

    response = setup["client"].post(
        ask_url(setup["organization_id"]),
        json={"query": "authentication"},
    )

    assert response.status_code == 503
    mock_pipeline.assert_not_called()


def test_llm_provider_error_returns_503(
    ask_test_setup,
    monkeypatch,
):
    setup = ask_test_setup

    mock_generator = MagicMock()

    monkeypatch.setattr(
        ask_module,
        "create_answer_generator",
        MagicMock(return_value=mock_generator),
    )

    mock_pipeline = MagicMock(
        side_effect=LLMProviderError("Private provider error")
    )

    monkeypatch.setattr(
        ask_module,
        "run_rag_pipeline",
        mock_pipeline,
    )

    response = setup["client"].post(
        ask_url(setup["organization_id"]),
        json={"query": "authentication"},
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "The answer generation service is temporarily unavailable."
    )
