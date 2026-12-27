
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import app.api.v1.ai_workflow as workflow_module

from app.api.authorization import get_current_organization_member
from app.core.database import get_db
from app.api.v1.ml_predictions import get_inference_service
from app.ml.inference.inference_service import (
    InferenceServiceError,
    InvalidPredictionInput,
)
from app.services.openai_provider import LLMProviderError


@pytest.fixture
def workflow_setup(monkeypatch):
    organization_id = uuid4()
    job_id = uuid4()

    membership = SimpleNamespace(
        organization_id=organization_id,
        user_id=uuid4(),
        role="analyst",
    )

    role_holder = {
        "role": "analyst",
        "is_member": True,
    }

    job = SimpleNamespace(
        id=job_id,
        organization_id=organization_id,
        status="completed",
        registered_model_name="nexa-classifier",
        registered_model_version="3",
    )

    db = MagicMock()
    db.scalar.return_value = job

    inference_service = MagicMock()
    inference_service.predict_version.return_value = (
        SimpleNamespace(
            model_name="nexa-classifier",
            model_alias="version:3",
            prediction_count=1,
            predictions=["approved"],
            classes=["approved", "rejected"],
            probabilities=[[0.8, 0.2]],
        )
    )

    mock_generator = MagicMock()

    monkeypatch.setattr(
        workflow_module,
        "create_answer_generator",
        MagicMock(return_value=mock_generator),
    )

    monkeypatch.setattr(
        workflow_module,
        "record_ml_prediction",
        MagicMock(return_value=True),
    )

    monkeypatch.setattr(
        workflow_module,
        "record_ml_prediction_metrics",
        MagicMock(),
    )

    app = FastAPI()
    app.include_router(
        workflow_module.router,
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

    app.dependency_overrides[
        get_inference_service
    ] = lambda: inference_service

    client = TestClient(app)

    yield {
        "client": client,
        "app": app,
        "db": db,
        "organization_id": organization_id,
        "job_id": job_id,
        "job": job,
        "membership": membership,
        "role_holder": role_holder,
        "inference_service": inference_service,
        "mock_generator": mock_generator,
    }

    app.dependency_overrides.clear()


def workflow_url(organization_id):
    return (
        f"/api/v1/organizations/{organization_id}"
        "/ai/workflow"
    )


def valid_ml_payload(job_id):
    return {
        "include_rag": False,
        "training_job_id": str(job_id),
        "records": [
            {
                "age": 30,
                "income": 50000,
            }
        ],
    }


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


def configure_rag_pipeline(monkeypatch):
    mock_pipeline = MagicMock(
        return_value=make_rag_result()
    )

    monkeypatch.setattr(
        workflow_module,
        "run_rag_pipeline",
        mock_pipeline,
    )

    return mock_pipeline


def test_rag_only_workflow(
    workflow_setup,
    monkeypatch,
):
    setup = workflow_setup

    mock_pipeline = configure_rag_pipeline(monkeypatch)

    response = setup["client"].post(
        workflow_url(setup["organization_id"]),
        json={
            "query": "How does authentication work?",
            "include_rag": True,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["rag"]["query"] == (
        "How does authentication work?"
    )
    assert data["rag"]["answer"] == (
        "Authentication uses signed tokens [S1]."
    )
    assert data["rag"]["sources"][0]["source_id"] == "S1"
    assert data["ml"] is None

    mock_pipeline.assert_called_once()

    setup["inference_service"].predict_version.assert_not_called()


def test_ml_only_workflow(workflow_setup):
    setup = workflow_setup

    response = setup["client"].post(
        workflow_url(setup["organization_id"]),
        json=valid_ml_payload(setup["job_id"]),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["rag"] is None
    assert data["ml"]["training_job_id"] == str(setup["job_id"])
    assert data["ml"]["model_name"] == "nexa-classifier"
    assert data["ml"]["model_version"] == "3"
    assert data["ml"]["predictions"] == ["approved"]

    setup["inference_service"].predict_version.assert_called_once_with(
        model_name="nexa-classifier",
        version="3",
        records=[
            {
                "age": 30,
                "income": 50000,
            }
        ],
    )

    setup["inference_service"].predict.assert_not_called()


def test_combined_rag_and_ml_workflow(
    workflow_setup,
    monkeypatch,
):
    setup = workflow_setup

    mock_pipeline = configure_rag_pipeline(monkeypatch)

    payload = valid_ml_payload(setup["job_id"])
    payload.update({
        "include_rag": True,
        "query": "Explain and analyze this organization.",
    })

    response = setup["client"].post(
        workflow_url(setup["organization_id"]),
        json=payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["rag"] is not None
    assert data["ml"] is not None

    mock_pipeline.assert_called_once()

    setup["inference_service"].predict_version.assert_called_once()


def test_non_member_cannot_execute_workflow(
    workflow_setup,
    monkeypatch,
):
    setup = workflow_setup
    setup["role_holder"]["is_member"] = False

    mock_pipeline = MagicMock()

    monkeypatch.setattr(
        workflow_module,
        "run_rag_pipeline",
        mock_pipeline,
    )

    response = setup["client"].post(
        workflow_url(setup["organization_id"]),
        json={
            "query": "Explain authentication.",
        },
    )

    assert response.status_code == 404
    setup["db"].scalar.assert_not_called()
    mock_pipeline.assert_not_called()


def test_cross_organization_path_is_rejected(
    workflow_setup,
):
    setup = workflow_setup

    response = setup["client"].post(
        workflow_url(uuid4()),
        json={
            "query": "Explain authentication.",
        },
    )

    assert response.status_code == 403
    setup["db"].scalar.assert_not_called()


def test_training_job_from_another_organization_is_not_found(
    workflow_setup,
):
    setup = workflow_setup
    setup["db"].scalar.return_value = None

    response = setup["client"].post(
        workflow_url(setup["organization_id"]),
        json=valid_ml_payload(setup["job_id"]),
    )

    assert response.status_code == 404

    setup["inference_service"].predict_version.assert_not_called()


@pytest.mark.parametrize(
    "job_status",
    ["queued", "running", "failed"],
)
def test_non_completed_training_job_is_rejected(
    workflow_setup,
    job_status,
):
    setup = workflow_setup
    setup["job"].status = job_status

    response = setup["client"].post(
        workflow_url(setup["organization_id"]),
        json=valid_ml_payload(setup["job_id"]),
    )

    assert response.status_code == 409

    setup["inference_service"].predict_version.assert_not_called()


@pytest.mark.parametrize(
    "field",
    ["registered_model_name", "registered_model_version"],
)
def test_missing_registered_model_is_rejected(
    workflow_setup,
    field,
):
    setup = workflow_setup
    setattr(setup["job"], field, None)

    response = setup["client"].post(
        workflow_url(setup["organization_id"]),
        json=valid_ml_payload(setup["job_id"]),
    )

    assert response.status_code == 409

    setup["inference_service"].predict_version.assert_not_called()


def test_invalid_prediction_input_returns_422(
    workflow_setup,
):
    setup = workflow_setup

    setup["inference_service"].predict_version.side_effect = (
        InvalidPredictionInput("Invalid features")
    )

    response = setup["client"].post(
        workflow_url(setup["organization_id"]),
        json=valid_ml_payload(setup["job_id"]),
    )

    assert response.status_code == 422

    workflow_module.record_ml_prediction.assert_called_once()

    audit_call = workflow_module.record_ml_prediction.call_args.kwargs

    assert audit_call["status"] == "failed"
    assert audit_call["error_code"] == "invalid_input"
    assert audit_call["prediction_count"] == 0


def test_model_inference_failure_returns_503(
    workflow_setup,
):
    setup = workflow_setup

    setup["inference_service"].predict_version.side_effect = (
        InferenceServiceError("Model unavailable")
    )

    response = setup["client"].post(
        workflow_url(setup["organization_id"]),
        json=valid_ml_payload(setup["job_id"]),
    )

    assert response.status_code == 503

    audit_call = workflow_module.record_ml_prediction.call_args.kwargs

    assert audit_call["status"] == "failed"
    assert audit_call["error_code"] == "model_inference"


def test_empty_records_are_rejected(
    workflow_setup,
):
    setup = workflow_setup

    payload = valid_ml_payload(setup["job_id"])
    payload["records"] = []

    response = setup["client"].post(
        workflow_url(setup["organization_id"]),
        json=payload,
    )

    assert response.status_code == 422

    setup["db"].scalar.assert_not_called()
    setup["inference_service"].predict_version.assert_not_called()


def test_invalid_job_uuid_is_rejected(
    workflow_setup,
):
    setup = workflow_setup

    payload = valid_ml_payload(setup["job_id"])
    payload["training_job_id"] = "not-a-uuid"

    response = setup["client"].post(
        workflow_url(setup["organization_id"]),
        json=payload,
    )

    assert response.status_code == 422
    setup["db"].scalar.assert_not_called()


def test_llm_configuration_failure_returns_503(
    workflow_setup,
    monkeypatch,
):
    setup = workflow_setup

    monkeypatch.setattr(
        workflow_module,
        "create_answer_generator",
        MagicMock(side_effect=ValueError("Provider configuration error")),
    )

    response = setup["client"].post(
        workflow_url(setup["organization_id"]),
        json={
            "query": "Explain authentication.",
        },
    )

    assert response.status_code == 503


def test_llm_provider_failure_returns_503(
    workflow_setup,
    monkeypatch,
):
    setup = workflow_setup

    monkeypatch.setattr(
        workflow_module,
        "run_rag_pipeline",
        MagicMock(
            side_effect=LLMProviderError("Provider unavailable")
        ),
    )

    response = setup["client"].post(
        workflow_url(setup["organization_id"]),
        json={
            "query": "Explain authentication.",
        },
    )

    assert response.status_code == 503
