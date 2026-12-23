
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import app.api.v1.ml_predictions as predictions_module

from app.api.authorization import get_current_organization_member
from app.core.database import get_db
from app.ml.inference.inference_service import (
    InferenceServiceError,
    InvalidPredictionInput,
)


@pytest.fixture
def prediction_setup():
    organization_id = uuid4()
    job_id = uuid4()

    membership = SimpleNamespace(
        organization_id=organization_id,
        role="analyst",
    )

    role_holder = {"role": "analyst", "is_member": True}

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
    inference_service.predict_version.return_value = SimpleNamespace(
        model_name="nexa-classifier",
        model_alias="version:3",
        prediction_count=1,
        predictions=["approved"],
        classes=["approved", "rejected"],
        probabilities=[[0.8, 0.2]],
    )

    app = FastAPI()
    app.include_router(
        predictions_module.router,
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
        predictions_module.get_inference_service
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
    }

    app.dependency_overrides.clear()


def prediction_url(organization_id):
    return (
        f"/api/v1/organizations/{organization_id}"
        "/ml/predictions"
    )


def valid_payload(job_id):
    return {
        "training_job_id": str(job_id),
        "records": [
            {
                "age": 30,
                "income": 50000,
                "country": "India",
            }
        ],
    }


def test_analyst_can_predict_with_registered_version(
    prediction_setup,
):
    setup = prediction_setup

    response = setup["client"].post(
        prediction_url(setup["organization_id"]),
        json=valid_payload(setup["job_id"]),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["training_job_id"] == str(setup["job_id"])
    assert data["model_name"] == "nexa-classifier"
    assert data["model_version"] == "3"
    assert data["prediction_count"] == 1
    assert data["predictions"] == ["approved"]
    assert data["classes"] == ["approved", "rejected"]
    assert data["probabilities"] == [[0.8, 0.2]]

    setup["inference_service"].predict_version.assert_called_once_with(
        model_name="nexa-classifier",
        version="3",
        records=[
            {
                "age": 30,
                "income": 50000,
                "country": "India",
            }
        ],
    )


@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst", "viewer"],
)
def test_all_organization_roles_can_predict(
    prediction_setup,
    role,
):
    setup = prediction_setup
    setup["role_holder"]["role"] = role

    response = setup["client"].post(
        prediction_url(setup["organization_id"]),
        json=valid_payload(setup["job_id"]),
    )

    assert response.status_code == 200


def test_non_member_cannot_predict(prediction_setup):
    setup = prediction_setup
    setup["role_holder"]["is_member"] = False

    response = setup["client"].post(
        prediction_url(setup["organization_id"]),
        json=valid_payload(setup["job_id"]),
    )

    assert response.status_code == 404
    setup["db"].scalar.assert_not_called()
    setup["inference_service"].predict_version.assert_not_called()


def test_cross_organization_path_is_rejected(prediction_setup):
    setup = prediction_setup

    response = setup["client"].post(
        prediction_url(uuid4()),
        json=valid_payload(setup["job_id"]),
    )

    assert response.status_code == 403
    setup["db"].scalar.assert_not_called()
    setup["inference_service"].predict_version.assert_not_called()


def test_job_from_another_organization_is_not_found(
    prediction_setup,
):
    setup = prediction_setup
    setup["db"].scalar.return_value = None

    response = setup["client"].post(
        prediction_url(setup["organization_id"]),
        json=valid_payload(setup["job_id"]),
    )

    assert response.status_code == 404
    setup["inference_service"].predict_version.assert_not_called()


@pytest.mark.parametrize(
    "job_status",
    ["queued", "running", "failed"],
)
def test_non_completed_job_cannot_predict(
    prediction_setup,
    job_status,
):
    setup = prediction_setup
    setup["job"].status = job_status

    response = setup["client"].post(
        prediction_url(setup["organization_id"]),
        json=valid_payload(setup["job_id"]),
    )

    assert response.status_code == 409
    setup["inference_service"].predict_version.assert_not_called()


@pytest.mark.parametrize(
    "field",
    ["registered_model_name", "registered_model_version"],
)
def test_job_without_registered_model_cannot_predict(
    prediction_setup,
    field,
):
    setup = prediction_setup
    setattr(setup["job"], field, None)

    response = setup["client"].post(
        prediction_url(setup["organization_id"]),
        json=valid_payload(setup["job_id"]),
    )

    assert response.status_code == 409
    setup["inference_service"].predict_version.assert_not_called()


def test_invalid_prediction_input_returns_422(
    prediction_setup,
):
    setup = prediction_setup

    setup["inference_service"].predict_version.side_effect = (
        InvalidPredictionInput("Missing required feature columns.")
    )

    response = setup["client"].post(
        prediction_url(setup["organization_id"]),
        json=valid_payload(setup["job_id"]),
    )

    assert response.status_code == 422
    assert "Missing required feature columns" in response.json()["detail"]


def test_model_inference_failure_returns_503(
    prediction_setup,
):
    setup = prediction_setup

    setup["inference_service"].predict_version.side_effect = (
        InferenceServiceError("Internal model loading failure")
    )

    response = setup["client"].post(
        prediction_url(setup["organization_id"]),
        json=valid_payload(setup["job_id"]),
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "The registered model is temporarily unavailable."
    )


def test_empty_records_are_rejected_by_request_schema(
    prediction_setup,
):
    setup = prediction_setup

    payload = valid_payload(setup["job_id"])
    payload["records"] = []

    response = setup["client"].post(
        prediction_url(setup["organization_id"]),
        json=payload,
    )

    assert response.status_code == 422
    setup["inference_service"].predict_version.assert_not_called()


def test_invalid_job_uuid_is_rejected(prediction_setup):
    setup = prediction_setup

    payload = valid_payload(setup["job_id"])
    payload["training_job_id"] = "not-a-uuid"

    response = setup["client"].post(
        prediction_url(setup["organization_id"]),
        json=payload,
    )

    assert response.status_code == 422
    setup["db"].scalar.assert_not_called()
