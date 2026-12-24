
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

import app.api.v1.ml_retraining as ml_retraining_module

from app.api.authorization import get_current_organization_member
from app.api.deps import get_current_user
from app.core.database import get_db
from app.services.ml_retraining_policy_service import (
    InvalidTrainingConfiguration,
    RetrainingDatasetNotFound,
    RetrainingDatasetNotReady,
    UnsupportedRetrainingDataset,
)


# ---------------------------------------------------------
# Test setup
# ---------------------------------------------------------

@pytest.fixture
def retraining_api_setup(monkeypatch):
    organization_id = uuid4()
    user_id = uuid4()

    role_holder = {
        "role": "owner",
        "is_member": True,
    }

    membership = SimpleNamespace(
        organization_id=organization_id,
        user_id=user_id,
        role="owner",
    )

    current_user = SimpleNamespace(
        id=user_id,
        is_active=True,
    )

    db = MagicMock()

    mock_get_policy = MagicMock()
    mock_upsert_policy = MagicMock()

    monkeypatch.setattr(
        ml_retraining_module,
        "get_retraining_policy",
        mock_get_policy,
    )

    monkeypatch.setattr(
        ml_retraining_module,
        "upsert_retraining_policy",
        mock_upsert_policy,
    )

    app = FastAPI()

    app.include_router(
        ml_retraining_module.router,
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

    def override_current_user():
        return current_user

    def override_db():
        yield db

    app.dependency_overrides[
        get_current_organization_member
    ] = override_membership

    app.dependency_overrides[
        get_current_user
    ] = override_current_user

    app.dependency_overrides[get_db] = override_db

    client = TestClient(app)

    yield {
        "client": client,
        "app": app,
        "db": db,
        "organization_id": organization_id,
        "user_id": user_id,
        "membership": membership,
        "current_user": current_user,
        "role_holder": role_holder,
        "mock_get_policy": mock_get_policy,
        "mock_upsert_policy": mock_upsert_policy,
    }

    app.dependency_overrides.clear()


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def policy_url(organization_id):
    return (
        f"/api/v1/organizations/{organization_id}"
        "/ml/retraining-policy"
    )


def make_policy(
    organization_id,
    user_id,
    dataset_document_id=None,
    policy_id=None,
):
    now = datetime.now(timezone.utc)

    return SimpleNamespace(
        id=policy_id or uuid4(),
        organization_id=organization_id,
        dataset_document_id=dataset_document_id or uuid4(),
        created_by=user_id,
        enabled=True,
        config_json={
            "target_column": "target",
            "test_size": 0.2,
            "random_state": 42,
        },
        max_model_age_days=30,
        min_prediction_count=None,
        max_failure_rate_percent=None,
        cooldown_hours=24,
        last_evaluated_at=None,
        last_triggered_at=None,
        last_trigger_reason=None,
        last_error=None,
        created_at=now,
        updated_at=now,
    )


def valid_payload(document_id):
    return {
        "dataset_document_id": str(document_id),
        "enabled": True,
        "max_model_age_days": 30,
        "min_prediction_count": None,
        "max_failure_rate_percent": None,
        "cooldown_hours": 24,
        "training_config": {
            "target_column": "target",
            "test_size": 0.2,
            "random_state": 42,
            "max_iter": 1000,
            "required_columns": ["feature_a"],
            "max_missing_fraction": 0.5,
            "reject_duplicates": False,
        },
    }


# ---------------------------------------------------------
# GET: Retrieve policy
# ---------------------------------------------------------

@pytest.mark.parametrize("role", ["owner", "admin"])
def test_owner_and_admin_can_get_policy(
    retraining_api_setup,
    role,
):
    setup = retraining_api_setup
    setup["role_holder"]["role"] = role

    policy = make_policy(
        setup["organization_id"],
        setup["user_id"],
    )

    setup["mock_get_policy"].return_value = policy

    response = setup["client"].get(
        policy_url(setup["organization_id"])
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == str(policy.id)
    assert data["organization_id"] == str(
        setup["organization_id"]
    )
    assert data["dataset_document_id"] == str(
        policy.dataset_document_id
    )
    assert data["enabled"] is True
    assert data["max_model_age_days"] == 30
    assert data["cooldown_hours"] == 24

    setup["mock_get_policy"].assert_called_once_with(
        db=setup["db"],
        organization_id=setup["organization_id"],
    )


@pytest.mark.parametrize("role", ["analyst", "viewer"])
def test_analyst_and_viewer_cannot_get_policy(
    retraining_api_setup,
    role,
):
    setup = retraining_api_setup
    setup["role_holder"]["role"] = role

    response = setup["client"].get(
        policy_url(setup["organization_id"])
    )

    assert response.status_code == 403
    setup["mock_get_policy"].assert_not_called()


def test_non_member_cannot_get_policy(
    retraining_api_setup,
):
    setup = retraining_api_setup
    setup["role_holder"]["is_member"] = False

    response = setup["client"].get(
        policy_url(setup["organization_id"])
    )

    assert response.status_code == 404
    setup["mock_get_policy"].assert_not_called()


def test_cross_organization_path_is_rejected_on_get(
    retraining_api_setup,
):
    setup = retraining_api_setup
    another_organization_id = uuid4()

    response = setup["client"].get(
        policy_url(another_organization_id)
    )

    assert response.status_code == 403
    setup["mock_get_policy"].assert_not_called()


def test_get_missing_policy_returns_404(
    retraining_api_setup,
):
    setup = retraining_api_setup
    setup["mock_get_policy"].return_value = None

    response = setup["client"].get(
        policy_url(setup["organization_id"])
    )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Retraining policy not found."
    )


# ---------------------------------------------------------
# PUT: Create or update policy
# ---------------------------------------------------------

@pytest.mark.parametrize("role", ["owner", "admin"])
def test_owner_and_admin_can_upsert_policy(
    retraining_api_setup,
    role,
):
    setup = retraining_api_setup
    setup["role_holder"]["role"] = role

    document_id = uuid4()

    policy = make_policy(
        setup["organization_id"],
        setup["user_id"],
        dataset_document_id=document_id,
    )

    setup["mock_upsert_policy"].return_value = policy

    response = setup["client"].put(
        policy_url(setup["organization_id"]),
        json=valid_payload(document_id),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == str(policy.id)
    assert data["dataset_document_id"] == str(document_id)
    assert data["enabled"] is True
    assert data["max_model_age_days"] == 30

    setup["mock_upsert_policy"].assert_called_once()

    kwargs = setup[
        "mock_upsert_policy"
    ].call_args.kwargs

    assert kwargs["db"] is setup["db"]
    assert kwargs["organization_id"] == (
        setup["organization_id"]
    )
    assert kwargs["user_id"] == setup["user_id"]

    assert kwargs["payload"].dataset_document_id == document_id

    setup["db"].commit.assert_called_once()
    setup["db"].refresh.assert_called_once_with(policy)
    setup["db"].rollback.assert_not_called()


@pytest.mark.parametrize("role", ["analyst", "viewer"])
def test_analyst_and_viewer_cannot_upsert_policy(
    retraining_api_setup,
    role,
):
    setup = retraining_api_setup
    setup["role_holder"]["role"] = role

    response = setup["client"].put(
        policy_url(setup["organization_id"]),
        json=valid_payload(uuid4()),
    )

    assert response.status_code == 403

    setup["mock_upsert_policy"].assert_not_called()
    setup["db"].commit.assert_not_called()


def test_non_member_cannot_upsert_policy(
    retraining_api_setup,
):
    setup = retraining_api_setup
    setup["role_holder"]["is_member"] = False

    response = setup["client"].put(
        policy_url(setup["organization_id"]),
        json=valid_payload(uuid4()),
    )

    assert response.status_code == 404

    setup["mock_upsert_policy"].assert_not_called()
    setup["db"].commit.assert_not_called()


def test_cross_organization_path_is_rejected_on_put(
    retraining_api_setup,
):
    setup = retraining_api_setup
    another_organization_id = uuid4()

    response = setup["client"].put(
        policy_url(another_organization_id),
        json=valid_payload(uuid4()),
    )

    assert response.status_code == 403

    setup["mock_upsert_policy"].assert_not_called()
    setup["db"].commit.assert_not_called()


def test_inactive_user_cannot_upsert_policy(
    retraining_api_setup,
):
    setup = retraining_api_setup
    setup["current_user"].is_active = False

    response = setup["client"].put(
        policy_url(setup["organization_id"]),
        json=valid_payload(uuid4()),
    )

    assert response.status_code == 403

    setup["mock_upsert_policy"].assert_not_called()
    setup["db"].commit.assert_not_called()


# ---------------------------------------------------------
# Request schema validation
# ---------------------------------------------------------

def test_policy_requires_at_least_one_trigger(
    retraining_api_setup,
):
    setup = retraining_api_setup

    payload = valid_payload(uuid4())

    payload["max_model_age_days"] = None
    payload["min_prediction_count"] = None
    payload["max_failure_rate_percent"] = None

    response = setup["client"].put(
        policy_url(setup["organization_id"]),
        json=payload,
    )

    assert response.status_code == 422
    setup["mock_upsert_policy"].assert_not_called()


def test_invalid_cooldown_is_rejected(
    retraining_api_setup,
):
    setup = retraining_api_setup

    payload = valid_payload(uuid4())
    payload["cooldown_hours"] = -1

    response = setup["client"].put(
        policy_url(setup["organization_id"]),
        json=payload,
    )

    assert response.status_code == 422
    setup["mock_upsert_policy"].assert_not_called()


# ---------------------------------------------------------
# Service exception mapping
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "exception,expected_status",
    [
        (RetrainingDatasetNotFound("Dataset not found."), 404),
        (RetrainingDatasetNotReady("Dataset not ready."), 409),
        (UnsupportedRetrainingDataset("Unsupported dataset."), 422),
        (
            InvalidTrainingConfiguration("Invalid configuration."),
            422,
        ),
    ],
)
def test_service_validation_errors_are_mapped(
    retraining_api_setup,
    exception,
    expected_status,
):
    setup = retraining_api_setup

    setup["mock_upsert_policy"].side_effect = exception

    response = setup["client"].put(
        policy_url(setup["organization_id"]),
        json=valid_payload(uuid4()),
    )

    assert response.status_code == expected_status
    assert response.json()["detail"] == str(exception)

    setup["db"].rollback.assert_called_once()
    setup["db"].commit.assert_not_called()


# ---------------------------------------------------------
# Transaction safety
# ---------------------------------------------------------

def test_database_commit_failure_rolls_back_policy(
    retraining_api_setup,
):
    setup = retraining_api_setup

    policy = make_policy(
        setup["organization_id"],
        setup["user_id"],
    )

    setup["mock_upsert_policy"].return_value = policy

    setup["db"].commit.side_effect = SQLAlchemyError(
        "Simulated commit failure"
    )

    response = setup["client"].put(
        policy_url(setup["organization_id"]),
        json=valid_payload(policy.dataset_document_id),
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Could not save the retraining policy."
    )

    setup["db"].commit.assert_called_once()
    setup["db"].rollback.assert_called_once()


def test_integrity_error_returns_conflict(
    retraining_api_setup,
):
    setup = retraining_api_setup

    setup["mock_upsert_policy"].side_effect = IntegrityError(
        "INSERT",
        {},
        Exception("Unique constraint violation"),
    )

    response = setup["client"].put(
        policy_url(setup["organization_id"]),
        json=valid_payload(uuid4()),
    )

    assert response.status_code == 409

    assert response.json()["detail"] == (
        "A retraining policy already exists or violates a database constraint."
    )

    setup["db"].rollback.assert_called_once()
    setup["db"].commit.assert_not_called()


def test_service_database_error_returns_500(
    retraining_api_setup,
):
    setup = retraining_api_setup

    setup["mock_upsert_policy"].side_effect = SQLAlchemyError(
        "Simulated database query failure"
    )

    response = setup["client"].put(
        policy_url(setup["organization_id"]),
        json=valid_payload(uuid4()),
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Could not save the retraining policy."
    )

    setup["db"].rollback.assert_called_once()


def test_policy_update_preserves_evaluation_metadata_in_response(
    retraining_api_setup,
):
    setup = retraining_api_setup

    now = datetime.now(timezone.utc)

    policy = make_policy(
        setup["organization_id"],
        setup["user_id"],
    )

    policy.last_evaluated_at = now
    policy.last_triggered_at = now
    policy.last_trigger_reason = "model_age"
    policy.last_error = None

    setup["mock_upsert_policy"].return_value = policy

    response = setup["client"].put(
        policy_url(setup["organization_id"]),
        json=valid_payload(policy.dataset_document_id),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["last_evaluated_at"] is not None
    assert data["last_triggered_at"] is not None
    assert data["last_trigger_reason"] == "model_age"
    assert data["last_error"] is None
