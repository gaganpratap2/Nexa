
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

import app.api.v1.ml_training as ml_training_module

from app.api.authorization import get_current_organization_member
from app.api.deps import get_current_user
from app.core.database import get_db


# ---------------------------------------------------------
# Test setup
# ---------------------------------------------------------

@pytest.fixture
def ml_training_api_setup(monkeypatch):
    organization_id = uuid4()
    user_id = uuid4()

    role_holder = {
        "role": "analyst",
        "is_member": True,
    }

    membership = SimpleNamespace(
        organization_id=organization_id,
        user_id=user_id,
        role="analyst",
    )

    current_user = SimpleNamespace(
        id=user_id,
        is_active=True,
    )

    db = MagicMock()

    mock_create_event = MagicMock()

    monkeypatch.setattr(
        ml_training_module,
        "create_ml_training_event",
        mock_create_event,
    )

    # Simulate database-generated timestamps.
    def fake_flush():
        job = db.add.call_args.args[0]
        now = datetime.now(timezone.utc)

        job.created_at = now
        job.updated_at = now

    db.flush.side_effect = fake_flush
    db.refresh.side_effect = lambda obj: None

    app = FastAPI()

    app.include_router(
        ml_training_module.router,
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
        "mock_create_event": mock_create_event,
    }

    app.dependency_overrides.clear()


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def training_jobs_url(organization_id):
    return (
        f"/api/v1/organizations/{organization_id}"
        "/ml/training-jobs"
    )


def training_job_url(organization_id, job_id):
    return (
        f"{training_jobs_url(organization_id)}/{job_id}"
    )


def make_document(
    organization_id,
    status="completed",
    filename="dataset.csv",
    content_type="text/csv",
):
    return SimpleNamespace(
        id=uuid4(),
        organization_id=organization_id,
        status=status,
        filename=filename,
        content_type=content_type,
    )


def make_job(
    organization_id,
    created_by,
    dataset_document_id=None,
    job_id=None,
    status="queued",
):
    now = datetime.now(timezone.utc)

    return SimpleNamespace(
        id=job_id or uuid4(),
        organization_id=organization_id,
        created_by=created_by,
        dataset_document_id=dataset_document_id or uuid4(),
        status=status,
        attempts=0,
        dataset_version=None,
        mlflow_run_id=None,
        registered_model_name=None,
        registered_model_version=None,
        metrics_json=None,
        quality_gate_json=None,
        promoted=False,
        error_code=None,
        error_message=None,
        created_at=now,
        started_at=None,
        completed_at=None,
        updated_at=now,
    )


def valid_training_payload(document_id):
    return {
        "dataset_document_id": str(document_id),
        "target_column": "target",
        "test_size": 0.2,
        "random_state": 42,
        "max_iter": 1000,
        "required_columns": ["feature_a"],
        "max_missing_fraction": 0.5,
        "reject_duplicates": False,
    }


# ---------------------------------------------------------
# Successful job submission
# ---------------------------------------------------------

def test_analyst_can_submit_training_job(
    ml_training_api_setup,
):
    setup = ml_training_api_setup

    document = make_document(
        setup["organization_id"],
    )

    setup["db"].scalar.return_value = document

    response = setup["client"].post(
        training_jobs_url(setup["organization_id"]),
        json=valid_training_payload(document.id),
    )


    print("\nSTATUS:", response.status_code)
    print("RESPONSE:", response.json())


    assert response.status_code == 202

    data = response.json()

    assert data["organization_id"] == str(
        setup["organization_id"]
    )
    assert data["created_by"] == str(setup["user_id"])
    assert data["dataset_document_id"] == str(document.id)
    assert data["status"] == "queued"
    assert data["attempts"] == 0
    assert data["promoted"] is False

    setup["db"].add.assert_called_once()
    setup["db"].flush.assert_called_once()
    setup["db"].commit.assert_called_once()
    setup["db"].refresh.assert_called_once()

    setup["mock_create_event"].assert_called_once()

    job = setup["db"].add.call_args.args[0]

    assert job.organization_id == setup["organization_id"]
    assert job.created_by == setup["user_id"]
    assert job.dataset_document_id == document.id
    assert job.status == "queued"
    assert job.attempts == 0

    event_kwargs = setup[
        "mock_create_event"
    ].call_args.kwargs

    assert event_kwargs["db"] is setup["db"]
    assert event_kwargs["job_id"] == job.id
    assert (
        event_kwargs["organization_id"]
        == setup["organization_id"]
    )


# ---------------------------------------------------------
# Role authorization
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst"],
)
def test_authorized_roles_can_submit_training_jobs(
    ml_training_api_setup,
    role,
):
    setup = ml_training_api_setup
    setup["role_holder"]["role"] = role

    document = make_document(
        setup["organization_id"],
    )

    setup["db"].scalar.return_value = document

    response = setup["client"].post(
        training_jobs_url(setup["organization_id"]),
        json=valid_training_payload(document.id),
    )

    assert response.status_code == 202


def test_viewer_cannot_submit_training_job(
    ml_training_api_setup,
):
    setup = ml_training_api_setup
    setup["role_holder"]["role"] = "viewer"

    response = setup["client"].post(
        training_jobs_url(setup["organization_id"]),
        json=valid_training_payload(uuid4()),
    )

    assert response.status_code == 403

    setup["db"].add.assert_not_called()
    setup["mock_create_event"].assert_not_called()


def test_non_member_cannot_submit_training_job(
    ml_training_api_setup,
):
    setup = ml_training_api_setup
    setup["role_holder"]["is_member"] = False

    response = setup["client"].post(
        training_jobs_url(setup["organization_id"]),
        json=valid_training_payload(uuid4()),
    )

    assert response.status_code == 404

    setup["db"].add.assert_not_called()
    setup["mock_create_event"].assert_not_called()


def test_cross_organization_path_is_rejected(
    ml_training_api_setup,
):
    setup = ml_training_api_setup

    another_organization_id = uuid4()

    response = setup["client"].post(
        training_jobs_url(another_organization_id),
        json=valid_training_payload(uuid4()),
    )

    assert response.status_code == 403
    setup["db"].scalar.assert_not_called()
    setup["db"].add.assert_not_called()


# ---------------------------------------------------------
# Dataset authorization and validation
# ---------------------------------------------------------

def test_cross_organization_dataset_is_not_found(
    ml_training_api_setup,
):
    setup = ml_training_api_setup

    # Simulate a dataset that does not belong to this organization.
    setup["db"].scalar.return_value = None

    response = setup["client"].post(
        training_jobs_url(setup["organization_id"]),
        json=valid_training_payload(uuid4()),
    )

    assert response.status_code == 404

    setup["db"].add.assert_not_called()
    setup["mock_create_event"].assert_not_called()


@pytest.mark.parametrize(
    "document_status",
    ["pending", "processing", "failed"],
)
def test_unprocessed_dataset_is_rejected(
    ml_training_api_setup,
    document_status,
):
    setup = ml_training_api_setup

    document = make_document(
        setup["organization_id"],
        status=document_status,
    )

    setup["db"].scalar.return_value = document

    response = setup["client"].post(
        training_jobs_url(setup["organization_id"]),
        json=valid_training_payload(document.id),
    )

    assert response.status_code == 409

    setup["db"].add.assert_not_called()
    setup["mock_create_event"].assert_not_called()


def test_non_csv_dataset_is_rejected(
    ml_training_api_setup,
):
    setup = ml_training_api_setup

    document = make_document(
        setup["organization_id"],
        filename="report.pdf",
        content_type="application/pdf",
    )

    setup["db"].scalar.return_value = document

    response = setup["client"].post(
        training_jobs_url(setup["organization_id"]),
        json=valid_training_payload(document.id),
    )

    assert response.status_code == 422

    setup["db"].add.assert_not_called()
    setup["mock_create_event"].assert_not_called()


def test_invalid_csv_content_type_is_rejected(
    ml_training_api_setup,
):
    setup = ml_training_api_setup

    document = make_document(
        setup["organization_id"],
        filename="dataset.csv",
        content_type="application/octet-stream",
    )

    setup["db"].scalar.return_value = document

    response = setup["client"].post(
        training_jobs_url(setup["organization_id"]),
        json=valid_training_payload(document.id),
    )

    assert response.status_code == 422

    setup["db"].add.assert_not_called()
    setup["mock_create_event"].assert_not_called()


# ---------------------------------------------------------
# Transaction and outbox guarantees
# ---------------------------------------------------------

def test_outbox_event_is_created_before_commit(
    ml_training_api_setup,
):
    setup = ml_training_api_setup

    document = make_document(
        setup["organization_id"],
    )

    setup["db"].scalar.return_value = document

    def verify_before_commit(*args, **kwargs):
        assert setup["db"].commit.call_count == 0

    setup["mock_create_event"].side_effect = (
        verify_before_commit
    )

    response = setup["client"].post(
        training_jobs_url(setup["organization_id"]),
        json=valid_training_payload(document.id),
    )

    assert response.status_code == 202

    setup["mock_create_event"].assert_called_once()
    setup["db"].commit.assert_called_once()


def test_outbox_failure_rolls_back_training_job(
    ml_training_api_setup,
):
    setup = ml_training_api_setup

    document = make_document(
        setup["organization_id"],
    )

    setup["db"].scalar.return_value = document

    setup["mock_create_event"].side_effect = (
        SQLAlchemyError("Simulated outbox insertion failure")
    )

    response = setup["client"].post(
        training_jobs_url(setup["organization_id"]),
        json=valid_training_payload(document.id),
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Could not submit the ML training job."
    )

    setup["db"].add.assert_called_once()
    setup["db"].flush.assert_called_once()
    setup["mock_create_event"].assert_called_once()

    setup["db"].commit.assert_not_called()
    setup["db"].rollback.assert_called_once()


def test_database_commit_failure_rolls_back_training_job(
    ml_training_api_setup,
):
    setup = ml_training_api_setup

    document = make_document(
        setup["organization_id"],
    )

    setup["db"].scalar.return_value = document

    setup["db"].commit.side_effect = SQLAlchemyError(
        "Simulated commit failure"
    )

    response = setup["client"].post(
        training_jobs_url(setup["organization_id"]),
        json=valid_training_payload(document.id),
    )

    assert response.status_code == 500

    setup["mock_create_event"].assert_called_once()
    setup["db"].commit.assert_called_once()
    setup["db"].rollback.assert_called_once()


# ---------------------------------------------------------
# Training job listing
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst", "viewer"],
)
def test_all_organization_roles_can_list_training_jobs(
    ml_training_api_setup,
    role,
):
    setup = ml_training_api_setup
    setup["role_holder"]["role"] = role

    job = make_job(
        setup["organization_id"],
        setup["user_id"],
    )

    setup["db"].scalar.return_value = 1
    setup["db"].scalars.return_value.all.return_value = [job]

    response = setup["client"].get(
        training_jobs_url(setup["organization_id"]),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert data["limit"] == 20
    assert data["offset"] == 0
    assert len(data["items"]) == 1

    assert data["items"][0]["id"] == str(job.id)
    assert data["items"][0]["status"] == "queued"


def test_training_job_listing_supports_pagination(
    ml_training_api_setup,
):
    setup = ml_training_api_setup

    jobs = [
        make_job(
            setup["organization_id"],
            setup["user_id"],
        ),
        make_job(
            setup["organization_id"],
            setup["user_id"],
        ),
    ]

    setup["db"].scalar.return_value = 10
    setup["db"].scalars.return_value.all.return_value = jobs

    response = setup["client"].get(
        training_jobs_url(setup["organization_id"]),
        params={
            "limit": 2,
            "offset": 4,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 10
    assert data["limit"] == 2
    assert data["offset"] == 4
    assert len(data["items"]) == 2


def test_invalid_pagination_parameters_are_rejected(
    ml_training_api_setup,
):
    setup = ml_training_api_setup

    response = setup["client"].get(
        training_jobs_url(setup["organization_id"]),
        params={
            "limit": 0,
            "offset": -1,
        },
    )

    assert response.status_code == 422
    setup["db"].scalar.assert_not_called()


def test_non_member_cannot_list_training_jobs(
    ml_training_api_setup,
):
    setup = ml_training_api_setup
    setup["role_holder"]["is_member"] = False

    response = setup["client"].get(
        training_jobs_url(setup["organization_id"]),
    )

    assert response.status_code == 404
    setup["db"].scalar.assert_not_called()


# ---------------------------------------------------------
# Training job retrieval
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst", "viewer"],
)
def test_all_roles_can_retrieve_training_job(
    ml_training_api_setup,
    role,
):
    setup = ml_training_api_setup
    setup["role_holder"]["role"] = role

    job = make_job(
        setup["organization_id"],
        setup["user_id"],
    )

    setup["db"].scalar.return_value = job

    response = setup["client"].get(
        training_job_url(
            setup["organization_id"],
            job.id,
        ),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == str(job.id)
    assert data["organization_id"] == str(
        setup["organization_id"]
    )


def test_job_from_another_organization_is_not_found(
    ml_training_api_setup,
):
    setup = ml_training_api_setup

    # The scoped query must not return another organization's job.
    setup["db"].scalar.return_value = None

    response = setup["client"].get(
        training_job_url(
            setup["organization_id"],
            uuid4(),
        ),
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Training job not found."


def test_non_member_cannot_retrieve_training_job(
    ml_training_api_setup,
):
    setup = ml_training_api_setup
    setup["role_holder"]["is_member"] = False

    response = setup["client"].get(
        training_job_url(
            setup["organization_id"],
            uuid4(),
        ),
    )

    assert response.status_code == 404
    setup["db"].scalar.assert_not_called()
