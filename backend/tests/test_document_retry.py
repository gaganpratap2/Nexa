
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import MagicMock

import pytest

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import app.api.v1.documents as documents_module

from app.api.authorization import get_current_organization_member
from app.core.database import get_db


@pytest.fixture
def retry_test_setup(monkeypatch):
    organization_id = uuid4()
    user_id = uuid4()
    document_id = uuid4()

    role_holder = {
        "role": "analyst",
        "is_member": True,
    }

    membership = SimpleNamespace(
        organization_id=organization_id,
        user_id=user_id,
        role="analyst",
    )

    document = SimpleNamespace(
        id=document_id,
        organization_id=organization_id,
        filename="report.pdf",
        content_type="application/pdf",
        file_size=1024,
        status="failed",
        created_at=datetime.now(timezone.utc),
        processing_started_at=None,
        metadata_json={
            "source": "upload",
            "processing_error": "Previous processing failed.",
        },
    )

    db = MagicMock()

    query = db.query.return_value
    filtered_query = query.filter.return_value
    locked_query = filtered_query.with_for_update.return_value

    locked_query.first.return_value = document

    # Mock transactional outbox event creation.
    mock_create_event = MagicMock()

    monkeypatch.setattr(
        documents_module,
        "create_document_processing_event",
        mock_create_event,
    )

    # Mock refresh without changing the document.
    db.refresh.side_effect = lambda obj: None

    app = FastAPI()

    app.include_router(
        documents_module.router,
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
        "db": db,
        "document": document,
        "document_id": document_id,
        "organization_id": organization_id,
        "role_holder": role_holder,
        "mock_create_event": mock_create_event,
    }

    app.dependency_overrides.clear()


def retry_url(organization_id, document_id):
    return (
        f"/api/v1/organizations/{organization_id}"
        f"/documents/{document_id}/retry"
    )


# ---------------------------------------------------------
# Successful Retry
# ---------------------------------------------------------

def test_analyst_can_retry_failed_document(retry_test_setup):
    setup = retry_test_setup

    client = setup["client"]
    db = setup["db"]
    document = setup["document"]

    organization_id = setup["organization_id"]
    document_id = setup["document_id"]

    mock_create_event = setup["mock_create_event"]

    response = client.post(
        retry_url(organization_id, document_id)
    )

    assert response.status_code == 202

    data = response.json()

    assert data["id"] == str(document_id)
    assert data["status"] == "pending"

    # Document status must be reset.
    assert document.status == "pending"

    assert document.processing_started_at is None

    # Previous processing error must be removed.
    assert "processing_error" not in document.metadata_json

    # Other metadata must be preserved.
    assert document.metadata_json["source"] == "upload"

    # Outbox event must be created.
    mock_create_event.assert_called_once_with(
        db=db,
        document_id=document_id,
        organization_id=organization_id,
    )

    # Database transaction must be committed.
    db.commit.assert_called_once()

    # Updated document must be refreshed.
    db.refresh.assert_called_once_with(document)

    # No rollback on successful retry.
    db.rollback.assert_not_called()


# ---------------------------------------------------------
# Retry Only Failed Documents
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "document_status",
    [
        "pending",
        "processing",
        "completed",
    ],
)
def test_non_failed_document_cannot_be_retried(
    retry_test_setup,
    document_status,
):
    setup = retry_test_setup

    setup["document"].status = document_status

    response = setup["client"].post(
        retry_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 409

    assert response.json()["detail"] == (
        "Only failed documents can be retried."
    )

    setup["mock_create_event"].assert_not_called()

    setup["db"].commit.assert_not_called()


# ---------------------------------------------------------
# Authorization Tests
# ---------------------------------------------------------

def test_viewer_cannot_retry_document(retry_test_setup):
    setup = retry_test_setup

    setup["role_holder"]["role"] = "viewer"

    response = setup["client"].post(
        retry_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 403

    setup["mock_create_event"].assert_not_called()

    setup["db"].commit.assert_not_called()


def test_non_member_cannot_retry_document(retry_test_setup):
    setup = retry_test_setup

    setup["role_holder"]["is_member"] = False

    response = setup["client"].post(
        retry_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 404

    setup["mock_create_event"].assert_not_called()

    setup["db"].commit.assert_not_called()


# ---------------------------------------------------------
# Organization Isolation
# ---------------------------------------------------------

def test_document_from_another_organization_is_not_found(
    retry_test_setup,
):
    setup = retry_test_setup

    # Simulate document not found for this organization.
    setup["db"].query.return_value.filter.return_value \
        .with_for_update.return_value.first.return_value = None

    response = setup["client"].post(
        retry_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 404

    assert response.json()["detail"] == "Document not found."

    setup["mock_create_event"].assert_not_called()

    setup["db"].commit.assert_not_called()


# ---------------------------------------------------------
# Outbox Event Creation Failure
# ---------------------------------------------------------

def test_outbox_failure_rolls_back_retry(retry_test_setup):
    setup = retry_test_setup

    db = setup["db"]
    document = setup["document"]
    mock_create_event = setup["mock_create_event"]

    mock_create_event.side_effect = RuntimeError(
        "Outbox insertion failed"
    )

    response = setup["client"].post(
        retry_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    # Retry endpoint returns 503 when event creation fails.
    assert response.status_code == 503

    assert response.json()["detail"] == (
        "Could not schedule document retry. Please try again."
    )

    # Verify event creation was attempted.
    mock_create_event.assert_called_once_with(
        db=db,
        document_id=setup["document_id"],
        organization_id=setup["organization_id"],
    )

    # Transaction must be rolled back.
    db.rollback.assert_called_once()

    # Commit must never happen.
    db.commit.assert_not_called()

    # Refresh must not happen.
    db.refresh.assert_not_called()

    # No successful retry should remain in the in-memory fixture.
    # Note: rollback in a MagicMock does not restore object attributes.
    # SQLAlchemy handles this through its actual transaction rollback.
