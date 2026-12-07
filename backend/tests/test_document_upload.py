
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
def upload_test_setup(tmp_path, monkeypatch):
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

    db = MagicMock()

    # Mock the outbox event creation helper.
    mock_create_event = MagicMock()

    monkeypatch.setattr(
        documents_module,
        "create_document_processing_event",
        mock_create_event,
    )

    # Simulate SQLAlchemy assigning database-generated fields.
    def fake_flush():
        document = db.add.call_args.args[0]
        document.id = uuid4()
        document.created_at = datetime.now(timezone.utc)

    db.flush.side_effect = fake_flush

    db.refresh.side_effect = lambda document: None

    settings = SimpleNamespace(
        MAX_UPLOAD_SIZE_MB=1,
        DOCUMENT_STORAGE_DIR=tmp_path,
    )

    monkeypatch.setattr(
        documents_module,
        "get_settings",
        lambda: settings,
    )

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
        "organization_id": organization_id,
        "storage_dir": tmp_path,
        "role_holder": role_holder,
        "mock_create_event": mock_create_event,
    }

    app.dependency_overrides.clear()


def upload_url(organization_id):
    return f"/api/v1/organizations/{organization_id}/documents"


# ---------------------------------------------------------
# Successful Upload
# ---------------------------------------------------------

def test_analyst_can_upload_valid_pdf(upload_test_setup):
    setup = upload_test_setup

    client = setup["client"]
    organization_id = setup["organization_id"]
    db = setup["db"]
    mock_create_event = setup["mock_create_event"]

    # Verify that outbox event creation happens before commit.
    def verify_event_created_before_commit(*args, **kwargs):
        assert db.commit.call_count == 0

    mock_create_event.side_effect = verify_event_created_before_commit

    response = client.post(
        upload_url(organization_id),
        files={
            "file": (
                "report.pdf",
                b"%PDF-1.7\nSample PDF document",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["filename"] == "report.pdf"
    assert data["content_type"] == "application/pdf"
    assert data["status"] == "pending"
    assert data["organization_id"] == str(organization_id)

    # Internal storage keys must never be exposed.
    assert "storage_key" not in data

    # Verify database operations.
    db.add.assert_called_once()
    db.flush.assert_called_once()
    db.commit.assert_called_once()
    db.refresh.assert_called_once()

    # Verify outbox event creation.
    mock_create_event.assert_called_once()

    event_kwargs = mock_create_event.call_args.kwargs

    assert event_kwargs["db"] is db
    assert str(event_kwargs["document_id"]) == data["id"]
    assert event_kwargs["organization_id"] == organization_id

    # Verify uploaded file exists.
    stored_files = list(setup["storage_dir"].iterdir())

    assert len(stored_files) == 1


# ---------------------------------------------------------
# Authorization Tests
# ---------------------------------------------------------

def test_viewer_cannot_upload_document(upload_test_setup):
    setup = upload_test_setup

    setup["role_holder"]["role"] = "viewer"

    response = setup["client"].post(
        upload_url(setup["organization_id"]),
        files={
            "file": (
                "report.pdf",
                b"%PDF-1.7\nSample PDF",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 403

    setup["db"].add.assert_not_called()
    setup["mock_create_event"].assert_not_called()


def test_non_member_cannot_upload_document(upload_test_setup):
    setup = upload_test_setup

    setup["role_holder"]["is_member"] = False

    response = setup["client"].post(
        upload_url(setup["organization_id"]),
        files={
            "file": (
                "report.pdf",
                b"%PDF-1.7\nSample PDF",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 404

    setup["db"].add.assert_not_called()
    setup["mock_create_event"].assert_not_called()


# ---------------------------------------------------------
# Validation Tests
# ---------------------------------------------------------

def test_invalid_pdf_is_rejected(upload_test_setup):
    setup = upload_test_setup

    response = setup["client"].post(
        upload_url(setup["organization_id"]),
        files={
            "file": (
                "report.pdf",
                b"This is not a PDF file",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400

    setup["db"].add.assert_not_called()
    setup["mock_create_event"].assert_not_called()

    assert list(setup["storage_dir"].iterdir()) == []


def test_unsupported_extension_is_rejected(upload_test_setup):
    setup = upload_test_setup

    response = setup["client"].post(
        upload_url(setup["organization_id"]),
        files={
            "file": (
                "malware.exe",
                b"some content",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400

    setup["db"].add.assert_not_called()
    setup["mock_create_event"].assert_not_called()

    assert list(setup["storage_dir"].iterdir()) == []


def test_oversized_file_is_rejected(upload_test_setup):
    setup = upload_test_setup

    # Test configuration allows 1 MB.
    oversized_content = b"x" * (1024 * 1024 + 1)

    response = setup["client"].post(
        upload_url(setup["organization_id"]),
        files={
            "file": (
                "large.csv",
                oversized_content,
                "text/csv",
            )
        },
    )

    assert response.status_code == 413

    setup["db"].add.assert_not_called()
    setup["mock_create_event"].assert_not_called()

    assert list(setup["storage_dir"].iterdir()) == []


# ---------------------------------------------------------
# Database Failure Cleanup
# ---------------------------------------------------------

def test_database_failure_removes_uploaded_file(upload_test_setup):
    setup = upload_test_setup

    db = setup["db"]

    db.commit.side_effect = Exception(
        "Simulated database failure"
    )

    response = setup["client"].post(
        upload_url(setup["organization_id"]),
        files={
            "file": (
                "report.pdf",
                b"%PDF-1.7\nSample PDF document",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500

    db.rollback.assert_called_once()

    # Outbox creation happened before the commit attempt.
    setup["mock_create_event"].assert_called_once()

    # The uploaded file must be removed after database failure.
    assert list(setup["storage_dir"].iterdir()) == []


# ---------------------------------------------------------
# Outbox Event Creation Failure
# ---------------------------------------------------------

def test_upload_rolls_back_when_outbox_event_creation_fails(
    upload_test_setup,
):
    setup = upload_test_setup

    db = setup["db"]
    mock_create_event = setup["mock_create_event"]

    mock_create_event.side_effect = RuntimeError(
        "Outbox insertion failed"
    )

    response = setup["client"].post(
        upload_url(setup["organization_id"]),
        files={
            "file": (
                "report.pdf",
                b"%PDF-1.7\nSample PDF document",
                "application/pdf",
            )
        },
    )

    # The upload endpoint returns HTTP 500 for database/outbox failures.
    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Could not save the uploaded document."
    )

    # Verify document creation was attempted.
    db.add.assert_called_once()

    # The document ID was generated before outbox insertion.
    db.flush.assert_called_once()

    # Verify outbox creation was attempted.
    mock_create_event.assert_called_once()

    # Commit must not happen when outbox creation fails.
    db.commit.assert_not_called()

    # Verify transaction rollback.
    db.rollback.assert_called_once()

    # Verify the uploaded file was deleted.
    assert list(setup["storage_dir"].iterdir()) == []
