
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from unittest.mock import MagicMock

import app.api.v1.documents as documents_module
from app.api.authorization import get_current_organization_member
from app.core.database import get_db


@pytest.fixture
def upload_test_setup(tmp_path, monkeypatch):
    organization_id = uuid4()
    user_id = uuid4()

    role_holder = {"role": "analyst", "is_member": True}

    membership = SimpleNamespace(
        organization_id=organization_id,
        user_id=user_id,
        role="analyst",
    )

    db = MagicMock()

    enqueue_task = MagicMock()

    monkeypatch.setattr(
        documents_module,
        "process_document_task",
        SimpleNamespace(delay=enqueue_task),
    )

    # "enqueue_task": enqueue_task,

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
        "enqueue_task": enqueue_task,
    }

    app.dependency_overrides.clear()


def upload_url(organization_id):
    return f"/api/v1/organizations/{organization_id}/documents"


def test_analyst_can_upload_valid_pdf(upload_test_setup):
    setup = upload_test_setup
    client = setup["client"]
    organization_id = setup["organization_id"]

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

    assert setup["db"].add.call_count == 1
    assert setup["db"].commit.call_count == 1

    stored_files = list(setup["storage_dir"].iterdir())
    assert len(stored_files) == 1

    setup["enqueue_task"].assert_called_once_with(
        data["id"],
        str(organization_id),
    )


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
    assert setup["db"].add.call_count == 0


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
    assert setup["db"].add.call_count == 0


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
    assert setup["db"].add.call_count == 0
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
    assert setup["db"].add.call_count == 0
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
    assert setup["db"].add.call_count == 0
    assert list(setup["storage_dir"].iterdir()) == []


def test_database_failure_removes_uploaded_file(upload_test_setup):
    setup = upload_test_setup

    setup["db"].commit.side_effect = Exception(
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
    setup["db"].rollback.assert_called_once()

    # The file must be removed if database persistence fails.
    assert list(setup["storage_dir"].iterdir()) == []
    setup["enqueue_task"].assert_not_called()



def test_queue_failure_preserves_uploaded_document(upload_test_setup):
    setup = upload_test_setup

    setup["enqueue_task"].side_effect = Exception(
        "Redis is unavailable"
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

    assert response.status_code == 503
    assert "Document ID:" in response.json()["detail"]

    # Database persistence succeeded.
    setup["db"].add.assert_called_once()
    setup["db"].commit.assert_called_once()

    # The uploaded file must remain available for retry.
    stored_files = list(setup["storage_dir"].iterdir())
    assert len(stored_files) == 1

    # The document remains pending because processing wasn't scheduled.
    document = setup["db"].add.call_args.args[0]
    assert document.status == "pending"

    setup["enqueue_task"].assert_called_once()