
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import app.api.v1.documents as documents_module
from app.api.authorization import get_current_organization_member
from app.api.v1.documents import router
from app.core.database import get_db


@pytest.fixture
def upload_environment(tmp_path, monkeypatch):
    """
    Creates an isolated FastAPI application, mocked database,
    organization membership, and temporary document storage.
    """
    organization_id = uuid4()
    user_id = uuid4()

    membership = SimpleNamespace(
        organization_id=organization_id,
        user_id=user_id,
        role="owner",
    )

    db = MagicMock()

    def fake_flush():
        document = db.add.call_args.args[0]
        document.id = uuid4()
        document.created_at = datetime.now(timezone.utc)

    db.flush.side_effect = fake_flush
    db.refresh.side_effect = lambda document: None

    storage_dir = tmp_path / "documents"
    settings = SimpleNamespace(
        MAX_UPLOAD_SIZE_MB=20,
        DOCUMENT_STORAGE_DIR=storage_dir,
    )

    monkeypatch.setattr(
        documents_module,
        "get_settings",
        lambda: settings,
    )

    app = FastAPI()
    app.include_router(router, prefix="/api/v1")

    def override_membership():
        return membership

    def override_db():
        yield db

    app.dependency_overrides[get_current_organization_member] = (
        override_membership
    )
    app.dependency_overrides[get_db] = override_db

    client = TestClient(app)

    yield SimpleNamespace(
        client=client,
        db=db,
        membership=membership,
        organization_id=organization_id,
        storage_dir=storage_dir,
        settings=settings,
        app=app,
    )

    app.dependency_overrides.clear()


def upload_url(environment):
    return (
        f"/api/v1/organizations/"
        f"{environment.organization_id}/documents"
    )


def test_successful_document_upload(upload_environment):
    env = upload_environment

    response = env.client.post(
        upload_url(env),
        files={
            "file": (
                "report.pdf",
                b"%PDF-1.7\nNEXA test document",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["filename"] == "report.pdf"
    assert data["organization_id"] == str(env.organization_id)
    assert data["status"] == "pending"
    assert data["file_size"] > 0

    # Internal storage keys must never be exposed by the API.
    assert "storage_key" not in data

    # Database operations should have been performed.
    env.db.add.assert_called_once()
    env.db.commit.assert_called_once()

    # The physical file should exist in private storage.
    stored_files = list(env.storage_dir.iterdir())
    assert len(stored_files) == 1
    assert stored_files[0].read_bytes().startswith(b"%PDF-")


def test_viewer_cannot_upload_documents(upload_environment):
    env = upload_environment
    env.membership.role = "viewer"

    response = env.client.post(
        upload_url(env),
        files={
            "file": (
                "report.pdf",
                b"%PDF-1.7\nTest",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 403
    env.db.add.assert_not_called()


def test_non_member_cannot_upload_documents(upload_environment):
    env = upload_environment

    def reject_membership():
        raise HTTPException(
            status_code=404,
            detail="Organization not found",
        )

    env.app.dependency_overrides[
        get_current_organization_member
    ] = reject_membership

    response = env.client.post(
        upload_url(env),
        files={
            "file": (
                "report.pdf",
                b"%PDF-1.7\nTest",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 404
    env.db.add.assert_not_called()


def test_invalid_pdf_is_rejected(upload_environment):
    env = upload_environment

    response = env.client.post(
        upload_url(env),
        files={
            "file": (
                "report.pdf",
                b"This is not a PDF file",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    env.db.add.assert_not_called()

    if env.storage_dir.exists():
        assert list(env.storage_dir.iterdir()) == []


def test_unsupported_file_extension_is_rejected(upload_environment):
    env = upload_environment

    response = env.client.post(
        upload_url(env),
        files={
            "file": (
                "script.exe",
                b"some content",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400
    env.db.add.assert_not_called()


def test_oversized_upload_is_rejected(upload_environment):
    env = upload_environment

    # Use a 1 MB limit for this test to avoid allocating a large file.
    env.settings.MAX_UPLOAD_SIZE_MB = 1

    oversized_content = b"x" * (1024 * 1024 + 1)

    response = env.client.post(
        upload_url(env),
        files={
            "file": (
                "large.pdf",
                oversized_content,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 413
    env.db.add.assert_not_called()


def test_database_failure_removes_stored_file(upload_environment):
    env = upload_environment

    env.db.commit.side_effect = Exception("Simulated database failure")

    response = env.client.post(
        upload_url(env),
        files={
            "file": (
                "report.pdf",
                b"%PDF-1.7\nNEXA test document",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    env.db.rollback.assert_called_once()

    # The uploaded file must not remain if the DB transaction fails.
    if env.storage_dir.exists():
        assert list(env.storage_dir.iterdir()) == []
