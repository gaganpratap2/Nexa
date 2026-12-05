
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
from app.core.database import get_db


@pytest.fixture
def download_setup(tmp_path, monkeypatch):
    organization_id = uuid4()
    document_id = uuid4()

    role_holder = {
        "role": "viewer",
        "is_member": True,
    }

    membership = SimpleNamespace(
        organization_id=organization_id,
        user_id=uuid4(),
        role="viewer",
    )

    storage_dir = tmp_path / "documents"
    storage_dir.mkdir()

    storage_key = "test-document.pdf"
    file_content = b"%PDF-1.7\nNEXA test document"

    (storage_dir / storage_key).write_bytes(file_content)

    document = SimpleNamespace(
        id=document_id,
        organization_id=organization_id,
        filename="report.pdf",
        content_type="application/pdf",
        file_size=len(file_content),
        status="completed",
        created_at=datetime.now(timezone.utc),
        storage_key=storage_key,
    )

    db = MagicMock()

    settings = SimpleNamespace(
        DOCUMENT_STORAGE_DIR=storage_dir,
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

    db.query.return_value.filter.return_value.first.return_value = document

    yield {
        "client": client,
        "db": db,
        "document": document,
        "document_id": document_id,
        "organization_id": organization_id,
        "storage_dir": storage_dir,
        "file_content": file_content,
        "role_holder": role_holder,
    }

    app.dependency_overrides.clear()


def download_url(organization_id, document_id):
    return (
        f"/api/v1/organizations/{organization_id}"
        f"/documents/{document_id}/download"
    )


def test_member_can_download_document(download_setup):
    setup = download_setup

    response = setup["client"].get(
        download_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 200
    assert response.content == setup["file_content"]
    assert response.headers["content-type"] == "application/pdf"
    assert "report.pdf" in response.headers["content-disposition"]


@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst", "viewer"],
)
def test_all_organization_roles_can_download(
    download_setup,
    role,
):
    setup = download_setup
    setup["role_holder"]["role"] = role

    response = setup["client"].get(
        download_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 200
    assert response.content == setup["file_content"]


def test_non_member_cannot_download_document(download_setup):
    setup = download_setup
    setup["role_holder"]["is_member"] = False

    response = setup["client"].get(
        download_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 404
    setup["db"].query.assert_not_called()


def test_document_from_another_organization_cannot_be_downloaded(
    download_setup,
):
    setup = download_setup

    setup["db"].query.return_value.filter.return_value.first.return_value = (
        None
    )

    response = setup["client"].get(
        download_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found"


def test_missing_physical_file_returns_404(download_setup):
    setup = download_setup

    (setup["storage_dir"] / setup["document"].storage_key).unlink()

    response = setup["client"].get(
        download_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document file not found"


def test_storage_path_traversal_is_blocked(download_setup):
    setup = download_setup

    outside_file = setup["storage_dir"].parent / "outside.pdf"
    outside_file.write_bytes(b"private data")

    setup["document"].storage_key = "../outside.pdf"

    response = setup["client"].get(
        download_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document file not found"
