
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
def deletion_test_setup(tmp_path, monkeypatch):
    organization_id = uuid4()
    document_id = uuid4()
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

    document = SimpleNamespace(
        id=document_id,
        organization_id=organization_id,
        storage_key="test-document.pdf",
    )

    document_holder = {
        "document": document,
    }

    # Simulate an existing stored document.
    stored_file = tmp_path / document.storage_key
    stored_file.write_bytes(b"%PDF-1.7 test document")

    db = MagicMock()

    settings = SimpleNamespace(
        DOCUMENT_STORAGE_DIR=tmp_path,
    )

    monkeypatch.setattr(
        documents_module,
        "get_settings",
        lambda: settings,
    )

    # Simulate organization-scoped document lookup.
    
    def fake_get_organization_document(
        db,
        document_id,
        organization_id,
    ):
        current_document = document_holder["document"]

        if (
            current_document is None
            or document_id != current_document.id
            or organization_id != current_document.organization_id
        ):
            raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

        return current_document


    monkeypatch.setattr(
        documents_module,
        "get_organization_document",
        fake_get_organization_document,
        raising=False,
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
        "document_id": document_id,
        "document": document,
        "document_holder": document_holder,
        "role_holder": role_holder,
        "storage_dir": tmp_path,
        "stored_file": stored_file,
    }

    app.dependency_overrides.clear()


def deletion_url(organization_id, document_id):
    return (
        f"/api/v1/organizations/{organization_id}"
        f"/documents/{document_id}"
    )


def test_owner_can_delete_document(deletion_test_setup):
    setup = deletion_test_setup

    response = setup["client"].delete(
        deletion_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 204
    setup["db"].delete.assert_called_once_with(
        setup["document"]
    )
    setup["db"].commit.assert_called_once()
    assert not setup["stored_file"].exists()


def test_admin_can_delete_document(deletion_test_setup):
    setup = deletion_test_setup
    setup["role_holder"]["role"] = "admin"

    response = setup["client"].delete(
        deletion_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 204
    setup["db"].delete.assert_called_once()


@pytest.mark.parametrize("role", ["analyst", "viewer"])
def test_analyst_and_viewer_cannot_delete_document(
    deletion_test_setup,
    role,
):
    setup = deletion_test_setup
    setup["role_holder"]["role"] = role

    response = setup["client"].delete(
        deletion_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 403
    setup["db"].delete.assert_not_called()
    assert setup["stored_file"].exists()


def test_non_member_cannot_delete_document(deletion_test_setup):
    setup = deletion_test_setup
    setup["role_holder"]["is_member"] = False

    response = setup["client"].delete(
        deletion_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 404
    setup["db"].delete.assert_not_called()
    assert setup["stored_file"].exists()


def test_nonexistent_document_returns_404(deletion_test_setup):
    setup = deletion_test_setup
    setup["document_holder"]["document"] = None

    response = setup["client"].delete(
        deletion_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 404
    setup["db"].delete.assert_not_called()


def test_database_failure_does_not_delete_physical_file(
    deletion_test_setup,
):
    setup = deletion_test_setup
    setup["db"].commit.side_effect = Exception(
        "Simulated database failure"
    )

    response = setup["client"].delete(
        deletion_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 500
    setup["db"].rollback.assert_called_once()

    # Never remove the physical file if DB deletion fails.
    assert setup["stored_file"].exists()
