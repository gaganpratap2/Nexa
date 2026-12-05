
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
def retrieval_setup():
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

    db = MagicMock()

    document = SimpleNamespace(
        id=document_id,
        organization_id=organization_id,
        filename="report.pdf",
        content_type="application/pdf",
        file_size=1024,
        status="completed",
        created_at=datetime.now(timezone.utc),
        storage_key="internal-secret-storage-key",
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
        "document": document,
        "document_id": document_id,
        "organization_id": organization_id,
        "role_holder": role_holder,
    }

    app.dependency_overrides.clear()


def retrieval_url(organization_id, document_id):
    return (
        f"/api/v1/organizations/{organization_id}"
        f"/documents/{document_id}"
    )


def test_member_can_retrieve_organization_document(retrieval_setup):
    setup = retrieval_setup

    setup["db"].query.return_value.filter.return_value.first.return_value = (
        setup["document"]
    )

    response = setup["client"].get(
        retrieval_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == str(setup["document_id"])
    assert data["organization_id"] == str(setup["organization_id"])
    assert data["filename"] == "report.pdf"
    assert data["status"] == "completed"

    # Internal storage details must not be exposed.
    assert "storage_key" not in data


@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst", "viewer"],
)
def test_all_roles_can_retrieve_document(retrieval_setup, role):
    setup = retrieval_setup
    setup["role_holder"]["role"] = role

    setup["db"].query.return_value.filter.return_value.first.return_value = (
        setup["document"]
    )

    response = setup["client"].get(
        retrieval_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 200


def test_non_member_cannot_retrieve_document(retrieval_setup):
    setup = retrieval_setup
    setup["role_holder"]["is_member"] = False

    response = setup["client"].get(
        retrieval_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 404
    setup["db"].query.assert_not_called()


def test_document_from_another_organization_is_not_found(
    retrieval_setup,
):
    setup = retrieval_setup

    # The document lookup returns nothing when the requested
    # document does not belong to the member's organization.
    setup["db"].query.return_value.filter.return_value.first.return_value = (
        None
    )

    response = setup["client"].get(
        retrieval_url(
            setup["organization_id"],
            setup["document_id"],
        )
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found"


def test_invalid_document_uuid_is_rejected(retrieval_setup):
    setup = retrieval_setup

    response = setup["client"].get(
        f"/api/v1/organizations/{setup['organization_id']}"
        "/documents/not-a-valid-uuid"
    )

    assert response.status_code == 422
    setup["db"].query.assert_not_called()
