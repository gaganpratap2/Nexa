
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.api.authorization import get_current_organization_member
from app.api.v1.organization_access import router

from unittest.mock import MagicMock

from app.models.document import Document
from app.services.document_access import get_organization_document


@pytest.fixture
def test_app():
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    return app


@pytest.fixture
def client(test_app):
    return TestClient(test_app)


def set_membership(test_app, role):
    organization_id = uuid4()
    user_id = uuid4()

    membership = SimpleNamespace(
        organization_id=organization_id,
        user_id=user_id,
        role=role,
    )

    def override_membership():
        return membership

    test_app.dependency_overrides[
        get_current_organization_member
    ] = override_membership

    return organization_id, membership


@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst", "viewer"],
)
def test_all_roles_can_view_own_access(
    test_app,
    client,
    role,
):
    organization_id, membership = set_membership(
        test_app,
        role,
    )

    response = client.get(
        f"/api/v1/organizations/{organization_id}/my-access"
    )

    assert response.status_code == 200
    assert response.json()["role"] == role
    assert response.json()["organization_id"] == str(
        membership.organization_id
    )


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_owner_and_admin_can_access_admin_endpoint(
    test_app,
    client,
    role,
):
    organization_id, _ = set_membership(test_app, role)

    response = client.get(
        f"/api/v1/organizations/{organization_id}/admin-check"
    )

    assert response.status_code == 200
    assert response.json()["role"] == role


@pytest.mark.parametrize("role", ["analyst", "viewer"])
def test_analyst_and_viewer_cannot_access_admin_endpoint(
    test_app,
    client,
    role,
):
    organization_id, _ = set_membership(test_app, role)

    response = client.get(
        f"/api/v1/organizations/{organization_id}/admin-check"
    )

    assert response.status_code == 403


def test_non_member_cannot_access_organization(
    test_app,
    client,
):
    def reject_membership():
        raise HTTPException(
            status_code=404,
            detail="Organization not found",
        )

    test_app.dependency_overrides[
        get_current_organization_member
    ] = reject_membership

    response = client.get(
        f"/api/v1/organizations/{uuid4()}/my-access"
    )

    assert response.status_code == 404



def test_document_lookup_is_scoped_to_organization():
    db = MagicMock()

    db.query.return_value.filter.return_value.first.return_value = None

    document_id = uuid4()
    organization_id = uuid4()

    with pytest.raises(HTTPException) as exc_info:
        get_organization_document(
            db=db,
            document_id=document_id,
            organization_id=organization_id,
        )

    assert exc_info.value.status_code == 404

    # Verify that the SQLAlchemy query contains both restrictions.
    filters = db.query.return_value.filter.call_args.args

    assert len(filters) == 2
    assert "documents.id" in str(filters[0])
    assert "documents.organization_id" in str(filters[1])


def test_document_lookup_returns_matching_document():
    db = MagicMock()
    expected_document = MagicMock(spec=Document)

    db.query.return_value.filter.return_value.first.return_value = (
        expected_document
    )

    result = get_organization_document(
        db=db,
        document_id=uuid4(),
        organization_id=uuid4(),
    )

    assert result is expected_document
