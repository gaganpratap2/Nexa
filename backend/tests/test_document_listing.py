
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
def listing_setup():
    organization_id = uuid4()
    other_organization_id = uuid4()
    user_id = uuid4()

    role_holder = {
        "role": "viewer",
        "is_member": True,
    }

    membership = SimpleNamespace(
        organization_id=organization_id,
        user_id=user_id,
        role="viewer",
    )

    db = MagicMock()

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
        "other_organization_id": other_organization_id,
        "role_holder": role_holder,
    }

    app.dependency_overrides.clear()


def listing_url(organization_id):
    return f"/api/v1/organizations/{organization_id}/documents"


@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst", "viewer"],
)
def test_all_organization_roles_can_list_documents(
    listing_setup,
    role,
):
    setup = listing_setup
    setup["role_holder"]["role"] = role

    setup["db"].query.return_value.filter.return_value.order_by.return_value.offset.return_value.limit.return_value.all.return_value = []

    response = setup["client"].get(
        listing_url(setup["organization_id"])
    )

    assert response.status_code == 200
    assert response.json() == []


def test_non_member_cannot_list_documents(listing_setup):
    setup = listing_setup
    setup["role_holder"]["is_member"] = False

    response = setup["client"].get(
        listing_url(setup["organization_id"])
    )

    assert response.status_code == 404
    setup["db"].query.assert_not_called()


def test_listing_uses_organization_scope(listing_setup):
    setup = listing_setup

    setup["db"].query.return_value.filter.return_value.order_by.return_value.offset.return_value.limit.return_value.all.return_value = []

    response = setup["client"].get(
        listing_url(setup["organization_id"])
    )

    assert response.status_code == 200

    # The query must include an organization filter.
    query = setup["db"].query.return_value
    query.filter.assert_called_once()


def test_listing_supports_pagination(listing_setup):
    setup = listing_setup

    setup["db"].query.return_value.filter.return_value.order_by.return_value.offset.return_value.limit.return_value.all.return_value = []

    response = setup["client"].get(
        listing_url(setup["organization_id"]),
        params={"skip": 10, "limit": 20},
    )

    assert response.status_code == 200

    query = setup["db"].query.return_value.filter.return_value.order_by.return_value
    query.offset.assert_called_once_with(10)
    query.offset.return_value.limit.assert_called_once_with(20)


@pytest.mark.parametrize(
    "params",
    [
        {"skip": -1},
        {"limit": 0},
        {"limit": 101},
    ],
)
def test_invalid_pagination_is_rejected(listing_setup, params):
    setup = listing_setup

    response = setup["client"].get(
        listing_url(setup["organization_id"]),
        params=params,
    )

    assert response.status_code == 422
