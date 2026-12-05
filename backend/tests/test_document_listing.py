
from types import SimpleNamespace
from uuid import uuid4
from datetime import datetime, timezone

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from unittest.mock import MagicMock

import app.api.v1.documents as documents_module
from app.api.authorization import get_current_organization_member
from app.core.database import get_db
from app.models.document import Document


@pytest.fixture
def listing_test_setup():
    organization_id = uuid4()

    role_holder = {
        "role": "viewer",
        "is_member": True,
    }

    membership = SimpleNamespace(
        organization_id=organization_id,
        user_id=uuid4(),
        role="viewer",
    )

    documents = [
        SimpleNamespace(
            id=uuid4(),
            organization_id=organization_id,
            filename="report.pdf",
            content_type="application/pdf",
            file_size=1024,
            status="completed",
            created_at=datetime.now(timezone.utc),
        ),
        SimpleNamespace(
            id=uuid4(),
            organization_id=organization_id,
            filename="data.csv",
            content_type="text/csv",
            file_size=2048,
            status="pending",
            created_at=datetime.now(timezone.utc),
        ),
    ]

    db = MagicMock()

    
    query = db.query.return_value
    filtered = query.filter.return_value

    # Every chained filter returns the same query object.
    filtered.filter.side_effect = lambda *args, **kwargs: filtered

    ordered = filtered.order_by.return_value
    offset_query = ordered.offset.return_value
    limit_query = offset_query.limit.return_value

    limit_query.all.return_value = documents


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
        "documents": documents,
        "role_holder": role_holder,
        "membership": membership,
        "query": query,
        "filtered": filtered,
        "ordered": ordered,
        "offset_query": offset_query,
        "limit_query": limit_query,
    }

    app.dependency_overrides.clear()


def listing_url(organization_id):
    return (
        f"/api/v1/organizations/{organization_id}/documents"
    )


def test_viewer_can_list_documents(listing_test_setup):
    setup = listing_test_setup

    response = setup["client"].get(
        listing_url(setup["organization_id"])
    )

    assert response.status_code == 200
    assert len(response.json()) == 2

    assert response.json()[0]["filename"] == "report.pdf"
    assert response.json()[1]["filename"] == "data.csv"

    setup["db"].query.assert_called_once_with(Document)


@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst", "viewer"],
)
def test_all_organization_roles_can_list_documents(
    listing_test_setup,
    role,
):
    setup = listing_test_setup
    setup["role_holder"]["role"] = role

    response = setup["client"].get(
        listing_url(setup["organization_id"])
    )

    assert response.status_code == 200


def test_non_member_cannot_list_documents(listing_test_setup):
    setup = listing_test_setup
    setup["role_holder"]["is_member"] = False

    response = setup["client"].get(
        listing_url(setup["organization_id"])
    )

    assert response.status_code == 404
    setup["db"].query.assert_not_called()


def test_pagination_parameters_are_applied(listing_test_setup):
    setup = listing_test_setup

    response = setup["client"].get(
        listing_url(setup["organization_id"])
        + "?skip=10&limit=5"
    )

    assert response.status_code == 200
    setup["ordered"].offset.assert_called_once_with(10)
    setup["offset_query"].limit.assert_called_once_with(5)


def test_invalid_limit_is_rejected(listing_test_setup):
    setup = listing_test_setup

    response = setup["client"].get(
        listing_url(setup["organization_id"])
        + "?limit=101"
    )

    assert response.status_code == 422


def test_invalid_status_is_rejected(listing_test_setup):
    setup = listing_test_setup

    response = setup["client"].get(
        listing_url(setup["organization_id"])
        + "?status=unknown"
    )

    assert response.status_code == 422



def test_status_filter_is_applied_to_database_query(
    listing_test_setup,
):
    setup = listing_test_setup

    response = setup["client"].get(
        listing_url(setup["organization_id"])
        + "?status=completed"
    )

    assert response.status_code == 200

    filters = setup["filtered"].filter.call_args_list

    # First filter is organization isolation.
    # Second filter must be document status.
    assert len(filters) == 1

    status_filter = filters[0].args[0]

    assert status_filter.left.name == "status"
    assert status_filter.right.value == "completed"


def test_filename_search_is_applied_to_database_query(
    listing_test_setup,
):
    setup = listing_test_setup

    response = setup["client"].get(
        listing_url(setup["organization_id"])
        + "?search=report"
    )

    assert response.status_code == 200

    filters = setup["filtered"].filter.call_args_list

    assert len(filters) == 1

    filename_filter = filters[0].args[0]

    assert filename_filter.left.name == "filename"
    assert filename_filter.right.value == "%report%"


def test_status_and_filename_filters_can_be_combined(
    listing_test_setup,
):
    setup = listing_test_setup

    response = setup["client"].get(
        listing_url(setup["organization_id"])
        + "?status=completed&search=report"
    )

    assert response.status_code == 200

    filters = setup["filtered"].filter.call_args_list

    assert len(filters) == 2

    assert filters[0].args[0].left.name == "status"
    assert filters[0].args[0].right.value == "completed"

    assert filters[1].args[0].left.name == "filename"
    assert filters[1].args[0].right.value == "%report%"


def test_whitespace_only_search_is_rejected(
    listing_test_setup,
):
    setup = listing_test_setup

    response = setup["client"].get(
        listing_url(setup["organization_id"])
        + "?search=%20%20%20"
    )

    assert response.status_code == 422
