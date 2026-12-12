
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import app.api.v1.usage as usage_module
from app.api.authorization import get_current_organization_member
from app.core.database import get_db


@pytest.fixture
def usage_api_setup():
    organization_id = uuid4()

    membership = SimpleNamespace(
        organization_id=organization_id,
        user_id=uuid4(),
        role="viewer",
    )

    role_holder = {
        "role": "viewer",
        "is_member": True,
    }

    db = MagicMock()

    app = FastAPI()
    app.include_router(
        usage_module.router,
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
        "app": app,
        "db": db,
        "organization_id": organization_id,
        "membership": membership,
        "role_holder": role_holder,
    }

    app.dependency_overrides.clear()


def usage_url(organization_id):
    return (
        f"/api/v1/organizations/{organization_id}/usage/summary"
    )


def daily_usage_url(organization_id):
    return (
        f"/api/v1/organizations/{organization_id}/usage/daily"
    )


def breakdown_usage_url(organization_id):
    return (
        f"/api/v1/organizations/{organization_id}/usage/breakdown"
    )


def make_summary(organization_id):
    return {
        "organization_id": str(organization_id),
        "start_date": None,
        "end_date": None,
        "total_requests": 120,
        "successful_requests": 115,
        "failed_requests": 5,
        "total_input_tokens": 150000,
        "total_output_tokens": 45000,
        "priced_requests": 110,
        "unpriced_requests": 5,
        "estimated_cost_usd": "2.4500000000",
        "currency": "USD",
    }


def test_viewer_can_read_usage_summary(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup

    mock_service = MagicMock(
        return_value=make_summary(setup["organization_id"])
    )

    monkeypatch.setattr(
        usage_module,
        "get_usage_summary",
        mock_service,
    )

    response = setup["client"].get(
        usage_url(setup["organization_id"])
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_requests"] == 120
    assert data["successful_requests"] == 115
    assert data["failed_requests"] == 5

    assert data["total_input_tokens"] == 150000
    assert data["total_output_tokens"] == 45000

    assert data["priced_requests"] == 110
    assert data["unpriced_requests"] == 5

    assert data["estimated_cost_usd"] == "2.4500000000"
    assert data["currency"] == "USD"

    mock_service.assert_called_once_with(
        db=setup["db"],
        organization_id=setup["membership"].organization_id,
        start_date=None,
        end_date=None,
    )


@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst", "viewer"],
)
def test_all_organization_roles_can_read_usage(
    usage_api_setup,
    monkeypatch,
    role,
):
    setup = usage_api_setup
    setup["role_holder"]["role"] = role

    monkeypatch.setattr(
        usage_module,
        "get_usage_summary",
        MagicMock(
            return_value=make_summary(
                setup["organization_id"]
            )
        ),
    )

    response = setup["client"].get(
        usage_url(setup["organization_id"])
    )

    assert response.status_code == 200


def test_non_member_cannot_read_usage(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup
    setup["role_holder"]["is_member"] = False

    mock_service = MagicMock()

    monkeypatch.setattr(
        usage_module,
        "get_usage_summary",
        mock_service,
    )

    response = setup["client"].get(
        usage_url(setup["organization_id"])
    )

    assert response.status_code == 404
    mock_service.assert_not_called()


def test_cross_organization_usage_access_is_denied(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup

    another_organization_id = uuid4()

    mock_service = MagicMock()

    monkeypatch.setattr(
        usage_module,
        "get_usage_summary",
        mock_service,
    )

    response = setup["client"].get(
        usage_url(another_organization_id)
    )

    assert response.status_code == 403
    mock_service.assert_not_called()


def test_date_range_is_passed_to_service(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup

    mock_service = MagicMock(
        return_value=make_summary(
            setup["organization_id"]
        )
    )

    monkeypatch.setattr(
        usage_module,
        "get_usage_summary",
        mock_service,
    )

    response = setup["client"].get(
        usage_url(setup["organization_id"]),
        params={
            "start_date": "2026-12-01",
            "end_date": "2026-12-10",
        },
    )

    assert response.status_code == 200

    mock_service.assert_called_once_with(
        db=setup["db"],
        organization_id=setup["membership"].organization_id,
        start_date=date(2026, 12, 1),
        end_date=date(2026, 12, 10),
    )


def test_invalid_date_range_is_rejected(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup

    mock_service = MagicMock()

    monkeypatch.setattr(
        usage_module,
        "get_usage_summary",
        mock_service,
    )

    response = setup["client"].get(
        usage_url(setup["organization_id"]),
        params={
            "start_date": "2026-12-10",
            "end_date": "2026-12-01",
        },
    )

    assert response.status_code == 422
    mock_service.assert_not_called()


def test_invalid_date_format_is_rejected(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup

    mock_service = MagicMock()

    monkeypatch.setattr(
        usage_module,
        "get_usage_summary",
        mock_service,
    )

    response = setup["client"].get(
        usage_url(setup["organization_id"]),
        params={
            "start_date": "not-a-date",
        },
    )

    assert response.status_code == 422
    mock_service.assert_not_called()


def test_unpriced_usage_is_not_reported_as_free(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup

    summary = make_summary(setup["organization_id"])
    summary["priced_requests"] = 0
    summary["unpriced_requests"] = 3
    summary["estimated_cost_usd"] = None

    monkeypatch.setattr(
        usage_module,
        "get_usage_summary",
        MagicMock(return_value=summary),
    )

    response = setup["client"].get(
        usage_url(setup["organization_id"])
    )

    assert response.status_code == 200

    data = response.json()

    assert data["priced_requests"] == 0
    assert data["unpriced_requests"] == 3
    assert data["estimated_cost_usd"] is None


def test_empty_usage_summary_returns_zero_counts(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup

    empty_summary = {
        "organization_id": str(setup["organization_id"]),
        "start_date": None,
        "end_date": None,
        "total_requests": 0,
        "successful_requests": 0,
        "failed_requests": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "priced_requests": 0,
        "unpriced_requests": 0,
        "estimated_cost_usd": None,
        "currency": "USD",
    }

    monkeypatch.setattr(
        usage_module,
        "get_usage_summary",
        MagicMock(return_value=empty_summary),
    )

    response = setup["client"].get(
        usage_url(setup["organization_id"])
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_requests"] == 0
    assert data["total_input_tokens"] == 0
    assert data["total_output_tokens"] == 0
    assert data["estimated_cost_usd"] is None





def make_daily_usage(organization_id):
    return {
        "organization_id": str(organization_id),
        "start_date": None,
        "end_date": None,
        "days": [
            {
                "usage_date": "2026-12-10",
                "total_requests": 10,
                "successful_requests": 9,
                "failed_requests": 1,
                "total_input_tokens": 10000,
                "total_output_tokens": 5000,
                "priced_requests": 8,
                "unpriced_requests": 1,
                "estimated_cost_usd": "0.0500000000",
                "currency": "USD",
            }
        ],
    }


def make_usage_breakdown(organization_id):
    return {
        "organization_id": str(organization_id),
        "start_date": None,
        "end_date": None,
        "groups": [
            {
                "provider": "openai",
                "model": "test-model",
                "total_requests": 10,
                "successful_requests": 9,
                "failed_requests": 1,
                "total_input_tokens": 10000,
                "total_output_tokens": 5000,
                "priced_requests": 8,
                "unpriced_requests": 1,
                "estimated_cost_usd": "0.0500000000",
                "currency": "USD",
            }
        ],
    }





@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst", "viewer"],
)
def test_all_roles_can_read_daily_usage(
    usage_api_setup,
    monkeypatch,
    role,
):
    setup = usage_api_setup
    setup["role_holder"]["role"] = role

    mock_service = MagicMock(
        return_value=make_daily_usage(
            setup["organization_id"]
        )
    )

    monkeypatch.setattr(
        usage_module,
        "get_daily_usage",
        mock_service,
    )

    response = setup["client"].get(
        daily_usage_url(setup["organization_id"])
    )

    assert response.status_code == 200
    assert len(response.json()["days"]) == 1
    assert response.json()["days"][0]["total_requests"] == 10

    mock_service.assert_called_once_with(
        db=setup["db"],
        organization_id=setup["membership"].organization_id,
        start_date=None,
        end_date=None,
    )


def test_non_member_cannot_read_daily_usage(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup
    setup["role_holder"]["is_member"] = False

    mock_service = MagicMock()

    monkeypatch.setattr(
        usage_module,
        "get_daily_usage",
        mock_service,
    )

    response = setup["client"].get(
        daily_usage_url(setup["organization_id"])
    )

    assert response.status_code == 404
    mock_service.assert_not_called()


def test_cross_organization_daily_usage_is_denied(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup
    mock_service = MagicMock()

    monkeypatch.setattr(
        usage_module,
        "get_daily_usage",
        mock_service,
    )

    response = setup["client"].get(
        daily_usage_url(uuid4())
    )

    assert response.status_code == 403
    mock_service.assert_not_called()


def test_daily_usage_rejects_invalid_date_range(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup
    mock_service = MagicMock()

    monkeypatch.setattr(
        usage_module,
        "get_daily_usage",
        mock_service,
    )

    response = setup["client"].get(
        daily_usage_url(setup["organization_id"]),
        params={
            "start_date": "2026-12-10",
            "end_date": "2026-12-01",
        },
    )

    assert response.status_code == 422
    mock_service.assert_not_called()




@pytest.mark.parametrize(
    "role",
    ["owner", "admin", "analyst", "viewer"],
)
def test_all_roles_can_read_usage_breakdown(
    usage_api_setup,
    monkeypatch,
    role,
):
    setup = usage_api_setup
    setup["role_holder"]["role"] = role

    mock_service = MagicMock(
        return_value=make_usage_breakdown(
            setup["organization_id"]
        )
    )

    monkeypatch.setattr(
        usage_module,
        "get_usage_breakdown",
        mock_service,
    )

    response = setup["client"].get(
        breakdown_usage_url(setup["organization_id"])
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["groups"]) == 1
    assert data["groups"][0]["provider"] == "openai"
    assert data["groups"][0]["model"] == "test-model"
    assert data["groups"][0]["total_requests"] == 10

    mock_service.assert_called_once_with(
        db=setup["db"],
        organization_id=setup["membership"].organization_id,
        start_date=None,
        end_date=None,
    )


def test_non_member_cannot_read_usage_breakdown(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup
    setup["role_holder"]["is_member"] = False

    mock_service = MagicMock()

    monkeypatch.setattr(
        usage_module,
        "get_usage_breakdown",
        mock_service,
    )

    response = setup["client"].get(
        breakdown_usage_url(setup["organization_id"])
    )

    assert response.status_code == 404
    mock_service.assert_not_called()


def test_cross_organization_breakdown_is_denied(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup
    mock_service = MagicMock()

    monkeypatch.setattr(
        usage_module,
        "get_usage_breakdown",
        mock_service,
    )

    response = setup["client"].get(
        breakdown_usage_url(uuid4())
    )

    assert response.status_code == 403
    mock_service.assert_not_called()


def test_breakdown_rejects_invalid_date_range(
    usage_api_setup,
    monkeypatch,
):
    setup = usage_api_setup
    mock_service = MagicMock()

    monkeypatch.setattr(
        usage_module,
        "get_usage_breakdown",
        mock_service,
    )

    response = setup["client"].get(
        breakdown_usage_url(setup["organization_id"]),
        params={
            "start_date": "2026-12-10",
            "end_date": "2026-12-01",
        },
    )

    assert response.status_code == 422
    mock_service.assert_not_called()


