
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import app.api.v1.ml_monitoring as monitoring_module

from app.api.authorization import get_current_organization_member
from app.core.database import get_db


@pytest.fixture
def monitoring_api_setup():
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
        monitoring_module.router,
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


def monitoring_url(organization_id):
    return (
        f"/api/v1/organizations/{organization_id}"
        "/ml/monitoring"
    )


def make_monitoring_summary(organization_id):
    return {
        "organization_id": organization_id,
        "start_date": None,
        "end_date": None,
        "total_predictions": 100,
        "successful_predictions": 95,
        "failed_predictions": 5,
        "success_rate": 95.0,
        "failure_rate": 5.0,
        "average_latency_ms": 42.5,
        "p95_latency_ms": 88.75,
    }


def test_viewer_can_read_ml_monitoring(
    monitoring_api_setup,
    monkeypatch,
):
    setup = monitoring_api_setup

    mock_service = MagicMock(
        return_value=make_monitoring_summary(
            setup["organization_id"]
        )
    )

    monkeypatch.setattr(
        monitoring_module,
        "get_prediction_monitoring_summary",
        mock_service,
    )

    response = setup["client"].get(
        monitoring_url(setup["organization_id"])
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_predictions"] == 100
    assert data["successful_predictions"] == 95
    assert data["failed_predictions"] == 5

    assert data["success_rate"] == 95.0
    assert data["failure_rate"] == 5.0

    assert data["average_latency_ms"] == 42.5
    assert data["p95_latency_ms"] == 88.75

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
def test_all_organization_roles_can_read_ml_monitoring(
    monitoring_api_setup,
    monkeypatch,
    role,
):
    setup = monitoring_api_setup
    setup["role_holder"]["role"] = role

    mock_service = MagicMock(
        return_value=make_monitoring_summary(
            setup["organization_id"]
        )
    )

    monkeypatch.setattr(
        monitoring_module,
        "get_prediction_monitoring_summary",
        mock_service,
    )

    response = setup["client"].get(
        monitoring_url(setup["organization_id"])
    )

    assert response.status_code == 200
    mock_service.assert_called_once()


def test_non_member_cannot_read_ml_monitoring(
    monitoring_api_setup,
    monkeypatch,
):
    setup = monitoring_api_setup
    setup["role_holder"]["is_member"] = False

    mock_service = MagicMock()

    monkeypatch.setattr(
        monitoring_module,
        "get_prediction_monitoring_summary",
        mock_service,
    )

    response = setup["client"].get(
        monitoring_url(setup["organization_id"])
    )

    assert response.status_code == 404
    mock_service.assert_not_called()


def test_cross_organization_monitoring_access_is_denied(
    monitoring_api_setup,
    monkeypatch,
):
    setup = monitoring_api_setup

    mock_service = MagicMock()

    monkeypatch.setattr(
        monitoring_module,
        "get_prediction_monitoring_summary",
        mock_service,
    )

    response = setup["client"].get(
        monitoring_url(uuid4())
    )

    assert response.status_code == 403
    mock_service.assert_not_called()


def test_date_range_is_passed_to_analytics_service(
    monitoring_api_setup,
    monkeypatch,
):
    setup = monitoring_api_setup

    mock_service = MagicMock(
        return_value=make_monitoring_summary(
            setup["organization_id"]
        )
    )

    monkeypatch.setattr(
        monitoring_module,
        "get_prediction_monitoring_summary",
        mock_service,
    )

    response = setup["client"].get(
        monitoring_url(setup["organization_id"]),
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


def test_start_date_after_end_date_is_rejected(
    monitoring_api_setup,
    monkeypatch,
):
    setup = monitoring_api_setup

    mock_service = MagicMock()

    monkeypatch.setattr(
        monitoring_module,
        "get_prediction_monitoring_summary",
        mock_service,
    )

    response = setup["client"].get(
        monitoring_url(setup["organization_id"]),
        params={
            "start_date": "2026-12-10",
            "end_date": "2026-12-01",
        },
    )

    assert response.status_code == 422
    mock_service.assert_not_called()


def test_date_range_exceeding_90_days_is_rejected(
    monitoring_api_setup,
    monkeypatch,
):
    setup = monitoring_api_setup

    mock_service = MagicMock()

    monkeypatch.setattr(
        monitoring_module,
        "get_prediction_monitoring_summary",
        mock_service,
    )

    response = setup["client"].get(
        monitoring_url(setup["organization_id"]),
        params={
            "start_date": "2026-01-01",
            "end_date": "2026-04-01",
        },
    )

    assert response.status_code == 422
    mock_service.assert_not_called()


def test_exactly_90_calendar_days_is_allowed(
    monitoring_api_setup,
    monkeypatch,
):
    setup = monitoring_api_setup

    mock_service = MagicMock(
        return_value=make_monitoring_summary(
            setup["organization_id"]
        )
    )

    monkeypatch.setattr(
        monitoring_module,
        "get_prediction_monitoring_summary",
        mock_service,
    )

    response = setup["client"].get(
        monitoring_url(setup["organization_id"]),
        params={
            "start_date": "2026-01-01",
            "end_date": "2026-03-31",
        },
    )

    assert response.status_code == 200
    mock_service.assert_called_once()


def test_invalid_date_format_is_rejected(
    monitoring_api_setup,
    monkeypatch,
):
    setup = monitoring_api_setup

    mock_service = MagicMock()

    monkeypatch.setattr(
        monitoring_module,
        "get_prediction_monitoring_summary",
        mock_service,
    )

    response = setup["client"].get(
        monitoring_url(setup["organization_id"]),
        params={
            "start_date": "not-a-date",
        },
    )

    assert response.status_code == 422
    mock_service.assert_not_called()


def test_empty_monitoring_summary_returns_zero_counts(
    monitoring_api_setup,
    monkeypatch,
):
    setup = monitoring_api_setup

    empty_summary = {
        "organization_id": setup["organization_id"],
        "start_date": None,
        "end_date": None,
        "total_predictions": 0,
        "successful_predictions": 0,
        "failed_predictions": 0,
        "success_rate": 0.0,
        "failure_rate": 0.0,
        "average_latency_ms": None,
        "p95_latency_ms": None,
    }

    monkeypatch.setattr(
        monitoring_module,
        "get_prediction_monitoring_summary",
        MagicMock(return_value=empty_summary),
    )

    response = setup["client"].get(
        monitoring_url(setup["organization_id"])
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_predictions"] == 0
    assert data["successful_predictions"] == 0
    assert data["failed_predictions"] == 0

    assert data["success_rate"] == 0.0
    assert data["failure_rate"] == 0.0

    assert data["average_latency_ms"] is None
    assert data["p95_latency_ms"] is None
