
from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from app.core.request_context import correlation_id_var
from app.models.ml_prediction_record import MLPredictionRecord
from app.services import ml_prediction_audit_service as audit_service


class FakeSession:
    def __init__(self, commit_error=None):
        self.record = None
        self.commit_error = commit_error
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def add(self, record):
        self.record = record

    def commit(self):
        if self.commit_error:
            raise self.commit_error
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


@pytest.fixture
def audit_session(monkeypatch):
    session = FakeSession()
    monkeypatch.setattr(
        audit_service,
        "SessionLocal",
        lambda: session,
    )
    return session


def test_successful_prediction_audit_is_persisted(audit_session):
    organization_id = uuid4()
    job_id = uuid4()
    request_id = uuid4()

    result = audit_service.record_ml_prediction(
        organization_id=organization_id,
        training_job_id=job_id,
        model_name="nexa-classifier",
        model_version="1",
        prediction_count=10,
        latency_ms=125,
        status="succeeded",
        request_id=request_id,
    )

    assert result is True
    assert audit_session.committed is True
    assert audit_session.closed is True

    record = audit_session.record

    assert isinstance(record, MLPredictionRecord)
    assert record.request_id == request_id
    assert record.organization_id == organization_id
    assert record.training_job_id == job_id
    assert record.model_name == "nexa-classifier"
    assert record.model_version == "1"
    assert record.prediction_count == 10
    assert record.latency_ms == 125
    assert record.status == "succeeded"
    assert record.error_code is None


def test_failed_prediction_audit_is_persisted(audit_session):
    result = audit_service.record_ml_prediction(
        organization_id=uuid4(),
        training_job_id=uuid4(),
        model_name="nexa-classifier",
        model_version="1",
        prediction_count=10,
        latency_ms=80,
        status="failed",
        error_code="model_inference",
        request_id=uuid4(),
    )

    assert result is True

    record = audit_session.record

    assert record.status == "failed"
    assert record.prediction_count == 0
    assert record.error_code == "model_inference"


def test_unknown_failure_code_is_normalized(audit_session):
    result = audit_service.record_ml_prediction(
        organization_id=uuid4(),
        training_job_id=None,
        model_name="nexa-classifier",
        model_version="1",
        prediction_count=0,
        latency_ms=20,
        status="failed",
        error_code="unexpected-sensitive-error",
        request_id=uuid4(),
    )

    assert result is True
    assert audit_session.record.error_code == "internal"


def test_correlation_id_is_used_when_request_id_missing(
    audit_session,
):
    request_id = uuid4()
    token = correlation_id_var.set(str(request_id))

    try:
        result = audit_service.record_ml_prediction(
            organization_id=uuid4(),
            training_job_id=None,
            model_name="nexa-classifier",
            model_version="1",
            prediction_count=1,
            latency_ms=10,
            status="succeeded",
        )
    finally:
        correlation_id_var.reset(token)

    assert result is True
    assert audit_session.record.request_id == request_id


def test_duplicate_request_id_does_not_break_prediction(
    monkeypatch,
):
    duplicate_error = IntegrityError(
        "INSERT",
        {},
        Exception("duplicate request ID"),
    )
    session = FakeSession(commit_error=duplicate_error)

    monkeypatch.setattr(
        audit_service,
        "SessionLocal",
        lambda: session,
    )

    result = audit_service.record_ml_prediction(
        organization_id=uuid4(),
        training_job_id=None,
        model_name="nexa-classifier",
        model_version="1",
        prediction_count=1,
        latency_ms=10,
        status="succeeded",
        request_id=uuid4(),
    )

    assert result is False
    assert session.rolled_back is True
    assert session.closed is True


def test_database_failure_does_not_break_prediction(monkeypatch):
    session = FakeSession(
        commit_error=RuntimeError("database unavailable")
    )

    monkeypatch.setattr(
        audit_service,
        "SessionLocal",
        lambda: session,
    )

    result = audit_service.record_ml_prediction(
        organization_id=uuid4(),
        training_job_id=None,
        model_name="nexa-classifier",
        model_version="1",
        prediction_count=1,
        latency_ms=10,
        status="succeeded",
        request_id=uuid4(),
    )

    assert result is False
    assert session.rolled_back is True
    assert session.closed is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"prediction_count": -1},
        {"prediction_count": True},
        {"latency_ms": -1},
        {"latency_ms": float("nan")},
        {"status": "unknown"},
        {"model_name": ""},
        {"model_version": ""},
    ],
)
def test_invalid_audit_metadata_is_rejected(
    audit_session,
    overrides,
):
    arguments = {
        "organization_id": uuid4(),
        "training_job_id": None,
        "model_name": "nexa-classifier",
        "model_version": "1",
        "prediction_count": 1,
        "latency_ms": 10,
        "status": "succeeded",
        "request_id": uuid4(),
    }

    arguments.update(overrides)

    result = audit_service.record_ml_prediction(**arguments)

    assert result is False
    assert audit_session.committed is False
    assert audit_session.closed is False
