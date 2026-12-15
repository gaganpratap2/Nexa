
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from app.services import ml_training_service as service


class FakeScalarResult:
    def __init__(self, items):
        self.items = items

    def all(self):
        return self.items


class FakeSession:
    def __init__(self, job=None, jobs=None):
        self.job = job
        self.jobs = jobs or []
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def scalar(self, statement):
        return self.job

    def scalars(self, statement):
        return FakeScalarResult(self.jobs)

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


def make_job(
    *,
    status="running",
    attempts=1,
    lease_expires_at=None,
):
    now = datetime.now(timezone.utc)

    return SimpleNamespace(
        id=uuid4(),
        organization_id=uuid4(),
        status=status,
        attempts=attempts,
        lease_expires_at=(
            lease_expires_at
            if lease_expires_at is not None
            else now + timedelta(minutes=10)
        ),
        completed_at=None,
        error_code=None,
        error_message=None,
        dataset_version=None,
        mlflow_run_id=None,
        metrics_json=None,
        quality_gate_json=None,
        promoted=False,
        registered_model_name=None,
        registered_model_version=None,
    )


def install_session(monkeypatch, session):
    monkeypatch.setattr(
        service,
        "SessionLocal",
        lambda: session,
    )


def test_mark_job_failed_with_valid_lease(monkeypatch):
    now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
    lease = now + timedelta(minutes=10)

    job = make_job(lease_expires_at=lease)
    session = FakeSession(job=job)

    monkeypatch.setattr(service, "_utc_now", lambda: now)
    install_session(monkeypatch, session)

    service._mark_job_failed(
        job.id,
        ValueError("internal failure"),
        lease,
    )

    assert job.status == "failed"
    assert job.completed_at == now
    assert job.lease_expires_at is None
    assert job.error_code == "ValueError"
    assert job.error_message is not None
    assert session.committed is True
    assert session.closed is True


@pytest.mark.parametrize(
    "job_lease, expected_lease",
    [
        (
            datetime(2026, 12, 15, 9, 59, tzinfo=timezone.utc),
            datetime(2026, 12, 15, 9, 59, tzinfo=timezone.utc),
        ),
        (
            datetime(2026, 12, 15, 10, 20, tzinfo=timezone.utc),
            datetime(2026, 12, 15, 10, 10, tzinfo=timezone.utc),
        ),
    ],
    ids=["expired-lease", "replaced-lease"],
)
def test_mark_job_failed_rejects_stale_worker(
    monkeypatch,
    job_lease,
    expected_lease,
):
    now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)

    job = make_job(lease_expires_at=job_lease)
    session = FakeSession(job=job)

    original_status = job.status
    monkeypatch.setattr(service, "_utc_now", lambda: now)
    install_session(monkeypatch, session)

    service._mark_job_failed(
        job.id,
        RuntimeError("old worker failed"),
        expected_lease,
    )

    assert job.status == original_status
    assert job.completed_at is None
    assert session.committed is False
    assert session.closed is True


def make_success_result():
    return SimpleNamespace(
        registered_model=None,
        dataset_version=SimpleNamespace(
            version_id="dataset-version-123",
        ),
        experiment_run=SimpleNamespace(
            run_id="mlflow-run-123",
        ),
        evaluation_report=SimpleNamespace(
            metrics={
                "accuracy": 0.91,
                "f1": 0.89,
            },
        ),
        quality_gate=SimpleNamespace(
            passed=True,
            checks={"accuracy": True},
            failures=[],
        ),
        promoted=True,
    )


def test_persist_success_with_valid_lease(monkeypatch):
    now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
    lease = now + timedelta(minutes=10)

    job = make_job(lease_expires_at=lease)
    session = FakeSession(job=job)

    monkeypatch.setattr(service, "_utc_now", lambda: now)
    install_session(monkeypatch, session)

    service._persist_success(
        job.id,
        make_success_result(),
        lease,
    )

    assert job.status == "completed"
    assert job.completed_at == now
    assert job.lease_expires_at is None
    assert job.dataset_version == "dataset-version-123"
    assert job.mlflow_run_id == "mlflow-run-123"
    assert job.metrics_json["accuracy"] == 0.91
    assert job.quality_gate_json["passed"] is True
    assert job.promoted is True
    assert session.committed is True
    assert session.closed is True


@pytest.mark.parametrize(
    "job_lease, expected_lease",
    [
        (
            datetime(2026, 12, 15, 9, 59, tzinfo=timezone.utc),
            datetime(2026, 12, 15, 9, 59, tzinfo=timezone.utc),
        ),
        (
            datetime(2026, 12, 15, 10, 20, tzinfo=timezone.utc),
            datetime(2026, 12, 15, 10, 10, tzinfo=timezone.utc),
        ),
    ],
    ids=["expired-lease", "replaced-lease"],
)
def test_persist_success_rejects_stale_worker(
    monkeypatch,
    job_lease,
    expected_lease,
):
    now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)

    job = make_job(lease_expires_at=job_lease)
    session = FakeSession(job=job)

    monkeypatch.setattr(service, "_utc_now", lambda: now)
    install_session(monkeypatch, session)

    with pytest.raises(
        RuntimeError,
        match="lease is expired or no longer owned",
    ):
        service._persist_success(
            job.id,
            make_success_result(),
            expected_lease,
        )

    assert job.status == "running"
    assert session.committed is False
    assert session.rolled_back is True
    assert session.closed is True


def test_recover_stale_job_requeues_and_creates_outbox_event(
    monkeypatch,
):
    now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)

    job = make_job(
        attempts=1,
        lease_expires_at=now - timedelta(minutes=1),
    )
    session = FakeSession(jobs=[job])

    event_calls = []

    def fake_create_event(db, job_id, organization_id):
        event_calls.append(
            (db, job_id, organization_id)
        )

    monkeypatch.setattr(service, "_utc_now", lambda: now)
    monkeypatch.setattr(
        service,
        "create_ml_training_event",
        fake_create_event,
    )
    install_session(monkeypatch, session)

    result = service.recover_stale_ml_training_jobs()

    assert result == {
        "recovered": 1,
        "permanently_failed": 0,
        "processed": 1,
    }
    assert job.status == "queued"
    assert job.lease_expires_at is None
    assert job.error_code is None
    assert job.error_message is None
    assert event_calls == [
        (session, job.id, job.organization_id)
    ]
    assert session.committed is True
    assert session.closed is True


def test_recover_stale_job_at_attempt_limit_marks_failed(
    monkeypatch,
):
    now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)

    job = make_job(
        attempts=service.MAX_ML_TRAINING_ATTEMPTS,
        lease_expires_at=now - timedelta(minutes=1),
    )
    session = FakeSession(jobs=[job])

    event_creator = MagicMock()

    monkeypatch.setattr(service, "_utc_now", lambda: now)
    monkeypatch.setattr(
        service,
        "create_ml_training_event",
        event_creator,
    )
    install_session(monkeypatch, session)

    result = service.recover_stale_ml_training_jobs()

    assert result == {
        "recovered": 0,
        "permanently_failed": 1,
        "processed": 1,
    }
    assert job.status == "failed"
    assert job.completed_at == now
    assert job.lease_expires_at is None
    assert job.error_code == "MaxAttemptsExceeded"
    event_creator.assert_not_called()
    assert session.committed is True


def test_recovery_rolls_back_when_outbox_creation_fails(
    monkeypatch,
):
    now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)

    job = make_job(
        attempts=1,
        lease_expires_at=now - timedelta(minutes=1),
    )
    session = FakeSession(jobs=[job])

    def fail_event_creation(**kwargs):
        raise RuntimeError("outbox insert failed")

    monkeypatch.setattr(service, "_utc_now", lambda: now)
    monkeypatch.setattr(
        service,
        "create_ml_training_event",
        fail_event_creation,
    )
    install_session(monkeypatch, session)

    with pytest.raises(
        RuntimeError,
        match="outbox insert failed",
    ):
        service.recover_stale_ml_training_jobs()

    assert job.status == "queued"
    assert session.committed is False
    assert session.rolled_back is True
    assert session.closed is True


@pytest.mark.parametrize("batch_size", [0, -1, 1001])
def test_recovery_rejects_invalid_batch_size(
    monkeypatch,
    batch_size,
):
    session_factory = MagicMock()

    monkeypatch.setattr(
        service,
        "SessionLocal",
        session_factory,
    )

    with pytest.raises(
        ValueError,
        match="batch_size must be between 1 and 1000",
    ):
        service.recover_stale_ml_training_jobs(
            batch_size=batch_size,
        )

    session_factory.assert_not_called()
