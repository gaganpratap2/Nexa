
import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.models.organization import Organization
from app.models.user import User
from app.models.document import Document
from app.models.ml_training_job import MLTrainingJob
from app.models.outbox_event import OutboxEvent
from dotenv import load_dotenv
from app.services import ml_training_service as service


@pytest.fixture
def ml_recovery_db(monkeypatch):
    """
    Use only the dedicated PostgreSQL integration-test database.
    """
    
    load_dotenv() 


    database_url = os.getenv("NEXA_TEST_DATABASE_URL")

    if not database_url:
        pytest.fail(
            "NEXA_TEST_DATABASE_URL is not configured. "
            "Set it to the dedicated nexa_test_db connection."
        )

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
    )

    try:
        with engine.connect() as connection:
            database_name = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

        if database_name != "nexa_test_db":
            pytest.fail(
                "Safety check failed: ML recovery integration "
                "tests must run only against nexa_test_db. "
                f"Connected database: {database_name}"
            )

        TestSession = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )

        # Production service opens its own database sessions.
        monkeypatch.setattr(
            service,
            "SessionLocal",
            TestSession,
        )

        db = TestSession()

        try:
            yield db
        finally:
            db.close()

    finally:
        engine.dispose()


@pytest.fixture
def ml_recovery_identity(ml_recovery_db):
    """
    Create an isolated organization, user, document and training job.
    """

    db = ml_recovery_db

    organization = Organization(
        name="ML Recovery Integration Organization",
        slug=f"ml-recovery-{uuid4().hex}",
    )

    user = User(
        email=f"ml-recovery-{uuid4().hex}@example.com",
        password_hash="integration-test-hash",
        full_name="ML Recovery Integration User",
    )

    db.add_all([organization, user])
    db.flush()

    document = Document(
        organization_id=organization.id,
        uploaded_by=user.id,
        filename="training-dataset.csv",
        storage_key=f"test/{uuid4().hex}.csv",
        content_type="text/csv",
        file_size=100,
        status="completed",
        metadata_json={},
    )

    db.add(document)
    db.flush()

    now = datetime.now(timezone.utc)

    job = MLTrainingJob(
        organization_id=organization.id,
        created_by=user.id,
        dataset_document_id=document.id,
        status="running",
        config_json={
            "target_column": "target",
        },
        attempts=1,
        lease_expires_at=now - timedelta(minutes=5),
        promoted=False,
    )

    db.add(job)
    db.commit()

    identity = {
        "organization_id": organization.id,
        "user_id": user.id,
        "document_id": document.id,
        "job_id": job.id,
    }

    try:
        yield identity

    finally:
        db.rollback()

        # Delete only outbox events belonging to this test job.
        events = db.query(OutboxEvent).filter(
            OutboxEvent.event_type == "ml.training.requested"
        ).all()

        for event in events:
            if event.payload.get("job_id") == str(identity["job_id"]):
                db.delete(event)

        db.query(MLTrainingJob).filter(
            MLTrainingJob.id == identity["job_id"]
        ).delete(synchronize_session=False)

        db.query(Document).filter(
            Document.id == identity["document_id"]
        ).delete(synchronize_session=False)

        db.query(Organization).filter(
            Organization.id == identity["organization_id"]
        ).delete(synchronize_session=False)

        db.query(User).filter(
            User.id == identity["user_id"]
        ).delete(synchronize_session=False)

        db.commit()


def test_expired_job_is_recovered_with_real_postgresql(
    ml_recovery_db,
    ml_recovery_identity,
):
    db = ml_recovery_db
    job_id = ml_recovery_identity["job_id"]

    result = service.recover_stale_ml_training_jobs()

    assert result["recovered"] == 1
    assert result["permanently_failed"] == 0
    assert result["processed"] == 1

    db.expire_all()

    job = db.get(MLTrainingJob, job_id)

    assert job.status == "queued"
    assert job.lease_expires_at is None
    assert job.error_code is None

    events = db.query(OutboxEvent).filter(
        OutboxEvent.event_type == "ml.training.requested"
    ).all()

    matching_events = [
        event
        for event in events
        if event.payload.get("job_id") == str(job_id)
    ]

    assert len(matching_events) == 1

    assert (
        matching_events[0].payload["organization_id"]
        == str(ml_recovery_identity["organization_id"])
    )


def test_exhausted_job_is_failed_in_postgresql(
    ml_recovery_db,
    ml_recovery_identity,
):
    db = ml_recovery_db
    job_id = ml_recovery_identity["job_id"]

    job = db.get(MLTrainingJob, job_id)

    job.attempts = service.MAX_ML_TRAINING_ATTEMPTS
    db.commit()

    result = service.recover_stale_ml_training_jobs()

    assert result["recovered"] == 0
    assert result["permanently_failed"] == 1
    assert result["processed"] == 1

    db.expire_all()

    job = db.get(MLTrainingJob, job_id)

    assert job.status == "failed"
    assert job.error_code == "MaxAttemptsExceeded"
    assert job.lease_expires_at is None
    assert job.completed_at is not None

    events = db.query(OutboxEvent).filter(
        OutboxEvent.event_type == "ml.training.requested"
    ).all()

    assert not any(
        event.payload.get("job_id") == str(job_id)
        for event in events
    )


def test_recovery_rolls_back_when_outbox_creation_fails(
    ml_recovery_db,
    ml_recovery_identity,
    monkeypatch,
):
    db = ml_recovery_db
    job_id = ml_recovery_identity["job_id"]

    def fail_event_creation(**kwargs):
        raise RuntimeError("Simulated outbox insertion failure")

    monkeypatch.setattr(
        service,
        "create_ml_training_event",
        fail_event_creation,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated outbox insertion failure",
    ):
        service.recover_stale_ml_training_jobs()

    db.expire_all()

    job = db.get(MLTrainingJob, job_id)

    # The recovery update must not persist without its outbox event.
    assert job.status == "running"
    assert job.lease_expires_at is not None
    assert job.lease_expires_at < datetime.now(timezone.utc)


def test_postgresql_skip_locked_prevents_duplicate_recovery(
    ml_recovery_db,
    ml_recovery_identity,
):
    """
    Hold the job lock in session A.

    Recovery in session B must skip the locked row.
    Once A releases the lock, recovery must process it.
    """

    db = ml_recovery_db
    job_id = ml_recovery_identity["job_id"]

    # Independent transaction/session A acquires the row lock.
    locking_session = service.SessionLocal()

    try:
        locked_job = locking_session.query(
            MLTrainingJob
        ).filter(
            MLTrainingJob.id == job_id
        ).with_for_update().one()

        assert locked_job.status == "running"

        # Recovery opens another independent session.
        # PostgreSQL SKIP LOCKED must skip the row held by A.
        first_result = service.recover_stale_ml_training_jobs()

        assert first_result["recovered"] == 0
        assert first_result["permanently_failed"] == 0
        assert first_result["processed"] == 0

        # Release session A's row lock.
        locking_session.rollback()

        # Recovery can now acquire and process the same job.
        second_result = service.recover_stale_ml_training_jobs()

        assert second_result["recovered"] == 1
        assert second_result["permanently_failed"] == 0
        assert second_result["processed"] == 1

        db.expire_all()

        job = db.get(MLTrainingJob, job_id)

        assert job.status == "queued"

        events = db.query(OutboxEvent).filter(
            OutboxEvent.event_type == "ml.training.requested"
        ).all()

        matching_events = [
            event
            for event in events
            if event.payload.get("job_id") == str(job_id)
        ]

        assert len(matching_events) == 1

    finally:
        locking_session.rollback()
        locking_session.close()



