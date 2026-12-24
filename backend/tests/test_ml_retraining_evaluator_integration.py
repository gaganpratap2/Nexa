
import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.models.document import Document
from app.models.ml_prediction_record import MLPredictionRecord
from app.models.ml_retraining_policy import MLRetrainingPolicy
from app.models.ml_training_job import MLTrainingJob
from app.models.organization import Organization
from app.models.outbox_event import OutboxEvent
from app.models.user import User
from app.services import ml_retraining_evaluator as evaluator


@pytest.fixture
def retraining_db(monkeypatch):
    """Connect exclusively to the dedicated integration-test database."""

    load_dotenv()

    database_url = os.getenv("NEXA_TEST_DATABASE_URL")

    if not database_url:
        pytest.fail(
            "NEXA_TEST_DATABASE_URL is not configured."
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
                "Safety check failed. Retraining integration tests "
                "must only use nexa_test_db. "
                f"Connected database: {database_name}"
            )

        TestSession = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )

        monkeypatch.setattr(
            evaluator,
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
def retraining_identity(retraining_db):
    """Create isolated records for one retraining integration test."""

    db = retraining_db

    organization = Organization(
        name="Retraining Integration Organization",
        slug=f"retraining-{uuid4().hex}",
    )

    user = User(
        email=f"retraining-{uuid4().hex}@example.com",
        password_hash="integration-test-hash",
        full_name="Retraining Integration User",
    )

    db.add_all([organization, user])
    db.flush()

    document = Document(
        organization_id=organization.id,
        uploaded_by=user.id,
        filename="retraining-dataset.csv",
        storage_key=f"test/{uuid4().hex}.csv",
        content_type="text/csv",
        file_size=100,
        status="completed",
        metadata_json={},
    )

    db.add(document)
    db.flush()

    now = datetime.now(timezone.utc)

    policy = MLRetrainingPolicy(
        id=uuid4(),
        organization_id=organization.id,
        dataset_document_id=document.id,
        created_by=user.id,
        enabled=True,
        config_json={
            "target_column": "target",
            "test_size": 0.2,
            "random_state": 42,
            "max_iter": 1000,
            "max_missing_fraction": 0.5,
            "reject_duplicates": False,
        },
        max_model_age_days=30,
        min_prediction_count=None,
        max_failure_rate_percent=None,
        cooldown_hours=24,
    )

    # An old completed model makes the age trigger qualify.
    previous_job = MLTrainingJob(
        id=uuid4(),
        organization_id=organization.id,
        created_by=user.id,
        dataset_document_id=document.id,
        status="completed",
        config_json={"target_column": "target"},
        attempts=1,
        completed_at=now - timedelta(days=45),
        promoted=True,
    )

    db.add_all([policy, previous_job])
    db.commit()

    identity = {
        "organization_id": organization.id,
        "user_id": user.id,
        "document_id": document.id,
        "policy_id": policy.id,
        "previous_job_id": previous_job.id,
    }

    try:
        yield identity

    finally:
        db.rollback()

        # Delete only records created for this test.
        policy_ids = [identity["policy_id"]]
        job_ids = [identity["previous_job_id"]]

        events = db.query(OutboxEvent).filter(
            OutboxEvent.event_type == "ml.training.requested"
        ).all()

        for event in events:
            if event.payload.get("organization_id") == str(
                identity["organization_id"]
            ):
                db.delete(event)

        db.query(MLPredictionRecord).filter(
            MLPredictionRecord.organization_id
            == identity["organization_id"]
        ).delete(synchronize_session=False)

        db.query(MLTrainingJob).filter(
            MLTrainingJob.organization_id
            == identity["organization_id"]
        ).delete(synchronize_session=False)

        db.query(MLRetrainingPolicy).filter(
            MLRetrainingPolicy.id.in_(policy_ids)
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


def get_matching_events(db, job_id):
    events = db.query(OutboxEvent).filter(
        OutboxEvent.event_type == "ml.training.requested"
    ).all()

    return [
        event
        for event in events
        if event.payload.get("job_id") == str(job_id)
    ]


def get_new_training_jobs(db, organization_id, previous_job_id):
    return db.query(MLTrainingJob).filter(
        MLTrainingJob.organization_id == organization_id,
        MLTrainingJob.id != previous_job_id,
    ).all()


def test_qualifying_policy_creates_job_and_outbox_event(
    retraining_db,
    retraining_identity,
):
    db = retraining_db
    identity = retraining_identity

    result = evaluator.evaluate_ml_retraining_policies()

    assert result["evaluated"] == 1
    assert result["triggered"] == 1
    assert result["errors"] == 0

    db.expire_all()

    jobs = get_new_training_jobs(
        db,
        identity["organization_id"],
        identity["previous_job_id"],
    )

    assert len(jobs) == 1

    job = jobs[0]

    assert job.status == "queued"
    assert job.dataset_document_id == identity["document_id"]
    assert job.created_by == identity["user_id"]
    assert job.config_json["target_column"] == "target"

    events = get_matching_events(db, job.id)

    assert len(events) == 1

    assert events[0].payload == {
        "job_id": str(job.id),
        "organization_id": str(identity["organization_id"]),
    }

    policy = db.get(
        MLRetrainingPolicy,
        identity["policy_id"],
    )

    assert policy.last_triggered_at is not None
    assert policy.last_trigger_reason == "model_age"
    assert policy.last_evaluated_at is not None


def test_active_training_job_prevents_duplicate_retraining(
    retraining_db,
    retraining_identity,
):
    db = retraining_db
    identity = retraining_identity

    active_job = MLTrainingJob(
        organization_id=identity["organization_id"],
        created_by=identity["user_id"],
        dataset_document_id=identity["document_id"],
        status="queued",
        config_json={"target_column": "target"},
        attempts=0,
        promoted=False,
    )

    db.add(active_job)
    db.commit()

    result = evaluator.evaluate_ml_retraining_policies()

    assert result["active_job_exists"] == 1
    assert result["triggered"] == 0

    db.expire_all()

    jobs = get_new_training_jobs(
        db,
        identity["organization_id"],
        identity["previous_job_id"],
    )

    assert len(jobs) == 1
    assert jobs[0].id == active_job.id

    assert get_matching_events(db, active_job.id) == []


def test_cooldown_prevents_retraining(
    retraining_db,
    retraining_identity,
):
    db = retraining_db
    identity = retraining_identity

    policy = db.get(
        MLRetrainingPolicy,
        identity["policy_id"],
    )

    policy.last_triggered_at = (
        datetime.now(timezone.utc) - timedelta(hours=1)
    )

    policy.cooldown_hours = 24
    db.commit()

    result = evaluator.evaluate_ml_retraining_policies()

    assert result["cooldown"] == 1
    assert result["triggered"] == 0

    db.expire_all()

    jobs = get_new_training_jobs(
        db,
        identity["organization_id"],
        identity["previous_job_id"],
    )

    assert jobs == []


def test_disabled_policy_is_not_evaluated(
    retraining_db,
    retraining_identity,
):
    db = retraining_db
    identity = retraining_identity

    policy = db.get(
        MLRetrainingPolicy,
        identity["policy_id"],
    )

    policy.enabled = False
    db.commit()

    result = evaluator.evaluate_ml_retraining_policies()

    assert result["evaluated"] == 0
    assert result["triggered"] == 0

    assert get_new_training_jobs(
        db,
        identity["organization_id"],
        identity["previous_job_id"],
    ) == []


def test_outbox_failure_rolls_back_training_job_and_policy(
    retraining_db,
    retraining_identity,
    monkeypatch,
):
    db = retraining_db
    identity = retraining_identity

    def fail_event_creation(**kwargs):
        raise RuntimeError("Simulated outbox insertion failure")

    monkeypatch.setattr(
        evaluator,
        "create_ml_training_event",
        fail_event_creation,
    )

    result = evaluator.evaluate_ml_retraining_policies()

    assert result["errors"] == 1
    assert result["triggered"] == 0

    db.expire_all()

    jobs = get_new_training_jobs(
        db,
        identity["organization_id"],
        identity["previous_job_id"],
    )

    assert jobs == []

    policy = db.get(
        MLRetrainingPolicy,
        identity["policy_id"],
    )

    assert policy.last_triggered_at is None
    assert policy.last_trigger_reason is None

    assert get_matching_events(db, uuid4()) == []


def test_postgresql_skip_locked_prevents_duplicate_policy_evaluation(
    retraining_db,
    retraining_identity,
):
    """
    Hold the policy row lock in session A.

    Evaluator session B must skip that policy rather than block.
    After releasing A's lock, a later evaluation should trigger once.
    """

    db = retraining_db
    identity = retraining_identity

    locking_session = evaluator.SessionLocal()

    try:
        locked_policy = (
            locking_session.query(MLRetrainingPolicy)
            .filter(
                MLRetrainingPolicy.id == identity["policy_id"]
            )
            .with_for_update()
            .one()
        )

        assert locked_policy.enabled is True

        first_result = evaluator.evaluate_ml_retraining_policies()

        assert first_result["evaluated"] == 0
        assert first_result["triggered"] == 0

        locking_session.rollback()

        second_result = evaluator.evaluate_ml_retraining_policies()

        assert second_result["triggered"] == 1
        assert second_result["errors"] == 0

        db.expire_all()

        jobs = get_new_training_jobs(
            db,
            identity["organization_id"],
            identity["previous_job_id"],
        )

        assert len(jobs) == 1

        events = get_matching_events(db, jobs[0].id)

        assert len(events) == 1

    finally:
        locking_session.rollback()
        locking_session.close()
