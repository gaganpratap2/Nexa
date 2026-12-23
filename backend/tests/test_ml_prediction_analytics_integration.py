
import os
from datetime import date, datetime, timezone
from uuid import uuid4

import pytest
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.models.organization import Organization
from app.models.ml_prediction_record import MLPredictionRecord
from app.services.ml_prediction_analytics import (
    get_prediction_monitoring_summary,
)

from dotenv import load_dotenv

load_dotenv()


@pytest.fixture
def ml_analytics_db():
    """Use only the dedicated PostgreSQL integration-test database."""

    load_dotenv()

    database_url = os.getenv("NEXA_TEST_DATABASE_URL")

    if not database_url:
        pytest.fail("NEXA_TEST_DATABASE_URL is not configured.")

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
                "Safety check failed: analytics integration tests "
                "must run only against nexa_test_db. "
                f"Connected database: {database_name}"
            )

        TestSession = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )

        db = TestSession()

        organization_ids = []

        try:
            organization_a = Organization(
                name="ML Analytics Test Organization A",
                slug=f"ml-analytics-a-{uuid4().hex}",
            )

            organization_b = Organization(
                name="ML Analytics Test Organization B",
                slug=f"ml-analytics-b-{uuid4().hex}",
            )

            db.add_all([organization_a, organization_b])
            db.flush()

            organization_ids.extend(
                [organization_a.id, organization_b.id]
            )

            db.commit()

            yield {
                "db": db,
                "organization_a": organization_a.id,
                "organization_b": organization_b.id,
            }

        finally:
            db.rollback()

            # Delete only prediction records created for these
            # unique test organizations.
            db.query(MLPredictionRecord).filter(
                MLPredictionRecord.organization_id.in_(
                    organization_ids
                )
            ).delete(synchronize_session=False)

            for organization_id in organization_ids:
                db.query(Organization).filter(
                    Organization.id == organization_id
                ).delete(synchronize_session=False)

            db.commit()
            db.close()

    finally:
        engine.dispose()


def insert_prediction(
    db,
    organization_id,
    *,
    latency_ms,
    status="succeeded",
    created_at=None,
):
    """Insert one isolated prediction audit record."""

    record = MLPredictionRecord(
        request_id=uuid4(),
        organization_id=organization_id,
        training_job_id=None,
        model_name="nexa-test-classifier",
        model_version="1",
        prediction_count=1 if status == "succeeded" else 0,
        latency_ms=latency_ms,
        status=status,
        error_code=None if status == "succeeded" else "model_inference",
    )

    if created_at is not None:
        record.created_at = created_at

    db.add(record)
    db.flush()

    return record


def test_monitoring_summary_and_tenant_isolation(
    ml_analytics_db,
):
    db = ml_analytics_db["db"]
    organization_a = ml_analytics_db["organization_a"]
    organization_b = ml_analytics_db["organization_b"]

    latencies = [10, 20, 30, 40, 100]

    for index, latency in enumerate(latencies):
        insert_prediction(
            db,
            organization_a,
            latency_ms=latency,
            status="failed" if index == 4 else "succeeded",
        )

    # This record must never appear in organization A's metrics.
    insert_prediction(
        db,
        organization_b,
        latency_ms=999,
    )

    db.commit()

    result = get_prediction_monitoring_summary(
        db=db,
        organization_id=organization_a,
    )

    assert result["organization_id"] == organization_a

    assert result["total_predictions"] == 5
    assert result["successful_predictions"] == 4
    assert result["failed_predictions"] == 1

    assert result["success_rate"] == 80.0
    assert result["failure_rate"] == 20.0

    assert result["average_latency_ms"] == 40.0

    # PostgreSQL percentile_cont(0.95):
    # 40 + (100 - 40) * 0.8 = 88.
    assert result["p95_latency_ms"] == 88.0


def test_monitoring_summary_for_empty_dataset(
    ml_analytics_db,
):
    db = ml_analytics_db["db"]
    organization_id = ml_analytics_db["organization_a"]

    result = get_prediction_monitoring_summary(
        db=db,
        organization_id=organization_id,
    )

    assert result["total_predictions"] == 0
    assert result["successful_predictions"] == 0
    assert result["failed_predictions"] == 0

    assert result["success_rate"] == 0.0
    assert result["failure_rate"] == 0.0

    assert result["average_latency_ms"] is None
    assert result["p95_latency_ms"] is None


def test_monitoring_date_range_is_inclusive(
    ml_analytics_db,
):
    db = ml_analytics_db["db"]
    organization_id = ml_analytics_db["organization_a"]

    first_day_start = datetime(
        2026, 12, 1, 0, 0, 0,
        tzinfo=timezone.utc,
    )

    first_day_end = datetime(
        2026, 12, 1, 23, 59, 59,
        tzinfo=timezone.utc,
    )

    second_day_start = datetime(
        2026, 12, 2, 0, 0, 0,
        tzinfo=timezone.utc,
    )

    insert_prediction(
        db,
        organization_id,
        latency_ms=10,
        created_at=first_day_start,
    )

    insert_prediction(
        db,
        organization_id,
        latency_ms=20,
        created_at=first_day_end,
    )

    insert_prediction(
        db,
        organization_id,
        latency_ms=30,
        created_at=second_day_start,
    )

    db.commit()

    result = get_prediction_monitoring_summary(
        db=db,
        organization_id=organization_id,
        start_date=date(2026, 12, 1),
        end_date=date(2026, 12, 1),
    )

    assert result["total_predictions"] == 2
    assert result["successful_predictions"] == 2
    assert result["failed_predictions"] == 0

    assert result["average_latency_ms"] == 15.0


def test_monitoring_start_date_filter(
    ml_analytics_db,
):
    db = ml_analytics_db["db"]
    organization_id = ml_analytics_db["organization_a"]

    insert_prediction(
        db,
        organization_id,
        latency_ms=10,
        created_at=datetime(
            2026, 11, 30, 23, 59,
            tzinfo=timezone.utc,
        ),
    )

    insert_prediction(
        db,
        organization_id,
        latency_ms=20,
        created_at=datetime(
            2026, 12, 1, 0, 0,
            tzinfo=timezone.utc,
        ),
    )

    db.commit()

    result = get_prediction_monitoring_summary(
        db=db,
        organization_id=organization_id,
        start_date=date(2026, 12, 1),
    )

    assert result["total_predictions"] == 1
    assert result["average_latency_ms"] == 20.0


def test_monitoring_end_date_filter(
    ml_analytics_db,
):
    db = ml_analytics_db["db"]
    organization_id = ml_analytics_db["organization_a"]

    insert_prediction(
        db,
        organization_id,
        latency_ms=10,
        created_at=datetime(
            2026, 12, 1, 23, 59,
            tzinfo=timezone.utc,
        ),
    )

    insert_prediction(
        db,
        organization_id,
        latency_ms=20,
        created_at=datetime(
            2026, 12, 2, 0, 0,
            tzinfo=timezone.utc,
        ),
    )

    db.commit()

    result = get_prediction_monitoring_summary(
        db=db,
        organization_id=organization_id,
        end_date=date(2026, 12, 1),
    )

    assert result["total_predictions"] == 1
    assert result["average_latency_ms"] == 10.0
