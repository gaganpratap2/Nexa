import os
from datetime import date, datetime, timezone
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker


from app.services.llm_usage_analytics import (
    get_daily_usage,
    get_usage_summary,
    get_usage_breakdown
)

from app.models import Organization, User
from app.models.llm_usage_record import LLMUsageRecord
from app.services.llm_usage_analytics import get_usage_summary
from dotenv import load_dotenv

load_dotenv()

@pytest.fixture
def analytics_db():
    """Connect exclusively to the dedicated integration-test database."""

    database_url = os.getenv("NEXA_TEST_DATABASE_URL")

    if not database_url:
        pytest.fail(
            "NEXA_TEST_DATABASE_URL is not configured."
        )

    engine = create_engine(database_url, pool_pre_ping=True)

    try:
        with engine.connect() as connection:
            database_name = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

        if database_name != "nexa_test_db":
            pytest.fail(
                "Safety check failed: analytics tests must "
                f"run only against nexa_test_db. Connected: {database_name}"
            )

        TestSession = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )

        db = TestSession()

        try:
            yield db
        finally:
            db.close()

    finally:
        engine.dispose()


@pytest.fixture
def analytics_identity(analytics_db):
    """Create isolated organization and user records."""

    organization = Organization(
        name="Analytics Integration Organization",
        slug=f"analytics-{uuid4().hex}",
    )

    user = User(
        email=f"analytics-{uuid4().hex}@example.com",
        password_hash="integration-test-hash",
        full_name="Analytics Integration User",
    )

    analytics_db.add_all([organization, user])
    analytics_db.commit()

    identity = {
        "organization_id": organization.id,
        "user_id": user.id,
    }

    try:
        yield identity
    finally:
        analytics_db.rollback()

        analytics_db.query(LLMUsageRecord).filter(
            LLMUsageRecord.organization_id
            == identity["organization_id"]
        ).delete(synchronize_session=False)

        analytics_db.query(Organization).filter(
            Organization.id == identity["organization_id"]
        ).delete(synchronize_session=False)

        analytics_db.query(User).filter(
            User.id == identity["user_id"]
        ).delete(synchronize_session=False)

        analytics_db.commit()


def add_usage(
    db,
    organization_id,
    user_id,
    *,
    status="succeeded",
    input_tokens=1000,
    output_tokens=500,
    cost=Decimal("0.0100000000"),
    created_at=None,
    provider="openai",
    model="test-model",
):
    record = LLMUsageRecord(
        request_id=uuid4(),
        organization_id=organization_id,
        user_id=user_id,
        provider=provider,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=cost,
        currency="USD",
        pricing_version="analytics-test-v1",
        latency_ms=100,
        status=status,
        created_at=created_at or datetime.now(timezone.utc),
    )

    db.add(record)
    db.commit()

    return record


def test_usage_summary_aggregates_real_postgresql_records(
    analytics_db,
    analytics_identity,
):
    organization_id = analytics_identity["organization_id"]
    user_id = analytics_identity["user_id"]

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        input_tokens=1000,
        output_tokens=500,
        cost=Decimal("0.0100000000"),
    )

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        input_tokens=2000,
        output_tokens=1000,
        cost=Decimal("0.0200000000"),
    )

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        status="failed",
        input_tokens=None,
        output_tokens=None,
        cost=None,
    )

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        input_tokens=3000,
        output_tokens=1500,
        cost=None,
    )

    result = get_usage_summary(
        db=analytics_db,
        organization_id=organization_id,
    )

    assert result["total_requests"] == 4
    assert result["successful_requests"] == 3
    assert result["failed_requests"] == 1

    assert result["total_input_tokens"] == 6000
    assert result["total_output_tokens"] == 3000

    assert result["priced_requests"] == 2
    assert result["unpriced_requests"] == 1

    assert result["estimated_cost_usd"] == Decimal("0.0300000000")
    assert result["currency"] == "USD"


def test_usage_summary_returns_zero_for_empty_organization(
    analytics_db,
    analytics_identity,
):
    result = get_usage_summary(
        db=analytics_db,
        organization_id=analytics_identity["organization_id"],
    )

    assert result["total_requests"] == 0
    assert result["successful_requests"] == 0
    assert result["failed_requests"] == 0

    assert result["total_input_tokens"] == 0
    assert result["total_output_tokens"] == 0

    assert result["priced_requests"] == 0
    assert result["unpriced_requests"] == 0

    assert result["estimated_cost_usd"] is None


def test_usage_summary_filters_inclusive_date_range(
    analytics_db,
    analytics_identity,
):
    organization_id = analytics_identity["organization_id"]
    user_id = analytics_identity["user_id"]

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        input_tokens=100,
        output_tokens=50,
        cost=Decimal("0.0100000000"),
        created_at=datetime(
            2026, 12, 8, 12, 0, tzinfo=timezone.utc
        ),
    )

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        input_tokens=200,
        output_tokens=100,
        cost=Decimal("0.0200000000"),
        created_at=datetime(
            2026, 12, 9, 15, 0, tzinfo=timezone.utc
        ),
    )

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        input_tokens=300,
        output_tokens=150,
        cost=Decimal("0.0300000000"),
        created_at=datetime(
            2026, 12, 10, 10, 0, tzinfo=timezone.utc
        ),
    )

    result = get_usage_summary(
        db=analytics_db,
        organization_id=organization_id,
        start_date=date(2026, 12, 9),
        end_date=date(2026, 12, 9),
    )

    assert result["total_requests"] == 1
    assert result["total_input_tokens"] == 200
    assert result["total_output_tokens"] == 100
    assert result["estimated_cost_usd"] == Decimal("0.0200000000")


def test_usage_summary_isolated_by_organization(
    analytics_db,
    analytics_identity,
):
    organization_id = analytics_identity["organization_id"]
    user_id = analytics_identity["user_id"]

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        input_tokens=100,
        output_tokens=50,
        cost=Decimal("0.0100000000"),
    )

    other_organization = Organization(
        name="Other Analytics Organization",
        slug=f"analytics-other-{uuid4().hex}",
    )

    analytics_db.add(other_organization)
    analytics_db.commit()

    other_organization_id = other_organization.id

    try:
        add_usage(
            analytics_db,
            other_organization_id,
            user_id,
            input_tokens=9000,
            output_tokens=5000,
            cost=Decimal("9.0000000000"),
        )

        result = get_usage_summary(
            db=analytics_db,
            organization_id=organization_id,
        )

        assert result["total_requests"] == 1
        assert result["total_input_tokens"] == 100
        assert result["total_output_tokens"] == 50
        assert result["estimated_cost_usd"] == Decimal("0.0100000000")

    finally:
        analytics_db.rollback()

        analytics_db.query(LLMUsageRecord).filter(
            LLMUsageRecord.organization_id == other_organization_id
        ).delete(synchronize_session=False)

        analytics_db.query(Organization).filter(
            Organization.id == other_organization_id
        ).delete(synchronize_session=False)

        analytics_db.commit()


def test_usage_summary_rejects_invalid_date_range(
    analytics_db,
    analytics_identity,
):
    with pytest.raises(ValueError):
        get_usage_summary(
            db=analytics_db,
            organization_id=analytics_identity["organization_id"],
            start_date=date(2026, 12, 10),
            end_date=date(2026, 12, 9),
        )




def test_daily_usage_groups_records_by_utc_date(
    analytics_db,
    analytics_identity,
):
    organization_id = analytics_identity["organization_id"]
    user_id = analytics_identity["user_id"]

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        input_tokens=1000,
        output_tokens=500,
        cost=Decimal("0.0100000000"),
        created_at=datetime(
            2026, 12, 9, 10, 0, tzinfo=timezone.utc
        ),
    )

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        input_tokens=2000,
        output_tokens=1000,
        cost=Decimal("0.0200000000"),
        created_at=datetime(
            2026, 12, 9, 18, 0, tzinfo=timezone.utc
        ),
    )

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        status="failed",
        input_tokens=None,
        output_tokens=None,
        cost=None,
        created_at=datetime(
            2026, 12, 10, 8, 0, tzinfo=timezone.utc
        ),
    )

    result = get_daily_usage(
        db=analytics_db,
        organization_id=organization_id,
    )

    assert len(result["days"]) == 2

    first_day = result["days"][0]
    second_day = result["days"][1]

    assert first_day["usage_date"] == date(2026, 12, 9)
    assert first_day["total_requests"] == 2
    assert first_day["successful_requests"] == 2
    assert first_day["failed_requests"] == 0
    assert first_day["total_input_tokens"] == 3000
    assert first_day["total_output_tokens"] == 1500
    assert first_day["priced_requests"] == 2
    assert first_day["estimated_cost_usd"] == Decimal("0.0300000000")

    assert second_day["usage_date"] == date(2026, 12, 10)
    assert second_day["total_requests"] == 1
    assert second_day["successful_requests"] == 0
    assert second_day["failed_requests"] == 1
    assert second_day["total_input_tokens"] == 0
    assert second_day["total_output_tokens"] == 0
    assert second_day["estimated_cost_usd"] is None


def test_daily_usage_applies_date_filters(
    analytics_db,
    analytics_identity,
):
    organization_id = analytics_identity["organization_id"]
    user_id = analytics_identity["user_id"]

    for day in (8, 9, 10):
        add_usage(
            analytics_db,
            organization_id,
            user_id,
            input_tokens=100 * day,
            output_tokens=50 * day,
            cost=Decimal("0.0100000000"),
            created_at=datetime(
                2026, 12, day, 12, 0, tzinfo=timezone.utc
            ),
        )

    result = get_daily_usage(
        db=analytics_db,
        organization_id=organization_id,
        start_date=date(2026, 12, 9),
        end_date=date(2026, 12, 9),
    )

    assert len(result["days"]) == 1
    assert result["days"][0]["usage_date"] == date(2026, 12, 9)
    assert result["days"][0]["total_requests"] == 1


def test_daily_usage_returns_empty_days_for_empty_organization(
    analytics_db,
    analytics_identity,
):
    result = get_daily_usage(
        db=analytics_db,
        organization_id=analytics_identity["organization_id"],
    )

    assert result["days"] == []


def test_daily_usage_rejects_invalid_date_range(
    analytics_db,
    analytics_identity,
):
    with pytest.raises(ValueError):
        get_daily_usage(
            db=analytics_db,
            organization_id=analytics_identity["organization_id"],
            start_date=date(2026, 12, 10),
            end_date=date(2026, 12, 9),
        )






def test_usage_breakdown_groups_by_provider_and_model(
    analytics_db,
    analytics_identity,
):
    organization_id = analytics_identity["organization_id"]
    user_id = analytics_identity["user_id"]

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        provider="openai",
        model="model-a",
        input_tokens=1000,
        output_tokens=500,
        cost=Decimal("0.0100000000"),
    )

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        provider="openai",
        model="model-a",
        input_tokens=2000,
        output_tokens=1000,
        cost=Decimal("0.0200000000"),
    )

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        provider="openai",
        model="model-b",
        input_tokens=3000,
        output_tokens=1500,
        cost=None,
    )

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        provider="another-provider",
        model="model-c",
        status="failed",
        input_tokens=None,
        output_tokens=None,
        cost=None,
    )

    result = get_usage_breakdown(
        db=analytics_db,
        organization_id=organization_id,
    )

    assert len(result["groups"]) == 3

    groups = {
        (item["provider"], item["model"]): item
        for item in result["groups"]
    }

    model_a = groups[("openai", "model-a")]

    assert model_a["total_requests"] == 2
    assert model_a["successful_requests"] == 2
    assert model_a["failed_requests"] == 0
    assert model_a["total_input_tokens"] == 3000
    assert model_a["total_output_tokens"] == 1500
    assert model_a["priced_requests"] == 2
    assert model_a["unpriced_requests"] == 0
    assert model_a["estimated_cost_usd"] == Decimal("0.0300000000")

    model_b = groups[("openai", "model-b")]

    assert model_b["total_requests"] == 1
    assert model_b["priced_requests"] == 0
    assert model_b["unpriced_requests"] == 1
    assert model_b["estimated_cost_usd"] is None

    model_c = groups[("another-provider", "model-c")]

    assert model_c["total_requests"] == 1
    assert model_c["failed_requests"] == 1
    assert model_c["estimated_cost_usd"] is None


def test_usage_breakdown_applies_date_filters(
    analytics_db,
    analytics_identity,
):
    organization_id = analytics_identity["organization_id"]
    user_id = analytics_identity["user_id"]

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        model="model-a",
        created_at=datetime(
            2026, 12, 8, 12, 0, tzinfo=timezone.utc
        ),
    )

    add_usage(
        analytics_db,
        organization_id,
        user_id,
        model="model-b",
        created_at=datetime(
            2026, 12, 9, 12, 0, tzinfo=timezone.utc
        ),
    )

    result = get_usage_breakdown(
        db=analytics_db,
        organization_id=organization_id,
        start_date=date(2026, 12, 9),
        end_date=date(2026, 12, 9),
    )

    assert len(result["groups"]) == 1
    assert result["groups"][0]["model"] == "model-b"


def test_usage_breakdown_returns_empty_groups(
    analytics_db,
    analytics_identity,
):
    result = get_usage_breakdown(
        db=analytics_db,
        organization_id=analytics_identity["organization_id"],
    )

    assert result["groups"] == []


def test_usage_breakdown_rejects_invalid_date_range(
    analytics_db,
    analytics_identity,
):
    with pytest.raises(ValueError):
        get_usage_breakdown(
            db=analytics_db,
            organization_id=analytics_identity["organization_id"],
            start_date=date(2026, 12, 10),
            end_date=date(2026, 12, 9),
        )
