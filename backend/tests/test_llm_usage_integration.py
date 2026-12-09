import os
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.models import Organization, User
from app.models.llm_usage_record import LLMUsageRecord
from app.services import llm_usage_service
from app.services.llm_pricing import LLMPricingCalculator
from app.services.llm_provider import LLMUsageEvent


@pytest.fixture
def usage_db(monkeypatch):
    """Use only the dedicated PostgreSQL integration-test database."""

    database_url = os.getenv("NEXA_TEST_DATABASE_URL")

    if not database_url:
        pytest.fail(
            "NEXA_TEST_DATABASE_URL is not configured. "
            "Set it to the dedicated nexa_test_db connection."
        )

    engine = create_engine(database_url, pool_pre_ping=True)

    try:
        with engine.connect() as connection:
            database_name = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

        if database_name != "nexa_test_db":
            pytest.fail(
                "Safety check failed: usage integration tests must "
                "run only against nexa_test_db. "
                f"Connected database: {database_name}"
            )

        TestSession = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )

        # The production service opens its own SessionLocal session.
        # Redirect that session factory to the dedicated test database.
        monkeypatch.setattr(
            llm_usage_service,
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
def usage_identity(usage_db):
    """Create an isolated organization and user for each test."""

    organization = Organization(
        name="LLM Usage Integration Organization",
        slug=f"llm-usage-{uuid4().hex}",
    )

    user = User(
        email=f"llm-usage-{uuid4().hex}@example.com",
        password_hash="integration-test-hash",
        full_name="LLM Usage Integration User",
    )

    usage_db.add_all([organization, user])
    usage_db.commit()

    identity = {
        "organization_id": organization.id,
        "user_id": user.id,
    }

    try:
        yield identity
    finally:
        usage_db.rollback()

        # Delete only records belonging to this test organization.
        usage_db.query(LLMUsageRecord).filter(
            LLMUsageRecord.organization_id == identity["organization_id"]
        ).delete(synchronize_session=False)

        usage_db.query(Organization).filter(
            Organization.id == identity["organization_id"]
        ).delete(synchronize_session=False)

        usage_db.query(User).filter(
            User.id == identity["user_id"]
        ).delete(synchronize_session=False)

        usage_db.commit()


def make_event(
    *,
    status="succeeded",
    request_id=None,
    provider="openai",
    model="test-model",
    input_tokens=500_000,
    output_tokens=250_000,
    latency_ms=125,
    error_type=None,
):
    return LLMUsageEvent(
        request_id=request_id or uuid4().hex,
        provider=provider,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        status=status,
        error_type=error_type,
    )


def install_test_pricing(monkeypatch, pricing):
    calculator = LLMPricingCalculator(
        pricing=pricing,
        pricing_version="integration-test-v1",
    )

    monkeypatch.setattr(
        LLMPricingCalculator,
        "from_settings",
        classmethod(lambda cls: calculator),
    )


def test_successful_usage_is_persisted_with_exact_cost(
    usage_db,
    usage_identity,
    monkeypatch,
):
    install_test_pricing(
        monkeypatch,
        {
            "openai": {
                "test-model": {
                    "input_cost_per_million": "2.00",
                    "output_cost_per_million": "8.00",
                }
            }
        },
    )

    event = make_event()

    inserted = llm_usage_service.record_llm_usage(
        event=event,
        organization_id=usage_identity["organization_id"],
        user_id=usage_identity["user_id"],
    )

    assert inserted is True

    record = usage_db.query(LLMUsageRecord).filter_by(
        request_id=UUID(event.request_id)
    ).one()

    assert record.organization_id == usage_identity["organization_id"]
    assert record.user_id == usage_identity["user_id"]
    assert record.provider == "openai"
    assert record.model == "test-model"
    assert record.input_tokens == 500_000
    assert record.output_tokens == 250_000
    assert record.input_cost_per_million == Decimal("2.00000000")
    assert record.output_cost_per_million == Decimal("8.00000000")

    # 500,000 / 1,000,000 * $2 = $1
    # 250,000 / 1,000,000 * $8 = $2
    assert record.estimated_cost_usd == Decimal("3.0000000000")

    assert record.currency == "USD"
    assert record.pricing_version == "integration-test-v1"
    assert record.latency_ms == 125
    assert record.status == "succeeded"


def test_failed_usage_is_persisted_without_cost(
    usage_db,
    usage_identity,
):
    event = make_event(
        status="failed",
        input_tokens=None,
        output_tokens=None,
        error_type="LLMProviderError",
    )

    inserted = llm_usage_service.record_llm_usage(
        event=event,
        organization_id=usage_identity["organization_id"],
        user_id=usage_identity["user_id"],
    )

    assert inserted is True

    record = usage_db.query(LLMUsageRecord).filter_by(
        request_id=UUID(event.request_id)
    ).one()

    assert record.status == "failed"
    assert record.input_tokens is None
    assert record.output_tokens is None
    assert record.estimated_cost_usd is None
    assert record.input_cost_per_million is None
    assert record.output_cost_per_million is None


def test_unknown_model_pricing_preserves_tokens_without_cost(
    usage_db,
    usage_identity,
    monkeypatch,
):
    install_test_pricing(monkeypatch, {})

    event = make_event(model="unconfigured-model")

    inserted = llm_usage_service.record_llm_usage(
        event=event,
        organization_id=usage_identity["organization_id"],
        user_id=usage_identity["user_id"],
    )

    assert inserted is True

    record = usage_db.query(LLMUsageRecord).filter_by(
        request_id=UUID(event.request_id)
    ).one()

    assert record.input_tokens == 500_000
    assert record.output_tokens == 250_000
    assert record.estimated_cost_usd is None
    assert record.input_cost_per_million is None
    assert record.output_cost_per_million is None
    assert record.pricing_version == "integration-test-v1"


def test_duplicate_request_id_is_idempotent(
    usage_db,
    usage_identity,
    monkeypatch,
):
    install_test_pricing(
        monkeypatch,
        {
            "openai": {
                "test-model": {
                    "input_cost_per_million": "2",
                    "output_cost_per_million": "8",
                }
            }
        },
    )

    event = make_event()

    first_result = llm_usage_service.record_llm_usage(
        event=event,
        organization_id=usage_identity["organization_id"],
        user_id=usage_identity["user_id"],
    )

    second_result = llm_usage_service.record_llm_usage(
        event=event,
        organization_id=usage_identity["organization_id"],
        user_id=usage_identity["user_id"],
    )

    assert first_result is True
    assert second_result is False

    count = usage_db.query(LLMUsageRecord).filter_by(
        request_id=UUID(event.request_id)
    ).count()

    assert count == 1


def test_usage_is_attributed_to_correct_organization_and_user(
    usage_db,
    usage_identity,
    monkeypatch,
):
    install_test_pricing(monkeypatch, {})

    event = make_event()

    llm_usage_service.record_llm_usage(
        event=event,
        organization_id=usage_identity["organization_id"],
        user_id=usage_identity["user_id"],
    )

    record = usage_db.query(LLMUsageRecord).filter_by(
        request_id=UUID(event.request_id)
    ).one()

    assert record.organization_id == usage_identity["organization_id"]
    assert record.user_id == usage_identity["user_id"]

