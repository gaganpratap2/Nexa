
import logging
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import SessionLocal
from app.models.llm_usage_record import LLMUsageRecord
from app.services.llm_pricing import (
    LLMPricingCalculator,
    PricingConfigurationError,
)
from app.services.llm_provider import LLMUsageEvent


logger = logging.getLogger(__name__)


def record_llm_usage(
    event: LLMUsageEvent,
    organization_id: UUID,
    user_id: UUID | None,
) -> bool:
    """
    Persist provider usage metadata in an independent transaction.

    Returns True when a record is inserted and False when the
    request ID has already been recorded.

    Does not store prompts, answers, or provider credentials.
    """

    if not isinstance(event, LLMUsageEvent):
        raise TypeError("event must be an LLMUsageEvent.")

    if event.status not in {"succeeded", "failed"}:
        raise ValueError("Unsupported LLM usage status.")

    if not event.request_id:
        raise ValueError("A provider request ID is required.")

    request_uuid = UUID(event.request_id)

    calculator = None
    pricing_version = None
    cost_estimate = None

    if event.status == "succeeded":
        try:
            calculator = LLMPricingCalculator.from_settings()
            pricing_version = calculator.pricing_version

            cost_estimate = calculator.calculate(
                provider=event.provider,
                model=event.model,
                input_tokens=event.input_tokens,
                output_tokens=event.output_tokens,
            )

        except PricingConfigurationError:
            # Token usage is still valuable even if pricing
            # configuration is temporarily invalid.
            logger.exception(
                "llm_pricing_configuration_failed",
                extra={
                    "event": "llm_pricing_configuration_failed",
                    "request_id": event.request_id,
                    "provider": event.provider,
                    "model": event.model,
                },
            )

    record = LLMUsageRecord(
        request_id=request_uuid,
        organization_id=organization_id,
        user_id=user_id,
        provider=event.provider,
        model=event.model,
        input_tokens=event.input_tokens,
        output_tokens=event.output_tokens,
        input_cost_per_million=(
            cost_estimate.input_cost_per_million
            if cost_estimate is not None
            else None
        ),
        output_cost_per_million=(
            cost_estimate.output_cost_per_million
            if cost_estimate is not None
            else None
        ),
        estimated_cost_usd=(
            cost_estimate.estimated_cost_usd
            if cost_estimate is not None
            else None
        ),
        currency="USD",
        pricing_version=pricing_version,
        latency_ms=event.latency_ms,
        status=event.status,
    )

    db: Session = SessionLocal()

    try:
        db.add(record)
        db.commit()

        logger.info(
            "llm_usage_recorded",
            extra={
                "event": "llm_usage_recorded",
                "request_id": event.request_id,
                "organization_id": str(organization_id),
                "provider": event.provider,
                "model": event.model,
                "status": event.status,
                "estimated_cost_usd": (
                    str(cost_estimate.estimated_cost_usd)
                    if cost_estimate is not None
                    else None
                ),
            },
        )

        return True

    except IntegrityError:
        db.rollback()

        # The unique request_id constraint makes recording
        # idempotent when a callback is delivered more than once.
        existing = (
            db.query(LLMUsageRecord.id)
            .filter(LLMUsageRecord.request_id == request_uuid)
            .first()
        )

        if existing is not None:
            logger.info(
                "llm_usage_duplicate_ignored",
                extra={
                    "event": "llm_usage_duplicate_ignored",
                    "request_id": event.request_id,
                },
            )
            return False

        raise

    finally:
        db.close()
