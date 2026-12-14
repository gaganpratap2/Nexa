
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.core.database import SessionLocal
from app.models.outbox_event import OutboxEvent
from app.services.outbox_service import (
    DOCUMENT_PROCESSING_EVENT,
    ML_TRAINING_EVENT,
)


@dataclass(frozen=True)
class ClaimedOutboxEvent:
    id: UUID
    event_type: str
    payload: dict[str, Any]
    attempts: int
    locked_at: datetime


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def calculate_retry_delay(attempts: int) -> int:
    """Exponential backoff, capped at five minutes."""
    return min(2 ** max(attempts - 1, 0), 300)


def claim_pending_outbox_events(
    db: Session,
    batch_size: int = 100,
    lease_seconds: int = 300,
) -> list[ClaimedOutboxEvent]:
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    if lease_seconds <= 0:
        raise ValueError("lease_seconds must be greater than zero")

    now = utc_now()
    expired_before = now - timedelta(seconds=lease_seconds)

    statement = (
        select(OutboxEvent)
        .where(
            or_(
                (
                    (OutboxEvent.status == "pending")
                    & (OutboxEvent.available_at <= now)
                ),
                (
                    (OutboxEvent.status == "processing")
                    & (OutboxEvent.locked_at.is_not(None))
                    & (OutboxEvent.locked_at < expired_before)
                ),
            )
        )
        .order_by(OutboxEvent.created_at.asc())
        .limit(batch_size)
        .with_for_update(skip_locked=True)
    )

    events = db.scalars(statement).all()
    claimed = []

    for event in events:
        event.status = "processing"
        event.locked_at = now
        event.attempts += 1

        claimed.append(
            ClaimedOutboxEvent(
                id=event.id,
                event_type=event.event_type,
                payload=dict(event.payload),
                attempts=event.attempts,
                locked_at=now,
            )
        )

    db.commit()
    return claimed


def mark_event_published(
    db: Session,
    claimed_event: ClaimedOutboxEvent,
) -> bool:
    event = db.get(OutboxEvent, claimed_event.id)

    if (
        event is None
        or event.status != "processing"
        or event.locked_at != claimed_event.locked_at
    ):
        return False

    event.status = "published"
    event.published_at = utc_now()
    event.locked_at = None
    event.last_error = None

    db.commit()
    return True


def mark_event_failed(
    db: Session,
    claimed_event: ClaimedOutboxEvent,
    error: Exception,
) -> bool:
    event = db.get(OutboxEvent, claimed_event.id)

    if (
        event is None
        or event.status != "processing"
        or event.locked_at != claimed_event.locked_at
    ):
        return False

    event.status = "pending"
    event.locked_at = None
    event.available_at = utc_now() + timedelta(
        seconds=calculate_retry_delay(claimed_event.attempts)
    )
    event.last_error = str(error)[:2000]

    db.commit()
    return True


def _publish_event(
    claimed_event: ClaimedOutboxEvent,
    publishers: dict[str, Callable[..., Any]],
) -> None:
    publisher = publishers.get(claimed_event.event_type)

    if publisher is None:
        raise ValueError(
            f"Unsupported outbox event type: {claimed_event.event_type}"
        )

    payload = claimed_event.payload

    if claimed_event.event_type == DOCUMENT_PROCESSING_EVENT:
        document_id = str(UUID(payload["document_id"]))
        organization_id = str(UUID(payload["organization_id"]))

        publisher(args=[document_id, organization_id])
        return

    if claimed_event.event_type == ML_TRAINING_EVENT:
        job_id = str(UUID(payload["job_id"]))
        organization_id = str(UUID(payload["organization_id"]))

        # The task receives only the job ID. The worker loads and
        # verifies the organization from the database.
        publisher(args=[job_id])
        return

    raise ValueError(
        f"Unsupported outbox event type: {claimed_event.event_type}"
    )


def dispatch_outbox_events(
    batch_size: int = 100,
    lease_seconds: int = 300,
    publisher: Callable[..., Any] | None = None,
    publishers: dict[str, Callable[..., Any]] | None = None,
) -> dict[str, int]:
    """
    Claim events in a short transaction, publish outside that
    transaction, then record the outcome in a new transaction.

    Delivery is at-least-once, not exactly-once.

    `publisher` is retained for backward compatibility and overrides
    only the document-processing publisher.
    """
    if publishers is None:
        from app.tasks.document_tasks import process_document_task
        from app.tasks.ml_tasks import run_ml_training_task

        event_publishers = {
            DOCUMENT_PROCESSING_EVENT: process_document_task.apply_async,
            ML_TRAINING_EVENT: run_ml_training_task.apply_async,
        }
    else:
        event_publishers = dict(publishers)

    if publisher is not None:
        event_publishers[DOCUMENT_PROCESSING_EVENT] = publisher

    claim_db = SessionLocal()

    try:
        claimed_events = claim_pending_outbox_events(
            claim_db,
            batch_size=batch_size,
            lease_seconds=lease_seconds,
        )
    finally:
        claim_db.close()

    result = {
        "claimed": len(claimed_events),
        "published": 0,
        "failed": 0,
    }

    for claimed_event in claimed_events:
        try:
            _publish_event(claimed_event, event_publishers)
            outcome = "published"
            publish_error = None

        except Exception as exc:
            outcome = "failed"
            publish_error = exc

        result_db = SessionLocal()

        try:
            if outcome == "published":
                updated = mark_event_published(
                    result_db,
                    claimed_event,
                )
                if updated:
                    result["published"] += 1
            else:
                updated = mark_event_failed(
                    result_db,
                    claimed_event,
                    publish_error,
                )
                if updated:
                    result["failed"] += 1

        except Exception:
            result_db.rollback()
            raise
        finally:
            result_db.close()

    return result
