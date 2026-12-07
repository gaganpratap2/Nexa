
from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from app.services.outbox_dispatcher import (
    calculate_retry_delay,
    claim_pending_outbox_events,
    mark_event_failed,
    mark_event_published,
    ClaimedOutboxEvent,
)


def test_retry_delay_uses_exponential_backoff():
    assert calculate_retry_delay(1) == 1
    assert calculate_retry_delay(2) == 2
    assert calculate_retry_delay(3) == 4
    assert calculate_retry_delay(4) == 8


def test_retry_delay_is_capped_at_five_minutes():
    assert calculate_retry_delay(20) == 300


def test_claim_pending_events_marks_events_processing():
    db = MagicMock()

    event = MagicMock()
    event.id = uuid4()
    event.event_type = "document.process"
    event.payload = {
        "document_id": str(uuid4()),
        "organization_id": str(uuid4()),
    }
    event.attempts = 0

    db.scalars.return_value.all.return_value = [event]

    claimed = claim_pending_outbox_events(db)

    assert len(claimed) == 1
    assert claimed[0].id == event.id
    assert claimed[0].attempts == 1

    assert event.status == "processing"
    assert event.locked_at is not None
    assert event.attempts == 1

    db.commit.assert_called_once()


def test_claim_rejects_invalid_batch_size():
    db = MagicMock()

    with pytest.raises(ValueError):
        claim_pending_outbox_events(db, batch_size=0)

    db.commit.assert_not_called()


def test_mark_event_published():
    db = MagicMock()

    claimed = ClaimedOutboxEvent(
        id=uuid4(),
        event_type="document.process",
        payload={},
        attempts=1,
        locked_at=datetime.now(timezone.utc),
    )

    event = MagicMock()
    event.status = "processing"
    event.locked_at = claimed.locked_at

    db.get.return_value = event

    result = mark_event_published(db, claimed)

    assert result is True
    assert event.status == "published"
    assert event.published_at is not None
    assert event.locked_at is None

    db.commit.assert_called_once()


def test_mark_event_failed_schedules_retry():
    db = MagicMock()

    claimed = ClaimedOutboxEvent(
        id=uuid4(),
        event_type="document.process",
        payload={},
        attempts=2,
        locked_at=datetime.now(timezone.utc),
    )

    event = MagicMock()
    event.status = "processing"
    event.locked_at = claimed.locked_at

    db.get.return_value = event

    result = mark_event_failed(
        db,
        claimed,
        RuntimeError("Redis unavailable"),
    )

    assert result is True
    assert event.status == "pending"
    assert event.locked_at is None
    assert event.last_error == "Redis unavailable"
    assert event.available_at is not None

    db.commit.assert_called_once()


def test_stale_claim_cannot_update_reclaimed_event():
    db = MagicMock()

    claimed = ClaimedOutboxEvent(
        id=uuid4(),
        event_type="document.process",
        payload={},
        attempts=1,
        locked_at=datetime.now(timezone.utc),
    )

    event = MagicMock()
    event.status = "processing"
    event.locked_at = datetime.now(timezone.utc)

    db.get.return_value = event

    result = mark_event_published(db, claimed)

    assert result is False
    db.commit.assert_not_called()
