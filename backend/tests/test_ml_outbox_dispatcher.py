
from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from app.services.outbox_dispatcher import (
    ClaimedOutboxEvent,
    _publish_event,
)
from app.services.outbox_service import (
    DOCUMENT_PROCESSING_EVENT,
    ML_TRAINING_EVENT,
)


def make_event(event_type, payload):
    return ClaimedOutboxEvent(
        id=uuid4(),
        event_type=event_type,
        payload=payload,
        attempts=1,
        locked_at=datetime.now(timezone.utc),
    )


def test_ml_event_routes_to_ml_task_with_job_id_only():
    publisher = MagicMock()

    job_id = uuid4()
    organization_id = uuid4()

    event = make_event(
        ML_TRAINING_EVENT,
        {
            "job_id": str(job_id),
            "organization_id": str(organization_id),
        },
    )

    _publish_event(
        event,
        {ML_TRAINING_EVENT: publisher},
    )

    publisher.assert_called_once_with(
        args=[str(job_id)],
    )


def test_document_event_preserves_existing_routing():
    publisher = MagicMock()

    document_id = uuid4()
    organization_id = uuid4()

    event = make_event(
        DOCUMENT_PROCESSING_EVENT,
        {
            "document_id": str(document_id),
            "organization_id": str(organization_id),
        },
    )

    _publish_event(
        event,
        {DOCUMENT_PROCESSING_EVENT: publisher},
    )

    publisher.assert_called_once_with(
        args=[
            str(document_id),
            str(organization_id),
        ],
    )


def test_unknown_event_type_is_rejected():
    event = make_event(
        "unknown.event",
        {},
    )

    with pytest.raises(ValueError, match="Unsupported"):
        _publish_event(event, {})


def test_invalid_ml_job_uuid_is_rejected():
    publisher = MagicMock()

    event = make_event(
        ML_TRAINING_EVENT,
        {
            "job_id": "not-a-uuid",
            "organization_id": str(uuid4()),
        },
    )

    with pytest.raises(ValueError):
        _publish_event(
            event,
            {ML_TRAINING_EVENT: publisher},
        )

    publisher.assert_not_called()
