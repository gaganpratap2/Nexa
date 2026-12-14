
from uuid import uuid4
from unittest.mock import MagicMock

from app.services.outbox_service import (
    DOCUMENT_PROCESSING_EVENT,
    create_document_processing_event,
)

from app.services.outbox_service import (
    ML_TRAINING_EVENT,
    create_ml_training_event,
)


def test_create_document_processing_event():
    db = MagicMock()

    document_id = uuid4()
    organization_id = uuid4()

    event = create_document_processing_event(
        db=db,
        document_id=document_id,
        organization_id=organization_id,
    )

    assert event.event_type == DOCUMENT_PROCESSING_EVENT

    assert event.payload == {
        "document_id": str(document_id),
        "organization_id": str(organization_id),
    }

    assert event.status == "pending"
    assert event.attempts == 0

    db.add.assert_called_once_with(event)
    db.flush.assert_called_once()

    # The service must not commit independently.
    db.commit.assert_not_called()


def test_event_creation_does_not_commit_transaction():
    db = MagicMock()

    event = create_document_processing_event(
        db=db,
        document_id=uuid4(),
        organization_id=uuid4(),
    )

    assert event.id is not None
    db.commit.assert_not_called()
    db.rollback.assert_not_called()




def test_create_ml_training_event():
    db = MagicMock()

    job_id = uuid4()
    organization_id = uuid4()

    event = create_ml_training_event(
        db=db,
        job_id=job_id,
        organization_id=organization_id,
    )

    assert event.event_type == ML_TRAINING_EVENT
    assert event.payload == {
        "job_id": str(job_id),
        "organization_id": str(organization_id),
    }
    assert event.status == "pending"
    assert event.attempts == 0

    db.add.assert_called_once_with(event)
    db.flush.assert_called_once()
    db.commit.assert_not_called()


def test_ml_training_event_does_not_commit_transaction():
    db = MagicMock()

    create_ml_training_event(
        db=db,
        job_id=uuid4(),
        organization_id=uuid4(),
    )

    db.commit.assert_not_called()
    db.rollback.assert_not_called()
