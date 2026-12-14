
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from app.models.outbox_event import OutboxEvent


DOCUMENT_PROCESSING_EVENT = "document.process"
ML_TRAINING_EVENT = "ml.training.requested"


def _create_event(
    db: Session,
    event_type: str,
    payload: dict,
) -> OutboxEvent:
    event = OutboxEvent(
        id=uuid4(),
        event_type=event_type,
        payload=payload,
        status="pending",
        attempts=0,
    )

    db.add(event)
    db.flush()

    return event


def create_document_processing_event(
    db: Session,
    document_id: UUID,
    organization_id: UUID,
) -> OutboxEvent:
    """Add a document-processing event to the caller's transaction."""
    return _create_event(
        db=db,
        event_type=DOCUMENT_PROCESSING_EVENT,
        payload={
            "document_id": str(document_id),
            "organization_id": str(organization_id),
        },
    )


def create_ml_training_event(
    db: Session,
    job_id: UUID,
    organization_id: UUID,
) -> OutboxEvent:
    """Add an ML training event to the caller's transaction."""
    return _create_event(
        db=db,
        event_type=ML_TRAINING_EVENT,
        payload={
            "job_id": str(job_id),
            "organization_id": str(organization_id),
        },
    )
