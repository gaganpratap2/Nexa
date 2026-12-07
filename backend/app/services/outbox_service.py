
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from app.models.outbox_event import OutboxEvent


DOCUMENT_PROCESSING_EVENT = "document.process"


def create_document_processing_event(
    db: Session,
    document_id: UUID,
    organization_id: UUID,
) -> OutboxEvent:
    """
    Add a document-processing event to the current transaction.

    The caller owns the transaction and must commit the
    document change and event together.
    """

    event = OutboxEvent(
        id=uuid4(),
        event_type=DOCUMENT_PROCESSING_EVENT,
        payload={
            "document_id": str(document_id),
            "organization_id": str(organization_id),
        },
        status="pending",
        attempts=0,
    )

    db.add(event)
    db.flush()

    return event
