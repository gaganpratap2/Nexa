
from uuid import UUID

from sqlalchemy.exc import OperationalError

from app.core.celery_app import celery_app
from app.core.database import SessionLocal
from app.services.document_processing import (
    process_document as process_document_service,
)
from app.services.document_recovery import (
    recover_stale_documents as recover_stale_documents_service,
)
import app.tasks.outbox_tasks

@celery_app.task(
    bind=True,
    name="nexa.process_document",
    max_retries=3,
)
def process_document_task(
    self,
    document_id: str,
    organization_id: str,
) -> dict:
    # Validate identifiers before opening the database session.
    parsed_document_id = UUID(document_id)
    parsed_organization_id = UUID(organization_id)

    db = SessionLocal()

    try:
        chunk_count = process_document_service(
            db=db,
            document_id=parsed_document_id,
            organization_id=parsed_organization_id,
        )

        return {
            "document_id": document_id,
            "organization_id": organization_id,
            "status": "completed",
            "chunks_created": chunk_count,
        }

    except (OperationalError, TimeoutError, ConnectionError) as exc:
        retry_delay = 2 ** self.request.retries

        raise self.retry(
            exc=exc,
            countdown=retry_delay,
        )

    finally:
        db.close()



@celery_app.task(name="nexa.recover_stale_documents")
def recover_stale_documents_task() -> dict:
    db = SessionLocal()

    try:
        recovered_count = recover_stale_documents_service(db=db)

        return {
            "status": "completed",
            "recovered_documents": recovered_count,
        }
    finally:
        db.close()