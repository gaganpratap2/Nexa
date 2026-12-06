
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.document import Document


def recover_stale_documents(
    db: Session,
    timeout_seconds: int | None = None,
    batch_size: int = 100,
) -> int:
    """
    Mark documents with expired processing leases as failed.

    Uses row-level locking so multiple recovery workers
    do not process the same document simultaneously.
    """

    if timeout_seconds is None:
        timeout_seconds = (
            get_settings().DOCUMENT_PROCESSING_TIMEOUT_SECONDS
        )

    if timeout_seconds <= 0:
        raise ValueError("Processing timeout must be positive.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    cutoff = datetime.now(timezone.utc) - timedelta(
        seconds=timeout_seconds
    )

    try:
        stale_documents = (
            db.query(Document)
            .filter(
                Document.status == "processing",
                Document.processing_started_at.is_not(None),
                Document.processing_started_at < cutoff,
            )
            .order_by(Document.processing_started_at.asc())
            .with_for_update(skip_locked=True)
            .limit(batch_size)
            .all()
        )

        for document in stale_documents:
            document.status = "failed"
            document.processing_started_at = None

            metadata = dict(document.metadata_json or {})
            metadata["processing_error"] = (
                "Processing exceeded the allowed time "
                "and was marked stale."
            )
            document.metadata_json = metadata

        db.commit()
        return len(stale_documents)

    except Exception:
        db.rollback()
        raise
