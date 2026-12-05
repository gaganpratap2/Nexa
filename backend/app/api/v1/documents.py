
import logging
from pathlib import Path
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from app.api.authorization import require_org_roles
from app.core.config import get_settings
from app.core.database import get_db
from app.models.document import Document
from app.models.membership import OrganizationMember
from app.schemas.document import DocumentUploadResponse
from app.services.document_storage import (
    UploadTooLargeError,
    delete_stored_file,
    save_uploaded_file,
)
from app.services.document_validation import (
    InvalidDocumentError,
    validate_document,
)


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Documents"])


@router.post(
    "/organizations/{organization_id}/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
def upload_document(
    organization_id: UUID,
    file: UploadFile = File(...),
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst")
    ),
    db: Session = Depends(get_db),
):
    settings = get_settings()

    max_size_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    # 1. Validate and normalize the original filename.
    raw_filename = file.filename or ""
    filename = Path(raw_filename.replace("\\", "/")).name

    if (
        not filename
        or len(filename) > 255
        or any(ord(character) < 32 for character in filename)
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename.",
        )

    # 2. Determine actual uploaded size.
    file.file.seek(0, 2)
    actual_size = file.file.tell()
    file.file.seek(0)

    if actual_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file cannot be empty.",
        )

    if actual_size > max_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File exceeds the maximum upload size.",
        )

    # 3. Validate extension, MIME type, and file contents.
    try:
        canonical_content_type = validate_document(
            source=file.file,
            filename=filename,
            content_type=file.content_type,
        )
    except InvalidDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    # 4. Save the file in private storage.
    try:
        stored_file = save_uploaded_file(
            source=file.file,
            original_filename=filename,
            storage_dir=settings.DOCUMENT_STORAGE_DIR,
            max_size_bytes=max_size_bytes,
        )
    except UploadTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File exceeds the maximum upload size.",
        ) from exc

    # 5. Create the database record.
    try:
        document = Document(
            organization_id=membership.organization_id,
            uploaded_by=membership.user_id,
            filename=filename,
            storage_key=stored_file.storage_key,
            content_type=canonical_content_type,
            file_size=stored_file.file_size,
            status="pending",
            metadata_json={},
        )

        db.add(document)
        db.flush()
        db.refresh(document)
        db.commit()

        return document

    except Exception as exc:
        # If database insertion fails, do not leave an orphaned file.
        db.rollback()

        try:
            delete_stored_file(
                storage_dir=settings.DOCUMENT_STORAGE_DIR,
                storage_key=stored_file.storage_key,
            )
        except OSError:
            logger.exception(
                "Failed to clean up stored file after database failure."
            )

        logger.exception("Document upload database operation failed.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not save the uploaded document.",
        ) from exc
