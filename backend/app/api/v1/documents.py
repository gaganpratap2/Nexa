
import logging
from pathlib import Path
from uuid import UUID
from typing import Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
    Query,
    Response,
)
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.authorization import require_org_roles
from app.core.config import get_settings
from app.core.database import get_db

from app.models.document import Document
from app.models.membership import OrganizationMember

from app.schemas.document import DocumentUploadResponse

from app.services.outbox_service import create_document_processing_event
from app.services.document_access import get_organization_document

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


# ---------------------------------------------------------
# Upload Document
# ---------------------------------------------------------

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

    # 5. Create document and outbox event in one transaction.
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

        # Generate the document ID and persist it within the transaction.
        db.flush()

        # Create the processing event in the SAME transaction.
        create_document_processing_event(
            db=db,
            document_id=document.id,
            organization_id=membership.organization_id,
        )

        # Document and outbox event are committed together.
        db.commit()
        db.refresh(document)

    except Exception as exc:
        db.rollback()

        try:
            delete_stored_file(
                settings.DOCUMENT_STORAGE_DIR,
                stored_file.storage_key,
            )

        except OSError:
            logger.exception(
                "Could not remove uploaded file after database failure."
            )

        logger.exception(
            "Could not save the uploaded document."
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not save the uploaded document.",
        ) from exc

    return document


# ---------------------------------------------------------
# List Documents
# ---------------------------------------------------------

@router.get(
    "/organizations/{organization_id}/documents",
    response_model=list[DocumentUploadResponse],
    status_code=status.HTTP_200_OK,
)
def list_documents(
    organization_id: UUID,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    document_status: Literal[
        "pending",
        "processing",
        "completed",
        "failed",
    ] | None = Query(default=None, alias="status"),
    search: str | None = Query(
        default=None,
        min_length=1,
        max_length=255,
    ),
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst", "viewer")
    ),
    db: Session = Depends(get_db),
):
    # Always restrict results to the authenticated member's organization.
    query = db.query(Document).filter(
        Document.organization_id == membership.organization_id
    )

    # Optional status filtering.
    if document_status is not None:
        query = query.filter(
            Document.status == document_status
        )

    # Optional case-insensitive filename search.
    if search is not None:
        search_term = search.strip()

        if not search_term:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Search term cannot be empty.",
            )

        query = query.filter(
            Document.filename.ilike(f"%{search_term}%")
        )

    # Stable ordering ensures predictable pagination.
    documents = (
        query
        .order_by(
            Document.created_at.desc(),
            Document.id.desc(),
        )
        .offset(skip)
        .limit(limit)
        .all()
    )

    return documents


# ---------------------------------------------------------
# Retrieve Document
# ---------------------------------------------------------

@router.get(
    "/organizations/{organization_id}/documents/{document_id}",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
)
def retrieve_document(
    organization_id: UUID,
    document_id: UUID,
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst", "viewer")
    ),
    db: Session = Depends(get_db),
):
    document = get_organization_document(
        db=db,
        document_id=document_id,
        organization_id=membership.organization_id,
    )

    return document


# ---------------------------------------------------------
# Retry Document Processing
# ---------------------------------------------------------

@router.post(
    "/organizations/{organization_id}/documents/{document_id}/retry",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def retry_document(
    organization_id: UUID,
    document_id: UUID,
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst")
    ),
    db: Session = Depends(get_db),
):
    document = (
        db.query(Document)
        .filter(
            Document.id == document_id,
            Document.organization_id == membership.organization_id,
        )
        .with_for_update()
        .first()
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    if document.status != "failed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only failed documents can be retried.",
        )

    document.status = "pending"
    document.processing_started_at = None

    metadata = dict(document.metadata_json or {})
    metadata.pop("processing_error", None)
    document.metadata_json = metadata

    try:
        # Create retry processing event in the same transaction.
        create_document_processing_event(
            db=db,
            document_id=document.id,
            organization_id=membership.organization_id,
        )

        db.commit()
        db.refresh(document)

    except Exception as exc:
        db.rollback()

        logger.exception(
            "Could not schedule document retry. Document ID: %s",
            document_id,
        )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not schedule document retry. Please try again.",
        ) from exc

    return document


# ---------------------------------------------------------
# Download Document
# ---------------------------------------------------------

@router.get(
    "/organizations/{organization_id}/documents/{document_id}/download",
    response_class=FileResponse,
    status_code=status.HTTP_200_OK,
)
def download_document(
    organization_id: UUID,
    document_id: UUID,
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst", "viewer")
    ),
    db: Session = Depends(get_db),
):
    document = get_organization_document(
        db=db,
        document_id=document_id,
        organization_id=membership.organization_id,
    )

    settings = get_settings()

    storage_root = Path(settings.DOCUMENT_STORAGE_DIR).resolve()
    file_path = (storage_root / document.storage_key).resolve()

    # Prevent storage keys from escaping the document storage directory.
    if file_path.parent != storage_root:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document file not found",
        )

    if not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document file not found",
        )

    return FileResponse(
        path=file_path,
        media_type=document.content_type,
        filename=document.filename,
    )


# ---------------------------------------------------------
# Delete Document
# ---------------------------------------------------------

@router.delete(
    "/organizations/{organization_id}/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_document(
    organization_id: UUID,
    document_id: UUID,
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin")
    ),
    db: Session = Depends(get_db),
):
    document = get_organization_document(
        db=db,
        document_id=document_id,
        organization_id=membership.organization_id,
    )

    storage_key = document.storage_key
    settings = get_settings()

    # Delete the database record first so it is no longer accessible.
    try:
        db.delete(document)
        db.commit()

    except Exception:
        db.rollback()

        logger.exception(
            "Could not delete document record"
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not delete the document.",
        )

    # Then remove the physical file using the safe storage helper.
    try:
        delete_stored_file(
            settings.DOCUMENT_STORAGE_DIR,
            storage_key,
        )

    except (OSError, ValueError):
        logger.exception(
            "Document record deleted, but physical file cleanup failed"
        )

    return Response(
        status_code=status.HTTP_204_NO_CONTENT
    )



































# import logging
# from pathlib import Path
# from uuid import UUID

# from fastapi import (
#     APIRouter,
#     Depends,
#     File,
#     HTTPException,
#     UploadFile,
#     status,
#     Query,
#     Response,
# )
# from sqlalchemy.orm import Session

# from typing import Literal

# from app.api.authorization import require_org_roles
# from app.core.config import get_settings
# from app.core.database import get_db
# from app.models.document import Document
# from app.models.membership import OrganizationMember
# from app.schemas.document import DocumentUploadResponse
# from fastapi.responses import FileResponse
# # from app.tasks.document_tasks import process_document_task
# from app.services.outbox_service import create_document_processing_event

# from app.services.document_access import get_organization_document
# from app.services.document_storage import (
#     UploadTooLargeError,
#     delete_stored_file,
#     save_uploaded_file,
# )
# from app.services.document_validation import (
#     InvalidDocumentError,
#     validate_document,
# )


# logger = logging.getLogger(__name__)

# router = APIRouter(tags=["Documents"])


# @router.post(
#     "/organizations/{organization_id}/documents",
#     response_model=DocumentUploadResponse,
#     status_code=status.HTTP_201_CREATED,
# )
# def upload_document(
#     organization_id: UUID,
#     file: UploadFile = File(...),
#     membership: OrganizationMember = Depends(
#         require_org_roles("owner", "admin", "analyst")
#     ),
#     db: Session = Depends(get_db),
# ):
#     settings = get_settings()

#     max_size_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

#     # 1. Validate and normalize the original filename.
#     raw_filename = file.filename or ""
#     filename = Path(raw_filename.replace("\\", "/")).name

#     if (
#         not filename
#         or len(filename) > 255
#         or any(ord(character) < 32 for character in filename)
#     ):
#         raise HTTPException(
#             status_code=status.HTTP_400_BAD_REQUEST,
#             detail="Invalid filename.",
#         )

#     # 2. Determine actual uploaded size.
#     file.file.seek(0, 2)
#     actual_size = file.file.tell()
#     file.file.seek(0)

#     if actual_size == 0:
#         raise HTTPException(
#             status_code=status.HTTP_400_BAD_REQUEST,
#             detail="Uploaded file cannot be empty.",
#         )

#     if actual_size > max_size_bytes:
#         raise HTTPException(
#             status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
#             detail="File exceeds the maximum upload size.",
#         )

#     # 3. Validate extension, MIME type, and file contents.
#     try:
#         canonical_content_type = validate_document(
#             source=file.file,
#             filename=filename,
#             content_type=file.content_type,
#         )
#     except InvalidDocumentError as exc:
#         raise HTTPException(
#             status_code=status.HTTP_400_BAD_REQUEST,
#             detail=str(exc),
#         ) from exc

#     # 4. Save the file in private storage.
#     try:
#         stored_file = save_uploaded_file(
#             source=file.file,
#             original_filename=filename,
#             storage_dir=settings.DOCUMENT_STORAGE_DIR,
#             max_size_bytes=max_size_bytes,
#         )
#     except UploadTooLargeError as exc:
#         raise HTTPException(
#             status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
#             detail="File exceeds the maximum upload size.",
#         ) from exc

#     # 5. Create the database record and processing event.
#     try:
#         document = Document(
#             organization_id=membership.organization_id,
#             uploaded_by=membership.user_id,
#             filename=filename,
#             storage_key=stored_file.storage_key,
#             content_type=canonical_content_type,
#             file_size=stored_file.file_size,
#             status="pending",
#             metadata_json={},
#         )

#         db.add(document)

#     # Generate the document ID and persist it within the transaction.
#         db.flush()

#     # Create the processing event in the SAME transaction.
#         create_document_processing_event(
#             db=db,
#             document_id=document.id,
#             organization_id=membership.organization_id,
#     )   

#     # Document and outbox event are committed together.
#         db.commit()
#         db.refresh(document)

#     except Exception as exc:
#         db.rollback()

#     try:
#         delete_stored_file(
#             settings.DOCUMENT_STORAGE_DIR,
#             stored_file.storage_key,
#         )
#     except OSError:
#         logger.exception(
#             "Could not remove uploaded file after database failure."
#         )

#     logger.exception("Could not save the uploaded document.")

#     raise HTTPException(
#         status_code=500,
#         detail="Could not save the uploaded document.",
#     ) from exc



# @router.get(
#     "/organizations/{organization_id}/documents",
#     response_model=list[DocumentUploadResponse],
#     status_code=status.HTTP_200_OK,
# )
# def list_documents(
#     organization_id: UUID,
#     skip: int = Query(default=0, ge=0),
#     limit: int = Query(default=50, ge=1, le=100),
#     document_status: Literal[
#         "pending",
#         "processing",
#         "completed",
#         "failed",
#     ] | None = Query(default=None, alias="status"),
#     search: str | None = Query(
#         default=None,
#         min_length=1,
#         max_length=255,
#     ),
#     membership: OrganizationMember = Depends(
#         require_org_roles("owner", "admin", "analyst", "viewer")
#     ),
#     db: Session = Depends(get_db),
# ):
#     # Always restrict results to the authenticated member's organization.
#     query = db.query(Document).filter(
#         Document.organization_id == membership.organization_id
#     )

#     # Optional status filtering.
#     if document_status is not None:
#         query = query.filter(
#             Document.status == document_status
#         )

#     # Optional case-insensitive filename search.
#     if search is not None:
#         search_term = search.strip()

#         if not search_term:
#             raise HTTPException(
#                 status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
#                 detail="Search term cannot be empty.",
#             )

#         query = query.filter(
#             Document.filename.ilike(f"%{search_term}%")
#         )

#     # Stable ordering ensures predictable pagination.
#     documents = (
#         query
#         .order_by(
#             Document.created_at.desc(),
#             Document.id.desc(),
#         )
#         .offset(skip)
#         .limit(limit)
#         .all()
#     )

#     return documents







# @router.get(
#     "/organizations/{organization_id}/documents/{document_id}",
#     response_model=DocumentUploadResponse,
#     status_code=status.HTTP_200_OK,
# )
# def retrieve_document(
#     organization_id: UUID,
#     document_id: UUID,
#     membership: OrganizationMember = Depends(
#         require_org_roles("owner", "admin", "analyst", "viewer")
#     ),
#     db: Session = Depends(get_db),
# ):
#     document = get_organization_document(
#         db=db,
#         document_id=document_id,
#         organization_id=membership.organization_id,
#     )

#     return document


# # Retry

# @router.post(
#     "/organizations/{organization_id}/documents/{document_id}/retry",
#     response_model=DocumentUploadResponse,
#     status_code=status.HTTP_202_ACCEPTED,
# )
# def retry_document(
#     organization_id: UUID,
#     document_id: UUID,
#     membership: OrganizationMember = Depends(
#         require_org_roles("owner", "admin", "analyst")
#     ),
#     db: Session = Depends(get_db),
# ):
#     document = (
#         db.query(Document)
#         .filter(
#             Document.id == document_id,
#             Document.organization_id == membership.organization_id,
#         )
#         .with_for_update()
#         .first()
#     )

#     if document is None:
#         raise HTTPException(
#             status_code=status.HTTP_404_NOT_FOUND,
#             detail="Document not found.",
#         )

#     if document.status != "failed":
#         raise HTTPException(
#             status_code=status.HTTP_409_CONFLICT,
#             detail="Only failed documents can be retried.",
#         )

#     document.status = "pending"
#     document.processing_started_at = None

#     metadata = dict(document.metadata_json or {})
#     metadata.pop("processing_error", None)
#     document.metadata_json = metadata

#     try:
#         process_document_task.delay(
#             str(document.id),
#             str(membership.organization_id),
#         )

#         db.commit()
#         db.refresh(document)

#     except Exception as exc:
#         db.rollback()

#         logger.exception(
#             "Could not schedule document retry. Document ID: %s",
#             document_id,
#         )

#         raise HTTPException(
#             status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
#             detail="Could not schedule document retry. Please try again.",
#         ) from exc

#     return document





# @router.get(
#     "/organizations/{organization_id}/documents/{document_id}/download",
#     response_class=FileResponse,
#     status_code=status.HTTP_200_OK,
# )
# def download_document(
#     organization_id: UUID,
#     document_id: UUID,
#     membership: OrganizationMember = Depends(
#         require_org_roles("owner", "admin", "analyst", "viewer")
#     ),
#     db: Session = Depends(get_db),
# ):
#     document = get_organization_document(
#         db=db,
#         document_id=document_id,
#         organization_id=membership.organization_id,
#     )

#     settings = get_settings()

#     storage_root = Path(settings.DOCUMENT_STORAGE_DIR).resolve()
#     file_path = (storage_root / document.storage_key).resolve()

#     # Prevent storage keys from escaping the document storage directory.
#     if file_path.parent != storage_root:
#         raise HTTPException(
#             status_code=status.HTTP_404_NOT_FOUND,
#             detail="Document file not found",
#         )

#     if not file_path.is_file():
#         raise HTTPException(
#             status_code=status.HTTP_404_NOT_FOUND,
#             detail="Document file not found",
#         )

#     return FileResponse(
#         path=file_path,
#         media_type=document.content_type,
#         filename=document.filename,
#     )





# @router.delete(
#     "/organizations/{organization_id}/documents/{document_id}",
#     status_code=status.HTTP_204_NO_CONTENT,
# )
# def delete_document(
#     organization_id: UUID,
#     document_id: UUID,
#     membership: OrganizationMember = Depends(
#         require_org_roles("owner", "admin")
#     ),
#     db: Session = Depends(get_db),
# ):
#     document = get_organization_document(
#         db=db,
#         document_id=document_id,
#         organization_id=membership.organization_id,
#     )

#     storage_key = document.storage_key
#     settings = get_settings()

#     # Delete the database record first so it is no longer accessible.
#     try:
#         db.delete(document)
#         db.commit()
#     except Exception:
#         db.rollback()
#         logger.exception("Could not delete document record")
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail="Could not delete the document.",
#         )

#     # Then remove the physical file using the safe storage helper.
#     try:
#         delete_stored_file(
#             settings.DOCUMENT_STORAGE_DIR,
#             storage_key,
#         )
#     except (OSError, ValueError):
#         # The database record is already deleted. Log the orphaned-file
#         # condition so it can be cleaned up operationally.
#         logger.exception(
#             "Document record deleted, but physical file cleanup failed"
#         )

#     return Response(status_code=status.HTTP_204_NO_CONTENT)




# # Retry 
