from pathlib import Path
from uuid import UUID
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.document_extraction import extract_document_text
from app.services.document_chunking import chunk_extracted_pages
from app.services.embedding_service import EmbeddingService
from app.models.document_chunk import DocumentChunk

# File extensions are controlled by the client, so an attacker can rename an executable file to report.pdf. Therefore, extension validation cannot establish the actual file format.
# NEXA should check the MIME type and PDF magic bytes, such as %PDF-, and then attempt to parse the file using a trusted PDF parser. For stronger security, the backend should also use malware scanning, resource limits and isolated processing.
# File validation reduces risk, but no single validation step guarantees that a file is harmless.



class DocumentNotFoundError(Exception):
    """Raised when a document does not exist in the requested organization."""


class DocumentAlreadyProcessingError(Exception):
    """Raised when another worker is already processing this document."""


class DocumentProcessingError(Exception):
    """Raised when document processing cannot be completed."""


def _get_document(
    db:Session,
    document_id : UUID,
    organization_id: UUID,
) -> Document | None:
    return(
        db.query(Document)
        .filter(
            Document.id == document_id,
            Document.organization_id == organization_id,
        )
        .with_for_update()
        .first()
    )



def _resolve_storage_path(
    storage_dir: Path,
    storage_key: str,
) -> Path:
    """
    Resolve a storage key safely. Prevents path traversal and symlink-based access outside the configured storage directory 
    """

    root = storage_dir.resolve()

    key_path = Path(storage_key)

    if(
        not storage_key
        or key_path.is_absolute()
        or key_path.name != storage_key
    ):
        raise ValueError("Invalid document storage key.")

    file_path = (root / storage_key).resolve(strict=True)

    if file_path.parent != root:
        raise ValueError("Document path is outside the storage directory.")

    if not file_path.is_file():
        raise ValueError("Stored document is not a regular file.")

    return file_path



def process_document(
    db: Session,
    document_id: UUID,
    organization_id: UUID,
    storage_dir: Path | None = None,
    embedding_service: EmbeddingService | None = None,
) -> int:
    """
    Extract, chunk, embed, and persist a document.
    Returns the number of persisted chunks. The document status is committed as processing before expensive inference begins. Chunk replacement and completed status are
    committed together in one transaction.
    """

    settings = get_settings()

    if storage_dir is None:
        storage_dir = settings.DOCUMENT_STORAGE_DIR

    if embedding_service is None:
        embedding_service = EmbeddingService()

    document = _get_document(
        db ,
        document_id,
        organization_id,
    )

    if document is None:
        raise DocumentNotFoundError("Document not found.")

    # Idempotency: a duplicate task must not process a
    # document that has already completed successfully.
    if document.status == "completed":
        return (
            db.query(DocumentChunk)
            .filter(
                DocumentChunk.document_id == document_id,
                DocumentChunk.organization_id == organization_id,
            )
            .count()
        )

    if document.status == "processing":
        raise DocumentAlreadyProcessingError(
            "Document is already being processed."
        )

    storage_key = document.storage_key

    document.status = "processing"
    document.processing_started_at = datetime.now(timezone.utc)
    db.commit()


    try:
        file_path = _resolve_storage_path(
            storage_dir,
            storage_key,
        )

        extracted_pages = extract_document_text(file_path)

        if not extracted_pages or not any(
            page.content.strip() for page in extracted_pages
        ):  
            raise DocumentProcessingError(
            "Document contains no extractable text."
        )
        chunks = chunk_extracted_pages(extracted_pages)

        if not chunks:
            raise DocumentProcessingError(
                "No extractable text was found in the document."
            )

        embeddings = embedding_service.embed_texts(
            [chunk.content for chunk in chunks]
        )

        if len(embeddings) != len(chunks):
            raise DocumentProcessingError(
                "Embedding count does not match chunk count."
            )

        new_chunks = [
            DocumentChunk(
                document_id=document_id,
                organization_id=organization_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                embedding=embedding,
                page_number=chunk.page_number,
            )
            for chunk, embedding in zip(chunks, embeddings)
        ]


        db.query(DocumentChunk).filter(
            DocumentChunk.document_id == document_id,
            DocumentChunk.organization_id == organization_id,
        ).delete(synchronize_session=False)

        db.add_all(new_chunks)

        # Re-fetch the document with tenant scoping.
        document = _get_document(
            db,
            document_id,
            organization_id,
        )

        if document is None:
            raise DocumentNotFoundError("Document no longer exists.")

        document.status = "completed"
        document.processing_started_at = None
        # Chunk replacement and completion happen together.
        db.commit()


        return len(new_chunks)


    except Exception:
        db.rollback()

        # Record failure without hiding the original exception.
        try:
            document = _get_document(
                db,
                document_id,
                organization_id,
            )

            if document is not None:
                document.status = "failed"
                document.processing_started_at = None
                db.commit()

        except Exception:
            db.rollback()

        raise
 