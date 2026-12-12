from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

CHUNK_SIZE = 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".csv",
    ".docx",
}

class UploadTooLargeError(Exception):
    """Raised when an uploaded file exceeds the configured size limit."""

class UnsupportedFileTypeError(Exception):
    """Raised when the uploaded file has an unsupported extension."""


class EmptyUploadError(Exception):
    """Raised when an uploaded file is empty."""

@dataclass(frozen=True)
class StoredFile:
    storage_key: str
    file_size: int

def save_uploaded_file(source: BinaryIO , original_filename : str , storage_dir : Path , max_size_bytes : int ) -> StoredFile:
    """
    Save an uploaded file using a generated storage key.

    The original filename is used only to determine the extension.
    It is never used as a filesystem path.
    """


    extension = Path(original_filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            "Only PDF, CSV, and DOCX files are supported."
        )
    
    if max_size_bytes <= 0:
        raise ValueError("Maximum upload size must be positive.")

    storage_dir.mkdir(parents=True, exist_ok=True)

    storage_key = f"{uuid4().hex}{extension}"
    destination = storage_dir / storage_key

    total_size = 0

    try:
        source.seek(0) 
        # seek() moves the current reading/writing position (file pointer) inside a file.
        # The 0 means move the file pointer to the beginning of the file.

        with destination.open("xb") as output:
            while True:
                chunk = source.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > max_size_bytes:
                    raise UploadTooLargeError(
                        "Uploaded file exceeds the maximum allowed size."
                    )

                output.write(chunk)

        if total_size == 0:
            raise EmptyUploadError("Uploaded file cannot be empty.")

        return StoredFile(
            storage_key=storage_key,
            file_size=total_size,
        )

    except Exception:
        destination.unlink(missing_ok=True)
        raise

    finally:
        source.seek(0)


# File storage and PostgreSQL are two separate systems, so an ordinary PostgreSQL transaction cannot atomically roll back both operations.

# I would implement a deletion workflow using a deleting state and a background worker. First, the application marks the document as deleting and commits that database change. Then the worker deletes the physical file. After successful deletion, it finalizes the metadata deletion.

# If a step fails, the system retries the operation and uses a reconciliation job to detect inconsistent records. This makes deletion recoverable rather than pretending that filesystem operations participate in PostgreSQL transactions.

def delete_stored_file( 
    storage_dir: Path,
    storage_key: str,
) -> None:

    """
    Delete a stored file without allowing path traversal.
    """

    root = storage_dir.resolve()
    destination = (root / storage_key).resolve()

    if destination.parent != root:
        raise ValueError("Invalid storage key.")
    
    destination.unlink(missing_ok=True)
    
