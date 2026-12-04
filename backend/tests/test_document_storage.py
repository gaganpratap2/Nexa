
from io import BytesIO

import pytest

from app.services.document_storage import (
    EmptyUploadError,
    UploadTooLargeError,
    UnsupportedFileTypeError,
    delete_stored_file,
    save_uploaded_file,
)


def test_save_pdf_successfully(tmp_path):
    content = b"%PDF-1.7 example document"

    result = save_uploaded_file(
        source=BytesIO(content),
        original_filename="report.pdf",
        storage_dir=tmp_path,
        max_size_bytes=1024,
    )

    saved_file = tmp_path / result.storage_key

    assert saved_file.exists()
    assert saved_file.read_bytes() == content
    assert result.file_size == len(content)
    assert result.storage_key.endswith(".pdf")


def test_generated_storage_key_does_not_use_original_filename(tmp_path):
    result = save_uploaded_file(
        source=BytesIO(b"document"),
        original_filename="my-secret-report.pdf",
        storage_dir=tmp_path,
        max_size_bytes=1024,
    )

    assert result.storage_key != "my-secret-report.pdf"
    assert "/" not in result.storage_key
    assert "\\" not in result.storage_key


def test_reject_unsupported_extension(tmp_path):
    with pytest.raises(UnsupportedFileTypeError):
        save_uploaded_file(
            source=BytesIO(b"some content"),
            original_filename="malware.exe",
            storage_dir=tmp_path,
            max_size_bytes=1024,
        )

    assert list(tmp_path.iterdir()) == []


def test_reject_file_exceeding_size_limit(tmp_path):
    with pytest.raises(UploadTooLargeError):
        save_uploaded_file(
            source=BytesIO(b"x" * 100),
            original_filename="large.pdf",
            storage_dir=tmp_path,
            max_size_bytes=50,
        )

    assert list(tmp_path.iterdir()) == []


def test_reject_empty_file(tmp_path):
    with pytest.raises(EmptyUploadError):
        save_uploaded_file(
            source=BytesIO(b""),
            original_filename="empty.pdf",
            storage_dir=tmp_path,
            max_size_bytes=1024,
        )

    assert list(tmp_path.iterdir()) == []


def test_delete_stored_file(tmp_path):
    result = save_uploaded_file(
        source=BytesIO(b"document"),
        original_filename="report.pdf",
        storage_dir=tmp_path,
        max_size_bytes=1024,
    )

    delete_stored_file(tmp_path, result.storage_key)

    assert not (tmp_path / result.storage_key).exists()


def test_prevent_path_traversal_during_delete(tmp_path):
    with pytest.raises(ValueError):
        delete_stored_file(
            tmp_path,
            "../important-file.txt",
        )
