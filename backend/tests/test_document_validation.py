
from io import BytesIO
import zipfile

import pytest

from app.services.document_validation import (
    InvalidDocumentError,
    validate_document,
)


def make_docx() -> bytes:
    """Create a minimal DOCX-like archive for validation tests."""

    buffer = BytesIO()

    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "[Content_Types].xml",
            """<?xml version="1.0" encoding="UTF-8"?>
            <Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
                <Default Extension="xml" ContentType="application/xml"/>
            </Types>""",
        )

        archive.writestr(
            "word/document.xml",
            """<?xml version="1.0" encoding="UTF-8"?>
            <document xmlns="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
                <body/>
            </document>""",
        )

    return buffer.getvalue()


def test_valid_pdf():
    source = BytesIO(b"%PDF-1.7\nexample PDF content")

    result = validate_document(
        source,
        "report.pdf",
        "application/pdf",
    )

    assert result == "application/pdf"
    assert source.tell() == 0


def test_invalid_pdf_signature():
    with pytest.raises(InvalidDocumentError):
        validate_document(
            BytesIO(b"this is not a PDF"),
            "report.pdf",
            "application/pdf",
        )


def test_valid_csv():
    source = BytesIO(b"name,age\nAlice,25\nBob,30\n")

    result = validate_document(
        source,
        "users.csv",
        "text/csv",
    )

    assert result == "text/csv"


def test_invalid_csv_encoding():
    with pytest.raises(InvalidDocumentError):
        validate_document(
            BytesIO(b"\xff\xfe\x00\x00"),
            "users.csv",
            "text/csv",
        )


def test_empty_csv():
    with pytest.raises(InvalidDocumentError):
        validate_document(
            BytesIO(b""),
            "users.csv",
            "text/csv",
        )


def test_csv_with_binary_null_bytes():
    with pytest.raises(InvalidDocumentError):
        validate_document(
            BytesIO(b"name\x00,age\nAlice,25"),
            "users.csv",
            "text/csv",
        )


def test_valid_docx():
    source = BytesIO(make_docx())

    result = validate_document(
        source,
        "report.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    assert result.endswith("wordprocessingml.document")


def test_invalid_docx_archive():
    with pytest.raises(InvalidDocumentError):
        validate_document(
            BytesIO(b"not a zip archive"),
            "report.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )


def test_docx_missing_required_files():
    buffer = BytesIO()

    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("random.txt", "not a Word document")

    with pytest.raises(InvalidDocumentError):
        validate_document(
            BytesIO(buffer.getvalue()),
            "report.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )


def test_reject_mismatched_mime_type():
    with pytest.raises(InvalidDocumentError):
        validate_document(
            BytesIO(b"%PDF-1.7\ncontent"),
            "report.pdf",
            "text/plain",
        )


def test_reject_unsupported_extension():
    with pytest.raises(InvalidDocumentError):
        validate_document(
            BytesIO(b"content"),
            "report.exe",
            "application/octet-stream",
        )
