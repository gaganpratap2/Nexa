
import csv
import io
import zipfile
from pathlib import Path
from typing import BinaryIO
from xml.etree import ElementTree

from app.services.document_storage import ALLOWED_EXTENSIONS


MAX_DOCX_ENTRIES = 1000
MAX_DOCX_UNCOMPRESSED_SIZE = 100 * 1024 * 1024
MAX_DOCX_XML_SIZE = 5 * 1024 * 1024
MAX_COMPRESSION_RATIO = 100


EXPECTED_CONTENT_TYPES = {
    ".pdf": {
        "application/pdf",
        "application/octet-stream",
    },
    ".csv": {
        "text/csv",
        "text/plain",
        "application/csv",
        "application/vnd.ms-excel",
        "application/octet-stream",
    },
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/octet-stream",
    },
}


class InvalidDocumentError(Exception):
    """Raised when uploaded content is not a valid supported document."""


def validate_document(
    source: BinaryIO,
    filename: str,
    content_type: str | None,
) -> str:
    """
    Validate a document's extension, MIME type, and actual contents.

    Returns the canonical MIME type for the validated file.
    """

    extension = Path(filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise InvalidDocumentError("Unsupported file extension.")

    supplied_type = (content_type or "").split(";")[0].strip().lower()

    if supplied_type not in EXPECTED_CONTENT_TYPES[extension]:
        raise InvalidDocumentError("Unsupported or mismatched MIME type.")

    source.seek(0)

    try:
        if extension == ".pdf":
            _validate_pdf(source)
            return "application/pdf"

        if extension == ".csv":
            _validate_csv(source)
            return "text/csv"

        if extension == ".docx":
            _validate_docx(source)
            return (
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            )

        raise InvalidDocumentError("Unsupported document type.")

    finally:
        source.seek(0)


def _validate_pdf(source: BinaryIO) -> None:
    header = source.read(1024)

    if not header.startswith(b"%PDF-"):
        raise InvalidDocumentError("Invalid PDF file signature.")


def _validate_csv(source: BinaryIO) -> None:
    content = source.read()

    if not content:
        raise InvalidDocumentError("CSV file cannot be empty.")

    if b"\x00" in content:
        raise InvalidDocumentError("CSV contains binary data.")

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidDocumentError(
            "CSV must use UTF-8 encoding."
        ) from exc

    try:
        rows = csv.reader(io.StringIO(text, newline=""))
        first_row = next(rows, None)

        if first_row is None or not any(cell.strip() for cell in first_row):
            raise InvalidDocumentError("CSV contains no usable data.")

        # Parse the remaining rows to detect malformed CSV quoting.
        for _ in rows:
            pass

    except csv.Error as exc:
        raise InvalidDocumentError("Malformed CSV document.") from exc


def _validate_docx(source: BinaryIO) -> None:
    try:
        source.seek(0)

        with zipfile.ZipFile(source) as archive:
            entries = archive.infolist()

            if len(entries) > MAX_DOCX_ENTRIES:
                raise InvalidDocumentError(
                    "DOCX contains too many archive entries."
                )

            names = [entry.filename for entry in entries]

            if len(names) != len(set(names)):
                raise InvalidDocumentError(
                    "DOCX contains duplicate archive entries."
                )

            required_files = {
                "[Content_Types].xml",
                "word/document.xml",
            }

            if not required_files.issubset(set(names)):
                raise InvalidDocumentError(
                    "Invalid DOCX document structure."
                )

            total_uncompressed = 0

            for entry in entries:
                if entry.flag_bits & 0x1:
                    raise InvalidDocumentError(
                        "Encrypted DOCX files are not supported."
                    )

                total_uncompressed += entry.file_size

                if total_uncompressed > MAX_DOCX_UNCOMPRESSED_SIZE:
                    raise InvalidDocumentError(
                        "DOCX expands beyond the allowed size."
                    )

                if entry.file_size > 0 and entry.compress_size == 0:
                    raise InvalidDocumentError(
                        "Invalid DOCX compression metadata."
                    )

                if entry.compress_size > 0:
                    ratio = entry.file_size / entry.compress_size

                    if ratio > MAX_COMPRESSION_RATIO:
                        raise InvalidDocumentError(
                            "DOCX compression ratio is too high."
                        )

            content_types_info = archive.getinfo("[Content_Types].xml")
            document_info = archive.getinfo("word/document.xml")

            if (
                content_types_info.file_size > MAX_DOCX_XML_SIZE
                or document_info.file_size > MAX_DOCX_XML_SIZE
            ):
                raise InvalidDocumentError(
                    "DOCX XML content exceeds the allowed size."
                )

            content_types_xml = archive.read("[Content_Types].xml")
            document_xml = archive.read("word/document.xml")

            content_types_root = ElementTree.fromstring(content_types_xml)
            document_root = ElementTree.fromstring(document_xml)

            if not content_types_root.tag.endswith("Types"):
                raise InvalidDocumentError(
                    "Invalid DOCX content types."
                )

            if not document_root.tag.endswith("document"):
                raise InvalidDocumentError(
                    "Invalid Word document XML."
                )

    except InvalidDocumentError:
        raise

    except (
        zipfile.BadZipFile,
        KeyError,
        ElementTree.ParseError,
        OSError,
        ValueError,
    ) as exc:
        raise InvalidDocumentError(
            "Invalid or corrupted DOCX document."
        ) from exc
