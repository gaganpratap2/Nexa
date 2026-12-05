
import csv

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from docx import Document as DocxDocument

import app.services.document_extraction as extraction

from app.services.document_extraction import (
    ExtractedPage,
    extract_csv,
    extract_docx,
    extract_document_text,
    extract_pdf,
)


def test_extract_csv_successfully(tmp_path: Path):
    file_path = tmp_path / "sample.csv"

    file_path.write_text(
        "name,age\nAlice,25\nBob,30\n",
        encoding="utf-8",
    )

    result = extract_csv(file_path)

    assert len(result) == 1
    assert result[0].page_number is None
    assert "name | age" in result[0].content
    assert "Alice | 25" in result[0].content
    assert "Bob | 30" in result[0].content


def test_extract_csv_with_utf8_bom(tmp_path: Path):
    file_path = tmp_path / "sample.csv"

    file_path.write_text(
        "\ufeffname,age\nAlice,25",
        encoding="utf-8",
    )

    result = extract_csv(file_path)

    assert "name | age" in result[0].content


def test_extract_empty_csv(tmp_path: Path):
    file_path = tmp_path / "empty.csv"
    file_path.write_text("", encoding="utf-8")

    result = extract_csv(file_path)

    assert result == []


def test_extract_docx_paragraphs(tmp_path: Path):
    file_path = tmp_path / "sample.docx"

    document = DocxDocument()
    document.add_paragraph("Introduction")
    document.add_paragraph("Machine Learning")
    document.save(file_path)

    result = extract_docx(file_path)

    assert len(result) == 1
    assert result[0].page_number is None
    assert "Introduction" in result[0].content
    assert "Machine Learning" in result[0].content


def test_extract_docx_tables(tmp_path: Path):
    file_path = tmp_path / "table.docx"

    document = DocxDocument()

    table = document.add_table(
        rows=2,
        cols=2,
    )

    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Age"
    table.cell(1, 0).text = "Alice"
    table.cell(1, 1).text = "25"

    document.save(file_path)

    result = extract_docx(file_path)

    assert "Name | Age" in result[0].content
    assert "Alice | 25" in result[0].content


def test_extract_empty_docx(tmp_path: Path):
    file_path = tmp_path / "empty.docx"

    document = DocxDocument()
    document.save(file_path)

    result = extract_docx(file_path)

    assert result == []


def test_extract_pdf_preserves_page_numbers(
    tmp_path: Path,
    monkeypatch,
):
    file_path = tmp_path / "sample.pdf"
    file_path.write_bytes(b"fake-pdf")

    page_one = MagicMock()
    page_one.extract_text.return_value = "First page"

    page_two = MagicMock()
    page_two.extract_text.return_value = "Second page"

    empty_page = MagicMock()
    empty_page.extract_text.return_value = ""

    reader = MagicMock()
    reader.pages = [
        page_one,
        empty_page,
        page_two,
    ]

    monkeypatch.setattr(
        extraction,
        "PdfReader",
        lambda path: reader,
    )

    result = extract_pdf(file_path)

    assert len(result) == 2

    assert result[0] == ExtractedPage(
        page_number=1,
        content="First page",
    )

    assert result[1] == ExtractedPage(
        page_number=3,
        content="Second page",
    )


def test_dispatcher_selects_csv_extractor(tmp_path: Path):
    file_path = tmp_path / "sample.csv"

    file_path.write_text(
        "name,age\nAlice,25",
        encoding="utf-8",
    )

    result = extract_document_text(file_path)

    assert len(result) == 1
    assert "Alice | 25" in result[0].content


def test_dispatcher_rejects_unsupported_extension(
    tmp_path: Path,
):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="Unsupported document format",
    ):
        extract_document_text(file_path)


def test_extraction_error_is_propagated(
    tmp_path: Path,
    monkeypatch,
):
    file_path = tmp_path / "broken.csv"
    file_path.write_text("name,age", encoding="utf-8")

    def failing_extractor(path):
        raise RuntimeError("Extraction failed")

    monkeypatch.setattr(
        extraction,
        "extract_csv",
        failing_extractor,
    )

    with pytest.raises(
        RuntimeError,
        match="Extraction failed",
    ):
        extract_document_text(file_path)
