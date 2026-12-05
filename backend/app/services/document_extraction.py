import csv
import io

from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

@dataclass(frozen = True)
class ExtractedPage:
    """
    Represents extracted text from a document page or section.
    """
    page_number : int | None
    content : str 

def extract_pdf(file_path : Path) -> list[ExtractedPage]:
    """Extract text from a PDF, preserving page numbers."""

    reader = PdfReader(str(file_path))

    extracted_pages = []

    for page_number , page in enumerate(reader.pages , start= 1):
        content = page.extract_text() or ""

        content = content.strip()

        if content :
            extracted_pages.append(
                ExtractedPage(
                    page_number=page_number,
                    content=content,
                )
            )

    return extracted_pages


def extract_csv(file_path : Path) -> list[ExtractedPage]:
    """Extract CSV rows and convert them into readable text."""

    text = file_path.read_text(encoding="utf-8-sig")   #read_text() --> Reads the entire file and returns its contents as a string.

    reader = csv.reader(io.StringIO(text))   
    #io.StringIO() makes that string behave like a file.
    #csv.reader() -> This reads CSV data and converts each row into a Python list.
    rows = []

    for row in reader :
        cleaned_row = [cell.strip() for cell in row]

        if any(cleaned_row):
            rows.append(" | ".join(cleaned_row))

    content = "\n".join(rows).strip()

    if not content:
        return []

    return [
        ExtractedPage(
            page_number=None,
            content=content,
        )
    ]


def extract_docx(file_path: Path) -> list[ExtractedPage]:
    """Extract paragraphs and tables from a DOCX document."""

    document =  DocxDocument(str(file_path))

    sections = []

    for paragraph in document.paragraphs:
        content = paragraph.text.strip()

        if content:
            sections.append(content)

    for table in document.tables:
        for row in table.rows:
            cells = [
                cell.text.strip()
                for cell in row.cells
            ]

            if any(cells):
                sections.append(" | ".join(cells))

    content = "\n".join(sections).strip()

    if not content :
        return []

    return [
        ExtractedPage(
            page_number=None,
            content=content
        )
    ]



def extract_document_text(file_path: Path) -> list[ExtractedPage]:
    """
    Select the appropriate extractor based on file extension.
    """

    extension = file_path.suffix.lower()

    extractors = {
        ".pdf": extract_pdf,
        ".csv": extract_csv,
        ".docx": extract_docx,
    }

    extractor = extractors.get(extension)

    if extractor is None:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )

    return extractor(file_path)




#  limitations at this stage:
# - Scanned PDFs need OCR, which we haven't implemented.
# - CSV extraction currently reads the complete file into memory; we'll improve large-file handling before production.
# - DOCX page numbers aren't reliable, so they're intentionally None.
# - Extraction errors will be handled by the processing pipeline later.