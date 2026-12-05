from dataclasses import dataclass
from app.services.document_extraction import ExtractedPage

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150

@dataclass(frozen=True)
class TextChunk:
    """
    Represents one chunk of extracted document text.
    """

    chunk_index: int
    content: str
    page_number: int | None


def _split_text(text:str , chunk_size: int , chunk_overlap: int) -> list[str]:
    """
    Split text into overlapping chunks. Attempts to split at whitespace boundaries to avoid unnecessarily breaking words.
    """

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0
    text_lenght = len(text)

    while start < text_lenght:
        end = min(start + chunk_size , text_lenght)

        if end < text_lenght:
            min_boundary = start + chunk_size // 2

            boundary = max(
                text.rfind(" ", min_boundary, end),
                text.rfind("\n", min_boundary, end),
                text.rfind("\t", min_boundary, end), 
            )

            if boundary > start :
                end = boundary

        content = text[start:end].strip()

        if content:
            chunks.append(content)

        if end >= text_lenght:
            break

        next_start = end - chunk_overlap

        if next_start <= start:
            raise RuntimeError(
                "Chunking failed to make forward progress"
            )

        start = next_start

    return chunks


def chunk_extracted_pages(pages:list[ExtractedPage] , chunk_size: int = DEFAULT_CHUNK_SIZE , chunk_overlap:int = DEFAULT_CHUNK_OVERLAP) -> list[TextChunk]:

    """
    Convert extracted document pages into indexed text chunks. Chunk indexes are global across the document. Page numbers are preserved from extraction.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero")

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller than chunk size"
        )

    result = []

    for page in pages:
        page_chunk = _split_text(
            text = page.content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for content in page_chunk:
            result.append(
                TextChunk(
                    chunk_index=len(result),
                    content=content,
                    page_number=page.page_number,
                )
            )

    return result

