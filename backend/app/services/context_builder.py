
from dataclasses import dataclass
from uuid import UUID

from app.services.retrieval_service import SearchResult


@dataclass(frozen=True)
class ContextSource:
    source_id: str
    document_id: UUID
    filename: str
    chunk_index: int
    page_number: int | None
    similarity: float


@dataclass(frozen=True)
class BuiltContext:
    context: str
    sources: list[ContextSource]
    included_chunks: int
    skipped_chunks: int


def build_context(
    results: list[SearchResult],
    max_chars: int = 12_000,
) -> BuiltContext:
    """
    Build a bounded, source-aware context from semantic search results.

    Results are expected to be ordered by relevance.
    Duplicate document chunks are ignored.
    Chunks that exceed the remaining character budget are skipped.
    """

    if not isinstance(max_chars, int) or isinstance(max_chars, bool):
        raise ValueError("max_chars must be an integer.")

    if max_chars < 1:
        raise ValueError("max_chars must be greater than zero.")

    sections: list[str] = []
    sources: list[ContextSource] = []
    seen_chunks: set[tuple[UUID, int]] = set()

    used_chars = 0
    skipped_chunks = 0

    for result in results:
        chunk_key = (result.document_id, result.chunk_index)

        if chunk_key in seen_chunks:
            continue

        seen_chunks.add(chunk_key)

        source_id = f"S{len(sources) + 1}"

        page_info = (
            str(result.page_number)
            if result.page_number is not None
            else "Unknown"
        )

        header = (
            f"[{source_id}] "
            f"Document: {result.filename}\n"
            f"Chunk: {result.chunk_index}\n"
            f"Page: {page_info}\n"
            f"Similarity: {result.similarity:.4f}\n"
            f"Content:\n"
        )

        section = f"{header}{result.content.strip()}"
        separator = "\n\n"

        additional_chars = len(section)
        if sections:
            additional_chars += len(separator)

        if used_chars + additional_chars > max_chars:
            skipped_chunks += 1
            continue

        sections.append(section)
        used_chars += additional_chars

        sources.append(
            ContextSource(
                source_id=source_id,
                document_id=result.document_id,
                filename=result.filename,
                chunk_index=result.chunk_index,
                page_number=result.page_number,
                similarity=result.similarity,
            )
        )

    return BuiltContext(
        context="\n\n".join(sections),
        sources=sources,
        included_chunks=len(sources),
        skipped_chunks=skipped_chunks,
    )
