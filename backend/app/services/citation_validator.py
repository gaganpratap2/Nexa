
import re
from dataclasses import dataclass

from app.services.context_builder import ContextSource


CITATION_PATTERN = re.compile(r"\[(S\d+)\]")


@dataclass(frozen=True)
class CitationValidation:
    is_valid: bool
    cited_source_ids: list[str]
    invalid_source_ids: list[str]
    missing_citations: bool


def validate_citations(
    answer: str,
    sources: list[ContextSource],
) -> CitationValidation:
    """
    Validate source citations in an LLM-generated answer.

    A citation is valid only when its source ID exists in the
    retrieved source list.

    If sources are available, at least one valid citation must
    appear in the answer.
    """

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer must not be empty.")

    if not isinstance(sources, list):
        raise ValueError("Sources must be a list.")

    valid_source_ids = set()

    for source in sources:
        source_id = source.source_id

        if not isinstance(source_id, str) or not source_id:
            raise ValueError("Every source must have a valid source ID.")

        if source_id in valid_source_ids:
            raise ValueError(f"Duplicate source ID: {source_id}")

        valid_source_ids.add(source_id)

    matches = CITATION_PATTERN.findall(answer)

    # Preserve citation order while removing duplicates.
    cited_source_ids = list(dict.fromkeys(matches))

    invalid_source_ids = [
        source_id
        for source_id in cited_source_ids
        if source_id not in valid_source_ids
    ]

    missing_citations = bool(valid_source_ids) and not cited_source_ids

    is_valid = (
        not invalid_source_ids
        and not missing_citations
    )

    return CitationValidation(
        is_valid=is_valid,
        cited_source_ids=cited_source_ids,
        invalid_source_ids=invalid_source_ids,
        missing_citations=missing_citations,
    )
