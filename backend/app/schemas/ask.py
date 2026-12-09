
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)

    min_similarity: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
    )

    max_context_chars: int = Field(
        default=12000,
        ge=1,
        le=50000,
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question must not be empty.")

        return value


class AskSourceResponse(BaseModel):
    source_id: str
    document_id: UUID
    filename: str
    chunk_index: int
    page_number: int | None
    similarity: float

    model_config = ConfigDict(from_attributes=True)


class CitationValidationResponse(BaseModel):
    is_valid: bool
    cited_source_ids: list[str]
    invalid_source_ids: list[str]
    missing_citations: bool

    model_config = ConfigDict(from_attributes=True)


class AskResponse(BaseModel):
    query: str
    answer: str
    sources: list[AskSourceResponse]

    retrieved_chunks: int
    included_chunks: int
    skipped_chunks: int

    citation_validation: CitationValidationResponse
