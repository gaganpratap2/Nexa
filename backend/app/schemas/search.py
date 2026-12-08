
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)

    min_similarity: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Search query must not be empty.")

        return value


class SearchResultResponse(BaseModel):
    document_id: UUID
    filename: str
    chunk_index: int
    content: str
    page_number: int | None
    similarity: float

    model_config = ConfigDict(from_attributes=True)


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultResponse]
