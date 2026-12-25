
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.ask import AskResponse


class AIWorkflowAPIRequest(BaseModel):
    """Request contract for the unified NEXA AI workflow."""

    include_rag: bool = True

    query: str | None = Field(
        default=None,
        min_length=1,
        max_length=2000,
    )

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

    training_job_id: UUID | None = None

    records: list[dict[str, Any]] | None = Field(
        default=None,
        min_length=1,
        max_length=1000,
    )

    @model_validator(mode="after")
    def validate_workflow(self):
        if self.include_rag:
            if not self.query or not self.query.strip():
                raise ValueError(
                    "A non-empty query is required when RAG is enabled."
                )

        has_training_job = self.training_job_id is not None
        has_records = self.records is not None

        if has_training_job != has_records:
            raise ValueError(
                "training_job_id and records must be provided together."
            )

        if not self.include_rag and not has_training_job:
            raise ValueError(
                "At least one AI capability must be enabled."
            )

        return self


class AIWorkflowAPIResponse(BaseModel):
    """Unified response containing optional RAG and ML results."""

    rag: AskResponse | None = None

    prediction: dict[str, Any] | None = None

    model_config = ConfigDict(from_attributes=True)
