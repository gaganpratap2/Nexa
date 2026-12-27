from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.ask import AskResponse
from app.schemas.ml_predictions import MLPredictionResponse


class AIWorkflowAPIRequest(BaseModel):
    """Validated request contract for the unified AI workflow API."""

    model_config = ConfigDict(extra="forbid")

    query: str | None = Field(
        default=None,
        min_length=1,
        max_length=20_000,
    )

    include_rag: bool = True

    top_k: int = Field(
        default=5,
        ge=1,
        le=100,
    )

    min_similarity: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    max_context_chars: int = Field(
        default=12_000,
        ge=1,
        le=100_000,
    )

    training_job_id: UUID | None = None

    records: list[dict[str, Any]] | None = Field(
        default=None,
        min_length=1,
        max_length=1000,
    )

    @model_validator(mode="after")
    def validate_workflow_configuration(self):
        if self.include_rag:
            if self.query is None or not self.query.strip():
                raise ValueError(
                    "A non-empty query is required when RAG is enabled."
                )

        if self.query is not None and not self.query.strip():
            raise ValueError("query cannot contain only whitespace.")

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
    """Combined response from enabled NEXA AI capabilities."""

    rag: AskResponse | None = None

    ml: MLPredictionResponse | None = None