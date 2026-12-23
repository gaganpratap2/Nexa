
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class MLPredictionRequest(BaseModel):
    training_job_id: UUID

    records: list[dict[str, Any]] = Field(
        min_length=1,
        max_length=1000,
    )


class MLPredictionResponse(BaseModel):
    training_job_id: UUID
    model_name: str
    model_version: str
    prediction_count: int
    predictions: list[Any]
    classes: list[Any] | None
    probabilities: list[list[float]] | None
    