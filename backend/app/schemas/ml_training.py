
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class QualityThresholdsRequest(BaseModel):
    min_accuracy: float = Field(default=0.8, ge=0.0, le=1.0)
    min_f1: float = Field(default=0.75, ge=0.0, le=1.0)
    min_recall: float = Field(default=0.7, ge=0.0, le=1.0)
    min_balanced_accuracy: float = Field(
        default=0.7, ge=0.0, le=1.0
    )


class MLTrainingJobCreateRequest(BaseModel):
    dataset_document_id: UUID
    target_column: str = Field(min_length=1, max_length=255)
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    random_state: int = Field(default=42, ge=0)
    max_iter: int = Field(default=1000, ge=1, le=10000)
    required_columns: list[str] | None = Field(
        default=None, max_length=500
    )
    max_missing_fraction: float = Field(
        default=0.5, ge=0.0, le=1.0
    )
    reject_duplicates: bool = False
    thresholds: QualityThresholdsRequest | None = None


class MLTrainingJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    organization_id: UUID
    created_by: UUID | None
    dataset_document_id: UUID
    status: str
    attempts: int
    dataset_version: str | None
    mlflow_run_id: str | None
    registered_model_name: str | None
    registered_model_version: str | None
    metrics_json: dict | None
    quality_gate_json: dict | None
    promoted: bool
    error_code: str | None
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    updated_at: datetime


class MLTrainingJobListResponse(BaseModel):
    items: list[MLTrainingJobResponse]
    total: int
    limit: int
    offset: int
