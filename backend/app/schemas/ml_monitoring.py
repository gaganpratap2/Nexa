
from datetime import date
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class MLPredictionMonitoringResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    organization_id: UUID

    start_date: date | None
    end_date: date | None

    total_predictions: int = Field(ge=0)
    successful_predictions: int = Field(ge=0)
    failed_predictions: int = Field(ge=0)

    success_rate: float = Field(ge=0, le=100)
    failure_rate: float = Field(ge=0, le=100)

    average_latency_ms: float | None = Field(default=None, ge=0)
    p95_latency_ms: float | None = Field(default=None, ge=0)
