
from datetime import datetime
from uuid import UUID
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MLRetrainingPolicyUpsertRequest(BaseModel):
    dataset_document_id: UUID

    enabled: bool = True

    # At least one trigger must be configured.
    max_model_age_days: int | None = Field(
        default=None, gt=0, le=3650
    )
    min_prediction_count: int | None = Field(
        default=None, gt=0, le=100_000_000
    )
    max_failure_rate_percent: float | None = Field(
        default=None, ge=0.0, le=100.0
    )

    cooldown_hours: int = Field(
        default=24, ge=0, le=8760
    )

    # Validated against the existing ML training request schema
    # before the policy is persisted.
    training_config: dict[str, Any] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def require_at_least_one_trigger(self):
        if (
            self.max_model_age_days is None
            and self.min_prediction_count is None
            and self.max_failure_rate_percent is None
        ):
            raise ValueError(
                "At least one retraining trigger must be configured."
            )

        return self


class MLRetrainingPolicyResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    organization_id: UUID
    dataset_document_id: UUID
    created_by: UUID
    enabled: bool
    config_json: dict[str, Any]

    max_model_age_days: int | None
    min_prediction_count: int | None
    max_failure_rate_percent: float | None
    cooldown_hours: int

    last_evaluated_at: datetime | None
    last_triggered_at: datetime | None
    last_trigger_reason: str | None
    last_error: str | None

    created_at: datetime
    updated_at: datetime
