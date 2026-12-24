
import logging
from uuid import UUID, uuid4

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.ml_retraining_policy import MLRetrainingPolicy
from app.schemas.ml_retraining import MLRetrainingPolicyUpsertRequest
from app.schemas.ml_training import MLTrainingJobCreateRequest


logger = logging.getLogger(__name__)

CSV_CONTENT_TYPES = {
    "text/csv",
    "application/csv",
    "application/vnd.ms-excel",
}


class RetrainingPolicyError(Exception):
    """Base exception for retraining policy operations."""


class RetrainingDatasetNotFound(RetrainingPolicyError):
    pass


class RetrainingDatasetNotReady(RetrainingPolicyError):
    pass


class UnsupportedRetrainingDataset(RetrainingPolicyError):
    pass


class InvalidTrainingConfiguration(RetrainingPolicyError):
    pass


def _validate_dataset(
    db: Session,
    organization_id: UUID,
    document_id: UUID,
) -> Document:
    document = db.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.organization_id == organization_id,
        )
    )

    if document is None:
        raise RetrainingDatasetNotFound(
            "Dataset document not found."
        )

    if document.status != "completed":
        raise RetrainingDatasetNotReady(
            "Dataset document processing is not complete."
        )

    if not document.filename.lower().endswith(".csv"):
        raise UnsupportedRetrainingDataset(
            "Only CSV documents can be used for ML retraining."
        )

    if document.content_type not in CSV_CONTENT_TYPES:
        raise UnsupportedRetrainingDataset(
            "Unsupported CSV content type."
        )

    return document


def _validate_training_config(
    dataset_document_id: UUID,
    training_config: dict,
) -> dict:
    if not isinstance(training_config, dict):
        raise InvalidTrainingConfiguration(
            "Training configuration must be an object."
        )

    if "dataset_document_id" in training_config:
        raise InvalidTrainingConfiguration(
            "Dataset document ID must be configured separately."
        )

    try:
        validated = MLTrainingJobCreateRequest.model_validate(
            {
                "dataset_document_id": dataset_document_id,
                **training_config,
            }
        )
    except ValidationError as exc:
        raise InvalidTrainingConfiguration(
            "Training configuration is invalid."
        ) from exc

    return validated.model_dump(
        mode="json",
        exclude={"dataset_document_id"},
        exclude_none=True,
    )


def upsert_retraining_policy(
    db: Session,
    organization_id: UUID,
    user_id: UUID,
    payload: MLRetrainingPolicyUpsertRequest,
) -> MLRetrainingPolicy:
    """
    Create or update the single retraining policy for an organization.

    The caller owns the transaction and must commit or roll it back.
    """

    document = _validate_dataset(
        db=db,
        organization_id=organization_id,
        document_id=payload.dataset_document_id,
    )

    training_config = _validate_training_config(
        dataset_document_id=document.id,
        training_config=payload.training_config,
    )

    policy = db.scalar(
        select(MLRetrainingPolicy)
        .where(
            MLRetrainingPolicy.organization_id == organization_id
        )
        .with_for_update()
    )

    if policy is None:
        policy = MLRetrainingPolicy(
            id=uuid4(),
            organization_id=organization_id,
            created_by=user_id,
            dataset_document_id=document.id,
            enabled=payload.enabled,
            config_json=training_config,
            max_model_age_days=payload.max_model_age_days,
            min_prediction_count=payload.min_prediction_count,
            max_failure_rate_percent=payload.max_failure_rate_percent,
            cooldown_hours=payload.cooldown_hours,
        )
        db.add(policy)
    else:
        policy.dataset_document_id = document.id
        policy.enabled = payload.enabled
        policy.config_json = training_config
        policy.max_model_age_days = payload.max_model_age_days
        policy.min_prediction_count = payload.min_prediction_count
        policy.max_failure_rate_percent = (
            payload.max_failure_rate_percent
        )
        policy.cooldown_hours = payload.cooldown_hours

        # Preserve last_evaluated_at and last_triggered_at.
        # Changing a policy must not bypass its cooldown.

    db.flush()
    return policy


def get_retraining_policy(
    db: Session,
    organization_id: UUID,
) -> MLRetrainingPolicy | None:
    return db.scalar(
        select(MLRetrainingPolicy).where(
            MLRetrainingPolicy.organization_id == organization_id
        )
    )
