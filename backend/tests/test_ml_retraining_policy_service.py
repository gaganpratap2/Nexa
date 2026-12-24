
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.exc import SQLAlchemyError

from app.models.ml_retraining_policy import MLRetrainingPolicy
from app.schemas.ml_retraining import MLRetrainingPolicyUpsertRequest
from app.services.ml_retraining_policy_service import (
    InvalidTrainingConfiguration,
    RetrainingDatasetNotFound,
    RetrainingDatasetNotReady,
    UnsupportedRetrainingDataset,
    _validate_training_config,
    get_retraining_policy,
    upsert_retraining_policy,
)


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def make_document(
    organization_id,
    status="completed",
    filename="dataset.csv",
    content_type="text/csv",
):
    return SimpleNamespace(
        id=uuid4(),
        organization_id=organization_id,
        status=status,
        filename=filename,
        content_type=content_type,
    )


def valid_training_config():
    return {
        "target_column": "target",
        "test_size": 0.2,
        "random_state": 42,
        "max_iter": 1000,
        "required_columns": ["feature_a"],
        "max_missing_fraction": 0.5,
        "reject_duplicates": False,
    }


def valid_policy_payload(document_id, **overrides):
    data = {
        "dataset_document_id": document_id,
        "enabled": True,
        "max_model_age_days": 30,
        "min_prediction_count": None,
        "max_failure_rate_percent": None,
        "cooldown_hours": 24,
        "training_config": valid_training_config(),
    }

    data.update(overrides)

    return MLRetrainingPolicyUpsertRequest.model_validate(data)


# ---------------------------------------------------------
# Training configuration validation
# ---------------------------------------------------------

def test_valid_training_configuration_is_normalized():
    document_id = uuid4()

    result = _validate_training_config(
        dataset_document_id=document_id,
        training_config=valid_training_config(),
    )

    assert result["target_column"] == "target"
    assert result["test_size"] == 0.2
    assert result["random_state"] == 42
    assert result["max_iter"] == 1000

    # Dataset ID is stored separately on the policy.
    assert "dataset_document_id" not in result


def test_training_configuration_rejects_dataset_id():
    with pytest.raises(InvalidTrainingConfiguration):
        _validate_training_config(
            dataset_document_id=uuid4(),
            training_config={
                **valid_training_config(),
                "dataset_document_id": str(uuid4()),
            },
        )


@pytest.mark.parametrize(
    "invalid_config",
    [
        {},
        {"target_column": ""},
        {"target_column": "target", "test_size": 1.0},
        {"target_column": "target", "max_iter": 0},
        {"target_column": "target", "random_state": -1},
        {"target_column": "target", "max_missing_fraction": 2.0},
    ],
)
def test_invalid_training_configuration_is_rejected(
    invalid_config,
):
    with pytest.raises(InvalidTrainingConfiguration):
        _validate_training_config(
            dataset_document_id=uuid4(),
            training_config=invalid_config,
        )


def test_non_dictionary_training_configuration_is_rejected():
    with pytest.raises(InvalidTrainingConfiguration):
        _validate_training_config(
            dataset_document_id=uuid4(),
            training_config=None,
        )


# ---------------------------------------------------------
# Dataset validation through policy creation
# ---------------------------------------------------------

def test_missing_or_cross_organization_dataset_is_rejected():
    db = MagicMock()
    db.scalar.return_value = None

    organization_id = uuid4()

    payload = valid_policy_payload(uuid4())

    with pytest.raises(RetrainingDatasetNotFound):
        upsert_retraining_policy(
            db=db,
            organization_id=organization_id,
            user_id=uuid4(),
            payload=payload,
        )

    # Policy lookup and insertion must not happen.
    db.scalar.assert_called_once()
    db.add.assert_not_called()
    db.flush.assert_not_called()


@pytest.mark.parametrize(
    "document_status",
    ["pending", "processing", "failed"],
)
def test_unprocessed_dataset_is_rejected(document_status):
    db = MagicMock()

    organization_id = uuid4()
    document = make_document(
        organization_id,
        status=document_status,
    )

    db.scalar.return_value = document

    payload = valid_policy_payload(document.id)

    with pytest.raises(RetrainingDatasetNotReady):
        upsert_retraining_policy(
            db=db,
            organization_id=organization_id,
            user_id=uuid4(),
            payload=payload,
        )

    db.scalar.assert_called_once()
    db.add.assert_not_called()
    db.flush.assert_not_called()


@pytest.mark.parametrize(
    "filename,content_type",
    [
        ("report.pdf", "application/pdf"),
        ("dataset.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        ("dataset.csv", "application/octet-stream"),
    ],
)
def test_unsupported_dataset_is_rejected(
    filename,
    content_type,
):
    db = MagicMock()

    organization_id = uuid4()

    document = make_document(
        organization_id,
        filename=filename,
        content_type=content_type,
    )

    db.scalar.return_value = document

    payload = valid_policy_payload(document.id)

    with pytest.raises(UnsupportedRetrainingDataset):
        upsert_retraining_policy(
            db=db,
            organization_id=organization_id,
            user_id=uuid4(),
            payload=payload,
        )

    db.add.assert_not_called()
    db.flush.assert_not_called()


# ---------------------------------------------------------
# Policy creation
# ---------------------------------------------------------

def test_policy_is_created_with_correct_values():
    db = MagicMock()

    organization_id = uuid4()
    user_id = uuid4()

    document = make_document(organization_id)

    # First scalar call validates the dataset.
    # Second scalar call finds no existing policy.
    db.scalar.side_effect = [document, None]

    payload = valid_policy_payload(
        document.id,
        max_model_age_days=45,
        min_prediction_count=500,
        max_failure_rate_percent=10.5,
        cooldown_hours=48,
    )

    result = upsert_retraining_policy(
        db=db,
        organization_id=organization_id,
        user_id=user_id,
        payload=payload,
    )

    assert isinstance(result, MLRetrainingPolicy)

    assert result.organization_id == organization_id
    assert result.created_by == user_id
    assert result.dataset_document_id == document.id

    assert result.enabled is True
    assert result.max_model_age_days == 45
    assert result.min_prediction_count == 500
    assert result.max_failure_rate_percent == 10.5
    assert result.cooldown_hours == 48

    assert result.config_json["target_column"] == "target"
    assert "dataset_document_id" not in result.config_json

    db.add.assert_called_once_with(result)
    db.flush.assert_called_once()

    # Service must not commit. Transaction belongs to caller.
    db.commit.assert_not_called()
    db.rollback.assert_not_called()


def test_disabled_policy_can_be_created():
    db = MagicMock()

    organization_id = uuid4()
    user_id = uuid4()

    document = make_document(organization_id)
    db.scalar.side_effect = [document, None]

    payload = valid_policy_payload(
        document.id,
        enabled=False,
    )

    result = upsert_retraining_policy(
        db=db,
        organization_id=organization_id,
        user_id=user_id,
        payload=payload,
    )

    assert result.enabled is False
    db.add.assert_called_once_with(result)
    db.flush.assert_called_once()


# ---------------------------------------------------------
# Policy update
# ---------------------------------------------------------

def test_existing_policy_is_updated():
    db = MagicMock()

    organization_id = uuid4()
    user_id = uuid4()

    document = make_document(organization_id)

    original_created_at = datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )
    original_evaluated_at = datetime(
        2026, 12, 1, tzinfo=timezone.utc
    )
    original_triggered_at = datetime(
        2026, 12, 10, tzinfo=timezone.utc
    )

    policy = MLRetrainingPolicy(
        id=uuid4(),
        organization_id=organization_id,
        dataset_document_id=uuid4(),
        created_by=user_id,
        enabled=True,
        config_json={"target_column": "old_target"},
        max_model_age_days=30,
        min_prediction_count=None,
        max_failure_rate_percent=None,
        cooldown_hours=24,
    )

    policy.created_at = original_created_at
    policy.last_evaluated_at = original_evaluated_at
    policy.last_triggered_at = original_triggered_at
    policy.last_trigger_reason = "model_age"
    policy.last_error = None

    db.scalar.side_effect = [document, policy]

    payload = valid_policy_payload(
        document.id,
        enabled=False,
        max_model_age_days=60,
        min_prediction_count=1000,
        cooldown_hours=72,
    )

    result = upsert_retraining_policy(
        db=db,
        organization_id=organization_id,
        user_id=uuid4(),
        payload=payload,
    )

    assert result is policy

    assert result.dataset_document_id == document.id
    assert result.enabled is False
    assert result.max_model_age_days == 60
    assert result.min_prediction_count == 1000
    assert result.cooldown_hours == 72

    assert result.config_json["target_column"] == "target"

    # Original creator remains unchanged.
    assert result.created_by == user_id

    # Policy update must not bypass cooldown or erase evaluation history.
    assert result.created_at == original_created_at
    assert result.last_evaluated_at == original_evaluated_at
    assert result.last_triggered_at == original_triggered_at
    assert result.last_trigger_reason == "model_age"

    # Existing object is updated; no new row is added.
    db.add.assert_not_called()
    db.flush.assert_called_once()

    db.commit.assert_not_called()
    db.rollback.assert_not_called()


# ---------------------------------------------------------
# Database errors and retrieval
# ---------------------------------------------------------

def test_flush_error_is_propagated_to_caller():
    db = MagicMock()

    organization_id = uuid4()
    document = make_document(organization_id)

    db.scalar.side_effect = [document, None]

    db.flush.side_effect = SQLAlchemyError(
        "Simulated flush failure"
    )

    payload = valid_policy_payload(document.id)

    with pytest.raises(SQLAlchemyError):
        upsert_retraining_policy(
            db=db,
            organization_id=organization_id,
            user_id=uuid4(),
            payload=payload,
        )

    # Service deliberately does not own transaction rollback.
    db.commit.assert_not_called()
    db.rollback.assert_not_called()


def test_get_retraining_policy_returns_existing_policy():
    db = MagicMock()

    organization_id = uuid4()
    policy = SimpleNamespace(
        organization_id=organization_id,
    )

    db.scalar.return_value = policy

    result = get_retraining_policy(
        db=db,
        organization_id=organization_id,
    )

    assert result is policy
    db.scalar.assert_called_once()


def test_get_retraining_policy_returns_none_when_missing():
    db = MagicMock()
    db.scalar.return_value = None

    result = get_retraining_policy(
        db=db,
        organization_id=uuid4(),
    )

    assert result is None
    db.scalar.assert_called_once()
