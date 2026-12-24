
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from app.services.ml_retraining_evaluator import (
    _evaluate_trigger_conditions,
    _get_prediction_statistics,
    _has_active_training_job,
    evaluate_ml_retraining_policies,
)


NOW = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)


def make_policy(**overrides):
    values = {
        "max_model_age_days": 30,
        "min_prediction_count": None,
        "max_failure_rate_percent": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_training(completed_at):
    return SimpleNamespace(completed_at=completed_at)


# ---------------------------------------------------------
# Model age
# ---------------------------------------------------------

def test_model_age_trigger_fires_when_threshold_reached():
    policy = make_policy(max_model_age_days=30)

    training = make_training(
        NOW - timedelta(days=31)
    )

    reasons = _evaluate_trigger_conditions(
        policy,
        training,
        0,
        0,
        0,
        NOW,
    )

    assert "model_age" in reasons


def test_model_age_trigger_does_not_fire_before_threshold():
    policy = make_policy(max_model_age_days=30)

    training = make_training(
        NOW - timedelta(days=29)
    )

    reasons = _evaluate_trigger_conditions(
        policy,
        training,
        0,
        0,
        0,
        NOW,
    )

    assert "model_age" not in reasons


def test_model_age_does_not_trigger_without_existing_model():
    policy = make_policy(max_model_age_days=30)

    reasons = _evaluate_trigger_conditions(
        policy,
        None,
        0,
        0,
        0,
        NOW,
    )

    assert reasons == []


# ---------------------------------------------------------
# Prediction volume
# ---------------------------------------------------------

def test_prediction_volume_trigger_fires_at_threshold():
    policy = make_policy(
        max_model_age_days=None,
        min_prediction_count=500,
    )

    reasons = _evaluate_trigger_conditions(
        policy,
        None,
        500,
        100,
        0,
        NOW,
    )

    assert reasons == ["prediction_volume"]


def test_prediction_volume_does_not_trigger_below_threshold():
    policy = make_policy(
        max_model_age_days=None,
        min_prediction_count=500,
    )

    reasons = _evaluate_trigger_conditions(
        policy,
        None,
        499,
        100,
        0,
        NOW,
    )

    assert reasons == []


# ---------------------------------------------------------
# Failure rate
# ---------------------------------------------------------

def test_failure_rate_trigger_fires_above_threshold():
    policy = make_policy(
        max_model_age_days=None,
        max_failure_rate_percent=10,
    )

    reasons = _evaluate_trigger_conditions(
        policy,
        None,
        100,
        100,
        20,
        NOW,
    )

    assert reasons == ["failure_rate"]


def test_failure_rate_does_not_trigger_at_exact_threshold():
    policy = make_policy(
        max_model_age_days=None,
        max_failure_rate_percent=10,
    )

    reasons = _evaluate_trigger_conditions(
        policy,
        None,
        100,
        100,
        10,
        NOW,
    )

    assert reasons == []


def test_failure_rate_does_not_trigger_without_requests():
    policy = make_policy(
        max_model_age_days=None,
        max_failure_rate_percent=10,
    )

    reasons = _evaluate_trigger_conditions(
        policy,
        None,
        0,
        0,
        0,
        NOW,
    )

    assert reasons == []


# ---------------------------------------------------------
# OR semantics
# ---------------------------------------------------------

def test_multiple_trigger_conditions_can_fire_together():
    policy = make_policy(
        max_model_age_days=30,
        min_prediction_count=500,
        max_failure_rate_percent=10,
    )

    training = make_training(
        NOW - timedelta(days=31)
    )

    reasons = _evaluate_trigger_conditions(
        policy,
        training,
        600,
        100,
        20,
        NOW,
    )

    assert reasons == [
        "model_age",
        "prediction_volume",
        "failure_rate",
    ]


# ---------------------------------------------------------
# Prediction statistics
# ---------------------------------------------------------

def test_prediction_statistics_uses_organization_and_date_filter():
    db = MagicMock()

    db.execute.return_value.one.return_value = (
        750,
        100,
        12,
    )

    organization_id = uuid4()
    since = NOW - timedelta(days=10)

    result = _get_prediction_statistics(
        db,
        organization_id,
        since,
    )

    assert result == (750, 100, 12)
    db.execute.assert_called_once()


def test_prediction_statistics_converts_null_aggregates():
    db = MagicMock()

    db.execute.return_value.one.return_value = (
        None,
        0,
        None,
    )

    result = _get_prediction_statistics(
        db,
        uuid4(),
        None,
    )

    assert result == (0, 0, 0)


# ---------------------------------------------------------
# Active job prevention
# ---------------------------------------------------------

def test_active_training_job_returns_true():
    db = MagicMock()
    db.scalar.return_value = uuid4()

    assert _has_active_training_job(
        db,
        uuid4(),
    ) is True


def test_active_training_job_returns_false():
    db = MagicMock()
    db.scalar.return_value = None

    assert _has_active_training_job(
        db,
        uuid4(),
    ) is False


# ---------------------------------------------------------
# Batch validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "batch_size",
    [0, -1, 1001],
)
def test_invalid_batch_size_is_rejected(batch_size):
    with pytest.raises(ValueError):
        evaluate_ml_retraining_policies(
            batch_size=batch_size
        )


def test_evaluator_returns_zero_counts_without_policies():
    db = MagicMock()
    db.scalars.return_value.all.return_value = []

    with patch(
        "app.services.ml_retraining_evaluator.SessionLocal",
        return_value=db,
    ):
        result = evaluate_ml_retraining_policies()

    assert result == {
        "evaluated": 0,
        "triggered": 0,
        "no_trigger": 0,
        "cooldown": 0,
        "active_job_exists": 0,
        "skipped": 0,
        "errors": 0,
    }

    db.close.assert_called_once()
