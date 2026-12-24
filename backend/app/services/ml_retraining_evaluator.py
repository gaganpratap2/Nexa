
import logging
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.core.database import SessionLocal
from app.models.ml_prediction_record import MLPredictionRecord
from app.models.ml_retraining_policy import MLRetrainingPolicy
from app.models.ml_training_job import MLTrainingJob
from app.services.outbox_service import create_ml_training_event
from sqlalchemy import case, func, or_, select


logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 100


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _get_latest_successful_training(
    db: Session,
    organization_id,
) -> MLTrainingJob | None:
    return db.scalar(
        select(MLTrainingJob)
        .where(
            MLTrainingJob.organization_id == organization_id,
            MLTrainingJob.status == "completed",
            MLTrainingJob.completed_at.is_not(None),
        )
        .order_by(MLTrainingJob.completed_at.desc())
        .limit(1)
    )


def _get_prediction_statistics(
    db: Session,
    organization_id,
    since: datetime | None,
) -> tuple[int, int, int]:
    """
    Returns:
        prediction_volume,
        total_requests,
        failed_requests
    """

    statement = select(
        func.coalesce(
            func.sum(MLPredictionRecord.prediction_count),
            0,
        ),
        func.count(MLPredictionRecord.id),
        func.coalesce(
            func.sum(
                case(
                    (
                        MLPredictionRecord.status == "failed",
                        1,
                    ),
                    else_=0,
                )
            ),
            0,
        ),
    ).where(
        MLPredictionRecord.organization_id == organization_id,
    )

    if since is not None:
        statement = statement.where(
            MLPredictionRecord.created_at >= since
        )

    result = db.execute(statement).one()

    return (
        int(result[0] or 0),
        int(result[1] or 0),
        int(result[2] or 0),
    )


def _evaluate_trigger_conditions(
    policy: MLRetrainingPolicy,
    latest_training: MLTrainingJob | None,
    prediction_volume: int,
    total_requests: int,
    failed_requests: int,
    now: datetime,
) -> list[str]:
    reasons = []

    # Model age trigger.
    # No completed model means this trigger is not applicable.
    if (
        policy.max_model_age_days is not None
        and latest_training is not None
        and latest_training.completed_at is not None
    ):
        model_age = now - latest_training.completed_at

        if model_age >= timedelta(
            days=policy.max_model_age_days
        ):
            reasons.append("model_age")

    # Prediction volume trigger.
    if (
        policy.min_prediction_count is not None
        and prediction_volume >= policy.min_prediction_count
    ):
        reasons.append("prediction_volume")

    # Operational failure-rate trigger.
    if (
        policy.max_failure_rate_percent is not None
        and total_requests > 0
    ):
        failure_rate = (
            failed_requests / total_requests
        ) * 100

        if failure_rate > float(
            policy.max_failure_rate_percent
        ):
            reasons.append("failure_rate")

    return reasons


def _has_active_training_job(
    db: Session,
    organization_id,
) -> bool:
    active_job_id = db.scalar(
        select(MLTrainingJob.id)
        .where(
            MLTrainingJob.organization_id == organization_id,
            MLTrainingJob.status.in_(("queued", "running")),
        )
        .limit(1)
    )

    return active_job_id is not None


def _evaluate_one_policy(
    db: Session,
    policy_id,
    now: datetime,
) -> str:
    """
    Evaluate and, if necessary, create a training job.

    The policy lock, training job and outbox event are handled
    inside the caller's database transaction.
    """

    policy = db.scalar(
        select(MLRetrainingPolicy)
        .where(
            MLRetrainingPolicy.id == policy_id,
            MLRetrainingPolicy.enabled.is_(True),
        )
        .with_for_update(skip_locked=True)
    )

    if policy is None:
        return "skipped"

    policy.last_evaluated_at = now

    # Do not create another job while one is already active.
    if _has_active_training_job(
        db,
        policy.organization_id,
    ):
        db.commit()
        return "active_job_exists"

    latest_training = _get_latest_successful_training(
        db,
        policy.organization_id,
    )

    since = (
        latest_training.completed_at
        if latest_training is not None
        else None
    )

    prediction_volume, total_requests, failed_requests = (
        _get_prediction_statistics(
            db=db,
            organization_id=policy.organization_id,
            since=since,
        )
    )

    reasons = _evaluate_trigger_conditions(
        policy=policy,
        latest_training=latest_training,
        prediction_volume=prediction_volume,
        total_requests=total_requests,
        failed_requests=failed_requests,
        now=now,
    )

    if not reasons:
        db.commit()
        return "no_trigger"

    # Cooldown applies after a qualifying trigger is detected.
    if policy.last_triggered_at is not None:
        cooldown_until = (
            policy.last_triggered_at
            + timedelta(hours=policy.cooldown_hours)
        )

        if now < cooldown_until:
            db.commit()
            return "cooldown"

    reason = ",".join(reasons)[:100]

    job = MLTrainingJob(
        id=uuid4(),
        organization_id=policy.organization_id,
        created_by=policy.created_by,
        dataset_document_id=policy.dataset_document_id,
        status="queued",
        config_json=dict(policy.config_json),
        attempts=0,
        promoted=False,
    )

    db.add(job)

    # Ensure the job has been flushed before creating its event.
    db.flush()

    create_ml_training_event(
        db=db,
        job_id=job.id,
        organization_id=policy.organization_id,
    )

    policy.last_triggered_at = now
    policy.last_trigger_reason = reason
    policy.last_error = None

    # Job, event and policy update commit atomically.
    db.commit()

    logger.info(
        "ML retraining job created",
        extra={
            "organization_id": str(policy.organization_id),
            "training_job_id": str(job.id),
            "trigger_reason": reason,
        },
    )

    return "triggered"


def evaluate_ml_retraining_policies(
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict:
    """
    Evaluate enabled policies in bounded batches.

    Each policy is evaluated in its own transaction so that
    one organization's failure does not block other policies.
    """

    if batch_size < 1 or batch_size > 1000:
        raise ValueError(
            "batch_size must be between 1 and 1000."
        )

    discovery_db = SessionLocal()

    try:
        evaluation_cutoff = _utc_now() - timedelta(minutes=15)

        policy_ids = discovery_db.scalars(
            select(MLRetrainingPolicy.id)
            .where(
                MLRetrainingPolicy.enabled.is_(True),
                or_(
                    MLRetrainingPolicy.last_evaluated_at.is_(None),
                    MLRetrainingPolicy.last_evaluated_at
                    <= evaluation_cutoff,
                ),
            )
            .order_by(
                MLRetrainingPolicy.last_evaluated_at.asc().nulls_first(),
                MLRetrainingPolicy.created_at.asc(),
            )
            .limit(batch_size)
            .with_for_update(skip_locked=True)
        ).all()

        discovery_db.commit()
    finally:
        discovery_db.close()

    results = {
        "evaluated": 0,
        "triggered": 0,
        "no_trigger": 0,
        "cooldown": 0,
        "active_job_exists": 0,
        "skipped": 0,
        "errors": 0,
    }

    for policy_id in policy_ids:
        db = SessionLocal()

        try:
            outcome = _evaluate_one_policy(
                db=db,
                policy_id=policy_id,
                now=_utc_now(),
            )

            results["evaluated"] += 1
            results[outcome] += 1

        except Exception:
            db.rollback()
            results["errors"] += 1

            logger.exception(
                "ML retraining policy evaluation failed",
                extra={
                    "policy_id": str(policy_id),
                },
            )

        finally:
            db.close()

    return results
