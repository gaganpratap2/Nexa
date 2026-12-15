
import logging

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

from sqlalchemy import select

from app.core.config import get_settings
from app.core.database import SessionLocal
from app.models.document import Document
from app.models.ml_training_job import MLTrainingJob
from app.models.membership import OrganizationMember
from app.models.user import User
from app.ml.evaluation.quality_gates import QualityThresholds
from app.ml.training.pipeline import run_classification_pipeline
from sqlalchemy import or_
from app.services.outbox_service import create_ml_training_event


logger = logging.getLogger(__name__)

JOB_LEASE_SECONDS = 900
ALLOWED_TRAINING_ROLES = {"owner", "admin", "analyst"}


def _utc_now():
    return datetime.now(timezone.utc)


def _json_safe(value):
    """Convert common NumPy/Python values into JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if hasattr(value, "item"):
        return _json_safe(value.item())

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def _claim_job(job_id: UUID):
    db = SessionLocal()

    try:
        job = db.scalar(
            select(MLTrainingJob)
            .where(MLTrainingJob.id == job_id)
            .with_for_update()
        )

        if job is None:
            return None

        if job.status in {"completed", "failed"}:
            return None

        now = _utc_now()

        if (
            job.status == "running"
            and job.lease_expires_at is not None
            and job.lease_expires_at > now
        ):
            return None

        job.status = "running"
        job.attempts += 1
        job.lease_expires_at = now + timedelta(
            seconds=JOB_LEASE_SECONDS
        )

        if job.started_at is None:
            job.started_at = now

        job.error_code = None
        job.error_message = None

        claim = {
            "job_id": job.id,
            "organization_id": job.organization_id,
            "created_by": job.created_by,
            "dataset_document_id": job.dataset_document_id,
            "config": dict(job.config_json),
            "lease_expires_at": job.lease_expires_at,
        }

        db.commit()
        return claim

    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _get_authorized_dataset(claim):
    settings = get_settings()
    db = SessionLocal()

    try:
        user = db.get(User, claim["created_by"])

        if user is None or not user.is_active:
            raise ValueError("Training job creator is unavailable")

        membership = db.scalar(
            select(OrganizationMember).where(
                OrganizationMember.organization_id
                == claim["organization_id"],
                OrganizationMember.user_id == user.id,
            )
        )

        if (
            membership is None
            or membership.role not in ALLOWED_TRAINING_ROLES
        ):
            raise ValueError("Training authorization is no longer valid")

        document = db.scalar(
            select(Document).where(
                Document.id == claim["dataset_document_id"],
                Document.organization_id == claim["organization_id"],
            )
        )

        if document is None:
            raise ValueError("Training dataset is unavailable")

        if document.status != "completed":
            raise ValueError("Training dataset is not ready")

        if Path(document.filename).suffix.lower() != ".csv":
            raise ValueError("Training dataset must be CSV")

        if document.content_type not in {
            "text/csv",
            "application/csv",
            "application/vnd.ms-excel",
        }:
            raise ValueError("Unsupported dataset content type")

        storage_root = Path(
            settings.DOCUMENT_STORAGE_DIR
        ).resolve()

        storage_path = (
            storage_root / document.storage_key
        ).resolve()

        # Only files directly inside the configured storage directory.
        if storage_path.parent != storage_root:
            raise ValueError("Invalid dataset storage location")

        if not storage_path.is_file():
            raise ValueError("Training dataset file is unavailable")

        return storage_path

    finally:
        db.close()



def _mark_job_failed(
    job_id: UUID,
    error: Exception,
    expected_lease: datetime,
):
    db = SessionLocal()

    try:
        job = db.scalar(
            select(MLTrainingJob)
            .where(MLTrainingJob.id == job_id)
            .with_for_update()
        )

        now = _utc_now()

        # A worker may update the job only while it owns
        # the current, unexpired lease.
        if (
            job is None
            or job.status != "running"
            or job.lease_expires_at != expected_lease
            or job.lease_expires_at is None
            or job.lease_expires_at <= now
        ):
            logger.warning(
                "Ignoring stale ML worker failure for job %s",
                job_id,
            )
            return

        job.status = "failed"
        job.completed_at = now
        job.lease_expires_at = None
        job.error_code = type(error).__name__[:100]
        job.error_message = (
            "Training execution failed. "
            "Check application logs using the job ID."
        )

        db.commit()

    except Exception:
        db.rollback()
        logger.exception(
            "Could not persist ML training failure for job %s",
            job_id,
        )
        raise
    finally:
        db.close()



def _persist_success(job_id: UUID, result, expected_lease):
    db = SessionLocal()

    try:
        job = db.scalar(
            select(MLTrainingJob)
            .where(MLTrainingJob.id == job_id)
            .with_for_update()
        )

        now = _utc_now()

        if (
            job is None
            or job.status != "running"
            or job.lease_expires_at != expected_lease
            or job.lease_expires_at is None
            or job.lease_expires_at <= now
        ):
            raise RuntimeError(
                "Training job lease is expired or no longer owned by this worker"
            )

        registered_model = result.registered_model

        job.status = "completed"
        job.completed_at = now
        job.lease_expires_at = None

        job.dataset_version = result.dataset_version.version_id
        job.mlflow_run_id = result.experiment_run.run_id

        job.metrics_json = _json_safe(
            result.evaluation_report.metrics
        )

        job.quality_gate_json = _json_safe({
            "passed": result.quality_gate.passed,
            "checks": result.quality_gate.checks,
            "failures": result.quality_gate.failures,
        })

        job.promoted = bool(result.promoted)

        if registered_model is not None:
            job.registered_model_name = registered_model.name
            job.registered_model_version = str(
                registered_model.version
            )

        db.commit()

    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def execute_ml_training_job(job_id: UUID) -> dict:
    """
    Execute one ML job.

    Duplicate delivery is safe while a valid lease exists.
    """
    claim = _claim_job(job_id)

    if claim is None:
        return {
            "job_id": str(job_id),
            "status": "skipped",
            "reason": "missing_terminal_or_already_claimed",
        }

    try:
        settings = get_settings()
        config = claim["config"]

        dataset_path = _get_authorized_dataset(claim)

        thresholds_config = config.get("thresholds")
        thresholds = (
            QualityThresholds(**thresholds_config)
            if thresholds_config
            else None
        )

        organization_id = claim["organization_id"]
        document_id = claim["dataset_document_id"]

        organization_namespace = organization_id.hex

        result = run_classification_pipeline(
            source_path=dataset_path,
            storage_dir=(
                Path(settings.ML_DATASET_STORAGE_DIR)
                / organization_namespace
            ),
            dataset_name=f"dataset_{document_id.hex}",
            target_column=config["target_column"],
            tracking_uri=settings.MLFLOW_TRACKING_URI,
            registered_model_name=(
                f"nexa_org_{organization_namespace}_classifier"
            ),
            experiment_name=(
                f"nexa-org-{organization_namespace}-classification"
            ),
            test_size=config.get("test_size", 0.2),
            random_state=config.get("random_state", 42),
            max_iter=config.get("max_iter", 1000),
            thresholds=thresholds,
            required_columns=config.get("required_columns"),
            max_missing_fraction=config.get(
                "max_missing_fraction",
                0.5,
            ),
            reject_duplicates=config.get(
                "reject_duplicates",
                False,
            ),
        )

        _persist_success(job_id, result , claim["lease_expires_at"],)

        return {
            "job_id": str(job_id),
            "status": "completed",
            "promoted": bool(result.promoted),
        }

    except Exception as exc:
        logger.error(
            "ML training job %s failed with error type %s",
            job_id,
            type(exc).__name__,
        )

        _mark_job_failed(
            job_id,
            exc,
            claim["lease_expires_at"],
        )

        return {
            "job_id": str(job_id),
            "status": "failed",
        }




MAX_ML_TRAINING_ATTEMPTS = 3


def recover_stale_ml_training_jobs(batch_size: int = 100) -> dict:
    """
    Requeue expired ML training jobs using the transactional outbox.

    Jobs that exhausted their attempts are marked failed.
    """
    if batch_size < 1 or batch_size > 1000:
        raise ValueError("batch_size must be between 1 and 1000")

    db = SessionLocal()

    recovered = 0
    permanently_failed = 0

    try:
        now = _utc_now()

        stale_jobs = db.scalars(
            select(MLTrainingJob)
            .where(
                MLTrainingJob.status == "running",
                or_(
                    MLTrainingJob.lease_expires_at.is_(None),
                    MLTrainingJob.lease_expires_at <= now,
                ),
            )
            .order_by(MLTrainingJob.created_at.asc())
            .limit(batch_size)
            .with_for_update(skip_locked=True)
        ).all()

        for job in stale_jobs:
            if job.attempts >= MAX_ML_TRAINING_ATTEMPTS:
                job.status = "failed"
                job.completed_at = now
                job.lease_expires_at = None
                job.error_code = "MaxAttemptsExceeded"
                job.error_message = (
                    "Training job exceeded its maximum "
                    "number of execution attempts."
                )

                permanently_failed += 1
                continue

            job.status = "queued"
            job.lease_expires_at = None
            job.error_code = None
            job.error_message = None

            # Job requeue and outbox event must commit together.
            create_ml_training_event(
                db=db,
                job_id=job.id,
                organization_id=job.organization_id,
            )

            recovered += 1

        db.commit()

        return {
            "recovered": recovered,
            "permanently_failed": permanently_failed,
            "processed": len(stale_jobs),
        }

    except Exception:
        db.rollback()
        logger.exception("Stale ML training job recovery failed")
        raise

    finally:
        db.close()
