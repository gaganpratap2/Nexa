
import logging
import math
import uuid
from uuid import UUID

from sqlalchemy.exc import IntegrityError

from app.core.database import SessionLocal
from app.core.request_context import correlation_id_var
from app.models.ml_prediction_record import MLPredictionRecord


logger = logging.getLogger(__name__)

ALLOWED_STATUSES = {"succeeded", "failed"}

ALLOWED_ERROR_CODES = {
    "invalid_input",
    "model_load",
    "model_inference",
    "internal",
}


def record_ml_prediction(
    *,
    organization_id: UUID,
    training_job_id: UUID | None,
    model_name: str,
    model_version: str,
    prediction_count: int,
    latency_ms: int,
    status: str,
    error_code: str | None = None,
    request_id: UUID | None = None,
) -> bool:
    """
    Persist privacy-safe ML prediction audit metadata.

    Returns True when the audit record is committed.
    Returns False when validation, duplicate insertion, or database
    persistence fails. Audit failures must never break inference.
    """

    db = None

    try:
        # Validate identifiers.
        if not isinstance(organization_id, UUID):
            raise ValueError("organization_id must be a UUID")

        if training_job_id is not None and not isinstance(
            training_job_id, UUID
        ):
            raise ValueError("training_job_id must be a UUID")

        if request_id is None:
            correlation_id = correlation_id_var.get()

            if correlation_id:
                try:
                    request_id = UUID(correlation_id)
                except (ValueError, TypeError, AttributeError):
                    request_id = uuid.uuid4()
            else:
                request_id = uuid.uuid4()

        if not isinstance(request_id, UUID):
            raise ValueError("request_id must be a UUID")

        # Validate model metadata.
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Invalid model name")

        if len(model_name) > 255:
            raise ValueError("Model name is too long")

        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("Invalid model version")

        if len(model_version) > 50:
            raise ValueError("Model version is too long")

        # Validate prediction metadata.
        if (
            isinstance(prediction_count, bool)
            or not isinstance(prediction_count, int)
            or prediction_count < 0
        ):
            raise ValueError("Invalid prediction count")

        if (
            isinstance(latency_ms, bool)
            or not isinstance(latency_ms, (int, float))
            or not math.isfinite(latency_ms)
            or latency_ms < 0
        ):
            raise ValueError("Invalid prediction latency")

        if status not in ALLOWED_STATUSES:
            raise ValueError("Invalid prediction status")

        if status == "succeeded" and error_code is not None:
            raise ValueError("Successful predictions cannot have an error code")

        if status == "failed":
            if error_code not in ALLOWED_ERROR_CODES:
                error_code = "internal"
            prediction_count = 0

        db = SessionLocal()

        record = MLPredictionRecord(
            request_id=request_id,
            organization_id=organization_id,
            training_job_id=training_job_id,
            model_name=model_name.strip(),
            model_version=model_version.strip(),
            prediction_count=prediction_count,
            latency_ms=round(latency_ms),
            status=status,
            error_code=error_code,
        )

        db.add(record)
        db.commit()

        return True

    except IntegrityError:
        if db is not None:
            db.rollback()

        # A duplicate request_id is safely rejected by the database.
        logger.info("Prediction audit record rejected by integrity constraint")
        return False

    except Exception:
        if db is not None:
            db.rollback()

        # Do not log prediction inputs, outputs, or sensitive identifiers.
        logger.exception("Failed to persist ML prediction audit record")
        return False

    finally:
        if db is not None:
            db.close()
