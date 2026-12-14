
from uuid import UUID

from app.core.celery_app import celery_app
from app.services.ml_training_service import (
    execute_ml_training_job,
)


@celery_app.task(
    name="nexa.run_ml_training",
)
def run_ml_training_task(job_id: str) -> dict:
    parsed_job_id = UUID(job_id)

    return execute_ml_training_job(parsed_job_id)
