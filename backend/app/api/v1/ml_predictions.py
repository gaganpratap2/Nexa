
import logging
from functools import lru_cache
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.authorization import require_org_roles
from app.core.config import get_settings
from app.core.database import get_db
from app.ml.inference.inference_service import (
    InferenceService,
    InferenceServiceError,
    InvalidPredictionInput,
)
from app.ml.inference.model_loader import ModelLoader
from app.models.membership import OrganizationMember
from app.models.ml_training_job import MLTrainingJob
from app.schemas.ml_predictions import (
    MLPredictionRequest,
    MLPredictionResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ML Predictions"])


@lru_cache(maxsize=1)
def get_inference_service() -> InferenceService:
    settings = get_settings()

    model_loader = ModelLoader(
        tracking_uri=settings.MLFLOW_TRACKING_URI,
        max_cache_size=4,
    )

    return InferenceService(
        model_loader=model_loader,
        max_batch_size=1000,
    )


@router.post(
    "/organizations/{organization_id}/ml/predictions",
    response_model=MLPredictionResponse,
    status_code=status.HTTP_200_OK,
)
def create_predictions(
    organization_id: UUID,
    payload: MLPredictionRequest,
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst", "viewer")
    ),
    db: Session = Depends(get_db),
    inference_service: InferenceService = Depends(
        get_inference_service
    ),
) -> MLPredictionResponse:

    if organization_id != membership.organization_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Organization access denied.",
        )

    job = db.scalar(
        select(MLTrainingJob).where(
            MLTrainingJob.id == payload.training_job_id,
            MLTrainingJob.organization_id == membership.organization_id,
        )
    )

    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Training job not found.",
        )

    if job.status != "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Training job has not completed successfully.",
        )

    if (
        not job.registered_model_name
        or not job.registered_model_version
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Training job has no registered model version.",
        )

    try:
        result = inference_service.predict_version(
            model_name=job.registered_model_name,
            version=job.registered_model_version,
            records=payload.records,
        )

    except InvalidPredictionInput as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except InferenceServiceError as exc:
        logger.exception(
            "Prediction failed for training job %s",
            job.id,
        )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The registered model is temporarily unavailable.",
        ) from exc

    return MLPredictionResponse(
        training_job_id=job.id,
        model_name=result.model_name,
        model_version=job.registered_model_version,
        prediction_count=result.prediction_count,
        predictions=result.predictions,
        classes=result.classes,
        probabilities=result.probabilities,
    )
