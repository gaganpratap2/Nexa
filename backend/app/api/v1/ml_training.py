
import logging
from uuid import uuid4, UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.authorization import require_org_roles
from app.api.deps import get_current_user
from app.core.database import get_db
from app.models.document import Document
from app.models.membership import OrganizationMember
from app.models.ml_training_job import MLTrainingJob
from app.models.user import User
from app.schemas.ml_training import (
    MLTrainingJobCreateRequest,
    MLTrainingJobListResponse,
    MLTrainingJobResponse,
)
from app.services.outbox_service import create_ml_training_event


logger = logging.getLogger(__name__)

router = APIRouter(tags=["ML Training"])

CSV_CONTENT_TYPES = {
    "text/csv",
    "application/csv",
    "application/vnd.ms-excel",
}


@router.post(
    "/organizations/{organization_id}/ml/training-jobs",
    response_model=MLTrainingJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_training_job(
    organization_id: UUID,
    payload: MLTrainingJobCreateRequest,
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst")
    ),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MLTrainingJobResponse:

    if organization_id != membership.organization_id:
        raise HTTPException(
            status_code=403,
            detail="Organization access denied.",
        )

    if not current_user.is_active:
        raise HTTPException(
            status_code=403,
            detail="Inactive users cannot submit training jobs.",
        )

    document = db.scalar(
        select(Document).where(
            Document.id == payload.dataset_document_id,
            Document.organization_id == membership.organization_id,
        )
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Dataset document not found.",
        )

    if document.status != "completed":
        raise HTTPException(
            status_code=409,
            detail="Dataset document processing is not complete.",
        )

    if not document.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=422,
            detail="Only CSV documents can be used for ML training.",
        )

    if document.content_type not in CSV_CONTENT_TYPES:
        raise HTTPException(
            status_code=422,
            detail="Unsupported CSV content type.",
        )

    training_config = payload.model_dump(
        mode="json",
        exclude={"dataset_document_id"},
        exclude_none=True,
    )

    job = MLTrainingJob(
        id=uuid4(),
        organization_id=membership.organization_id,
        created_by=current_user.id,
        dataset_document_id=document.id,
        status="queued",
        config_json=training_config,
        attempts=0,
        promoted=False,
    )

    try:
        db.add(job)
        db.flush()

        create_ml_training_event(
            db=db,
            job_id=job.id,
            organization_id=membership.organization_id,
        )

        db.commit()
        db.refresh(job)

    except SQLAlchemyError:
        db.rollback()
        logger.exception(
            "ML training job submission failed for organization %s",
            membership.organization_id,
        )
        raise HTTPException(
            status_code=500,
            detail="Could not submit the ML training job.",
        )

    return MLTrainingJobResponse.model_validate(job)


@router.get(
    "/organizations/{organization_id}/ml/training-jobs",
    response_model=MLTrainingJobListResponse,
)
def list_training_jobs(
    organization_id: UUID,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst", "viewer")
    ),
    db: Session = Depends(get_db),
) -> MLTrainingJobListResponse:

    if organization_id != membership.organization_id:
        raise HTTPException(
            status_code=403,
            detail="Organization access denied.",
        )

    filters = [
        MLTrainingJob.organization_id == membership.organization_id
    ]

    total = db.scalar(
        select(func.count())
        .select_from(MLTrainingJob)
        .where(*filters)
    ) or 0

    jobs = db.scalars(
        select(MLTrainingJob)
        .where(*filters)
        .order_by(
            MLTrainingJob.created_at.desc(),
            MLTrainingJob.id.desc(),
        )
        .limit(limit)
        .offset(offset)
    ).all()

    return MLTrainingJobListResponse(
        items=[
            MLTrainingJobResponse.model_validate(job)
            for job in jobs
        ],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/organizations/{organization_id}/ml/training-jobs/{job_id}",
    response_model=MLTrainingJobResponse,
)
def get_training_job(
    organization_id: UUID,
    job_id: UUID,
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst", "viewer")
    ),
    db: Session = Depends(get_db),
) -> MLTrainingJobResponse:

    if organization_id != membership.organization_id:
        raise HTTPException(
            status_code=403,
            detail="Organization access denied.",
        )

    job = db.scalar(
        select(MLTrainingJob).where(
            MLTrainingJob.id == job_id,
            MLTrainingJob.organization_id == membership.organization_id,
        )
    )

    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Training job not found.",
        )

    return MLTrainingJobResponse.model_validate(job)
