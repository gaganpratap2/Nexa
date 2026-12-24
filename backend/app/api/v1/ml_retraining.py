
import logging
from uuid import UUID
from app.api.deps import get_current_user

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.authorization import require_org_roles
from app.core.database import get_db
from app.models.membership import OrganizationMember
from app.models.user import User
from app.schemas.ml_retraining import (
    MLRetrainingPolicyResponse,
    MLRetrainingPolicyUpsertRequest,
)
from app.services.ml_retraining_policy_service import (
    InvalidTrainingConfiguration,
    RetrainingDatasetNotFound,
    RetrainingDatasetNotReady,
    UnsupportedRetrainingDataset,
    get_retraining_policy,
    upsert_retraining_policy,
)


logger = logging.getLogger(__name__)

router = APIRouter(tags=["ML Retraining"])


@router.get(
    "/organizations/{organization_id}/ml/retraining-policy",
    response_model=MLRetrainingPolicyResponse,
)
def get_policy(
    organization_id: UUID,
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin")
    ),
    db: Session = Depends(get_db),
) -> MLRetrainingPolicyResponse:

    if organization_id != membership.organization_id:
        raise HTTPException(
            status_code=403,
            detail="Organization access denied.",
        )

    policy = get_retraining_policy(
        db=db,
        organization_id=membership.organization_id,
    )

    if policy is None:
        raise HTTPException(
            status_code=404,
            detail="Retraining policy not found.",
        )

    return MLRetrainingPolicyResponse.model_validate(policy)


@router.put(
    "/organizations/{organization_id}/ml/retraining-policy",
    response_model=MLRetrainingPolicyResponse,
    status_code=status.HTTP_200_OK,
)
def upsert_policy(
    organization_id: UUID,
    payload: MLRetrainingPolicyUpsertRequest,
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin")
    ),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MLRetrainingPolicyResponse:

    if organization_id != membership.organization_id:
        raise HTTPException(
            status_code=403,
            detail="Organization access denied.",
        )

    if not current_user.is_active:
        raise HTTPException(
            status_code=403,
            detail="Inactive users cannot manage retraining policies.",
        )

    try:
        policy = upsert_retraining_policy(
            db=db,
            organization_id=membership.organization_id,
            user_id=current_user.id,
            payload=payload,
        )

        db.commit()
        db.refresh(policy)

        return MLRetrainingPolicyResponse.model_validate(policy)

    except RetrainingDatasetNotFound as exc:
        db.rollback()
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    except RetrainingDatasetNotReady as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    except UnsupportedRetrainingDataset as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except InvalidTrainingConfiguration as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except IntegrityError as exc:
        db.rollback()
        logger.warning(
            "Concurrent retraining policy creation for organization %s",
            membership.organization_id,
        )
        raise HTTPException(
            status_code=409,
            detail="A retraining policy already exists or violates a database constraint.",
        ) from exc

    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception(
            "Retraining policy persistence failed for organization %s",
            membership.organization_id,
        )
        raise HTTPException(
            status_code=500,
            detail="Could not save the retraining policy.",
        ) from exc
