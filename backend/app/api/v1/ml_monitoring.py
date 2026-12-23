
from datetime import date
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.authorization import require_org_roles
from app.core.database import get_db
from app.models.membership import OrganizationMember
from app.schemas.ml_monitoring import MLPredictionMonitoringResponse
from app.services.ml_prediction_analytics import (
    get_prediction_monitoring_summary,
)


router = APIRouter(tags=["ML Monitoring"])


@router.get(
    "/organizations/{organization_id}/ml/monitoring",
    response_model=MLPredictionMonitoringResponse,
)
def get_organization_ml_monitoring(
    organization_id: UUID,
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst", "viewer")
    ),
    db: Session = Depends(get_db),
) -> MLPredictionMonitoringResponse:
    """
    Return prediction monitoring analytics for the authenticated
    organization.

    All organization roles can read monitoring metrics.
    Cross-organization access is denied.
    """

    if organization_id != membership.organization_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this organization.",
        )

    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="start_date must not be after end_date.",
        )

    # Maximum inclusive date range: 90 calendar days.
    if (
        start_date is not None
        and end_date is not None
        and (end_date - start_date).days > 89
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Date range cannot exceed 90 calendar days.",
        )

    result = get_prediction_monitoring_summary(
        db=db,
        organization_id=membership.organization_id,
        start_date=start_date,
        end_date=end_date,
    )

    return MLPredictionMonitoringResponse(**result)
