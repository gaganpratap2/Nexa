
from datetime import date
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.authorization import require_org_roles
from app.core.database import get_db
from app.models.membership import OrganizationMember
from app.schemas.usage import (
    DailyLLMUsageResponse,
    LLMUsageBreakdownResponse,
    LLMUsageSummaryResponse,
)
from app.services.llm_usage_analytics import (
    get_daily_usage,
    get_usage_breakdown,
    get_usage_summary,
)



router = APIRouter(tags=["LLM Usage Analytics"])

@router.get(
    "/organizations/{organization_id}/usage/summary",
    response_model=LLMUsageSummaryResponse,
)
def get_organization_usage_summary(
    organization_id: UUID,
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst", "viewer")
    ),
    db: Session = Depends(get_db),
) ->LLMUsageSummaryResponse:
    """
    Return aggregated LLM usage for the authenticated organization.
    All organization members can view their organization's usage.Cross-organization access is denied.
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

    result = get_usage_summary(
        db=db,
        organization_id=membership.organization_id,
        start_date=start_date,
        end_date=end_date,
    )

    return LLMUsageSummaryResponse(**result)





@router.get(
    "/organizations/{organization_id}/usage/daily",
    response_model=DailyLLMUsageResponse,
)
def get_organization_daily_usage(
    organization_id: UUID,
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst", "viewer")
    ),
    db: Session = Depends(get_db),
):
    if organization_id != membership.organization_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Organization access denied",
        )

    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="start_date cannot be after end_date",
        )

    result = get_daily_usage(
        db=db,
        organization_id=membership.organization_id,
        start_date=start_date,
        end_date=end_date,
    )

    return DailyLLMUsageResponse(**result)





@router.get(
    "/organizations/{organization_id}/usage/breakdown",
    response_model=LLMUsageBreakdownResponse,
)
def get_organization_usage_breakdown(
    organization_id: UUID,
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst", "viewer")
    ),
    db: Session = Depends(get_db),
) -> LLMUsageBreakdownResponse:
    """Return provider/model usage for the authenticated organization."""

    if organization_id != membership.organization_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Organization access denied",
        )

    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="start_date cannot be after end_date",
        )

    result = get_usage_breakdown(
        db=db,
        organization_id=membership.organization_id,
        start_date=start_date,
        end_date=end_date,
    )

    return LLMUsageBreakdownResponse(**result)
