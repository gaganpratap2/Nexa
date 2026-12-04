from uuid import UUID

from fastapi import APIRouter, Depends

from app.api.authorization import (get_current_organization_member, require_org_roles)
from app.models.membership import OrganizationMember

from uuid import UUID

from fastapi import Depends
from sqlalchemy.orm import Session

from app.api.authorization import get_current_organization_member
from app.core.database import get_db
from app.services.document_access import get_organization_document


router = APIRouter(
    prefix="/organizations",
    tags=["Organization Authorization"],
)

@router.get("/{organization_id}/my-access")
def get_my_organization_access(
    membership: OrganizationMember = Depends(
        get_current_organization_member
    ),
):
    return {
        "organization_id": str(membership.organization_id),
        "user_id": str(membership.user_id),
        "role": membership.role,
    }



@router.get("/{organization_id}/admin-check")
def check_admin_access(
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin")
    ),
):
    return {
        "message": "You have administrative access",
        "organization_id": str(membership.organization_id),
        "role": membership.role,
    }



@router.get("/{organization_id}/documents/{document_id}")
def read_organization_document(
    organization_id: UUID,
    document_id: UUID,
    membership: OrganizationMember = Depends(
        get_current_organization_member
    ),
    db: Session = Depends(get_db),
):
    return get_organization_document(
        db=db,
        document_id=document_id,
        organization_id=membership.organization_id,
    )