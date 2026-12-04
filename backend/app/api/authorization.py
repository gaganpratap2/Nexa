from uuid import UUID

from fastapi import Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.database import get_db
from app.models.membership import OrganizationMember
from app.models.user import User

def get_current_organization_member( organization_id: UUID, current_user: User = Depends(get_current_user), db: Session = Depends(get_db) ) -> OrganizationMember :
    """
    Confirm that the authenticated user belongs to this organization.
    """

    membership = (
          db.query(OrganizationMember)
          .filter(
            OrganizationMember.organization_id == organization_id,
            OrganizationMember.user_id == current_user.id,
        ).first()
    )

    if membership is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization not found",
        )

    return membership

def require_org_roles(*allowed_roles: str):
    """
    Create a dependency that permits only specified organization roles.
    """

    valid_roles = {"owner", "admin", "analyst", "viewer"}

    if not allowed_roles or not set(allowed_roles).issubset(valid_roles):
        raise ValueError("Invalid organization role configuration")

    def role_checker(membership : OrganizationMember = Depends(
             get_current_organization_member
        ), 
    ) -> OrganizationMember :
        if membership.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to perform this action",
            )
        return membership

    return role_checker