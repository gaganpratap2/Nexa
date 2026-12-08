
from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.authorization import require_org_roles
from app.core.database import get_db
from app.models.membership import OrganizationMember
from app.schemas.search import SearchRequest, SearchResponse
from app.services.retrieval_service import semantic_search

router = APIRouter(tags=["Semantic Search"])


@router.post(
    "/organizations/{organization_id}/search",
    response_model=SearchResponse,
)
def search_organization_documents(
    organization_id: UUID,
    request: SearchRequest,
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst", "viewer")
    ),
    db: Session = Depends(get_db),
) -> SearchResponse:
    """
    Search completed documents belonging to the authenticated
    user's organization using semantic similarity.
    """

    results = semantic_search(
        db=db,
        organization_id=membership.organization_id,
        query=request.query,
        top_k=request.top_k,
        min_similarity=request.min_similarity,
    )

    return SearchResponse(
        query=request.query,
        results=results,
    )
