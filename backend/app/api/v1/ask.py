
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.authorization import require_org_roles
from app.core.database import get_db
from app.models.membership import OrganizationMember
from app.schemas.ask import (
    AskRequest,
    AskResponse,
    AskSourceResponse,
    CitationValidationResponse,
)
from app.services.llm_factory import create_answer_generator
from app.services.openai_provider import LLMProviderError
from app.services.rag_pipeline import run_rag_pipeline


router = APIRouter(tags=["RAG Question Answering"])


@router.post(
    "/organizations/{organization_id}/ask",
    response_model=AskResponse,
)
def ask_organization_documents(
    organization_id: UUID,
    request: AskRequest,
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst", "viewer")
    ),
    db: Session = Depends(get_db),
) -> AskResponse:
    """
    Answer a question using documents belonging to the
    authenticated user's organization.
    """

    # Build the configured LLM provider.
    try:
        answer_generator = create_answer_generator()

    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The LLM service is not configured or available.",
        ) from exc

    # Execute retrieval, prompt construction, generation,
    # and citation validation.
    try:
        result = run_rag_pipeline(
            db=db,
            organization_id=membership.organization_id,
            query=request.query,
            answer_generator=answer_generator,
            top_k=request.top_k,
            min_similarity=request.min_similarity,
            max_context_chars=request.max_context_chars,
        )

    except LLMProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The answer generation service is temporarily unavailable.",
        ) from exc

    return AskResponse(
        query=result.query,
        answer=result.answer,
        sources=[
            AskSourceResponse(
                source_id=source.source_id,
                document_id=source.document_id,
                filename=source.filename,
                chunk_index=source.chunk_index,
                page_number=source.page_number,
                similarity=source.similarity,
            )
            for source in result.sources
        ],
        retrieved_chunks=result.retrieved_chunks,
        included_chunks=result.included_chunks,
        skipped_chunks=result.skipped_chunks,
        citation_validation=CitationValidationResponse(
            is_valid=result.citation_validation.is_valid,
            cited_source_ids=result.citation_validation.cited_source_ids,
            invalid_source_ids=result.citation_validation.invalid_source_ids,
            missing_citations=result.citation_validation.missing_citations,
        ),
    )
