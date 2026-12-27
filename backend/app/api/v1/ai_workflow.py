
import logging
import time
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.services.rag_pipeline import run_rag_pipeline

from app.ai.orchestration.exceptions import (
    AIOrchestrationConfigurationError,
)
from app.ai.orchestration.orchestrator import AIOrchestrator
from app.ai.orchestration.state import AIWorkflowRequest
from app.api.authorization import require_org_roles
from app.api.v1.ml_predictions import get_inference_service
from app.core.database import get_db
from app.core.metrics import record_ml_prediction_metrics, record_llm_metrics
from app.ml.inference.inference_service import (
    InferenceServiceError,
    InvalidPredictionInput,
)
from app.models.membership import OrganizationMember
from app.models.ml_training_job import MLTrainingJob
from app.schemas.ai_workflow import (
    AIWorkflowAPIRequest,
    AIWorkflowAPIResponse,
)
from app.schemas.ask import (
    AskResponse,
    AskSourceResponse,
    CitationValidationResponse,
)
from app.schemas.ml_predictions import MLPredictionResponse
from app.services.llm_factory import create_answer_generator
from app.services.llm_provider import LLMUsageEvent
from app.services.llm_usage_service import record_llm_usage
from app.services.ml_prediction_audit_service import record_ml_prediction
from app.services.openai_provider import LLMProviderError


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Unified AI Workflow"])


@router.post(
    "/organizations/{organization_id}/ai/workflow",
    response_model=AIWorkflowAPIResponse,
    status_code=status.HTTP_200_OK,
)
def execute_ai_workflow(
    organization_id: UUID,
    request: AIWorkflowAPIRequest,
    membership: OrganizationMember = Depends(
        require_org_roles("owner", "admin", "analyst", "viewer")
    ),
    db: Session = Depends(get_db),
    inference_service=Depends(get_inference_service),
) -> AIWorkflowAPIResponse:

    # ---------------------------------------------------------
    # 1. Verify organization access
    # ---------------------------------------------------------

    if organization_id != membership.organization_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this organization.",
        )

    # ---------------------------------------------------------
    # 2. Resolve and validate the ML training job
    # ---------------------------------------------------------

    training_job = None

    if request.training_job_id is not None:
        training_job = db.scalar(
            select(MLTrainingJob).where(
                MLTrainingJob.id == request.training_job_id,
                MLTrainingJob.organization_id == membership.organization_id,
            )
        )

        # Do not reveal whether another organization's job exists.
        if training_job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Training job not found.",
            )

        if training_job.status != "completed":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="The training job has not completed successfully.",
            )

        if (
            not training_job.registered_model_name
            or not training_job.registered_model_version
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="The training job has no registered model version.",
            )

    # ---------------------------------------------------------
    # 3. Create request-scoped LLM usage callback
    # ---------------------------------------------------------

    def usage_callback(event: LLMUsageEvent) -> None:
        record_llm_metrics(event)

        record_llm_usage(
            event=event,
            organization_id=membership.organization_id,
            user_id=membership.user_id,
        )

    # ---------------------------------------------------------
    # 4. Configure RAG only when requested
    # ---------------------------------------------------------

    answer_generator = None

    if request.include_rag:
        try:
            answer_generator = create_answer_generator(
                usage_callback=usage_callback,
            )

        except (ValueError, RuntimeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The LLM service is not configured or available.",
            ) from exc

    # ---------------------------------------------------------
    # 5. Construct trusted internal workflow request
    # ---------------------------------------------------------

    internal_request = AIWorkflowRequest(
        query=request.query,
        include_rag=request.include_rag,
        top_k=request.top_k,
        min_similarity=request.min_similarity,
        max_context_chars=request.max_context_chars,
        model_name=(
            training_job.registered_model_name
            if training_job is not None
            else None
        ),
        model_version=(
            training_job.registered_model_version
            if training_job is not None
            else None
        ),
        records=request.records,
    )

    # ---------------------------------------------------------
    # 6. Execute the unified workflow
    # ---------------------------------------------------------

    started_at = time.perf_counter()

    try:
        orchestrator = AIOrchestrator(
            inference_service=inference_service,
            rag_runner=run_rag_pipeline,
        )

        result = orchestrator.execute(
            db=db,
            organization_id=membership.organization_id,
            request=internal_request,
            answer_generator=answer_generator,
        )

    except LLMProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The answer generation service is temporarily unavailable.",
        ) from exc

    except InvalidPredictionInput as exc:
        _record_failed_ml_attempt(
            training_job=training_job,
            organization_id=membership.organization_id,
            started_at=started_at,
            error_code="invalid_input",
        )

        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The supplied prediction records are invalid.",
        ) from exc

    except InferenceServiceError as exc:
        _record_failed_ml_attempt(
            training_job=training_job,
            organization_id=membership.organization_id,
            started_at=started_at,
            error_code="model_inference",
        )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The ML inference service is temporarily unavailable.",
        ) from exc

    except AIOrchestrationConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The AI workflow is not correctly configured.",
        ) from exc

    except Exception as exc:
        logger.exception(
            "Unified AI workflow failed. Error type: %s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The AI workflow could not be completed.",
        ) from exc

    # ---------------------------------------------------------
    # 7. Convert RAG result
    # ---------------------------------------------------------

    rag_response = None

    if result.rag_result is not None:
        rag = result.rag_result

        rag_response = AskResponse(
            query=rag.query,
            answer=rag.answer,
            sources=[
                AskSourceResponse(
                    source_id=source.source_id,
                    document_id=source.document_id,
                    filename=source.filename,
                    chunk_index=source.chunk_index,
                    page_number=source.page_number,
                    similarity=source.similarity,
                )
                for source in rag.sources
            ],
            retrieved_chunks=rag.retrieved_chunks,
            included_chunks=rag.included_chunks,
            skipped_chunks=rag.skipped_chunks,
            citation_validation=CitationValidationResponse(
                is_valid=rag.citation_validation.is_valid,
                cited_source_ids=(
                    rag.citation_validation.cited_source_ids
                ),
                invalid_source_ids=(
                    rag.citation_validation.invalid_source_ids
                ),
                missing_citations=(
                    rag.citation_validation.missing_citations
                ),
            ),
        )

    # ---------------------------------------------------------
    # 8. Convert ML result and record audit metadata
    # ---------------------------------------------------------

    ml_response = None

    if result.prediction_result is not None:
        prediction = result.prediction_result

        assert training_job is not None
        assert training_job.registered_model_version is not None

        latency_seconds = max(
            0.0,
            time.perf_counter() - started_at,
        )

        record_ml_prediction_metrics(
            status="succeeded",
            latency_seconds=latency_seconds,
            prediction_count=prediction.prediction_count,
        )

        record_ml_prediction(
            organization_id=membership.organization_id,
            training_job_id=training_job.id,
            model_name=prediction.model_name,
            model_version=training_job.registered_model_version,
            prediction_count=prediction.prediction_count,
            latency_ms=round(latency_seconds * 1000),
            status="succeeded",
        )

        ml_response = MLPredictionResponse(
            training_job_id=training_job.id,
            model_name=prediction.model_name,
            model_version=training_job.registered_model_version,
            prediction_count=prediction.prediction_count,
            predictions=prediction.predictions,
            classes=prediction.classes,
            probabilities=prediction.probabilities,
        )

    # ---------------------------------------------------------
    # 9. Return unified response
    # ---------------------------------------------------------

    return AIWorkflowAPIResponse(
        rag=rag_response,
        ml=ml_response,
    )


def _record_failed_ml_attempt(
    *,
    training_job: MLTrainingJob | None,
    organization_id: UUID,
    started_at: float,
    error_code: str,
) -> None:
    """Record privacy-safe ML failure metadata."""

    if training_job is None:
        return

    latency_seconds = max(
        0.0,
        time.perf_counter() - started_at,
    )

    record_ml_prediction_metrics(
        status="failed",
        latency_seconds=latency_seconds,
        prediction_count=0,
        error_type=(
            "model_load"
            if error_code == "model_inference"
            else error_code
        ),
    )

    record_ml_prediction(
        organization_id=organization_id,
        training_job_id=training_job.id,
        model_name=training_job.registered_model_name,
        model_version=training_job.registered_model_version,
        prediction_count=0,
        latency_ms=round(latency_seconds * 1000),
        status="failed",
        error_code=error_code,
    )
