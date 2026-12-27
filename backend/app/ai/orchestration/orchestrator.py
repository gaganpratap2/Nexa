
from typing import Callable
from uuid import UUID

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from sqlalchemy.orm import Session

from app.ai.orchestration.exceptions import (
    AIOrchestrationConfigurationError,
)
from app.ai.orchestration.state import (
    AIWorkflowRequest,
    AIWorkflowResult,
)
from app.ml.inference.inference_service import InferenceService
from app.services.llm_provider import LLMAnswerGenerator
from app.services.rag_pipeline import (
    RAGResponse,
    run_rag_pipeline,
)


RAGRunner = Callable[..., RAGResponse]

tracer = trace.get_tracer("nexa.ai.orchestration")


class AIOrchestrator:
    """
    Coordinates existing NEXA AI capabilities.

    Retrieval, LLM generation and ML inference are delegated
    to their respective services.
    """

    def __init__(
        self,
        inference_service: InferenceService | None = None,
        rag_runner: RAGRunner = run_rag_pipeline,
    ) -> None:
        self.inference_service = inference_service
        self.rag_runner = rag_runner

    def execute(
        self,
        db: Session,
        organization_id: UUID,
        request: AIWorkflowRequest,
        answer_generator: Callable[[str, str], str] | None = None,
    ) -> AIWorkflowResult:

        with tracer.start_as_current_span(
            "nexa.ai.orchestration.execute"
        ) as span:
            span.set_attribute(
                "ai.workflow.include_rag",
                request.include_rag,
            )

            span.set_attribute(
                "ai.workflow.include_ml",
                request.model_name is not None,
            )

            try:
                rag_result = None
                prediction_result = None

                if request.include_rag:
                    if answer_generator is None:
                        raise AIOrchestrationConfigurationError(
                            "An answer generator is required for RAG."
                        )

                    assert request.query is not None

                    rag_result = self.rag_runner(
                        db=db,
                        organization_id=organization_id,
                        query=request.query,
                        answer_generator=answer_generator,
                        top_k=request.top_k,
                        min_similarity=request.min_similarity,
                        max_context_chars=request.max_context_chars,
                    )

                    span.set_attribute(
                        "ai.workflow.rag.completed",
                        True,
                    )

                if request.model_name is not None:
                    if self.inference_service is None:
                        raise AIOrchestrationConfigurationError(
                            "ML inference service is not configured."
                        )

                    assert request.records is not None

                    if request.model_version is not None:
                        prediction_result = (
                            self.inference_service.predict_version(
                                model_name=request.model_name,
                                version=request.model_version,
                                records=request.records,
                            )
                        )
                    else:
                        prediction_result = self.inference_service.predict(
                            model_name=request.model_name,
                            records=request.records,
                            alias=request.model_alias,
                        )

                    span.set_attribute(
                        "ai.workflow.ml.completed",
                        True,
                    )

                    span.set_attribute(
                        "ai.workflow.prediction_count",
                        prediction_result.prediction_count,
                    )

                return AIWorkflowResult(
                    rag_result=rag_result,
                    prediction_result=prediction_result,
                )

            except Exception as exc:
                span.set_attribute(
                    "error.type",
                    type(exc).__name__,
                )

                span.set_status(Status(StatusCode.ERROR))
                raise
