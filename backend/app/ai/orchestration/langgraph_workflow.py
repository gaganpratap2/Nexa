
import logging
from typing import Callable
from uuid import UUID
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from app.ai.orchestration.exceptions import (
    AIOrchestrationConfigurationError,
)
from app.ai.orchestration.langgraph_state import AIWorkflowGraphState
from app.ai.orchestration.state import (
    AIWorkflowRequest,
    AIWorkflowResult,
)
from app.ml.inference.inference_service import InferenceService
from app.services.rag_pipeline import RAGResponse, run_rag_pipeline


logger = logging.getLogger(__name__)
tracer = trace.get_tracer("nexa.ai.orchestration.langgraph")

RAGRunner = Callable[..., RAGResponse]


def build_ai_workflow_graph(
    inference_service: InferenceService | None = None,
    rag_runner: RAGRunner = run_rag_pipeline,
):
    """
    Build and compile NEXA's LangGraph workflow.

    Workflow paths:
      RAG only: RAG -> END
      ML only:  ML -> END
      Both:     RAG -> ML -> END

    Dependencies required by the requested workflow are
    validated before any node executes.
    """

    def run_rag_node(
        state: AIWorkflowGraphState,
    ) -> dict:
        request = state["request"]
        answer_generator = state.get("answer_generator")

        if not callable(answer_generator):
            raise AIOrchestrationConfigurationError(
                "RAG workflow requires an answer generator."
            )

        if request.query is None:
            raise AIOrchestrationConfigurationError(
                "RAG workflow requires a query."
            )

        result = rag_runner(
            db=state["db"],
            organization_id=state["organization_id"],
            query=request.query,
            answer_generator=answer_generator,
            top_k=request.top_k,
            min_similarity=request.min_similarity,
            max_context_chars=request.max_context_chars,
        )

        return {"rag_result": result}

    def run_ml_node(
        state: AIWorkflowGraphState,
    ) -> dict:
        request = state["request"]

        if inference_service is None:
            raise AIOrchestrationConfigurationError(
                "ML workflow requires an inference service."
            )

        if request.model_name is None or request.records is None:
            raise AIOrchestrationConfigurationError(
                "ML workflow requires a model name and records."
            )

        result = inference_service.predict(
            model_name=request.model_name,
            records=request.records,
            alias=request.model_alias,
        )

        return {"prediction_result": result}

    def route_initial(state: AIWorkflowGraphState) -> str:
        request = state["request"]

        # Validate every requested capability before executing
        # the first node. This prevents partial execution when
        # a combined workflow has missing dependencies.
        if request.model_name is not None and inference_service is None:
            raise AIOrchestrationConfigurationError(
                "ML workflow requires an inference service."
            )

        if request.include_rag:
            return "rag"

        if request.model_name is not None:
            return "ml"

        raise AIOrchestrationConfigurationError(
            "The workflow has no configured capability."
        )

    def route_after_rag(state: AIWorkflowGraphState) -> str:
        request = state["request"]

        if request.model_name is not None:
            return "ml"

        return "end"

    workflow = StateGraph(AIWorkflowGraphState)

    workflow.add_node("rag", run_rag_node)
    workflow.add_node("ml", run_ml_node)

    workflow.add_conditional_edges(
        START,
        route_initial,
        {
            "rag": "rag",
            "ml": "ml",
        },
    )

    workflow.add_conditional_edges(
        "rag",
        route_after_rag,
        {
            "ml": "ml",
            "end": END,
        },
    )

    workflow.add_edge("ml", END)

    return workflow.compile()


def execute_langgraph_workflow(
    graph,
    db: Session,
    organization_id: UUID,
    request: AIWorkflowRequest,
    answer_generator: Callable[[str, str], str] | None = None,
) -> AIWorkflowResult:
    """
    Validate and execute one workflow invocation.

    Exceptions propagate to the caller. Logs contain only
    operational error metadata, not sensitive AI content.
    """

    if not isinstance(organization_id, UUID):
        raise ValueError("organization_id must be a UUID.")

    if not isinstance(request, AIWorkflowRequest):
        raise ValueError("request must be an AIWorkflowRequest.")

    if not callable(getattr(graph, "invoke", None)):
        raise ValueError("A compiled LangGraph workflow is required.")

    if request.include_rag and not callable(answer_generator):
        raise AIOrchestrationConfigurationError(
            "RAG workflow requires an answer generator."
        )

    initial_state: AIWorkflowGraphState = {
        "db": db,
        "organization_id": organization_id,
        "request": request,
        "answer_generator": answer_generator,
    }

    with tracer.start_as_current_span(
    "nexa.ai.langgraph.execute"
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
        final_state = graph.invoke(initial_state)

        span.set_attribute(
            "ai.workflow.completed",
            True,
        )
        span.set_status(Status(StatusCode.OK))

    except Exception as exc:
        span.set_attribute(
            "error.type",
            type(exc).__name__,
        )
        span.set_attribute(
            "ai.workflow.completed",
            False,
        )
        span.set_status(Status(StatusCode.ERROR))

        logger.error(
            "NEXA LangGraph execution failed. error_type=%s",
            type(exc).__name__,
        )
        raise

    return AIWorkflowResult(
        rag_result=final_state.get("rag_result"),
        prediction_result=final_state.get("prediction_result"),
    )
