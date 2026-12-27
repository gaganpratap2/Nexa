# Graph orchestration: LangGraph decides which tasks should execute and in what order.
# Runtime context: Holds dependencies such as database sessions, ML services, and RAG functions.
# Checkpointing: Saves workflow progress and metadata so execution can be inspected or resumed using a thread ID.


from dataclasses import dataclass, field
from typing import Any, Callable
from uuid import UUID, uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from sqlalchemy.orm import Session

from app.ai.orchestration.checkpoint_state import AIWorkflowCheckpointState
from app.ai.orchestration.state import AIWorkflowRequest, AIWorkflowResult
from app.ml.inference.inference_service import PredictionResult
from app.services.rag_pipeline import RAGResponse, run_rag_pipeline



# graph nodes need external dependencies to perform their work.
@dataclass
class AIWorkflowRuntimeContext:
    """
    Runtime-only dependencies.

    This context is passed to graph nodes but is not checkpointed.
    """

    db: Session
    organization_id: UUID
    request: AIWorkflowRequest
    answer_generator: Callable[[str, str], str] | None = None
    inference_service: Any | None = None
    rag_runner: Callable[..., RAGResponse] = run_rag_pipeline

    # Results stay in memory for this invocation.
    results: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CheckpointedExecutionResult:
    workflow_id: str
    result: AIWorkflowResult


def _run_rag_node(
    state: AIWorkflowCheckpointState,
    runtime: Runtime[AIWorkflowRuntimeContext],
) -> dict[str, Any]:
    context = runtime.context
    request = context.request

    if not callable(context.answer_generator):
        raise ValueError("RAG requires a valid answer generator.")

    if not request.query:
        raise ValueError("RAG requires a query.")

    rag_result = context.rag_runner(
        db=context.db,
        organization_id=context.organization_id,
        query=request.query,
        answer_generator=context.answer_generator,
        top_k=request.top_k,
        min_similarity=request.min_similarity,
        max_context_chars=request.max_context_chars,
    )

    context.results["rag_result"] = rag_result

    return {
        "status": "running",
        "completed_nodes": [
            *state.get("completed_nodes", []),
            "rag",
        ],
    }


def _run_ml_node(
    state: AIWorkflowCheckpointState,
    runtime: Runtime[AIWorkflowRuntimeContext],
) -> dict[str, Any]:
    context = runtime.context
    request = context.request

    if context.inference_service is None:
        raise ValueError("ML inference service is not configured.")

    if not request.model_name or request.records is None:
        raise ValueError("ML requires a model name and input records.")

    prediction_result: PredictionResult = context.inference_service.predict(
        model_name=request.model_name,
        records=request.records,
        model_alias=request.model_alias,
    )

    context.results["prediction_result"] = prediction_result

    return {
        "status": "running",
        "completed_nodes": [
            *state.get("completed_nodes", []),
            "ml",
        ],
    }


def _route_initial(
    state: AIWorkflowCheckpointState,
) -> str:
    if state.get("run_rag"):
        return "rag"

    if state.get("run_ml"):
        return "ml"

    raise ValueError("Workflow has no enabled capability.")


def _route_after_rag(
    state: AIWorkflowCheckpointState,
) -> str:
    return "ml" if state.get("run_ml") else END


def build_checkpointed_ai_workflow(
    checkpointer: BaseCheckpointSaver,
):
    """
    Build a graph whose persisted state contains metadata only.
    """

    if checkpointer is None:
        raise ValueError("A checkpoint saver is required.")

    builder = StateGraph(
        AIWorkflowCheckpointState,
        context_schema=AIWorkflowRuntimeContext,
    )

    builder.add_node("rag", _run_rag_node)
    builder.add_node("ml", _run_ml_node)

    builder.add_conditional_edges(
        START,
        _route_initial,
        {
            "rag": "rag",
            "ml": "ml",
        },
    )

    builder.add_conditional_edges(
        "rag",
        _route_after_rag,
        {
            "ml": "ml",
            END: END,
        },
    )

    builder.add_edge("ml", END)

    return builder.compile(checkpointer=checkpointer)


# def execute_checkpointed_workflow(
#     graph,
#     db: Session,
#     organization_id: UUID,
#     request: AIWorkflowRequest,
#     answer_generator: Callable[[str, str], str] | None = None,
#     inference_service: Any | None = None,
# ) -> CheckpointedExecutionResult:
#     """
#     Execute one workflow using a fresh, server-generated thread ID.

#     The returned workflow_id can be used by trusted server-side code
#     to inspect this execution's checkpoint.
#     """

#     if not isinstance(organization_id, UUID):
#         raise ValueError("organization_id must be a UUID.")

#     if not isinstance(request, AIWorkflowRequest):
#         raise ValueError("request must be an AIWorkflowRequest.")

#     if not callable(getattr(graph, "invoke", None)):
#         raise ValueError("A compiled LangGraph workflow is required.")

#     if request.include_rag and not callable(answer_generator):
#         raise ValueError("RAG requires a valid answer generator.")

#     if request.model_name and inference_service is None:
#         raise ValueError("ML requires an inference service.")

#     workflow_id = str(uuid4())

#     context = AIWorkflowRuntimeContext(
#         db=db,
#         organization_id=organization_id,
#         request=request,
#         answer_generator=answer_generator,
#         inference_service=inference_service,
#     )

#     initial_state: AIWorkflowCheckpointState = {
#         "workflow_id": workflow_id,
#         "status": "started",
#         "completed_nodes": [],
#         "run_rag": request.include_rag,
#         "run_ml": request.model_name is not None,
#     }

#     config = {
#         "configurable": {
#             "thread_id": workflow_id,
#         }
#     }

#     graph.invoke(
#         initial_state,
#         config=config,
#         context=context,
#     )

#     # Persist only the final status metadata.
#     graph.update_state(
#         config,
#         {"status": "completed"},
#     )

#     result = AIWorkflowResult(
#         rag_result=context.results.get("rag_result"),
#         prediction_result=context.results.get("prediction_result"),
#     )

#     return CheckpointedExecutionResult(
#         workflow_id=workflow_id,
#         result=result,
#     )




def execute_checkpointed_workflow(
    graph,
    db: Session,
    organization_id: UUID,
    request: AIWorkflowRequest,
    answer_generator: Callable[[str, str], str] | None = None,
    inference_service: Any | None = None,
    rag_runner: Callable[..., RAGResponse] = run_rag_pipeline,
) -> CheckpointedExecutionResult:
    """
    Execute one workflow using a fresh, server-generated thread ID.

    The returned workflow_id can be used by trusted server-side code
    to inspect this execution's checkpoint.
    """

    if not isinstance(organization_id, UUID):
        raise ValueError("organization_id must be a UUID.")

    if not isinstance(request, AIWorkflowRequest):
        raise ValueError("request must be an AIWorkflowRequest.")

    if not callable(getattr(graph, "invoke", None)):
        raise ValueError("A compiled LangGraph workflow is required.")

    if request.include_rag and not callable(answer_generator):
        raise ValueError("RAG requires a valid answer generator.")

    if request.model_name and inference_service is None:
        raise ValueError("ML requires an inference service.")

    if not callable(rag_runner):
        raise ValueError("rag_runner must be callable.")

    workflow_id = str(uuid4())

    context = AIWorkflowRuntimeContext(
        db=db,
        organization_id=organization_id,
        request=request,
        answer_generator=answer_generator,
        inference_service=inference_service,
        rag_runner=rag_runner,
    )

    initial_state: AIWorkflowCheckpointState = {
        "workflow_id": workflow_id,
        "status": "started",
        "completed_nodes": [],
        "run_rag": request.include_rag,
        "run_ml": request.model_name is not None,
    }

    config = {
        "configurable": {
            "thread_id": workflow_id,
        }
    }

    graph.invoke(
        initial_state,
        config=config,
        context=context,
    )

    graph.update_state(
        config,
        {"status": "completed"},
    )

    result = AIWorkflowResult(
        rag_result=context.results.get("rag_result"),
        prediction_result=context.results.get("prediction_result"),
    )

    return CheckpointedExecutionResult(
        workflow_id=workflow_id,
        result=result,
    )



def resume_checkpointed_workflow(
    graph,
    workflow_id: str,
    db: Session,
    organization_id: UUID,
    request: AIWorkflowRequest,
    answer_generator: Callable[[str, str], str] | None = None,
    inference_service: Any | None = None,
    rag_runner: Callable[..., RAGResponse] = run_rag_pipeline,
) -> CheckpointedExecutionResult:
    """
    Resume an interrupted workflow using its existing checkpoint.

    The caller must independently authorize access to workflow_id.
    Runtime dependencies are supplied again and are never checkpointed.
    """

    if not isinstance(workflow_id, str):
        raise ValueError("workflow_id must be a string.")

    try:
        UUID(workflow_id)
    except ValueError as exc:
        raise ValueError("workflow_id must be a valid UUID.") from exc

    if not isinstance(organization_id, UUID):
        raise ValueError("organization_id must be a UUID.")

    if not isinstance(request, AIWorkflowRequest):
        raise ValueError("request must be an AIWorkflowRequest.")

    if not callable(getattr(graph, "invoke", None)):
        raise ValueError("A compiled LangGraph workflow is required.")

    if request.include_rag and not callable(answer_generator):
        raise ValueError("RAG requires a valid answer generator.")

    if request.model_name and inference_service is None:
        raise ValueError("ML requires an inference service.")

    if not callable(rag_runner):
        raise ValueError("rag_runner must be callable.")

    config = {
        "configurable": {
            "thread_id": workflow_id,
        }
    }

    snapshot = graph.get_state(config)

    if not snapshot.values:
        raise ValueError("No checkpoint exists for this workflow.")

    if snapshot.values.get("workflow_id") != workflow_id:
        raise ValueError("Checkpoint workflow ID mismatch.")

    if snapshot.values.get("status") == "completed":
        raise ValueError("Workflow has already completed.")

    if not snapshot.next:
        raise ValueError("Workflow has no pending nodes to resume.")

    if snapshot.values.get("run_rag") != request.include_rag:
        raise ValueError("RAG configuration does not match the checkpoint.")

    if snapshot.values.get("run_ml") != (request.model_name is not None):
        raise ValueError("ML configuration does not match the checkpoint.")

    context = AIWorkflowRuntimeContext(
        db=db,
        organization_id=organization_id,
        request=request,
        answer_generator=answer_generator,
        inference_service=inference_service,
        rag_runner=rag_runner,
    )

    graph.invoke(
        None,
        config=config,
        context=context,
    )

    graph.update_state(
        config,
        {"status": "completed"},
    )

    result = AIWorkflowResult(
        rag_result=context.results.get("rag_result"),
        prediction_result=context.results.get("prediction_result"),
    )

    return CheckpointedExecutionResult(
        workflow_id=workflow_id,
        result=result,
    )
