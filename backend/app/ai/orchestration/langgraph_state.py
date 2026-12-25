
from typing import Callable, TypedDict
from uuid import UUID

from sqlalchemy.orm import Session

from app.ai.orchestration.state import AIWorkflowRequest
from app.ml.inference.inference_service import PredictionResult
from app.services.rag_pipeline import RAGResponse


class AIWorkflowGraphState(TypedDict, total=False):
    """
    Shared state passed between NEXA LangGraph nodes.
    The database session and answer generator are runtime dependencies. They are not persisted by this workflow.
    """

    db: Session
    organization_id: UUID
    request: AIWorkflowRequest
    answer_generator: Callable[[str, str], str] | None

    rag_result: RAGResponse
    prediction_result: PredictionResult
