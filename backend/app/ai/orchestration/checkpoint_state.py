
from typing import Literal, TypedDict


class AIWorkflowCheckpointState(TypedDict, total=False):
    """
    Allowlisted workflow metadata.

    This state is checkpointed, so it must never contain:
    - Database sessions
    - Organization or user identifiers
    - Prompts or document content
    - Input records or predictions
    - Provider responses or credentials
    """

    workflow_id: str
    status: Literal["started", "running", "completed", "failed"]
    completed_nodes: list[str]
    run_rag: bool
    run_ml: bool
