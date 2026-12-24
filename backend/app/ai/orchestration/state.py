from dataclasses import dataclass
from typing import Any

from app.ml.inference.inference_service import PredictionResult
from app.services.rag_pipeline import RAGResponse

@dataclass(frozen=True)
class AIWorkflowRequest:
    """Input contract for a unified NEXA AI workflow."""

    query : str | None = None
    include_rag : bool = True

    top_k: int = 5
    min_similarity: float | None = None
    max_context_chars: int = 12_000

    model_name: str | None = None
    records: list[dict[str, Any]] | None = None
    model_alias: str = "champion"

    def __post_init__(self) -> None:
        if not isinstance(self.include_rag , bool):
            raise ValueError("include_rag must be a boolean.")

        if self.include_rag:
            if not isinstance(self.query, str) or not self.query.strip():
                raise ValueError(
                    "A non-empty query is required when RAG is enabled."
                )

        if self.query is not None:
            if not isinstance(self.query, str) or not self.query.strip():
                raise ValueError("query must be a non-empty string.")

        has_model_name = self.model_name is not None
        has_records = self.records is not None

        if has_model_name != has_records:
            raise ValueError(
                "model_name and records must be provided together."
            )

        if not self.include_rag and not has_model_name:
            raise ValueError(
                "At least one AI capability must be enabled."
            )

        if has_model_name:
            if not isinstance(self.model_name, str) or not self.model_name.strip():
                raise ValueError("model_name must be a non-empty string.")

            if not isinstance(self.model_alias, str) or not self.model_alias.strip():
                raise ValueError("model_alias must be a non-empty string.")



@dataclass(frozen=True)
class AIWorkflowResult:
    """Combined output from the enabled AI capabilities."""

    rag_result: RAGResponse | None = None

    prediction_result: PredictionResult | None = None

    