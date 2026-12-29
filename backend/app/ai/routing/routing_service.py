from dataclasses import dataclass

from app.ai.routing.contracts import (
    ModelCandidate,
    RoutingContext,
    RoutingDecision,
)
from app.ai.routing.exceptions import (
    ModelNotRegisteredError,
    ModelRoutingError,
)
from app.ai.routing.registry import ModelRegistry
from app.ai.routing.router import DeterministicModelRouter
from app.services.llm_provider import LLMProvider


@dataclass(frozen=True)
class RoutedModel:
    """A routing decision paired with its executable provider adapter."""

    decision: RoutingDecision
    provider_adapter: LLMProvider

    def __post_init__(self) -> None:
        if not isinstance(self.decision, RoutingDecision):
            raise TypeError("decision must be a RoutingDecision.")

        if not callable(getattr(self.provider_adapter, "generate", None)):
            raise TypeError(
                "provider_adapter must implement generate(request)."
            )

    @property
    def candidate(self) -> ModelCandidate:
        return self.decision.candidate


class ModelRoutingService:
    """Coordinates task-based model selection and adapter resolution."""

    def __init__(
        self,
        registry: ModelRegistry,
        router: DeterministicModelRouter | None = None,
    ) -> None:
        if not isinstance(registry, ModelRegistry):
            raise TypeError("registry must be a ModelRegistry.")

        self.registry = registry
        self.router = router or DeterministicModelRouter()

    def route_candidates(
        self,
        context: RoutingContext,
    ) -> tuple[RoutedModel, ...]:
        """Resolve all eligible models in deterministic priority order."""

        if not isinstance(context, RoutingContext):
            raise TypeError("context must be a RoutingContext.")

        decisions = self.router.route_all(
            context=context,
            candidates=self.registry.get_candidates(),
        )

        routed_models: list[RoutedModel] = []

        for decision in decisions:
            try:
                registration = self.registry.resolve(
                    provider=decision.candidate.provider,
                    model=decision.candidate.model,
                )
            except ModelNotRegisteredError as exc:
                raise ModelRoutingError(
                    "Selected model could not be resolved in the registry."
                ) from exc

            routed_models.append(
                RoutedModel(
                    decision=decision,
                    provider_adapter=registration.provider_adapter,
                )
            )

        return tuple(routed_models)

    def route(self, context: RoutingContext) -> RoutedModel:
        """Preserve the original single-model routing interface."""

        return self.route_candidates(context)[0]