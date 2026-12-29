
from decimal import Decimal
from typing import Iterable, Protocol, runtime_checkable

from app.ai.routing.contracts import (
    ModelCandidate,
    RoutingContext,
    RoutingDecision,
)
from app.ai.routing.exceptions import NoEligibleModelError
from app.services.llm_pricing import LLMPricingCalculator


@runtime_checkable
class ModelRouter(Protocol):
    """Interface implemented by NEXA model-routing strategies."""

    def route(
        self,
        context: RoutingContext,
        candidates: Iterable[ModelCandidate],
    ) -> RoutingDecision:
        ...


class DeterministicModelRouter:
    """
    Selects models using task compatibility, availability,
    token limits, centralized pricing, budget constraints,
    and deterministic priority.
    """

    def __init__(
        self,
        pricing_calculator: LLMPricingCalculator | None = None,
    ) -> None:
        self.pricing_calculator = (
            pricing_calculator or LLMPricingCalculator.from_settings()
        )

    def _estimate_cost(
        self,
        candidate: ModelCandidate,
        context: RoutingContext,
    ) -> Decimal | None:
        estimate = self.pricing_calculator.calculate(
            provider=candidate.provider,
            model=candidate.model,
            input_tokens=context.estimated_input_tokens,
            output_tokens=context.requested_output_tokens,
        )

        if estimate is None:
            return None

        return estimate.estimated_cost_usd

    def route_all(
        self,
        context: RoutingContext,
        candidates: Iterable[ModelCandidate],
    ) -> tuple[RoutingDecision, ...]:
        """Return every eligible candidate in deterministic priority order."""

        if not isinstance(context, RoutingContext):
            raise TypeError("context must be a RoutingContext.")

        candidates = tuple(candidates)

        if not candidates:
            raise NoEligibleModelError(
                "No model candidates were provided."
            )

        eligible: list[
            tuple[ModelCandidate, Decimal | None]
        ] = []

        seen_models: set[tuple[str, str]] = set()

        total_tokens = (
            context.estimated_input_tokens
            + context.requested_output_tokens
        )

        for candidate in candidates:
            if not isinstance(candidate, ModelCandidate):
                raise TypeError(
                    "Every routing candidate must be a ModelCandidate."
                )

            identity = (
                candidate.provider.strip().lower(),
                candidate.model.strip(),
            )

            if identity in seen_models:
                raise ValueError(
                    "Duplicate provider/model candidate detected: "
                    f"{identity[0]}/{identity[1]}."
                )

            seen_models.add(identity)

            if not candidate.enabled:
                continue

            if context.task not in candidate.supported_tasks:
                continue

            if (
                candidate.max_context_tokens is not None
                and total_tokens > candidate.max_context_tokens
            ):
                continue

            if (
                candidate.max_output_tokens is not None
                and context.requested_output_tokens
                > candidate.max_output_tokens
            ):
                continue

            estimated_cost = self._estimate_cost(
                candidate,
                context,
            )

            if context.max_cost_usd is not None:
                if estimated_cost is None:
                    continue

                if estimated_cost > context.max_cost_usd:
                    continue

            eligible.append((candidate, estimated_cost))

        if not eligible:
            raise NoEligibleModelError(
                "No enabled model satisfies the routing requirements."
            )

        eligible.sort(
            key=lambda item: (
                item[0].priority,
                item[0].provider.strip().lower(),
                item[0].model,
            )
        )

        return tuple(
            RoutingDecision(
                candidate=candidate,
                reason=(
                    f"Selected {candidate.provider}/{candidate.model} "
                    "because it is eligible and has the highest "
                    "routing priority."
                ),
                estimated_cost_usd=estimated_cost,
            )
            for candidate, estimated_cost in eligible
        )

    def route(
        self,
        context: RoutingContext,
        candidates: Iterable[ModelCandidate],
    ) -> RoutingDecision:
        """Preserve the original single-model routing interface."""

        return self.route_all(
            context=context,
            candidates=candidates,
        )[0]
