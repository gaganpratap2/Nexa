from decimal import Decimal
from typing import Iterable, Protocol, runtime_checkable

from app.ai.routing.contracts import (
    ModelCandidate,
    RoutingContext,
    RoutingDecision,
)
from app.ai.routing.exceptions import NoEligibleModelError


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
    Selects a model using task compatibility, availability,
    token limits, optional cost constraints, and priority.
    """

    @staticmethod
    def _estimate_cost(
        candidate: ModelCandidate,
        context: RoutingContext,
    ) ->Decimal | None:
        if (
            candidate.input_cost_per_million is None
            or candidate.output_cost_per_million is None
        ):
            return None

        input_cost = (
            Decimal(context.estimated_input_tokens)
            * candidate.input_cost_per_million
            / Decimal(1_000_000)
        )

        output_cost = (
            Decimal(context.requested_output_tokens)
            * candidate.output_cost_per_million
            / Decimal(1_000_000)
        )

        return input_cost + output_cost


    def route(
        self,
        context: RoutingContext,
        candidates: Iterable[ModelCandidate],
    ) -> RoutingDecision:

        if not isinstance(context, RoutingContext):
            raise TypeError("context must be a RoutingContext.")

        
        candidates = tuple(candidates)

        if not candidates:
            raise NoEligibleModelError("No model candidates were provided.")

        eligible: list[tuple[ModelCandidate, Decimal | None]] = []
        
        for candidate in candidates:
            if not isinstance(candidate, ModelCandidate):
                raise TypeError(
                    "Every routing candidate must be a ModelCandidate."
                )

            if not candidate.enabled:
                continue

            if context.task not in candidate.supported_tasks:
                continue

            total_tokens = (
                context.estimated_input_tokens
                + context.requested_output_tokens
            )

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

            estimated_cost = self._estimate_cost(candidate, context)

            if (
                context.max_cost_usd is not None
                and (
                    estimated_cost is None
                    or estimated_cost > context.max_cost_usd
                )
            ):
                continue

            eligible.append((candidate, estimated_cost))

        if not eligible:
            raise NoEligibleModelError(
                "No enabled model satisfies the routing requirements."
            )

        eligible.sort(
            key=lambda item: (
                item[0].priority,
                item[0].provider,
                item[0].model,
            )
        )


        selected, estimated_cost = eligible[0]

        return RoutingDecision(
            candidate=selected,
            reason=(
                f"Selected {selected.provider}/{selected.model} "
                f"because it is eligible and has the highest routing priority."
            ),
            estimated_cost_usd=estimated_cost,
        )    


