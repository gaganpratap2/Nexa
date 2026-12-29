
import logging
import time
from collections.abc import Callable

from app.ai.routing.contracts import RoutingContext
from app.ai.routing.routing_service import ModelRoutingService
from app.core.metrics import record_llm_fallback_attempt
from app.services.llm_provider import LLMRequest, LLMResponse
from app.services.openai_provider import LLMProviderError


logger = logging.getLogger(__name__)


class FallbackLLMProvider:
    """
    Executes LLM requests using ordered model candidates.

    Only explicitly retryable provider failures trigger fallback.
    Unexpected exceptions and permanent provider failures propagate.
    """

    def __init__(
        self,
        routing_service: ModelRoutingService,
        context_factory: Callable[[LLMRequest], RoutingContext],
        max_attempts: int = 2,
    ) -> None:
        if not isinstance(routing_service, ModelRoutingService):
            raise TypeError(
                "routing_service must be a ModelRoutingService."
            )

        if not callable(context_factory):
            raise TypeError(
                "context_factory must be callable."
            )

        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or max_attempts <= 0
        ):
            raise ValueError(
                "max_attempts must be a positive integer."
            )

        self.routing_service = routing_service
        self.context_factory = context_factory
        self.max_attempts = max_attempts

    def generate(self, request: LLMRequest) -> LLMResponse:
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest.")

        context = self.context_factory(request)

        if not isinstance(context, RoutingContext):
            raise TypeError(
                "context_factory must return a RoutingContext."
            )

        routed_models = self.routing_service.route_candidates(context)

        candidates = routed_models[:self.max_attempts]

        last_error: LLMProviderError | None = None

        for attempt, routed_model in enumerate(candidates, start=1):
            candidate = routed_model.candidate
            started_at = time.perf_counter()

            try:
                response = routed_model.provider_adapter.generate(request)

                latency_seconds = time.perf_counter() - started_at

                if not isinstance(response, LLMResponse):
                    raise TypeError(
                        "Provider adapter must return an LLMResponse."
                    )

                record_llm_fallback_attempt(
                    provider=candidate.provider,
                    model=candidate.model,
                    status="succeeded",
                    latency_seconds=latency_seconds,
                    attempt=attempt,
                )

                logger.info(
                    "llm_fallback_attempt_succeeded",
                    extra={
                        "provider": candidate.provider,
                        "model": candidate.model,
                        "attempt": attempt,
                        "max_attempts": len(candidates),
                        "status": "success",
                    },
                )

                return response

            except LLMProviderError as exc:
                latency_seconds = time.perf_counter() - started_at
                last_error = exc

                record_llm_fallback_attempt(
                    provider=candidate.provider,
                    model=candidate.model,
                    status="failed",
                    latency_seconds=latency_seconds,
                    attempt=attempt,
                )

                logger.warning(
                    "llm_fallback_attempt_failed",
                    extra={
                        "provider": candidate.provider,
                        "model": candidate.model,
                        "attempt": attempt,
                        "max_attempts": len(candidates),
                        "retryable": exc.retryable,
                        "error_type": type(exc).__name__,
                        "status": "failure",
                    },
                )

                if not exc.retryable:
                    raise

                if attempt >= len(candidates):
                    raise

        if last_error is not None:
            raise last_error

        raise RuntimeError(
            "No model attempt was executed."
        )
