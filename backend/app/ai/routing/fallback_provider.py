import logging
import time
from collections.abc import Callable
from dataclasses import replace

from app.ai.routing.contracts import RoutingContext
from app.ai.routing.routing_service import ModelRoutingService
from app.core.metrics import record_llm_fallback_attempt
from app.services.llm_provider import LLMRequest, LLMResponse
from app.services.openai_provider import LLMProviderError


logger = logging.getLogger(__name__)


class FallbackLLMProvider:
    """
    Executes LLM requests using ordered model candidates.

    The request timeout is the total execution budget across
    context creation, routing, and provider attempts.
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

    @staticmethod
    def _budget_exhausted(
        *,
        provider: str,
        model: str,
        started_at: float,
    ) -> LLMProviderError:
        latency_ms = max(
            0,
            round((time.perf_counter() - started_at) * 1000),
        )

        return LLMProviderError(
            "LLM execution budget was exhausted before a response "
            "could be returned.",
            provider=provider,
            model=model,
            latency_ms=latency_ms,
            retryable=False,
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest.")

        execution_started_at = time.perf_counter()
        deadline = execution_started_at + request.timeout_seconds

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

            remaining_seconds = deadline - time.perf_counter()

            if remaining_seconds <= 0:
                raise self._budget_exhausted(
                    provider=candidate.provider,
                    model=candidate.model,
                    started_at=execution_started_at,
                )

            if attempt == 1:
                # Allow the first attempt to start even if routing
                # consumed a few milliseconds of the original budget.
                attempt_timeout = max(
                    1.0,
                    min(request.timeout_seconds, remaining_seconds),
                )
            else:
                # Do not start another attempt without one full
                # second remaining.
                if remaining_seconds < 1.0:
                    raise self._budget_exhausted(
                        provider=candidate.provider,
                        model=candidate.model,
                        started_at=execution_started_at,
                    )

                attempt_timeout = min(
                    request.timeout_seconds,
                    remaining_seconds,
                )

            attempt_request = replace(
                request,
                timeout_seconds=attempt_timeout,
            )

            attempt_started_at = time.perf_counter()

            try:
                response = routed_model.provider_adapter.generate(
                    attempt_request
                )

                latency_seconds = (
                    time.perf_counter() - attempt_started_at
                )

                if not isinstance(response, LLMResponse):
                    raise TypeError(
                        "Provider adapter must return an LLMResponse."
                    )

                if time.perf_counter() >= deadline:
                    raise self._budget_exhausted(
                        provider=candidate.provider,
                        model=candidate.model,
                        started_at=execution_started_at,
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
                latency_seconds = (
                    time.perf_counter() - attempt_started_at
                )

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

                # The overall deadline takes precedence over retries.
                if time.perf_counter() >= deadline:
                    raise self._budget_exhausted(
                        provider=candidate.provider,
                        model=candidate.model,
                        started_at=execution_started_at,
                    ) from exc

                if not exc.retryable:
                    raise

                if attempt >= len(candidates):
                    raise

        if last_error is not None:
            raise last_error

        raise RuntimeError("No model attempt was executed.")