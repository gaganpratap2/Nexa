
from decimal import Decimal

import pytest

from app.ai.routing.contracts import ModelCandidate, RoutingContext
from app.ai.routing.exceptions import NoEligibleModelError
from app.ai.routing.fallback_provider import FallbackLLMProvider
from app.ai.routing.registry import ModelRegistry
from app.ai.routing.routing_service import ModelRoutingService
from app.services.llm_provider import LLMRequest, LLMResponse
from app.services.openai_provider import LLMProviderError


class FakeProvider:
    """Deterministic provider adapter for routing integration tests."""

    def __init__(
        self,
        model: str,
        *,
        error: Exception | None = None,
        content: str | None = None,
    ):
        self.model = model
        self.error = error
        self.content = content or f"response-from-{model}"
        self.calls: list[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)

        if self.error is not None:
            raise self.error

        return LLMResponse(
            content=self.content,
            provider="openai",
            model=self.model,
            input_tokens=100,
            output_tokens=50,
        )


def make_candidate(
    model: str,
    priority: int,
    *,
    task: str = "generation",
) -> ModelCandidate:
    return ModelCandidate(
        provider="openai",
        model=model,
        supported_tasks=(task,),
        priority=priority,
        input_cost_per_million=Decimal("1"),
        output_cost_per_million=Decimal("2"),
    )


def make_request(
    timeout_seconds: float = 60.0,
) -> LLMRequest:
    return LLMRequest(
        system_message="You are a helpful assistant.",
        user_message="Explain model routing.",
        max_output_tokens=256,
        timeout_seconds=timeout_seconds,
    )


def make_fallback_provider(
    providers: list[FakeProvider],
    *,
    max_attempts: int = 2,
    context_factory=None,
) -> FallbackLLMProvider:
    registry = ModelRegistry()

    for priority, provider in enumerate(providers, start=1):
        registry.register(
            make_candidate(provider.model, priority),
            provider,
        )

    routing_service = ModelRoutingService(registry)

    return FallbackLLMProvider(
        routing_service=routing_service,
        context_factory=(
            context_factory
            or (lambda request: RoutingContext(task="generation"))
        ),
        max_attempts=max_attempts,
    )


def retryable_error(model: str) -> LLMProviderError:
    return LLMProviderError(
        "Temporary provider failure.",
        provider="openai",
        model=model,
        retryable=True,
    )


def permanent_error(model: str) -> LLMProviderError:
    return LLMProviderError(
        "Permanent provider failure.",
        provider="openai",
        model=model,
        retryable=False,
    )


def test_complete_routing_pipeline_uses_primary_provider():
    primary = FakeProvider("primary-model")
    secondary = FakeProvider("secondary-model")

    provider = make_fallback_provider([primary, secondary])

    response = provider.generate(make_request())

    assert response.content == "response-from-primary-model"
    assert response.model == "primary-model"

    assert len(primary.calls) == 1
    assert len(secondary.calls) == 0


def test_complete_routing_pipeline_falls_back_after_retryable_error():
    primary = FakeProvider(
        "primary-model",
        error=retryable_error("primary-model"),
    )
    secondary = FakeProvider("secondary-model")

    provider = make_fallback_provider([primary, secondary])

    response = provider.generate(make_request())

    assert response.content == "response-from-secondary-model"
    assert response.model == "secondary-model"

    assert len(primary.calls) == 1
    assert len(secondary.calls) == 1


def test_complete_routing_pipeline_stops_on_permanent_error():
    primary = FakeProvider(
        "primary-model",
        error=permanent_error("primary-model"),
    )
    secondary = FakeProvider("secondary-model")

    provider = make_fallback_provider([primary, secondary])

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(make_request())

    assert exc_info.value.retryable is False
    assert len(primary.calls) == 1
    assert len(secondary.calls) == 0


def test_complete_routing_pipeline_raises_when_all_providers_fail():
    primary = FakeProvider(
        "primary-model",
        error=retryable_error("primary-model"),
    )
    secondary = FakeProvider(
        "secondary-model",
        error=retryable_error("secondary-model"),
    )

    provider = make_fallback_provider([primary, secondary])

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(make_request())

    assert exc_info.value.model == "secondary-model"
    assert len(primary.calls) == 1
    assert len(secondary.calls) == 1


def test_max_attempts_limits_provider_execution():
    primary = FakeProvider(
        "primary-model",
        error=retryable_error("primary-model"),
    )
    secondary = FakeProvider("secondary-model")
    tertiary = FakeProvider("tertiary-model")

    provider = make_fallback_provider(
        [primary, secondary, tertiary],
        max_attempts=1,
    )

    with pytest.raises(LLMProviderError):
        provider.generate(make_request())

    assert len(primary.calls) == 1
    assert len(secondary.calls) == 0
    assert len(tertiary.calls) == 0


def test_routing_selects_only_candidates_supporting_requested_task():
    registry = ModelRegistry()

    summarization = FakeProvider("summary-model")
    generation = FakeProvider("generation-model")

    registry.register(
        make_candidate(
            "summary-model",
            priority=1,
            task="summarization",
        ),
        summarization,
    )

    registry.register(
        make_candidate(
            "generation-model",
            priority=10,
            task="generation",
        ),
        generation,
    )

    routing_service = ModelRoutingService(registry)

    result = routing_service.route_candidates(
        RoutingContext(task="generation")
    )

    assert len(result) == 1
    assert result[0].candidate.model == "generation-model"


def test_complete_pipeline_rejects_unsupported_task():
    primary = FakeProvider("primary-model")

    provider = make_fallback_provider(
        [primary],
        context_factory=lambda request: RoutingContext(
            task="unsupported-task"
        ),
    )

    with pytest.raises(NoEligibleModelError):
        provider.generate(make_request())

    assert len(primary.calls) == 0


def test_fallback_attempts_preserve_request_configuration():
    primary = FakeProvider(
        "primary-model",
        error=retryable_error("primary-model"),
    )
    secondary = FakeProvider("secondary-model")

    provider = make_fallback_provider([primary, secondary])

    request = LLMRequest(
        system_message="System instructions",
        user_message="Test request",
        max_output_tokens=512,
        temperature=0.5,
        timeout_seconds=30.0,
    )

    provider.generate(request)

    assert primary.calls[0].system_message == request.system_message
    assert secondary.calls[0].system_message == request.system_message

    assert primary.calls[0].user_message == request.user_message
    assert secondary.calls[0].user_message == request.user_message

    assert primary.calls[0].max_output_tokens == 512
    assert secondary.calls[0].max_output_tokens == 512

    assert primary.calls[0].temperature == 0.5
    assert secondary.calls[0].temperature == 0.5

    assert primary.calls[0].timeout_seconds <= 30.0
    assert secondary.calls[0].timeout_seconds <= 30.0
