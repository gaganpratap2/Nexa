
from decimal import Decimal

import pytest

from app.ai.routing.contracts import ModelCandidate, RoutingContext
from app.ai.routing.fallback_provider import FallbackLLMProvider
from app.ai.routing.registry import ModelRegistry
from app.ai.routing.routing_service import ModelRoutingService
from app.services.llm_provider import LLMRequest, LLMResponse
from app.services.openai_provider import LLMProviderError


class FakeProvider:
    def __init__(self, model, error=None):
        self.model = model
        self.error = error
        self.calls = 0

    def generate(self, request):
        self.calls += 1

        if self.error is not None:
            raise self.error

        return LLMResponse(
            content=f"Response from {self.model}",
            provider="openai",
            model=self.model,
        )


def make_request():
    return LLMRequest(
        system_message="You are NEXA.",
        user_message="Explain authentication.",
    )


def make_context(request):
    return RoutingContext(
        task="generation",
        estimated_input_tokens=100,
        requested_output_tokens=request.max_output_tokens,
    )


def make_setup(providers, max_attempts=2):
    registry = ModelRegistry()

    for model, provider, priority in providers:
        registry.register(
            ModelCandidate(
                provider="openai",
                model=model,
                supported_tasks=("generation",),
                priority=priority,
            ),
            provider,
        )

    service = ModelRoutingService(registry)

    fallback = FallbackLLMProvider(
        routing_service=service,
        context_factory=make_context,
        max_attempts=max_attempts,
    )

    return fallback


def test_primary_model_success_does_not_attempt_fallback():
    primary = FakeProvider("primary")
    secondary = FakeProvider("secondary")

    fallback = make_setup([
        ("primary", primary, 1),
        ("secondary", secondary, 2),
    ])

    response = fallback.generate(make_request())

    assert response.model == "primary"
    assert primary.calls == 1
    assert secondary.calls == 0


def test_retryable_failure_uses_secondary_model():
    primary = FakeProvider(
        "primary",
        LLMProviderError(
            "Temporary failure",
            retryable=True,
        ),
    )
    secondary = FakeProvider("secondary")

    fallback = make_setup([
        ("primary", primary, 1),
        ("secondary", secondary, 2),
    ])

    response = fallback.generate(make_request())

    assert response.model == "secondary"
    assert primary.calls == 1
    assert secondary.calls == 1


def test_permanent_failure_does_not_use_secondary_model():
    primary_error = LLMProviderError(
        "Authentication failed",
        retryable=False,
    )

    primary = FakeProvider("primary", primary_error)
    secondary = FakeProvider("secondary")

    fallback = make_setup([
        ("primary", primary, 1),
        ("secondary", secondary, 2),
    ])

    with pytest.raises(LLMProviderError) as exc_info:
        fallback.generate(make_request())

    assert exc_info.value is primary_error
    assert primary.calls == 1
    assert secondary.calls == 0


def test_all_retryable_failures_raise_last_error():
    primary = FakeProvider(
        "primary",
        LLMProviderError("Primary unavailable", retryable=True),
    )
    secondary_error = LLMProviderError(
        "Secondary unavailable",
        retryable=True,
    )
    secondary = FakeProvider("secondary", secondary_error)

    fallback = make_setup([
        ("primary", primary, 1),
        ("secondary", secondary, 2),
    ])

    with pytest.raises(LLMProviderError) as exc_info:
        fallback.generate(make_request())

    assert exc_info.value is secondary_error
    assert primary.calls == 1
    assert secondary.calls == 1


def test_max_attempts_limits_fallback_calls():
    primary = FakeProvider(
        "primary",
        LLMProviderError("Primary unavailable", retryable=True),
    )
    secondary = FakeProvider(
        "secondary",
        LLMProviderError("Secondary unavailable", retryable=True),
    )
    tertiary = FakeProvider("tertiary")

    fallback = make_setup(
        [
            ("primary", primary, 1),
            ("secondary", secondary, 2),
            ("tertiary", tertiary, 3),
        ],
        max_attempts=2,
    )

    with pytest.raises(LLMProviderError):
        fallback.generate(make_request())

    assert primary.calls == 1
    assert secondary.calls == 1
    assert tertiary.calls == 0


def test_unexpected_exception_does_not_trigger_fallback():
    primary = FakeProvider(
        "primary",
        RuntimeError("Unexpected programming error"),
    )
    secondary = FakeProvider("secondary")

    fallback = make_setup([
        ("primary", primary, 1),
        ("secondary", secondary, 2),
    ])

    with pytest.raises(RuntimeError):
        fallback.generate(make_request())

    assert primary.calls == 1
    assert secondary.calls == 0


@pytest.mark.parametrize("max_attempts", [0, -1, True, 1.5, "2"])
def test_invalid_max_attempts_is_rejected(max_attempts):
    service = ModelRoutingService(ModelRegistry())

    with pytest.raises(ValueError, match="max_attempts"):
        FallbackLLMProvider(
            routing_service=service,
            context_factory=make_context,
            max_attempts=max_attempts,
        )


def test_invalid_routing_service_is_rejected():
    with pytest.raises(TypeError, match="routing_service"):
        FallbackLLMProvider(
            routing_service=object(),
            context_factory=make_context,
        )


def test_invalid_context_factory_result_is_rejected():
    service = ModelRoutingService(ModelRegistry())

    fallback = FallbackLLMProvider(
        routing_service=service,
        context_factory=lambda request: "invalid",
    )

    with pytest.raises(TypeError, match="RoutingContext"):
        fallback.generate(make_request())


def test_invalid_provider_response_is_rejected():
    class InvalidProvider:
        def generate(self, request):
            return "not an LLMResponse"

    fallback = make_setup([
        ("primary", InvalidProvider(), 1),
    ])

    with pytest.raises(TypeError, match="LLMResponse"):
        fallback.generate(make_request())



import time


def test_fallback_passes_only_remaining_execution_budget():
    class TimedProvider:
        def __init__(self, model, error=None, delay=0):
            self.model = model
            self.error = error
            self.delay = delay
            self.received_timeouts = []

        def generate(self, request):
            self.received_timeouts.append(request.timeout_seconds)

            if self.delay:
                time.sleep(self.delay)

            if self.error:
                raise self.error

            return LLMResponse(
                content="Success",
                provider="openai",
                model=self.model,
            )

    primary = TimedProvider(
        "primary",
        error=LLMProviderError(
            "Temporary failure",
            retryable=True,
        ),
        delay=0.05,
    )
    secondary = TimedProvider("secondary")

    fallback = make_setup([
        ("primary", primary, 1),
        ("secondary", secondary, 2),
    ])

    request = LLMRequest(
        system_message="You are NEXA.",
        user_message="Explain authentication.",
        timeout_seconds=2.0,
    )

    response = fallback.generate(request)

    assert response.model == "secondary"
    # assert primary.received_timeouts[0] == 2.0
    assert primary.received_timeouts[0] == pytest.approx(
        2.0,
        abs=0.01,
    )
    assert 1.0 <= secondary.received_timeouts[0] < 2.0


def test_fallback_does_not_start_attempt_without_one_second_remaining():
    primary = FakeProvider(
        "primary",
        LLMProviderError(
            "Temporary failure",
            retryable=True,
        ),
    )
    secondary = FakeProvider("secondary")

    fallback = make_setup([
        ("primary", primary, 1),
        ("secondary", secondary, 2),
    ])

    request = LLMRequest(
        system_message="You are NEXA.",
        user_message="Explain authentication.",
        timeout_seconds=1.0,
    )

    with pytest.raises(
        LLMProviderError,
        match="execution budget was exhausted",
    ):
        fallback.generate(request)

    assert primary.calls == 1
    assert secondary.calls == 0


def test_late_success_is_rejected_after_execution_budget():
    class SlowProvider:
        def __init__(self):
            self.calls = 0

        def generate(self, request):
            self.calls += 1
            time.sleep(1.1)

            return LLMResponse(
                content="Late response",
                provider="openai",
                model="primary",
            )

    primary = SlowProvider()
    secondary = FakeProvider("secondary")

    fallback = make_setup([
        ("primary", primary, 1),
        ("secondary", secondary, 2),
    ])

    request = LLMRequest(
        system_message="You are NEXA.",
        user_message="Explain authentication.",
        timeout_seconds=1.0,
    )

    with pytest.raises(
        LLMProviderError,
        match="execution budget was exhausted",
    ):
        fallback.generate(request)

    assert primary.calls == 1
    assert secondary.calls == 0


def test_total_budget_includes_routing_context_creation():
    primary = FakeProvider("primary")
    secondary = FakeProvider("secondary")

    fallback = make_setup([
        ("primary", primary, 1),
        ("secondary", secondary, 2),
    ])

    def slow_context_factory(request):
        time.sleep(1.05)
        return make_context(request)

    fallback.context_factory = slow_context_factory

    request = LLMRequest(
        system_message="You are NEXA.",
        user_message="Explain authentication.",
        timeout_seconds=1.0,
    )

    with pytest.raises(
        LLMProviderError,
        match="execution budget was exhausted",
    ):
        fallback.generate(request)

    assert primary.calls == 0
    assert secondary.calls == 0
