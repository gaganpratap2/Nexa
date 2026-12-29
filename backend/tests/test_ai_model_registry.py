from decimal import Decimal

import pytest

from app.ai.routing.contracts import ModelCandidate
from app.ai.routing.exceptions import (
    ModelNotRegisteredError,
    ModelRegistrationError,
)
from app.ai.routing.registry import ModelRegistry
from app.services.llm_provider import LLMResponse


class FakeProvider:
    def __init__(self, model="test-model"):
        self.model = model

    def generate(self, request):
        return LLMResponse(
            content="test response",
            provider="openai",
            model=self.model,
        )


@pytest.fixture
def candidate():
    return ModelCandidate(
        provider="openai",
        model="test-model",
        supported_tasks=("generation",),
        priority=10,
        input_cost_per_million=Decimal("1"),
        output_cost_per_million=Decimal("2"),
    )


def test_register_and_resolve_model(candidate):
    registry = ModelRegistry()
    adapter = FakeProvider()

    registry.register(candidate, adapter)

    registration = registry.resolve("openai", "test-model")

    assert registration.candidate == candidate
    assert registration.provider_adapter is adapter


def test_provider_name_is_case_insensitive(candidate):
    registry = ModelRegistry()

    registry.register(candidate, FakeProvider())

    registration = registry.resolve("OPENAI", "test-model")

    assert registration.candidate == candidate


def test_duplicate_registration_is_rejected(candidate):
    registry = ModelRegistry()

    registry.register(candidate, FakeProvider())

    with pytest.raises(ModelRegistrationError):
        registry.register(candidate, FakeProvider())


def test_invalid_adapter_is_rejected(candidate):
    registry = ModelRegistry()

    with pytest.raises(ModelRegistrationError):
        registry.register(candidate, object())


def test_mismatched_adapter_model_is_rejected(candidate):
    registry = ModelRegistry()

    with pytest.raises(ModelRegistrationError):
        registry.register(
            candidate,
            FakeProvider(model="different-model"),
        )


def test_unregistered_model_raises_error():
    registry = ModelRegistry()

    with pytest.raises(ModelNotRegisteredError):
        registry.resolve("openai", "unknown-model")


def test_get_candidates(candidate):
    registry = ModelRegistry()

    registry.register(candidate, FakeProvider())

    assert registry.get_candidates() == (candidate,)


def test_unregister_model(candidate):
    registry = ModelRegistry()

    registry.register(candidate, FakeProvider())
    registry.unregister("openai", "test-model")

    assert len(registry) == 0


def test_unregister_unknown_model_raises_error():
    registry = ModelRegistry()

    with pytest.raises(ModelNotRegisteredError):
        registry.unregister("openai", "unknown-model")


def test_empty_registry():
    registry = ModelRegistry()

    assert len(registry) == 0
    assert registry.get_candidates() == ()


def test_registry_rejects_invalid_candidate():
    registry = ModelRegistry()

    with pytest.raises(TypeError):
        registry.register(object(), FakeProvider())