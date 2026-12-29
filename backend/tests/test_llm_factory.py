from types import SimpleNamespace
from unittest.mock import MagicMock
from app.ai.routing.fallback_provider import FallbackLLMProvider

import pytest
from pydantic import SecretStr

from app.services import llm_factory
from app.services.llm_provider import (
    LLMAnswerGenerator,
    LLMRequest,
    LLMResponse,
)


class FakeProvider:
    def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            content="JWT uses signed tokens [S1].",
            provider="fake",
            model="fake-model",
        )


def make_settings(**overrides):
    values = {
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": SecretStr("test-key"),
        "OPENAI_MODEL": "test-model",
        "LLM_MAX_OUTPUT_TOKENS": 700,
        "LLM_TEMPERATURE": 0.2,
        "LLM_TIMEOUT_SECONDS": 45.0,
        "OPENAI_MAX_RETRIES": 2,
    }
    values.update(overrides)

    return SimpleNamespace(**values)


def test_factory_creates_answer_generator(monkeypatch):
    fake_provider = FakeProvider()

    provider_constructor = MagicMock(
        return_value=fake_provider
    )
    monkeypatch.setattr(
        llm_factory,
        "OpenAIProvider",
        provider_constructor,
    )

    settings = make_settings()

    generator = llm_factory.create_answer_generator(settings)

    assert isinstance(generator, LLMAnswerGenerator)

    provider_constructor.assert_called_once_with(
        model="test-model",
        api_key="test-key",
        max_retries=2,
    )

    assert generator.provider is fake_provider
    assert generator.max_output_tokens == 700
    assert generator.temperature == 0.2
    assert generator.timeout_seconds == 45.0


def test_factory_generator_works_with_provider():
    generator = LLMAnswerGenerator(FakeProvider())

    answer = generator(
        "You are NEXA.",
        "Explain JWT authentication.",
    )

    assert answer == "JWT uses signed tokens [S1]."


def test_factory_rejects_unsupported_provider():
    settings = make_settings(LLM_PROVIDER="unknown")

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        llm_factory.create_answer_generator(settings)


def test_factory_requires_model():
    settings = make_settings(OPENAI_MODEL=None)

    with pytest.raises(ValueError, match="OPENAI_MODEL"):
        llm_factory.create_answer_generator(settings)


def test_factory_requires_api_key():
    settings = make_settings(OPENAI_API_KEY=None)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        llm_factory.create_answer_generator(settings)



def test_factory_passes_custom_retry_count(monkeypatch):
    fake_provider = FakeProvider()

    provider_constructor = MagicMock(
        return_value=fake_provider
    )

    monkeypatch.setattr(
        llm_factory,
        "OpenAIProvider",
        provider_constructor,
    )

    settings = make_settings(OPENAI_MAX_RETRIES=4)

    llm_factory.create_answer_generator(settings)

    provider_constructor.assert_called_once_with(
        model="test-model",
        api_key="test-key",
        max_retries=4,
    )





def test_factory_rejects_duplicate_fallback_models():
    settings = make_settings(
        LLM_FALLBACK_MODELS="fallback-a, fallback-a",
    )

    with pytest.raises(ValueError, match="duplicate"):
        llm_factory.create_answer_generator(settings)


def test_factory_rejects_primary_model_as_fallback():
    settings = make_settings(
        LLM_FALLBACK_MODELS="test-model",
    )

    with pytest.raises(ValueError, match="Primary model"):
        llm_factory.create_answer_generator(settings)


def test_factory_rejects_empty_fallback_entry():
    settings = make_settings(
        LLM_FALLBACK_MODELS="fallback-a,,fallback-b",
    )

    with pytest.raises(ValueError, match="empty"):
        llm_factory.create_answer_generator(settings)


def test_factory_rejects_attempts_exceeding_model_count():
    settings = make_settings(
        LLM_FALLBACK_MODELS="fallback-a",
        LLM_FALLBACK_MAX_ATTEMPTS=3,
    )

    with pytest.raises(ValueError, match="number of configured models"):
        llm_factory.create_answer_generator(settings)


def test_factory_disables_sdk_retries_when_fallback_enabled(monkeypatch):
    provider_constructor = MagicMock(
        side_effect=lambda **kwargs: FakeProvider()
    )

    monkeypatch.setattr(
        llm_factory,
        "OpenAIProvider",
        provider_constructor,
    )

    settings = make_settings(
        LLM_FALLBACK_MODELS="fallback-a",
        LLM_FALLBACK_MAX_ATTEMPTS=2,
        OPENAI_MAX_RETRIES=4,
    )

    generator = llm_factory.create_answer_generator(settings)

    assert isinstance(generator.provider, FallbackLLMProvider)

    assert provider_constructor.call_count == 2

    for call in provider_constructor.call_args_list:
        assert call.kwargs["max_retries"] == 0


def test_factory_preserves_sdk_retries_without_fallback(monkeypatch):
    provider_constructor = MagicMock(
        return_value=FakeProvider()
    )

    monkeypatch.setattr(
        llm_factory,
        "OpenAIProvider",
        provider_constructor,
    )

    settings = make_settings(
        OPENAI_MAX_RETRIES=4,
        LLM_FALLBACK_MODELS="",
    )

    llm_factory.create_answer_generator(settings)

    provider_constructor.assert_called_once_with(
        model="test-model",
        api_key="test-key",
        max_retries=4,
    )


def test_input_token_estimator_uses_both_messages():
    request = LLMRequest(
        system_message="a" * 100,
        user_message="b" * 100,
    )

    estimate = llm_factory.estimate_input_tokens(request)

    assert estimate == 51


def test_fallback_context_uses_request_token_estimate():
    provider_constructor = MagicMock(
        side_effect=lambda **kwargs: FakeProvider()
    )

    original_constructor = llm_factory.OpenAIProvider

    llm_factory.OpenAIProvider = provider_constructor

    try:
        settings = make_settings(
            LLM_FALLBACK_MODELS="fallback-a",
            LLM_FALLBACK_MAX_ATTEMPTS=2,
        )

        generator = llm_factory.create_answer_generator(settings)

        request = LLMRequest(
            system_message="System instructions",
            user_message="Explain model routing.",
            max_output_tokens=500,
        )

        context = generator.provider.context_factory(request)

        assert context.task == "generation"
        assert context.estimated_input_tokens > 0
        assert context.requested_output_tokens == 500

    finally:
        llm_factory.OpenAIProvider = original_constructor
