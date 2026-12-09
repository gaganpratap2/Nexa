from types import SimpleNamespace
from unittest.mock import MagicMock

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