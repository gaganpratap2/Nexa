
from unittest.mock import MagicMock

import pytest

from app.services.llm_provider import (
    LLMAnswerGenerator,
    LLMProvider,
    LLMRequest,
    LLMResponse,
)


class FakeLLMProvider:
    def __init__(self, response=None):
        self.response = response or LLMResponse(
            content="Authentication uses JWT tokens [S1].",
            provider="fake",
            model="fake-model",
            input_tokens=100,
            output_tokens=20,
            finish_reason="stop",
        )
        self.last_request = None

    def generate(self, request):
        self.last_request = request
        return self.response


def test_llm_request_uses_default_configuration():
    request = LLMRequest(
        system_message="System instructions",
        user_message="User question",
    )

    assert request.max_output_tokens == 1024
    assert request.temperature == 0.2
    assert request.timeout_seconds == 60.0


def test_llm_request_accepts_custom_configuration():
    request = LLMRequest(
        system_message="System instructions",
        user_message="User question",
        max_output_tokens=2048,
        temperature=0.7,
        timeout_seconds=30,
    )

    assert request.max_output_tokens == 2048
    assert request.temperature == 0.7
    assert request.timeout_seconds == 30


@pytest.mark.parametrize(
    "field,value",
    [
        ("system_message", ""),
        ("system_message", "   "),
        ("user_message", ""),
        ("user_message", "   "),
    ],
)
def test_llm_request_rejects_empty_messages(field, value):
    values = {
        "system_message": "System",
        "user_message": "Question",
    }
    values[field] = value

    with pytest.raises(ValueError):
        LLMRequest(**values)


@pytest.mark.parametrize(
    "max_tokens",
    [0, -1, True, 1.5, "100"],
)
def test_llm_request_rejects_invalid_output_tokens(max_tokens):
    with pytest.raises(ValueError, match="max_output_tokens"):
        LLMRequest(
            system_message="System",
            user_message="Question",
            max_output_tokens=max_tokens,
        )


@pytest.mark.parametrize(
    "temperature",
    [-0.1, 2.1, True, "0.5"],
)
def test_llm_request_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        LLMRequest(
            system_message="System",
            user_message="Question",
            temperature=temperature,
        )


@pytest.mark.parametrize(
    "timeout",
    [0, 0.5, 301, True, "30"],
)
def test_llm_request_rejects_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="timeout_seconds"):
        LLMRequest(
            system_message="System",
            user_message="Question",
            timeout_seconds=timeout,
        )


def test_llm_response_stores_generation_metadata():
    response = LLMResponse(
        content="Generated answer",
        provider="openai",
        model="example-model",
        input_tokens=120,
        output_tokens=35,
        finish_reason="stop",
    )

    assert response.content == "Generated answer"
    assert response.provider == "openai"
    assert response.model == "example-model"
    assert response.input_tokens == 120
    assert response.output_tokens == 35
    assert response.finish_reason == "stop"


@pytest.mark.parametrize(
    "field,value",
    [
        ("content", 123),
        ("provider", ""),
        ("model", "   "),
        ("input_tokens", -1),
        ("output_tokens", -1),
        ("input_tokens", True),
    ],
)
def test_llm_response_rejects_invalid_metadata(field, value):
    values = {
        "content": "Answer",
        "provider": "fake",
        "model": "fake-model",
    }
    values[field] = value

    with pytest.raises(ValueError):
        LLMResponse(**values)


def test_fake_provider_implements_provider_protocol():
    provider = FakeLLMProvider()

    assert isinstance(provider, LLMProvider)


def test_answer_generator_adapts_provider_to_callable():
    provider = FakeLLMProvider()

    generator = LLMAnswerGenerator(provider)

    answer = generator(
        "System instructions",
        "Explain authentication",
    )

    assert answer == "Authentication uses JWT tokens [S1]."
    assert provider.last_request.system_message == "System instructions"
    assert provider.last_request.user_message == "Explain authentication"


def test_answer_generator_passes_configuration():
    provider = FakeLLMProvider()

    generator = LLMAnswerGenerator(
        provider,
        max_output_tokens=2048,
        temperature=0.5,
        timeout_seconds=45,
    )

    generator("System", "Question")

    assert provider.last_request.max_output_tokens == 2048
    assert provider.last_request.temperature == 0.5
    assert provider.last_request.timeout_seconds == 45


def test_answer_generator_propagates_provider_errors():
    provider = MagicMock()
    provider.generate.side_effect = RuntimeError("Provider unavailable")

    generator = LLMAnswerGenerator(provider)

    with pytest.raises(RuntimeError, match="Provider unavailable"):
        generator("System", "Question")


def test_answer_generator_rejects_invalid_provider_response():
    provider = MagicMock()
    provider.generate.return_value = "plain string"

    generator = LLMAnswerGenerator(provider)

    with pytest.raises(TypeError, match="must return an LLMResponse"):
        generator("System", "Question")


def test_answer_generator_rejects_invalid_provider():
    with pytest.raises(TypeError, match="LLMProvider"):
        LLMAnswerGenerator(object())


def test_answer_generator_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="max_output_tokens"):
        LLMAnswerGenerator(
            FakeLLMProvider(),
            max_output_tokens=0,
        )
