
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.services.llm_provider import (
    LLMAnswerGenerator,
    LLMResponse,
)


def test_answer_generator_calls_usage_callback_on_success():
    provider = MagicMock()

    provider.generate.return_value = LLMResponse(
        content="Answer [S1].",
        provider="openai",
        model="test-model",
        input_tokens=100,
        output_tokens=20,
        request_id="12345678123456781234567812345678",
        latency_ms=150,
    )

    callback = MagicMock()

    generator = LLMAnswerGenerator(
        provider=provider,
        usage_callback=callback,
    )

    result = generator("System instructions", "Question")

    assert result == "Answer [S1]."
    callback.assert_called_once()

    event = callback.call_args.args[0]

    assert event.status == "succeeded"
    assert event.provider == "openai"
    assert event.model == "test-model"
    assert event.input_tokens == 100
    assert event.output_tokens == 20
    assert event.latency_ms == 150
    assert event.request_id == "12345678123456781234567812345678"


def test_answer_generator_calls_usage_callback_on_failure():
    provider = MagicMock()

    provider.model = "test-model"
    provider.generate.side_effect = RuntimeError(
        "Provider unavailable"
    )

    callback = MagicMock()

    generator = LLMAnswerGenerator(
        provider=provider,
        usage_callback=callback,
    )

    with pytest.raises(RuntimeError):
        generator("System instructions", "Question")

    callback.assert_called_once()

    event = callback.call_args.args[0]

    assert event.status == "failed"
    assert event.model == "test-model"
    assert event.error_type == "RuntimeError"


def test_callback_failure_does_not_discard_generated_answer():
    provider = MagicMock()

    provider.generate.return_value = LLMResponse(
        content="Answer [S1].",
        provider="openai",
        model="test-model",
        request_id="12345678123456781234567812345678",
        latency_ms=50,
    )

    callback = MagicMock(
        side_effect=RuntimeError("Database unavailable")
    )

    generator = LLMAnswerGenerator(
        provider=provider,
        usage_callback=callback,
    )

    assert generator("System", "Question") == "Answer [S1]."


def test_answer_generator_without_callback_remains_compatible():
    provider = MagicMock()

    provider.generate.return_value = LLMResponse(
        content="Answer [S1].",
        provider="openai",
        model="test-model",
    )

    generator = LLMAnswerGenerator(provider=provider)

    assert generator("System", "Question") == "Answer [S1]."
