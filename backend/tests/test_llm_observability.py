
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.core.logging_config import JsonFormatter
from app.services.llm_provider import LLMRequest
from app.services.openai_provider import OpenAIProvider


def make_request():
    return LLMRequest(
        system_message="PRIVATE_SYSTEM_PROMPT",
        user_message="PRIVATE_USER_PROMPT",
    )


def make_provider(client):
    return OpenAIProvider(
        model="test-model",
        client=client,
    )


def test_json_formatter_includes_structured_llm_fields():
    record = logging.LogRecord(
        name="nexa.llm",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="LLM request completed",
        args=(),
        exc_info=None,
    )

    record.event = "llm_request"
    record.request_id = "test-request-id"
    record.provider = "openai"
    record.model = "test-model"
    record.latency_ms = 125.5
    record.input_tokens = 100
    record.output_tokens = 50
    record.status = "success"

    formatted = JsonFormatter().format(record)
    data = json.loads(formatted)

    assert data["event"] == "llm_request"
    assert data["request_id"] == "test-request-id"
    assert data["provider"] == "openai"
    assert data["model"] == "test-model"
    assert data["latency_ms"] == 125.5
    assert data["input_tokens"] == 100
    assert data["output_tokens"] == 50
    assert data["status"] == "success"


def test_successful_request_logs_latency_and_token_usage(caplog):
    client = MagicMock()
    client.with_options.return_value.responses.create.return_value = (
        SimpleNamespace(
            output_text="PRIVATE_GENERATED_ANSWER",
            usage=SimpleNamespace(
                input_tokens=100,
                output_tokens=50,
            ),
            model="test-model",
            status="completed",
        )
    )

    provider = make_provider(client)

    with caplog.at_level(
        logging.INFO,
        logger="app.services.openai_provider",
    ):
        result = provider.generate(make_request())

    assert result.content == "PRIVATE_GENERATED_ANSWER"

    records = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "llm_request"
    ]

    assert len(records) == 1

    record = records[0]

    assert record.status == "success"
    assert record.provider == "openai"
    assert record.model == "test-model"
    assert record.latency_ms >= 0
    assert record.input_tokens == 100
    assert record.output_tokens == 50
    assert record.request_id
    assert not hasattr(record, "user_message")
    assert not hasattr(record, "system_message")

    assert "PRIVATE_SYSTEM_PROMPT" not in caplog.text
    assert "PRIVATE_USER_PROMPT" not in caplog.text
    assert "PRIVATE_GENERATED_ANSWER" not in caplog.text


def test_failed_request_logs_safe_error_type(caplog):
    client = MagicMock()
    client.with_options.return_value.responses.create.side_effect = (
        RuntimeError("PRIVATE_ERROR_DETAIL")
    )

    provider = make_provider(client)

    with caplog.at_level(
        logging.WARNING,
        logger="app.services.openai_provider",
    ):
        with pytest.raises(RuntimeError):
            provider.generate(make_request())

    records = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "llm_request"
    ]

    assert len(records) == 1

    record = records[0]

    assert record.status == "failure"
    assert record.error_type == "RuntimeError"
    assert record.provider == "openai"
    assert record.model == "test-model"
    assert record.latency_ms >= 0

    assert "PRIVATE_ERROR_DETAIL" not in caplog.text
    assert "PRIVATE_USER_PROMPT" not in caplog.text
    assert "PRIVATE_SYSTEM_PROMPT" not in caplog.text


def test_empty_response_is_logged_as_failure(caplog):
    client = MagicMock()
    client.with_options.return_value.responses.create.return_value = (
        SimpleNamespace(
            output_text="",
            usage=None,
            model="test-model",
            status="completed",
        )
    )

    provider = make_provider(client)

    with caplog.at_level(
        logging.WARNING,
        logger="app.services.openai_provider",
    ):
        with pytest.raises(Exception, match="empty text response"):
            provider.generate(make_request())

    records = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "llm_request"
    ]

    assert len(records) == 1
    assert records[0].status == "failure"
    assert records[0].error_type == "EmptyResponse"
