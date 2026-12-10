import json
import logging

from app.core.logging_config import JsonFormatter
from app.core.request_context import correlation_id_var


def test_json_formatter_outputs_structured_fields():
    formatter = JsonFormatter()

    record = logging.LogRecord(
        name="nexa.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="llm_request_completed",
        args=(),
        exc_info=None,
    )

    record.event = "llm_request"
    record.request_id = "provider-request-123"
    record.provider = "openai"
    record.model = "test-model"
    record.latency_ms = 250
    record.input_tokens = 100
    record.output_tokens = 50
    record.status = "success"

    output = formatter.format(record)
    data = json.loads(output)

    assert data["level"] == "INFO"
    assert data["logger"] == "nexa.test"
    assert data["message"] == "llm_request_completed"
    assert data["event"] == "llm_request"
    assert data["request_id"] == "provider-request-123"
    assert data["provider"] == "openai"
    assert data["model"] == "test-model"
    assert data["latency_ms"] == 250
    assert data["input_tokens"] == 100
    assert data["output_tokens"] == 50
    assert data["status"] == "success"
    assert "timestamp" in data


def test_json_formatter_includes_correlation_id():
    formatter = JsonFormatter()

    token = correlation_id_var.set("test-correlation-id")

    try:
        record = logging.LogRecord(
            name="nexa.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="request_completed",
            args=(),
            exc_info=None,
        )

        output = formatter.format(record)
        data = json.loads(output)

        assert data["correlation_id"] == "test-correlation-id"

    finally:
        correlation_id_var.reset(token)


def test_json_formatter_does_not_expose_arbitrary_extra_fields():
    formatter = JsonFormatter()

    record = logging.LogRecord(
        name="nexa.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="safe_event",
        args=(),
        exc_info=None,
    )

    record.api_key = "secret-value"
    record.prompt = "sensitive prompt"
    record.document_content = "private document"

    output = formatter.format(record)
    data = json.loads(output)

    assert "api_key" not in data
    assert "prompt" not in data
    assert "document_content" not in data