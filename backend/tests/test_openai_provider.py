
from types import SimpleNamespace
from unittest.mock import MagicMock

import openai
import pytest

from app.services.llm_provider import LLMRequest, LLMResponse
from app.services.openai_provider import (
    LLMProviderError,
    OpenAIProvider,
)


def make_request():
    return LLMRequest(
        system_message="You are NEXA.",
        user_message="Explain JWT authentication.",
        max_output_tokens=500,
        temperature=0.2,
        timeout_seconds=30,
    )


def make_sdk_response(
    content="JWT authentication uses signed tokens [S1].",
    model="test-model",
    input_tokens=100,
    output_tokens=25,
    status="completed",
):
    return SimpleNamespace(
        output_text=content,
        model=model,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        ),
        status=status,
    )


def make_client(response=None):
    client = MagicMock()
    configured_client = MagicMock()

    client.with_options.return_value = configured_client
    configured_client.responses.create.return_value = (
        response or make_sdk_response()
    )

    return client, configured_client


def test_openai_provider_generates_response():
    client, configured_client = make_client()
    provider = OpenAIProvider(
        model="test-model",
        client=client,
    )

    response = provider.generate(make_request())

    assert isinstance(response, LLMResponse)
    assert response.content == "JWT authentication uses signed tokens [S1]."
    assert response.provider == "openai"
    assert response.model == "test-model"
    assert response.input_tokens == 100
    assert response.output_tokens == 25
    assert response.finish_reason == "completed"

    configured_client.responses.create.assert_called_once()


def test_openai_provider_passes_request_parameters():
    client, configured_client = make_client()
    provider = OpenAIProvider(
        model="test-model",
        client=client,
    )

    request = make_request()
    provider.generate(request)

    client.with_options.assert_called_once_with(timeout=30)

    kwargs = configured_client.responses.create.call_args.kwargs

    assert kwargs["model"] == "test-model"
    assert kwargs["instructions"] == request.system_message
    assert kwargs["input"] == request.user_message
    assert kwargs["max_output_tokens"] == 500
    assert kwargs["temperature"] == 0.2


def test_openai_provider_uses_configured_model():
    client, _ = make_client()
    provider = OpenAIProvider(
        model="custom-model",
        client=client,
    )

    assert provider.model == "custom-model"


def test_openai_provider_reads_model_from_environment(
    monkeypatch,
):
    monkeypatch.setenv("OPENAI_MODEL", "environment-model")
    client, _ = make_client()

    provider = OpenAIProvider(client=client)

    assert provider.model == "environment-model"


def test_openai_provider_requires_model(
    monkeypatch,
):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    with pytest.raises(ValueError, match="OPENAI_MODEL"):
        OpenAIProvider(client=MagicMock())


def test_openai_provider_requires_api_key(
    monkeypatch,
):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIProvider(model="test-model")


def test_openai_provider_rejects_invalid_retry_count():
    with pytest.raises(ValueError, match="max_retries"):
        OpenAIProvider(
            model="test-model",
            client=MagicMock(),
            max_retries=-1,
        )


@pytest.mark.parametrize("retry_count", [True, 1.5, "2"])
def test_openai_provider_rejects_non_integer_retry_count(
    retry_count,
):
    with pytest.raises(ValueError, match="max_retries"):
        OpenAIProvider(
            model="test-model",
            client=MagicMock(),
            max_retries=retry_count,
        )


def test_openai_provider_handles_missing_usage():
    client, configured_client = make_client(
        response=SimpleNamespace(
            output_text="JWT authentication [S1].",
            model="test-model",
            usage=None,
            status="completed",
        )
    )

    provider = OpenAIProvider(
        model="test-model",
        client=client,
    )

    response = provider.generate(make_request())

    assert response.input_tokens is None
    assert response.output_tokens is None


def test_openai_provider_rejects_empty_response():
    client, configured_client = make_client(
        response=make_sdk_response(content="   ")
    )

    provider = OpenAIProvider(
        model="test-model",
        client=client,
    )

    with pytest.raises(LLMProviderError, match="empty text response"):
        provider.generate(make_request())


def test_openai_provider_wraps_api_errors():
    client, configured_client = make_client()

    configured_client.responses.create.side_effect = (
        openai.APIConnectionError(request=MagicMock())
    )

    provider = OpenAIProvider(
        model="test-model",
        client=client,
    )

    with pytest.raises(LLMProviderError, match="OpenAI request failed"):
        provider.generate(make_request())


def test_openai_provider_rejects_invalid_request():
    provider = OpenAIProvider(
        model="test-model",
        client=MagicMock(),
    )

    with pytest.raises(TypeError, match="LLMRequest"):
        provider.generate("not a request")





def test_openai_provider_logs_success_metadata(caplog):
    client, _ = make_client()
    provider = OpenAIProvider(
        model="test-model",
        client=client,
    )

    request = make_request()

    with caplog.at_level(
        "INFO",
        logger="app.services.openai_provider",
    ):
        provider.generate(request)

    assert "llm_request_completed" in caplog.text

    record = next(
        record
        for record in caplog.records
        if record.message == "llm_request_completed"
    )

    assert record.provider == "openai"
    assert record.model == "test-model"
    assert record.status == "success"
    assert record.latency_ms >= 0
    assert record.input_tokens == 100
    assert record.output_tokens == 25
    assert record.request_id

    # Sensitive request data must never appear in logs.
    assert request.system_message not in caplog.text
    assert request.user_message not in caplog.text
    assert "JWT authentication uses signed tokens" not in caplog.text


def test_openai_provider_logs_api_failure_without_exception_details(
    caplog,
):
    client, configured_client = make_client()

    configured_client.responses.create.side_effect = (
        openai.APIConnectionError(
            request=MagicMock(),
        )
    )

    provider = OpenAIProvider(
        model="test-model",
        client=client,
    )

    request = make_request()

    with caplog.at_level(
        "WARNING",
        logger="app.services.openai_provider",
    ):
        with pytest.raises(
            LLMProviderError,
            match="OpenAI request failed",
        ):
            provider.generate(request)

    assert "llm_request_failed" in caplog.text

    record = next(
        record
        for record in caplog.records
        if record.message == "llm_request_failed"
    )

    assert record.provider == "openai"
    assert record.model == "test-model"
    assert record.status == "failure"
    assert record.latency_ms >= 0
    assert record.error_type == "APIConnectionError"
    assert record.request_id

    assert request.system_message not in caplog.text
    assert request.user_message not in caplog.text




def test_openai_provider_returns_request_metadata():
    client, _ = make_client()

    provider = OpenAIProvider(
        model="test-model",
        client=client,
    )

    response = provider.generate(make_request())

    assert response.request_id
    assert isinstance(response.request_id, str)
    assert response.latency_ms is not None
    assert response.latency_ms >= 0


def test_openai_provider_error_contains_request_metadata():
    client, configured_client = make_client()

    configured_client.responses.create.side_effect = (
        openai.APIConnectionError(request=MagicMock())
    )

    provider = OpenAIProvider(
        model="test-model",
        client=client,
    )

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(make_request())

    error = exc_info.value

    assert error.request_id
    assert error.provider == "openai"
    assert error.model == "test-model"
    assert error.latency_ms is not None
    assert error.latency_ms >= 0


@pytest.mark.parametrize(
    "exception_factory",
    [
        lambda: openai.APIConnectionError(
            request=MagicMock()
        ),
        lambda: openai.APITimeoutError(
            request=MagicMock()
        ),
        lambda: openai.RateLimitError(
            message="Rate limited",
            response=MagicMock(status_code=429),
            body=None,
        ),
        lambda: openai.InternalServerError(
            message="Server error",
            response=MagicMock(status_code=500),
            body=None,
        ),
    ],
)
def test_openai_provider_marks_transient_errors_retryable(
    exception_factory,
):
    client, configured_client = make_client()

    configured_client.responses.create.side_effect = (
        exception_factory()
    )

    provider = OpenAIProvider(
        model="test-model",
        client=client,
    )

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(make_request())

    assert exc_info.value.retryable is True


def test_openai_provider_marks_authentication_error_non_retryable():
    client, configured_client = make_client()

    configured_client.responses.create.side_effect = (
        openai.AuthenticationError(
            message="Authentication failed",
            response=MagicMock(status_code=401),
            body=None,
        )
    )

    provider = OpenAIProvider(
        model="test-model",
        client=client,
    )

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(make_request())

    assert exc_info.value.retryable is False


def test_llm_provider_error_defaults_to_non_retryable():
    error = LLMProviderError("Unknown provider failure")

    assert error.retryable is False




@pytest.mark.parametrize(
    "status_code",
    [408, 409, 500, 502, 503, 504],
)
def test_openai_provider_marks_transient_http_statuses_retryable(
    status_code,
):
    client, configured_client = make_client()

    configured_client.responses.create.side_effect = (
        openai.APIStatusError(
            message="Temporary HTTP failure",
            response=MagicMock(status_code=status_code),
            body=None,
        )
    )

    provider = OpenAIProvider(
        model="test-model",
        client=client,
    )

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(make_request())

    assert exc_info.value.retryable is True
    assert exc_info.value.provider == "openai"
    assert exc_info.value.model == "test-model"


@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403, 404, 422],
)
def test_openai_provider_marks_permanent_http_statuses_non_retryable(
    status_code,
):
    client, configured_client = make_client()

    configured_client.responses.create.side_effect = (
        openai.APIStatusError(
            message="Permanent HTTP failure",
            response=MagicMock(status_code=status_code),
            body=None,
        )
    )

    provider = OpenAIProvider(
        model="test-model",
        client=client,
    )

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(make_request())

    assert exc_info.value.retryable is False