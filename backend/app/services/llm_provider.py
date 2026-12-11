from dataclasses import dataclass
from typing import Protocol, runtime_checkable , Callable

import logging
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode


llm_tracer = trace.get_tracer("nexa.llm")

@dataclass(frozen=True)
class LLMRequest:
    system_message: str
    user_message: str
    max_output_tokens: int = 1024
    temperature: float = 0.2
    timeout_seconds: float = 60.0

    def __post_init__(self):
        if not isinstance(self.system_message, str) or not self.system_message.strip():
            raise ValueError("system_message must not be empty.")

        if not isinstance(self.user_message, str) or not self.user_message.strip():
            raise ValueError("user_message must not be empty.")

        if (
            isinstance(self.max_output_tokens, bool)
            or not isinstance(self.max_output_tokens, int)
            or self.max_output_tokens < 1
        ):
            raise ValueError("max_output_tokens must be a positive integer.")

        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not 0.0 <= self.temperature <= 2.0
        ):
            raise ValueError("temperature must be between 0 and 2.")

        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not 1.0 <= self.timeout_seconds <= 300.0
        ):
            raise ValueError("timeout_seconds must be between 1 and 300.")



@dataclass(frozen=True)
class LLMResponse:
    content: str
    provider: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    request_id: str | None = None
    latency_ms: int | None = None

    def __post_init__(self):
        if not isinstance(self.content, str):
            raise ValueError("LLM response content must be a string.")

        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("Provider name must not be empty.")

        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Model name must not be empty.")

        for field_name, value in (
            ("input_tokens", self.input_tokens),
            ("output_tokens", self.output_tokens),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(
                    f"{field_name} must be a non-negative integer."
                )

        if self.request_id is not None and (
            not isinstance(self.request_id, str)
            or not self.request_id.strip()
        ):
            raise ValueError("request_id must be a non-empty string or None.")

        if self.latency_ms is not None and (
            isinstance(self.latency_ms, bool)
            or not isinstance(self.latency_ms, int)
            or self.latency_ms < 0
        ):
            raise ValueError(
                "latency_ms must be a non-negative integer or None."
            )



@runtime_checkable
class LLMProvider(Protocol):
    """
    Contract implemented by every NEXA LLM provider adapter.
    """

    def generate(self, request: LLMRequest) -> LLMResponse:
        ...



@dataclass(frozen=True)
class LLMUsageEvent:
    request_id: str | None
    provider: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: int | None
    status: str
    error_type: str | None = None







logger = logging.getLogger(__name__)


class LLMAnswerGenerator:
    """
    Adapts an LLMProvider to the callable interface expected
    by run_rag_pipeline().

    Usage callbacks receive metadata only. They never receive
    prompts or generated answers.
    """

    def __init__(
        self,
        provider: LLMProvider,
        max_output_tokens: int = 1024,
        temperature: float = 0.2,
        timeout_seconds: float = 60.0,
        usage_callback: Callable[[LLMUsageEvent], None] | None = None,
    ):
        if not callable(getattr(provider, "generate", None)):
            raise TypeError(
                "provider must implement the LLMProvider interface "
                "with a callable generate(request) method."
            )

        if usage_callback is not None and not callable(usage_callback):
            raise TypeError("usage_callback must be callable or None.")

        self.provider = provider
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.usage_callback = usage_callback

        LLMRequest(
            system_message="validation",
            user_message="validation",
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
        )

    def _notify_usage(self, event: LLMUsageEvent) -> None:
        if self.usage_callback is None:
            return

        try:
            self.usage_callback(event)
        except Exception:
            # A usage-ledger outage must not discard an answer
            # that the provider has already generated.
            logger.exception(
                "llm_usage_callback_failed",
                extra={
                    "event": "llm_usage_callback_failed",
                    "request_id": event.request_id,
                    "provider": event.provider,
                    "model": event.model,
                    "status": event.status,
                },
            )

    
    def __call__(self, system_message: str, user_message: str) -> str:
        request = LLMRequest(
            system_message=system_message,
            user_message=user_message,
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
            timeout_seconds=self.timeout_seconds,
        )

        with llm_tracer.start_as_current_span(
            "nexa.llm.generate"
        ) as span:
            provider_name = getattr(
                self.provider, "provider", "unknown"
            )
            model_name = getattr(
                self.provider, "model", "unknown"
            )

            span.set_attribute("llm.provider", provider_name)
            span.set_attribute("llm.model", model_name)
            span.set_attribute(
                "llm.max_output_tokens",
                self.max_output_tokens,
            )

            try:
                response = self.provider.generate(request)

                if not isinstance(response, LLMResponse):
                    raise TypeError(
                        "LLM provider must return an LLMResponse."
                    )

            except Exception as exc:
                span.set_attribute(
                    "error.type",
                    type(exc).__name__,
                )
                span.set_attribute("llm.status", "failed")
                span.set_status(Status(StatusCode.ERROR))

                self._notify_usage(
                    LLMUsageEvent(
                        request_id=getattr(exc, "request_id", None),
                        provider=getattr(
                            exc,
                            "provider",
                            provider_name,
                        ),
                        model=getattr(
                            exc,
                            "model",
                            model_name,
                        ),
                        input_tokens=None,
                        output_tokens=None,
                        latency_ms=getattr(
                            exc,
                            "latency_ms",
                            None,
                        ),
                        status="failed",
                        error_type=type(exc).__name__,
                    )
                )
                raise

            span.set_attribute("llm.status", "succeeded")

            if response.input_tokens is not None:
                span.set_attribute(
                    "llm.input_tokens",
                    response.input_tokens,
                )

            if response.output_tokens is not None:
                span.set_attribute(
                    "llm.output_tokens",
                    response.output_tokens,
                )

            if response.latency_ms is not None:
                span.set_attribute(
                    "llm.latency_ms",
                    response.latency_ms,
                )

            self._notify_usage(
                LLMUsageEvent(
                    request_id=response.request_id,
                    provider=response.provider,
                    model=response.model,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    latency_ms=response.latency_ms,
                    status="succeeded",
                )
            )

            return response.content
