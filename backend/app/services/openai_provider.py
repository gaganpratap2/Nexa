
import logging
import os
import time
from uuid import uuid4

import openai
from openai import OpenAI

from app.services.llm_provider import LLMRequest, LLMResponse


logger = logging.getLogger(__name__)


class LLMProviderError(RuntimeError):
    """Safe application-level error with request metadata."""

    def __init__(
        self,
        message: str,
        *,
        request_id: str | None = None,
        provider: str = "openai",
        model: str | None = None,
        latency_ms: int | None = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.request_id = request_id
        self.provider = provider
        self.model = model
        self.latency_ms = latency_ms
        self.retryable = retryable


class OpenAIProvider:
    """
    OpenAI Responses API adapter implementing the NEXA LLMProvider contract.

    A client can be injected for testing. In production, credentials and
    model configuration are read from environment variables.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        client=None,
        max_retries: int = 2,
    ):
        resolved_model = model or os.getenv("OPENAI_MODEL")

        if not isinstance(resolved_model, str) or not resolved_model.strip():
            raise ValueError("OPENAI_MODEL must be configured.")

        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or max_retries < 0
        ):
            raise ValueError("max_retries must be a non-negative integer.")

        self.model = resolved_model.strip()

        if client is not None:
            self.client = client
        else:
            resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")

            if not resolved_api_key or not resolved_api_key.strip():
                raise ValueError("OPENAI_API_KEY must be configured.")

            self.client = OpenAI(
                api_key=resolved_api_key,
                max_retries=max_retries,
            )

    def _log_request(
        self,
        *,
        request_id: str,
        status: str,
        started_at: float,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        error_type: str | None = None,
    ) -> None:
        latency_ms = round(
            (time.perf_counter() - started_at) * 1000,
            2,
        )

        log_data = {
            "extra": {
                "event": "llm_request",
                "request_id": request_id,
                "provider": "openai",
                "model": self.model,
                "latency_ms": latency_ms,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "status": status,
                "error_type": error_type,
            }
        }

        if status == "success":
            logger.info("llm_request_completed", **log_data)
        else:
            logger.warning("llm_request_failed", **log_data)

    
    def generate(self, request: LLMRequest) -> LLMResponse:
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest.")

        request_id = uuid4().hex
        started_at = time.perf_counter()

        def get_latency_ms() -> int:
            return max(
                0,
                round((time.perf_counter() - started_at) * 1000),
            )

        try:
            response = self.client.with_options(
                timeout=request.timeout_seconds,
            ).responses.create(
                model=self.model,
                instructions=request.system_message,
                input=request.user_message,
                max_output_tokens=request.max_output_tokens,
                temperature=request.temperature,
            )

            content = response.output_text

            if not isinstance(content, str) or not content.strip():
                latency_ms = get_latency_ms()

                self._log_request(
                    request_id=request_id,
                    status="failure",
                    started_at=started_at,
                    error_type="EmptyResponse",
                )

                raise LLMProviderError(
                    "OpenAI returned an empty text response.",
                    request_id=request_id,
                    model=self.model,
                    latency_ms=latency_ms,
                )

            usage = response.usage

            input_tokens = (
                usage.input_tokens if usage is not None else None
            )
            output_tokens = (
                usage.output_tokens if usage is not None else None
            )

            latency_ms = get_latency_ms()

            result = LLMResponse(
                content=content,
                provider="openai",
                model=getattr(response, "model", None) or self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                finish_reason=getattr(response, "status", None),
                request_id=request_id,
                latency_ms=latency_ms,
            )

            self._log_request(
                request_id=request_id,
                status="success",
                started_at=started_at,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

            return result

        except LLMProviderError:
            raise

        except openai.APIError as exc:
            latency_ms = int(
                (time.perf_counter() - started_at) * 1000
            )

            status_code = getattr(exc, "status_code", None)

            retryable = isinstance(
                exc,
                (
                    openai.APIConnectionError,
                    openai.APITimeoutError,     
                    openai.RateLimitError,
                    openai.InternalServerError,
                ),
            ) or (
                isinstance(status_code, int)
                and (
                    status_code in {408 , 409}
                    or status_code >= 500
                ) 
            )

            logger.warning(
                "llm_request_failed",
                extra={
                    "request_id": request_id,
                    "provider": "openai",
                    "model": self.model,
                    "latency_ms": latency_ms,
                    "status": "failure",
                    "error_type": type(exc).__name__,
                    "retryable": retryable,
                },
            )

            raise LLMProviderError(
                "OpenAI request failed. Check provider configuration, "
                "network connectivity, quota, and request limits.",
                request_id=request_id,
                provider="openai",
                model=self.model,
                latency_ms=latency_ms,
                retryable=retryable,
            ) from exc

        except Exception as exc:
            self._log_request(
                request_id=request_id,
                status="failure",
                started_at=started_at,
                error_type=type(exc).__name__,
            )
            raise

