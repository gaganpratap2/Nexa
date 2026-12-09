
import os

import openai
from openai import OpenAI

from app.services.llm_provider import LLMRequest, LLMResponse


class LLMProviderError(RuntimeError):
    """Safe application-level error for LLM provider failures."""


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

    def generate(self, request: LLMRequest) -> LLMResponse:
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest.")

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
                raise LLMProviderError(
                    "OpenAI returned an empty text response."
                )

            usage = response.usage

            input_tokens = (
                usage.input_tokens if usage is not None else None
            )
            output_tokens = (
                usage.output_tokens if usage is not None else None
            )

            return LLMResponse(
                content=content,
                provider="openai",
                model=getattr(response, "model", None) or self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                finish_reason=getattr(response, "status", None),
            )

        except openai.APIError as exc:
            raise LLMProviderError(
                "OpenAI request failed. Check provider configuration, "
                "network connectivity, quota, and request limits."
            ) from exc
