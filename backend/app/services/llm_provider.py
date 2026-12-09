from dataclasses import dataclass
from typing import Protocol, runtime_checkable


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
                raise ValueError(f"{field_name} must be a non-negative integer.")


@runtime_checkable
class LLMProvider(Protocol):
    """
    Contract implemented by every NEXA LLM provider adapter.
    """

    def generate(self, request: LLMRequest) -> LLMResponse:
        ...


class LLMAnswerGenerator:
    """
    Adapts an LLMProvider to the callable interface expected
    by run_rag_pipeline().
    """

    def __init__(
        self,
        provider: LLMProvider,
        max_output_tokens: int = 1024,
        temperature: float = 0.2,
        timeout_seconds: float = 60.0,
    ):
        if not callable(getattr(provider, "generate", None)):
            raise TypeError(
                "provider must implement the LLMProvider interface "
                "with a callable generate(request) method."
        )

        self.provider = provider
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

        # Validate configuration during initialization.
        LLMRequest(
            system_message="validation",
            user_message="validation",
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
        )

    def __call__(self, system_message: str, user_message: str) -> str:
        request = LLMRequest(
            system_message=system_message,
            user_message=user_message,
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
            timeout_seconds=self.timeout_seconds,
        )

        response = self.provider.generate(request)

        if not isinstance(response, LLMResponse):
            raise TypeError("LLM provider must return an LLMResponse.")

        return response.content
