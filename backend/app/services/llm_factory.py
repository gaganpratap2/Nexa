
from math import ceil
from typing import Callable

from app.ai.routing.contracts import ModelCandidate, RoutingContext
from app.ai.routing.fallback_provider import FallbackLLMProvider
from app.ai.routing.registry import ModelRegistry
from app.ai.routing.routing_service import ModelRoutingService
from app.core.config import Settings, get_settings
from app.services.llm_provider import (
    LLMAnswerGenerator,
    LLMRequest,
    LLMUsageEvent,
)
from app.services.openai_provider import OpenAIProvider


def estimate_input_tokens(request: LLMRequest) -> int:
    """
    Estimate prompt tokens using a conservative character heuristic.

    This is an approximation, not provider-exact tokenization.
    """

    if not isinstance(request, LLMRequest):
        raise TypeError("request must be an LLMRequest.")

    prompt = (
        request.system_message
        + "\n\n"
        + request.user_message
    )

    return max(1, ceil(len(prompt) / 4))


def create_answer_generator(
    settings: Settings | None = None,
    usage_callback: Callable[[LLMUsageEvent], None] | None = None,
) -> LLMAnswerGenerator:
    settings = settings or get_settings()

    provider_name = settings.LLM_PROVIDER.strip().lower()

    if provider_name != "openai":
        raise ValueError(
            f"Unsupported LLM provider: {provider_name}"
        )

    if not settings.OPENAI_MODEL:
        raise ValueError("OPENAI_MODEL is not configured.")

    if not settings.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is not configured.")

    primary_model = settings.OPENAI_MODEL.strip()

    if not primary_model:
        raise ValueError("OPENAI_MODEL cannot be empty.")

    api_key = settings.OPENAI_API_KEY.get_secret_value()

    fallback_models = getattr(
        settings,
        "LLM_FALLBACK_MODELS",
        "",
    )

    if not isinstance(fallback_models, str):
        raise ValueError("LLM_FALLBACK_MODELS must be a string.")

    fallback_model_names = []

    if fallback_models.strip():
        fallback_model_names = [
            model.strip()
            for model in fallback_models.split(",")
        ]

        if any(not model for model in fallback_model_names):
            raise ValueError(
                "LLM_FALLBACK_MODELS contains an empty model name."
            )

        if len(fallback_model_names) != len(set(fallback_model_names)):
            raise ValueError(
                "LLM_FALLBACK_MODELS contains duplicate model names."
            )

        if primary_model in fallback_model_names:
            raise ValueError(
                "Primary model cannot also appear in LLM_FALLBACK_MODELS."
            )

    def create_provider(
        model: str,
        max_retries: int,
    ) -> OpenAIProvider:
        return OpenAIProvider(
            model=model,
            api_key=api_key,
            max_retries=max_retries,
        )

    if not fallback_model_names:
        provider = create_provider(
            primary_model,
            settings.OPENAI_MAX_RETRIES,
        )

    else:
        max_attempts = getattr(
            settings,
            "LLM_FALLBACK_MAX_ATTEMPTS",
            2,
        )

        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or max_attempts < 1
        ):
            raise ValueError(
                "LLM_FALLBACK_MAX_ATTEMPTS must be a positive integer."
            )

        all_models = [
            primary_model,
            *fallback_model_names,
        ]

        if max_attempts > len(all_models):
            raise ValueError(
                "LLM_FALLBACK_MAX_ATTEMPTS cannot exceed "
                "the number of configured models."
            )

        registry = ModelRegistry()

        for priority, model_name in enumerate(all_models, start=1):
            candidate = ModelCandidate(
                provider="openai",
                model=model_name,
                supported_tasks=("generation",),
                priority=priority,
                enabled=True,
            )

            # The fallback layer owns retries when fallback is enabled.
            # This prevents SDK retries multiplying across model candidates.
            registry.register(
                candidate=candidate,
                provider_adapter=create_provider(
                    model_name,
                    max_retries=0,
                ),
            )

        routing_service = ModelRoutingService(
            registry=registry,
        )

        def context_factory(request: LLMRequest) -> RoutingContext:
            return RoutingContext(
                task="generation",
                estimated_input_tokens=estimate_input_tokens(request),
                requested_output_tokens=request.max_output_tokens,
            )

        provider = FallbackLLMProvider(
            routing_service=routing_service,
            context_factory=context_factory,
            max_attempts=max_attempts,
        )

    return LLMAnswerGenerator(
        provider=provider,
        max_output_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
        temperature=settings.LLM_TEMPERATURE,
        timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
        usage_callback=usage_callback,
    )
