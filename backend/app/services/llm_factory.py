
from typing import Callable

from app.ai.routing.contracts import ModelCandidate, RoutingContext
from app.ai.routing.fallback_provider import FallbackLLMProvider
from app.ai.routing.registry import ModelRegistry
from app.ai.routing.routing_service import ModelRoutingService
from app.core.config import Settings, get_settings
from app.services.llm_provider import (
    LLMAnswerGenerator,
    LLMUsageEvent,
)
from app.services.openai_provider import OpenAIProvider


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

    def create_provider(model: str) -> OpenAIProvider:
        return OpenAIProvider(
            model=model,
            api_key=api_key,
            max_retries=settings.OPENAI_MAX_RETRIES,
        )

    provider = create_provider(primary_model)

    fallback_models = getattr(
        settings,
        "LLM_FALLBACK_MODELS",
        "",
    )

    fallback_model_names = []
    seen_models = {primary_model}

    for model_name in fallback_models.split(","):
        model_name = model_name.strip()

        if not model_name:
            continue

        if model_name in seen_models:
            continue

        seen_models.add(model_name)
        fallback_model_names.append(model_name)

    if fallback_model_names:
        max_attempts = getattr(
            settings,
            "LLM_FALLBACK_MAX_ATTEMPTS",
            2,
        )

        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or max_attempts <= 0
        ):
            raise ValueError(
                "LLM_FALLBACK_MAX_ATTEMPTS must be a positive integer."
            )

        registry = ModelRegistry()

        all_models = [
            primary_model,
            *fallback_model_names,
        ]

        for priority, model_name in enumerate(all_models, start=1):
            candidate = ModelCandidate(
                provider="openai",
                model=model_name,
                supported_tasks=("generation",),
                priority=priority,
                enabled=True,
            )

            registry.register(
                candidate=candidate,
                provider_adapter=create_provider(model_name),
            )

        routing_service = ModelRoutingService(
            registry=registry,
        )

        def context_factory(request):
            return RoutingContext(
                task="generation",
                estimated_input_tokens=0,
                requested_output_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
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
