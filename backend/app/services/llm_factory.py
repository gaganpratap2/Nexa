
from app.core.config import Settings, get_settings
from app.services.llm_provider import LLMAnswerGenerator
from app.services.openai_provider import OpenAIProvider


def create_answer_generator(
    settings: Settings | None = None,
) -> LLMAnswerGenerator:
    """
    Build the configured LLM provider and adapt it
    to the callable interface required by the RAG pipeline.
    """

    settings = settings or get_settings()

    provider_name = settings.LLM_PROVIDER.strip().lower()

    if provider_name != "openai":
        raise ValueError(
            f"Unsupported LLM provider: {provider_name}"
        )

    if not settings.OPENAI_MODEL or not settings.OPENAI_MODEL.strip():
        raise ValueError("OPENAI_MODEL must be configured.")

    if settings.OPENAI_API_KEY is None:
        raise ValueError("OPENAI_API_KEY must be configured.")

    provider = OpenAIProvider(
        model=settings.OPENAI_MODEL,
        api_key=settings.OPENAI_API_KEY.get_secret_value(),
        max_retries=settings.OPENAI_MAX_RETRIES,
    )

    return LLMAnswerGenerator(
        provider=provider,
        max_output_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
        temperature=settings.LLM_TEMPERATURE,
        timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
    )
