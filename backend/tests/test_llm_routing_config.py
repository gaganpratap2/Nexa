
import pytest
from pydantic import ValidationError

from app.core.config import Settings


def make_settings(**overrides):
    values = {
        "DATABASE_URL": "postgresql://user:password@localhost/test_db",
        "JWT_SECRET_KEY": "test-secret",
    }
    values.update(overrides)

    return Settings(**values)


def test_fallback_models_are_normalized():
    settings = make_settings(
        LLM_FALLBACK_MODELS=" model-a , model-b ",
    )

    assert settings.LLM_FALLBACK_MODELS == "model-a,model-b"


def test_empty_fallback_models_are_allowed():
    settings = make_settings(LLM_FALLBACK_MODELS=" ")

    assert settings.LLM_FALLBACK_MODELS == ""


def test_duplicate_fallback_models_are_rejected():
    with pytest.raises(ValidationError, match="duplicate"):
        make_settings(
            LLM_FALLBACK_MODELS="model-a, model-a",
        )


def test_empty_fallback_model_entry_is_rejected():
    with pytest.raises(ValidationError, match="empty"):
        make_settings(
            LLM_FALLBACK_MODELS="model-a,,model-b",
        )


@pytest.mark.parametrize(
    "value",
    [-1, -5],
)
def test_negative_sdk_retry_count_is_rejected(value):
    with pytest.raises(ValidationError):
        make_settings(OPENAI_MAX_RETRIES=value)


@pytest.mark.parametrize(
    "value",
    [0, -1],
)
def test_invalid_fallback_attempt_count_is_rejected(value):
    with pytest.raises(ValidationError):
        make_settings(LLM_FALLBACK_MAX_ATTEMPTS=value)


def test_zero_output_token_limit_is_rejected():
    with pytest.raises(ValidationError):
        make_settings(LLM_MAX_OUTPUT_TOKENS=0)


def test_temperature_above_limit_is_rejected():
    with pytest.raises(ValidationError):
        make_settings(LLM_TEMPERATURE=2.1)


def test_timeout_above_limit_is_rejected():
    with pytest.raises(ValidationError):
        make_settings(LLM_TIMEOUT_SECONDS=301)
