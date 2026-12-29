from pydantic import Field, SecretStr, field_validator
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    APP_NAME: str = "NEXA"
    APP_VERSION: str = "0.1.0"
    API_V1_PREFIX: str = "/api/v1"

    DATABASE_URL: str
    REDIS_URL: str = "redis://localhost:6379/0"

    JWT_SECRET_KEY: str
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 15
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    DOCUMENT_PROCESSING_TIMEOUT_SECONDS: int = 900

    MAX_UPLOAD_SIZE_MB: int = 20

    MAX_REQUEST_BODY_SIZE_MB: int = Field(
        default=10,
        gt=0,
    )

    REQUEST_BODY_TIMEOUT_SECONDS: float = Field(
        default=120.0,
        gt=0,
    )

    DOCUMENT_STORAGE_DIR: Path = (
        Path(__file__).resolve().parents[2]
        / "storage"
        / "documents"
    )

    ENVIRONMENT: str = "development"
    DEBUG: bool = True

    EMBEDDING_MODEL_NAME: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    EMBEDDING_DIMENSION: int = 384

    # LLM configuration
        # LLM configuration
    LLM_PROVIDER: str = "openai"
    OPENAI_API_KEY: SecretStr | None = None
    OPENAI_MODEL: str | None = None

    LLM_MAX_OUTPUT_TOKENS: int = Field(default=1024, gt=0)
    LLM_TEMPERATURE: float = Field(default=0.2, ge=0.0, le=2.0)
    LLM_TIMEOUT_SECONDS: float = Field(default=60.0, ge=1.0, le=300.0)

    OPENAI_MAX_RETRIES: int = Field(default=2, ge=0)

    LLM_FALLBACK_MODELS: str = ""
    LLM_FALLBACK_MAX_ATTEMPTS: int = Field(default=2, ge=1)
    
        # LLM pricing configuration
    LLM_PRICING_JSON: str = "{}"
    LLM_PRICING_VERSION: str = "unconfigured"

    @field_validator("LLM_FALLBACK_MODELS")
    @classmethod
    def validate_fallback_models(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("LLM_FALLBACK_MODELS must be a string.")

        value = value.strip()

        if not value:
            return ""

        models = [item.strip() for item in value.split(",")]

        if any(not model for model in models):
            raise ValueError(
                "LLM_FALLBACK_MODELS contains an empty model name."
            )

        if len(models) != len(set(models)):
            raise ValueError(
                "LLM_FALLBACK_MODELS contains duplicate model names."
            )

        return ",".join(models)


        # OpenTelemetry configuration
    OTEL_TRACES_EXPORTER: str = "console"
    OTEL_EXPORTER_OTLP_ENDPOINT: str = "http://localhost:4317"
    OTEL_EXPORTER_OTLP_INSECURE: bool = True


    # MLFLOW_TRACKING_URI: str = "sqlite:///mlflow.db"
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"

    ML_DATASET_STORAGE_DIR: Path = (
        Path(__file__).resolve().parents[2]
        / "storage"
        / "ml_datasets"
    )

    model_config = SettingsConfigDict(
        env_file=BACKEND_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )



@lru_cache
def get_settings() -> Settings:
    return Settings()
