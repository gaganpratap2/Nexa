from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    APP_NAME: str = "NEXA"
    APP_VERSION: str = "0.1.0"
    API_V1_PREFIX:str = "api/v1"

    DATABASE_URL:str = (
        "postgresql+psycopg://aura_user:aura_dev_password"
        "@localhost:5432/aura_db"
    )

    EDIS_URL: str = "redis://localhost:6379/0"

    ENVIRONMENT: str = "development"
    DEBUG: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()