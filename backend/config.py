"""Settings from environment variables or a local .env file. Secrets never live in code."""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LOCAL_DATABASE = "sqlite:///./ipo_local.db"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: str = "development"
    database_url: str = LOCAL_DATABASE
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    cors_origin_regex: str | None = None
    admin_api_key: str | None = Field(default=None, repr=False)
    artifact_dir: str | None = None
    max_upload_mb: float = 5.0
    max_upload_rows: int = 5_000
    predict_limit_per_minute: int = 30
    upload_limit_per_minute: int = 10
    read_limit_per_minute: int = 240
    trust_proxy_headers: bool = False
    log_level: str = "INFO"

    @field_validator("admin_api_key", "cors_origin_regex", mode="before")
    @classmethod
    def _blank_is_none(cls, value: str | None) -> str | None:
        return value or None

    @field_validator("database_url", mode="before")
    @classmethod
    def _blank_uses_sqlite(cls, value: str | None) -> str:
        return value or LOCAL_DATABASE

    @field_validator("admin_api_key")
    @classmethod
    def _long_enough(cls, value: str | None) -> str | None:
        if value is not None and len(value) < 24:
            raise ValueError("ADMIN_API_KEY must have at least 24 characters")
        return value

    @property
    def origins(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
