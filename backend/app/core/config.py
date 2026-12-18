from functools import lru_cache
from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    app_name: str = "andaaz-se"
    app_version: str = "0.1.0"
    app_env: str = "development"
    api_v1_prefix: str = "/api/v1"
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173"]

    # AWS settings (used by app.services.aws)
    aws_region: str = "us-east-1"
    s3_bucket: str = ""
    dynamodb_table: str = ""

    # Spoken language detection settings
    language_model_backend: str = "anuvani"
    language_anuvani_model_id: str = "CIIL/Anuvani-LID"
    language_anuvani_runtime: str = "onnx_int8"
    language_whisper_model_size: str = "base"
    language_device: str = "auto"
    language_window_seconds: float = 5.0
    language_overlap_seconds: float = 2.0
    language_min_tail_seconds: float = 1.0
    language_confidence_threshold: float = 0.55
    language_smoothing_window: int = 3
    language_min_segment_duration: float = 2.0
    language_silence_rms_threshold: float = 1e-4
    language_ffmpeg_path: str | None = None
    language_job_integration_enabled: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
