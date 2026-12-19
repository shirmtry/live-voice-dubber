"""Application settings loaded from environment variables / ``.env``."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Runtime configuration. Secrets are never returned by the API."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- STT (Whisper, OpenAI-compatible) ----
    stt_base_url: str = "https://api.groq.com/openai/v1"
    stt_api_key: str = ""
    stt_model: str = "whisper-large-v3-turbo"
    stt_timeout_s: float = 45.0

    # ---- Translation (LLM, OpenAI-compatible) ----
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = "llama-3.3-70b-versatile"
    llm_timeout_s: float = 20.0

    # ---- TTS voices ----
    tts_voice_female: str = "vi-VN-HoaiMyNeural"
    tts_voice_male: str = "vi-VN-NamMinhNeural"

    # ---- VAD ----
    vad_silence_dbfs: float = -40.0
    vad_silence_ms: int = 500
    vad_max_chunk_ms: int = 4000
    vad_min_chunk_ms: int = 800

    # ---- Pipeline ----
    max_pending_chunks: int = 3
    tts_queue_max: int = 2
    ducking_mode: Literal["none", "pycaw"] = "none"

    # ---- Developer / demo mode (optional) ----
    fake_capture_wav: str = ""
    fake_capture_speed: float = 1.0

    @field_validator("ducking_mode", mode="before")
    @classmethod
    def _normalize_ducking_mode(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("stt_base_url", "llm_base_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.strip().rstrip("/")

    @property
    def stt_configured(self) -> bool:
        return bool(self.stt_api_key.strip()) and not self.stt_api_key.startswith("your_")

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key.strip()) and not self.llm_api_key.startswith("your_")

    def vad_config(self) -> dict[str, float | int]:
        return {
            "sample_rate": 16000,
            "silence_dbfs": self.vad_silence_dbfs,
            "silence_ms": self.vad_silence_ms,
            "max_chunk_ms": self.vad_max_chunk_ms,
            "min_chunk_ms": self.vad_min_chunk_ms,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()


def clear_settings_cache() -> None:
    get_settings.cache_clear()
