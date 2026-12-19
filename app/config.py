"""Application settings loaded from environment variables / ``.env``."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.constants import (
    DEFAULT_LATENCY_PROFILE,
    DUCKING_FADE_MS,
    DUCKING_LEVEL,
    LATENCY_PROFILE_IDS,
    SMART_FLUSH_GRACE_MS,
    SMART_FLUSH_PAUSE_DBFS,
    TARGET_SAMPLE_RATE,
    get_latency_profile,
)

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
    # Smart flush: at the hard cap keep listening briefly for a natural pause.
    vad_smart_flush: bool = True
    vad_smart_grace_ms: int = SMART_FLUSH_GRACE_MS
    vad_smart_pause_dbfs: float = SMART_FLUSH_PAUSE_DBFS

    # ---- Latency profile ----
    # "balanced" | "low-latency" | "ultra-low" — overrides vad_silence_ms / vad_max_chunk_ms
    latency_profile: str = DEFAULT_LATENCY_PROFILE

    # ---- Pipeline ----
    max_pending_chunks: int = 3
    tts_queue_max: int = 2
    ducking_mode: Literal["none", "pycaw"] = "none"
    ducking_level: float = DUCKING_LEVEL
    ducking_fade_ms: int = DUCKING_FADE_MS

    # ---- Developer / demo mode (optional) ----
    fake_capture_wav: str = ""
    fake_capture_speed: float = 1.0

    @field_validator("ducking_mode", mode="before")
    @classmethod
    def _normalize_ducking_mode(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("latency_profile", mode="before")
    @classmethod
    def _normalize_latency_profile(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_LATENCY_PROFILE
        key = str(value).strip().lower()
        if key not in LATENCY_PROFILE_IDS:
            raise ValueError(
                f"Unknown latency profile {value!r}; expected one of {sorted(LATENCY_PROFILE_IDS)}"
            )
        return key

    @field_validator("ducking_level")
    @classmethod
    def _clamp_ducking_level(cls, value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    @field_validator("ducking_fade_ms")
    @classmethod
    def _clamp_ducking_fade(cls, value: int) -> int:
        return max(0, min(2000, int(value)))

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

    @property
    def ducking_fade_up_ms(self) -> int:
        return int(round(self.ducking_fade_ms * 1.5))

    def effective_vad_config(self, profile_id: str | None = None) -> dict[str, Any]:
        """VAD parameters after applying a latency profile on top of the env values."""
        profile = get_latency_profile(profile_id or self.latency_profile) or get_latency_profile(
            DEFAULT_LATENCY_PROFILE
        )
        assert profile is not None  # guaranteed by the fallback above
        return {
            "sample_rate": TARGET_SAMPLE_RATE,
            "silence_dbfs": float(self.vad_silence_dbfs),
            "silence_ms": int(profile["vad_silence_ms"]),
            "max_chunk_ms": int(profile["vad_max_chunk_ms"]),
            "min_chunk_ms": int(self.vad_min_chunk_ms),
            "smart_flush": bool(self.vad_smart_flush),
            "smart_grace_ms": int(self.vad_smart_grace_ms),
            "smart_pause_dbfs": float(self.vad_smart_pause_dbfs),
        }

    def vad_config(self) -> dict[str, Any]:
        """Backwards-compatible alias for the effective VAD config of the default profile."""
        return self.effective_vad_config(self.latency_profile)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()


def clear_settings_cache() -> None:
    get_settings.cache_clear()
