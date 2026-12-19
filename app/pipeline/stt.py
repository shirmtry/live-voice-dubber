"""Whisper-compatible speech-to-text client (OpenAI ``/audio/transcriptions``).

Audio is encoded as 16-bit PCM mono 16 kHz WAV in an in-memory ``BytesIO``
before upload. ``language`` is omitted entirely when the source language is
``auto``.
"""
from __future__ import annotations

import asyncio
import io
import logging
import wave
from dataclasses import dataclass

import httpx
import numpy as np

from app.constants import TARGET_SAMPLE_RATE, normalize_lang

log = logging.getLogger(__name__)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class STTError(RuntimeError):
    """Raised when the STT provider fails after retries."""


@dataclass
class Transcription:
    text: str
    language: str | None = None


def encode_wav(samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Encode mono float32 samples in [-1, 1] as 16-bit PCM WAV bytes."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm16.tobytes())
    return buffer.getvalue()


class WhisperClient:
    """Async client for ``POST {base_url}/audio/transcriptions``."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 45.0,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_delay: float = 0.5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = float(timeout)
        self._transport = transport
        self.retry_delay = float(retry_delay)

    def _new_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=httpx.Timeout(self.timeout), transport=self._transport)

    async def transcribe(
        self,
        samples: np.ndarray | bytes,
        language: str | None = None,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> Transcription:
        if isinstance(samples, (bytes, bytearray)):
            wav_bytes = bytes(samples)
        else:
            wav_bytes = encode_wav(samples, sample_rate)

        form: dict[str, str] = {"model": self.model, "response_format": "json"}
        lang_code = normalize_lang(language)
        if lang_code and lang_code != "auto":
            form["language"] = lang_code
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/audio/transcriptions"
        last_error: Exception | None = None

        for attempt in (1, 2):
            try:
                async with self._new_client() as client:
                    response = await client.post(
                        url,
                        headers=headers,
                        data=form,
                        files={"file": ("chunk.wav", wav_bytes, "audio/wav")},
                    )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt == 1:
                    await asyncio.sleep(self.retry_delay)
                    continue
                raise STTError(f"STT request error: {exc}") from exc

            if response.status_code == 200:
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise STTError("STT provider returned invalid JSON") from exc
                text = str(payload.get("text") or "").strip()
                detected = normalize_lang(payload.get("language")) or (
                    lang_code if lang_code and lang_code != "auto" else None
                )
                return Transcription(text=text, language=detected)

            body = response.text[:300] if response.text else ""
            if response.status_code in _RETRYABLE_STATUS and attempt == 1:
                last_error = STTError(f"STT HTTP {response.status_code}: {body}")
                log.warning("STT HTTP %s — retrying once in %.0f ms", response.status_code, self.retry_delay * 1000)
                await asyncio.sleep(self.retry_delay)
                continue

            if response.status_code == 413:
                raise STTError(f"STT rejected the chunk as too large (HTTP 413): {body}")
            raise STTError(f"STT request failed (HTTP {response.status_code}): {body}")

        raise STTError(f"STT request failed: {last_error}")
