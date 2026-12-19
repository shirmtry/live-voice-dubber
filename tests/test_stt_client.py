"""Tests for the Whisper-compatible STT client (multipart request, language handling)."""
from __future__ import annotations

import asyncio
import io
import json
import wave

import httpx
import numpy as np
import pytest

from app.pipeline.stt import STTError, WhisperClient, encode_wav


def make_client(handler, api_key: str = "stt-key") -> WhisperClient:
    return WhisperClient(
        base_url="https://stt.test/v1/",
        api_key=api_key,
        model="whisper-large-v3-turbo",
        transport=httpx.MockTransport(handler),
        retry_delay=0.0,
    )


def sine(seconds: float = 1.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)


def test_encode_wav_format() -> None:
    wav_bytes = encode_wav(sine(0.5))
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 8000
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype="<i2")
    assert pcm.dtype == np.int16
    assert int(np.max(np.abs(pcm))) <= 32767
    assert int(np.max(np.abs(pcm))) > 1000


def test_transcribe_auto_language_omits_language_param() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["content_type"] = request.headers.get("content-type", "")
        captured["body"] = request.content
        return httpx.Response(200, json={"text": " Hello world "})

    client = make_client(handler)
    result = asyncio.run(client.transcribe(sine(0.5), language="auto"))

    assert result.text == "Hello world"
    assert result.language is None
    assert captured["url"] == "https://stt.test/v1/audio/transcriptions"
    assert captured["auth"] == "Bearer stt-key"
    assert "multipart/form-data" in captured["content_type"]
    body = captured["body"]
    assert b'name="model"' in body and b"whisper-large-v3-turbo" in body
    assert b'name="response_format"' in body and b"json" in body
    assert b'name="file"; filename="chunk.wav"' in body
    assert b"RIFF" in body and b"WAVE" in body
    assert b'name="language"' not in body


def test_transcribe_explicit_language_is_sent_as_iso639_1() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = request.content
        return httpx.Response(200, json={"text": "こんにちは世界"})

    client = make_client(handler)
    result = asyncio.run(client.transcribe(sine(0.5), language="ja-JP"))

    assert result.text == "こんにちは世界"
    assert result.language == "ja"
    body = captured["body"]
    assert b'name="language"' in body
    assert b"\r\n\r\nja\r\n" in body


def test_transcribe_retries_once_on_429() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, text="slow down")
        return httpx.Response(200, json={"text": "recovered", "language": "en"})

    client = make_client(handler)
    result = asyncio.run(client.transcribe(sine(0.2)))
    assert result.text == "recovered"
    assert result.language == "en"
    assert calls["n"] == 2


def test_transcribe_raises_stt_error_after_second_failure() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, text="boom")

    client = make_client(handler)
    with pytest.raises(STTError):
        asyncio.run(client.transcribe(sine(0.2)))
    assert calls["n"] == 2


def test_transcribe_413_hints_chunk_too_large() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(413, text="payload too large")

    client = make_client(handler)
    with pytest.raises(STTError) as excinfo:
        asyncio.run(client.transcribe(sine(0.2)))
    assert "too large" in str(excinfo.value)


def test_transcribe_empty_response_text() -> None:
    client = make_client(lambda request: httpx.Response(200, json={"text": ""}))
    result = asyncio.run(client.transcribe(sine(0.2)))
    assert result.text == ""


def test_transcribe_accepts_prebuilt_wav_bytes() -> None:
    wav_bytes = encode_wav(sine(0.2))
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.content
        return httpx.Response(200, json={"text": "ok"})

    client = make_client(handler)
    assert asyncio.run(client.transcribe(wav_bytes)).text == "ok"
    assert b"RIFF" in seen["body"]
