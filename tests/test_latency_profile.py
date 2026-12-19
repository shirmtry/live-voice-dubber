"""Tests for latency profiles: definitions, VAD limits and runtime profile switching."""
from __future__ import annotations

import asyncio
import time
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio.vad import make_vad
from app.config import Settings
from app.constants import (
    DEFAULT_LATENCY_PROFILE,
    LATENCY_PROFILES,
    get_latency_profile,
)
from app.main import DubberRuntime, create_app
from app.pipeline.stt import Transcription
from app.pipeline.tts import TTSPlayer

SR = 16000


def _tone(duration_s: float, freq: float = 440.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(round(duration_s * SR)), dtype=np.float64) / SR
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _silence(duration_s: float) -> np.ndarray:
    return np.zeros(int(round(duration_s * SR)), dtype=np.float32)


# --------------------------------------------------------------------------- units
def test_profile_definitions_match_spec() -> None:
    by_id = {p["id"]: p for p in LATENCY_PROFILES}
    assert list(by_id) == ["balanced", "low-latency", "ultra-low"]
    assert by_id["balanced"]["vad_silence_ms"] == 500 and by_id["balanced"]["vad_max_chunk_ms"] == 4000
    assert by_id["low-latency"]["vad_silence_ms"] == 300 and by_id["low-latency"]["vad_max_chunk_ms"] == 2500
    assert by_id["ultra-low"]["vad_silence_ms"] == 250 and by_id["ultra-low"]["vad_max_chunk_ms"] == 1800
    assert DEFAULT_LATENCY_PROFILE == "balanced"
    assert get_latency_profile("low-latency")["id"] == "low-latency"
    assert get_latency_profile("LOW-LATENCY")["id"] == "low-latency"
    assert get_latency_profile("turbo") is None


def test_profile_overrides_env_vad_values() -> None:
    settings = Settings(_env_file=None, vad_silence_ms=999, vad_max_chunk_ms=9999)
    balanced = settings.effective_vad_config("balanced")
    assert (balanced["silence_ms"], balanced["max_chunk_ms"]) == (500, 4000)
    low = settings.effective_vad_config("low-latency")
    assert (low["silence_ms"], low["max_chunk_ms"]) == (300, 2500)
    ultra = settings.effective_vad_config("ultra-low")
    assert (ultra["silence_ms"], ultra["max_chunk_ms"]) == (250, 1800)
    # Other VAD values come from the environment.
    assert low["silence_dbfs"] == settings.vad_silence_dbfs == -40.0
    assert low["min_chunk_ms"] == 800
    assert low["smart_flush"] is True and low["smart_grace_ms"] == 300 and low["smart_pause_dbfs"] == -35.0

    # Default profile comes from LATENCY_PROFILE (default balanced).
    assert Settings(_env_file=None).latency_profile == "balanced"
    assert Settings(_env_file=None, latency_profile="low-latency").effective_vad_config()["silence_ms"] == 300
    with pytest.raises(Exception):
        Settings(_env_file=None, latency_profile="turbo")


def test_vad_uses_profile_limits() -> None:
    settings = Settings(_env_file=None)

    # low-latency: 300 ms silence flush, 2500 ms cap.
    low = make_vad(settings.effective_vad_config("low-latency"))
    assert low.silence_frames_needed == 15  # ceil(300 / 20)
    assert low.max_frames == 125
    assert low.smart_flush is True
    assert low.feed(np.concatenate([_tone(1.0), _silence(0.28)])) == []
    flushed = low.feed(_silence(0.02))  # 300 ms consecutive silence reached
    assert len(flushed) == 1 and flushed[0].duration_ms == 1000

    # balanced: 500 ms silence flush.
    balanced = make_vad(settings.effective_vad_config("balanced"))
    assert balanced.silence_frames_needed == 25 and balanced.max_frames == 200
    assert balanced.feed(np.concatenate([_tone(1.0), _silence(0.48)])) == []
    assert len(balanced.feed(_silence(0.02))) == 1

    # ultra-low: 1800 ms cap; smart flush waits for a pause before cutting.
    ultra = make_vad(settings.effective_vad_config("ultra-low"))
    assert ultra.max_frames == 90
    assert ultra.feed(_tone(1.8)) == []
    assert ultra.smart_pending is True
    flushed = ultra.feed(_silence(0.02))
    assert len(flushed) == 1 and flushed[0].duration_ms == 1800


def test_update_limits_applies_live_without_dropping_chunk() -> None:
    vad = make_vad(Settings(_env_file=None).effective_vad_config("balanced"))
    assert vad.silence_frames_needed == 25 and vad.max_frames == 200
    assert vad.feed(_tone(1.0)) == []  # 50 speech frames in progress
    params = vad.update_limits(silence_ms=250, max_chunk_ms=1800, smart_flush=True)
    assert params["silence_ms"] == 250 and params["max_chunk_ms"] == 1800
    assert vad.silence_frames_needed == 13 and vad.max_frames == 90
    assert vad.in_speech_chunk is True and len(vad._chunk_frames) == 50  # in-progress chunk kept
    # The shorter silence window now flushes after 260 ms (13 frames) of silence;
    # the old 500 ms window would still be waiting here.
    assert vad.feed(_silence(0.24)) == []
    flushed = vad.feed(_silence(0.02))
    assert len(flushed) == 1 and flushed[0].duration_ms == 1000


# --------------------------------------------------------------------------- API / runtime
def make_harness(tmp_path, *, wav_speed: float = 8.0, ducking_mode: str = "none"):
    wav = tmp_path / "two_chunks.wav"
    signal = np.concatenate(
        [_tone(1.0), _silence(0.6), _tone(1.2, 660.0), _silence(0.6)]
    )
    pcm = np.round(np.clip(signal, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    settings = Settings(
        _env_file=None,
        stt_api_key="test-stt",
        llm_api_key="test-llm",
        fake_capture_wav=str(wav),
        fake_capture_speed=wav_speed,
        ducking_mode=ducking_mode,
    )
    devices = {
        "capture": [
            {
                "index": -1,
                "name": "Fake Capture (WAV demo)",
                "channels": 1,
                "sample_rate": 16000,
                "loopback": True,
                "fake": True,
                "default": True,
            }
        ],
        "playback": [
            {"index": 7, "name": "Headphones (Test)", "channels": 2, "sample_rate": 48000, "default": True}
        ],
        "messages": [],
        "ducking_mode": ducking_mode,
        "ducking_available": ducking_mode == "pycaw",
    }
    runtime = DubberRuntime(settings, device_provider=lambda: devices)

    class FakeSTT:
        def __init__(self) -> None:
            self.calls = 0

        async def transcribe(self, samples, language=None, sample_rate=16000) -> Transcription:
            self.calls += 1
            await asyncio.sleep(0.005)
            return Transcription(text=f"line {self.calls}", language="en")

    class FakeTranslator:
        async def translate(self, text: str, target_lang: str, **kwargs) -> str:
            await asyncio.sleep(0.005)
            return f"dòng {text}"

    stt = FakeSTT()
    runtime.stt_factory = lambda s: stt
    runtime.translator_factory = lambda s: FakeTranslator()

    def tts_factory(cfg, settings_, ducker, on_error):
        async def synth(text: str):
            await asyncio.sleep(0.002)
            return np.zeros((240, 1), dtype=np.float32), 24000

        async def play(pcm_data, sample_rate, interrupt):
            await asyncio.sleep(0.005)

        return TTSPlayer(
            voice=cfg.voice,
            rate="+0%",
            device_index=cfg.playback_device,
            queue_max=2,
            interrupt_mode=cfg.interrupt_mode,
            ducker=ducker,
            synthesize=synth,
            play=play,
            on_error=on_error,
        )

    runtime.tts_factory = tts_factory
    app = create_app(settings, runtime)
    return SimpleNamespace(app=app, runtime=runtime, stt=stt, settings=settings)


def payload(**overrides) -> dict:
    body = {
        "source_lang": "auto",
        "target_lang": "vi",
        "voice": "female",
        "speed": 1.0,
        "capture_device": -1,
        "playback_device": 7,
        "ducking": False,
        "interrupt_mode": True,
    }
    body.update(overrides)
    return body


def test_config_and_idle_status_expose_profiles(tmp_path) -> None:
    h = make_harness(tmp_path)
    with TestClient(h.app) as client:
        cfg = client.get("/api/config").json()
        assert [p["id"] for p in cfg["latency_profiles"]] == ["balanced", "low-latency", "ultra-low"]
        assert cfg["default_latency_profile"] == "balanced"
        assert cfg["defaults"]["latency_profile"] == "balanced"
        assert cfg["vad"]["silence_ms"] == 500 and cfg["vad"]["max_chunk_ms"] == 4000
        assert cfg["vad"]["smart_flush"] is True
        status = client.get("/api/status").json()
        assert status["latency_profile"] == "balanced"
        assert status["vad"]["silence_ms"] == 500 and status["vad"]["max_chunk_ms"] == 4000


def test_profile_change_updates_vad_params_at_runtime(tmp_path) -> None:
    h = make_harness(tmp_path, wav_speed=8.0)
    with TestClient(h.app) as client:
        with client.websocket_connect("/ws/subtitles"):
            resp = client.post("/api/start", json=payload())  # no profile -> runtime default (balanced)
            assert resp.status_code == 200, resp.text
            status = client.get("/api/status").json()
            assert status["latency_profile"] == "balanced"
            assert status["vad"]["silence_ms"] == 500 and status["vad"]["max_chunk_ms"] == 4000

            session = h.runtime.session
            assert session is not None
            capture = session.capture_thread
            assert capture is not None
            assert capture.active_vad_params["silence_ms"] == 500
            assert capture.active_vad_params["max_chunk_ms"] == 4000

            # Switch profile while the pipeline is running (no restart).
            res = client.post("/api/profile", json={"profile": "ultra-low"})
            assert res.status_code == 200, res.text
            body = res.json()
            assert body["ok"] is True
            assert body["latency_profile"] == "ultra-low"
            assert body["vad"]["silence_ms"] == 250 and body["vad"]["max_chunk_ms"] == 1800
            assert body["status"]["latency_profile"] == "ultra-low"
            assert body["status"]["vad"]["silence_ms"] == 250
            assert body["status"]["vad"]["max_chunk_ms"] == 1800
            assert session.cfg.latency_profile == "ultra-low"

            # The running capture thread applies the new limits to its live chunker.
            deadline = time.time() + 3.0
            while time.time() < deadline and capture.active_vad_params.get("max_chunk_ms") != 1800:
                time.sleep(0.02)
            assert capture.active_vad_params["silence_ms"] == 250
            assert capture.active_vad_params["max_chunk_ms"] == 1800
            assert capture.active_vad_params["smart_flush"] is True

            status = client.get("/api/status").json()
            assert status["running"] is True
            assert status["latency_profile"] == "ultra-low"
            assert status["vad"]["silence_ms"] == 250 and status["vad"]["max_chunk_ms"] == 1800

            # A second switch while still running -> low-latency.
            res = client.post("/api/profile", json={"profile": "low-latency"})
            assert res.status_code == 200
            assert res.json()["status"]["latency_profile"] == "low-latency"
            assert res.json()["status"]["vad"]["silence_ms"] == 300
            assert res.json()["status"]["vad"]["max_chunk_ms"] == 2500
            deadline = time.time() + 3.0
            while time.time() < deadline and capture.active_vad_params.get("max_chunk_ms") != 2500:
                time.sleep(0.02)
            assert capture.active_vad_params["silence_ms"] == 300
            assert capture.active_vad_params["max_chunk_ms"] == 2500

            assert client.post("/api/stop").status_code == 200

        # After stop the chosen profile is kept for /api/status and the next start.
        idle = client.get("/api/status").json()
        assert idle["running"] is False
        assert idle["latency_profile"] == "low-latency"
        assert idle["vad"]["silence_ms"] == 300 and idle["vad"]["max_chunk_ms"] == 2500


def test_unknown_profile_is_rejected(tmp_path) -> None:
    h = make_harness(tmp_path)
    with TestClient(h.app) as client:
        res = client.post("/api/profile", json={"profile": "turbo"})
        assert res.status_code == 400
        assert "Unknown latency profile" in res.json()["detail"]
        assert h.runtime.latency_profile == "balanced"
        res = client.post("/api/start", json=payload(latency_profile="turbo"))
        assert res.status_code == 400
        assert "Unknown latency profile" in res.json()["detail"]
        assert h.runtime.running is False


def test_start_uses_requested_profile_or_runtime_default(tmp_path) -> None:
    h = make_harness(tmp_path)
    with TestClient(h.app) as client:
        # Change the runtime profile while idle, then start without an explicit profile.
        assert client.post("/api/profile", json={"profile": "ultra-low"}).status_code == 200
        res = client.post("/api/start", json=payload())
        assert res.status_code == 200, res.text
        status = res.json()["status"]
        assert status["latency_profile"] == "ultra-low"
        assert status["vad"]["silence_ms"] == 250 and status["vad"]["max_chunk_ms"] == 1800
        capture = h.runtime.session.capture_thread
        assert capture.active_vad_params["silence_ms"] == 250
        assert capture.active_vad_params["max_chunk_ms"] == 1800
        assert client.post("/api/stop").status_code == 200

        # Explicit latency_profile on the start request wins.
        res = client.post("/api/start", json=payload(latency_profile="low-latency"))
        assert res.status_code == 200, res.text
        status = res.json()["status"]
        assert status["latency_profile"] == "low-latency"
        assert status["vad"]["silence_ms"] == 300 and status["vad"]["max_chunk_ms"] == 2500
        capture = h.runtime.session.capture_thread
        assert capture.active_vad_params["silence_ms"] == 300
        assert capture.active_vad_params["max_chunk_ms"] == 2500
        assert client.post("/api/stop").status_code == 200
