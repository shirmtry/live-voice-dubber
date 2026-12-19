"""Tests for the two-phase WS subtitle protocol, timings and latency events."""
from __future__ import annotations

import asyncio
import time
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import DubberRuntime, create_app
from app.pipeline.ducking import NullDucker
from app.pipeline.stt import Transcription
from app.pipeline.tts import TTSPlayer

SR = 16000


# --------------------------------------------------------------------------- helpers
def tone(duration_s: float, freq: float = 440.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(round(duration_s * SR)), dtype=np.float64) / SR
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def write_wav(path, signal: np.ndarray) -> None:
    pcm = np.round(np.clip(signal, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def make_source_wav(path, chunks: int = 1, speech_s: float = 1.0, silence_s: float = 0.5):
    parts = []
    for i in range(chunks):
        parts.append(tone(speech_s, 440.0 + 20.0 * i))
        parts.append(np.zeros(int(round(silence_s * SR)), dtype=np.float32))
    write_wav(path, np.concatenate(parts))
    return path


class FakeSTT:
    def __init__(self) -> None:
        self.calls = 0

    async def transcribe(self, samples, language=None, sample_rate=16000) -> Transcription:
        self.calls += 1
        index = self.calls
        await asyncio.sleep(0.01)
        return Transcription(text=f"Hello line {index}", language="en")


class FakeTranslator:
    def __init__(self, delay: float = 0.08) -> None:
        self.delay = delay
        self.calls: list[tuple[str, str]] = []

    async def translate(self, text: str, target_lang: str, **kwargs) -> str:
        self.calls.append((text, target_lang))
        await asyncio.sleep(self.delay)
        return f"Xin chào dòng {text.rsplit(' ', 1)[-1]}"


class FakeDucker:
    """Synchronous test double emitting on_change callbacks like the real PycawDucker."""

    enabled = True
    active = False
    app_name = None
    on_change = None

    def __init__(self) -> None:
        self.events: list[str] = []

    def duck(self) -> None:
        self.events.append("duck")
        if self.on_change is not None:
            self.on_change(True, "Chrome")

    def restore(self) -> None:
        self.events.append("restore")
        if self.on_change is not None:
            self.on_change(False, None)

    def close(self) -> None:
        if self.on_change is not None:
            self.on_change(False, None)


def build_harness(
    tmp_path,
    *,
    chunks: int = 1,
    speed: float = 25.0,
    translation_delay: float = 0.08,
    play_delay: float = 0.02,
    use_ducker: bool = False,
):
    wav = make_source_wav(tmp_path / "source.wav", chunks=chunks)
    settings = Settings(
        _env_file=None,
        stt_api_key="test-stt",
        llm_api_key="test-llm",
        fake_capture_wav=str(wav),
        fake_capture_speed=speed,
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
        "ducking_mode": "none",
        "ducking_available": False,
    }
    runtime = DubberRuntime(settings, device_provider=lambda: devices)
    stt = FakeSTT()
    translator = FakeTranslator(delay=translation_delay)
    ducker = FakeDucker()
    players: list[TTSPlayer] = []

    async def fake_synth(text: str):
        await asyncio.sleep(0.005)
        return np.zeros((480, 1), dtype=np.float32), 24000

    async def fake_play(pcm, sample_rate, interrupt):
        await asyncio.sleep(play_delay)

    def tts_factory(cfg, settings_, ducker_, on_error):
        player = TTSPlayer(
            voice=cfg.voice,
            rate="+0%",
            device_index=cfg.playback_device,
            queue_max=settings_.tts_queue_max,
            interrupt_mode=cfg.interrupt_mode,
            ducker=ducker_,
            synthesize=fake_synth,
            play=fake_play,
            on_error=on_error,
        )
        players.append(player)
        return player

    runtime.stt_factory = lambda s: stt
    runtime.translator_factory = lambda s: translator
    runtime.tts_factory = tts_factory
    runtime.ducker_factory = lambda s, enabled: ducker if (use_ducker and enabled) else NullDucker()
    app = create_app(settings, runtime)
    return SimpleNamespace(
        app=app, runtime=runtime, stt=stt, translator=translator, ducker=ducker, players=players, settings=settings
    )


def start_payload(**overrides) -> dict:
    body = {
        "source_lang": "auto",
        "target_lang": "vi",
        "voice": "female",
        "speed": 1.0,
        "capture_device": -1,
        "playback_device": 7,
        "ducking": False,
        "interrupt_mode": True,
        "latency_profile": "balanced",
    }
    body.update(overrides)
    return body


# --------------------------------------------------------------------------- tests
def test_subtitle_update_message_has_same_id_and_update_flag(tmp_path) -> None:
    h = build_harness(tmp_path, chunks=1, translation_delay=0.08)
    with TestClient(h.app) as client:
        with client.websocket_connect("/ws/subtitles") as ws:
            resp = client.post("/api/start", json=start_payload())
            assert resp.status_code == 200, resp.text

            # 1) Original arrives immediately after STT, with an empty translated slot.
            first = ws.receive_json()
            assert first["type"] == "subtitle"
            assert first["id"] == 1
            assert first["original"] == "Hello line 1"
            assert first["translated"] == ""
            assert first.get("update") is not True
            assert "update" not in first
            assert first["lang_src"] == "en"
            assert first["lang_tgt"] == "vi"
            assert first["duration_ms"] == 1000
            assert first["ts"].endswith("Z")

            # 2) Translation arrives as an update with the same id and update=true.
            update = ws.receive_json()
            assert update["type"] == "subtitle"
            assert update["update"] is True
            assert update["id"] == first["id"] == 1
            assert update["original"] == "Hello line 1"
            assert update["translated"] == "Xin chào dòng 1"
            assert update["lang_src"] == "en" and update["lang_tgt"] == "vi"
            assert update["duration_ms"] == 1000
            assert update["ts"] == first["ts"]
            assert h.translator.calls == [("Hello line 1", "vi")]

            # 3) Next event: latency (chunk end -> TTS playback start) once TTS starts.
            latency = ws.receive_json()
            assert latency["type"] == "latency"
            assert latency["id"] == 1
            assert latency["latency_ms"] > 0
            assert latency["total_ms"] == pytest.approx(
                latency["stt_ms"] + latency["translate_ms"] + latency["tts_ms"], abs=0.3
            )
            assert latency["translate_ms"] >= 70  # fake translator sleeps 80 ms
            assert latency["stt_ms"] >= 5  # fake STT sleeps 10 ms
            assert latency["chunk_end_ts"] < latency["tts_start_ts"]
            expected_latency = (latency["tts_start_ts"] - latency["chunk_end_ts"]) * 1000.0
            assert latency["latency_ms"] == pytest.approx(expected_latency, abs=1.0)
            assert latency["latency_ms"] >= latency["total_ms"] - 1.0  # includes queue/gap time

            assert client.post("/api/stop").status_code == 200

        exported = client.post("/api/export", json={"format": "json"}).json()
        assert exported["count"] == 1
        record = exported["subtitles"][0]
        assert record["original"] == "Hello line 1"
        assert record["translated"] == "Xin chào dòng 1"
        assert record["latency_ms"] == latency["latency_ms"]
        assert record["tts_ms"] == latency["tts_ms"]
        assert record["total_ms"] == latency["total_ms"]
        srt = client.post("/api/export", json={"format": "srt"}).text
        assert "Xin chào dòng 1" in srt


def test_ducking_badge_events_are_broadcast(tmp_path) -> None:
    h = build_harness(tmp_path, chunks=1, translation_delay=0.01, play_delay=0.06, use_ducker=True)
    with TestClient(h.app) as client:
        with client.websocket_connect("/ws/subtitles") as ws:
            resp = client.post("/api/start", json=start_payload(ducking=True))
            assert resp.status_code == 200, resp.text
            events = []
            deadline = time.time() + 8.0
            seen_true = seen_false = False
            while time.time() < deadline and not (seen_true and seen_false):
                msg = ws.receive_json()
                events.append(msg)
                if msg.get("type") == "ducking":
                    if msg.get("active") is True:
                        seen_true = True
                    elif msg.get("active") is False:
                        seen_false = True
            duck_events = [e for e in events if e.get("type") == "ducking"]
            assert duck_events, f"no ducking events in {[e.get('type') for e in events]}"
            assert duck_events[0] == {"type": "ducking", "active": True, "app": "Chrome"}
            assert duck_events[-1]["active"] is False
            assert duck_events[-1]["app"] is None
            assert "duck" in h.ducker.events and "restore" in h.ducker.events
            assert client.post("/api/stop").status_code == 200


def test_timings_endpoint_exposes_last_five_with_stage_breakdown(tmp_path) -> None:
    h = build_harness(
        tmp_path, chunks=6, speed=20.0, translation_delay=0.005, play_delay=0.012
    )
    with TestClient(h.app) as client:
        resp = client.post("/api/start", json=start_payload(interrupt_mode=False))
        assert resp.status_code == 200, resp.text

        body = None
        deadline = time.time() + 15.0
        while time.time() < deadline:
            body = client.get("/api/timings").json()
            if body["count"] >= 6:
                break
            time.sleep(0.05)
        assert body is not None and body["count"] >= 6, f"timings={body}"
        assert len(body["timings"]) == 5  # only the last 5 are exposed
        assert [t["chunk_id"] for t in body["timings"]] == [2, 3, 4, 5, 6]
        for timing in body["timings"]:
            for key in ("chunk_id", "stt_ms", "translate_ms", "tts_ms", "total_ms", "latency_ms", "ts", "latency_profile"):
                assert key in timing, key
            assert timing["total_ms"] == pytest.approx(
                timing["stt_ms"] + timing["translate_ms"] + timing["tts_ms"], abs=0.3
            )
            assert timing["latency_ms"] >= timing["total_ms"] - 1.0
            assert timing["ts"].endswith("Z")
            assert timing["latency_profile"] == "balanced"
        assert body["avg_latency_ms"] is not None and body["avg_latency_ms"] > 0
        assert body["avg_total_ms"] is not None and body["avg_total_ms"] > 0

        status = client.get("/api/status").json()
        assert status["chunks_processed"] == 6
        assert status["timings_count"] == body["count"]
        assert status["avg_latency_ms"] is not None
        assert status["last_latency_ms"] is not None
        assert status["avg_total_ms"] is not None

        assert client.get("/api/timings?limit=2").json()["timings"][0]["chunk_id"] == 5
        assert client.post("/api/stop").status_code == 200


def test_timing_log_line_format(tmp_path, caplog) -> None:
    import logging

    caplog.set_level(logging.INFO, logger="app.pipeline.orchestrator")
    h = build_harness(tmp_path, chunks=1, translation_delay=0.01, play_delay=0.01)
    with TestClient(h.app) as client:
        with client.websocket_connect("/ws/subtitles") as ws:
            assert client.post("/api/start", json=start_payload()).status_code == 200
            got_latency = False
            deadline = time.time() + 6.0
            while time.time() < deadline and not got_latency:
                msg = ws.receive_json()
                got_latency = msg.get("type") == "latency"
            assert got_latency
            client.post("/api/stop")
    import re

    matches = re.findall(r"\[chunk 1\] stt=\d+ms translate=\d+ms tts=\d+ms total=\d+ms", caplog.text)
    assert matches, caplog.text
