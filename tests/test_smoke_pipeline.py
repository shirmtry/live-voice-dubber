"""End-to-end pipeline smoke tests with a fake WAV capture source.

Covers verification step 6:
* start with fake capture -> inject a WAV -> subtitles arrive via WebSocket,
* two consecutive chunks are processed without crashing the pipeline,
* TTS receives the translated utterances (fake synthesizer/playback),
* stop leaves no leaked threads (``threading.enumerate()`` returns to baseline).
"""
from __future__ import annotations

import threading
import time
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import DubberRuntime, create_app
from app.pipeline.stt import Transcription
from app.pipeline.tts import TTSPlayer

SR = 16000


# --------------------------------------------------------------------------- helpers
def _tone(duration_s: float, freq: float = 440.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(round(duration_s * SR)), dtype=np.float64) / SR
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _silence(duration_s: float) -> np.ndarray:
    return np.zeros(int(round(duration_s * SR)), dtype=np.float32)


def write_wav(path, signal: np.ndarray, sr: int = SR) -> None:
    pcm = np.round(np.clip(signal, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


@pytest.fixture
def two_chunk_wav(tmp_path):
    # 1.0 s tone + 0.6 s silence -> chunk 1 (1000 ms); 1.2 s tone + 0.6 s silence -> chunk 2 (1200 ms).
    signal = np.concatenate([_tone(1.0, 440.0), _silence(0.6), _tone(1.2, 660.0), _silence(0.6)])
    path = tmp_path / "two_chunks.wav"
    write_wav(path, signal)
    return path


class FakeSTT:
    def __init__(self) -> None:
        self.calls = 0
        self.languages: list[str | None] = []
        self.sample_counts: list[int] = []

    async def transcribe(self, samples, language=None, sample_rate=16000) -> Transcription:
        self.calls += 1
        self.languages.append(language)
        self.sample_counts.append(int(len(samples)))
        await asyncio_sleep(0.003)
        return Transcription(text=f"hello number {self.calls}", language="en")


class FakeTranslator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def translate(self, text: str, target_lang: str, **kwargs) -> str:
        self.calls.append((text, target_lang))
        await asyncio_sleep(0.003)
        return f"xin chào {text}"


async def asyncio_sleep(seconds: float) -> None:
    import asyncio

    await asyncio.sleep(seconds)


class Harness:
    """Wires a DubberRuntime with fake STT/translator and a real TTSPlayer using fake audio I/O."""

    def __init__(self, wav_path, *, speed: float = 100.0, target_lang: str = "vi"):
        self.target_lang = target_lang
        self.settings = Settings(
            _env_file=None,
            stt_api_key="test-stt-key",
            llm_api_key="test-llm-key",
            fake_capture_wav=str(wav_path),
            fake_capture_speed=speed,
        )
        self.devices = {
            "capture": [
                {
                    "index": -1,
                    "name": "Fake Capture (WAV demo)",
                    "channels": 1,
                    "sample_rate": 16000,
                    "loopback": True,
                    "fake": True,
                    "default": False,
                }
            ],
            "playback": [
                {"index": 7, "name": "Headphones (Test)", "channels": 2, "sample_rate": 48000, "default": True}
            ],
            "messages": [],
            "ducking_mode": "none",
            "ducking_available": False,
        }
        self.runtime = DubberRuntime(self.settings, device_provider=lambda: self.devices)
        self.stt = FakeSTT()
        self.translator = FakeTranslator()
        self.players: list[TTSPlayer] = []
        self.play_calls: list[int] = []

        async def fake_synthesize(text: str):
            await asyncio_sleep(0.002)
            return np.zeros((240, 1), dtype=np.float32), 24000

        async def fake_play(pcm, sr, interrupt):
            await asyncio_sleep(0.002)
            self.play_calls.append(int(len(pcm)))

        def tts_factory(cfg, settings, ducker, on_error):
            player = TTSPlayer(
                voice=cfg.voice,
                rate="+0%",
                device_index=cfg.playback_device,
                queue_max=settings.tts_queue_max,
                interrupt_mode=cfg.interrupt_mode,
                ducker=ducker,
                synthesize=fake_synthesize,
                play=fake_play,
                on_error=on_error,
            )
            self.players.append(player)
            return player

        self.runtime.stt_factory = lambda settings: self.stt
        self.runtime.translator_factory = lambda settings: self.translator
        self.runtime.tts_factory = tts_factory
        self.app = create_app(self.settings, self.runtime)

    def start_payload(self, **overrides) -> dict:
        payload = {
            "source_lang": "auto",
            "target_lang": self.target_lang,
            "voice": "female",
            "speed": 1.2,
            "capture_device": -1,
            "playback_device": 7,
            "ducking": False,
            "interrupt_mode": True,
        }
        payload.update(overrides)
        return payload


def lvd_threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("lvd-")]


def wait_until(predicate, timeout: float = 3.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def read_finalized_subtitle(ws, max_messages: int = 60):
    """Consume WS messages until one subtitle is finalized (``update=true``).

    Returns ``(first_msg, final_msg, seen_types)``: ``first_msg`` is the initial
    emit for the same id (translated empty, emitted right after STT), and
    ``final_msg`` is the translation update. Non-subtitle events (latency,
    ducking, pong) are skipped.
    """
    first_by_id: dict[int, dict] = {}
    seen: list[str] = []
    for _ in range(max_messages):
        msg = ws.receive_json()
        seen.append(str(msg.get("type")))
        if msg.get("type") != "subtitle":
            continue
        chunk_id = msg.get("id")
        if msg.get("update") is True:
            return first_by_id.get(chunk_id), msg, seen
        first_by_id[chunk_id] = msg
    raise AssertionError(f"no finalized subtitle within {max_messages} messages; seen={seen}")


# --------------------------------------------------------------------------- tests
def test_fake_capture_two_chunks_ws_tts_and_no_leaked_threads(two_chunk_wav) -> None:
    harness = Harness(two_chunk_wav, speed=100.0)
    with TestClient(harness.app) as client:
        baseline = len(threading.enumerate())
        baseline_names = {t.name for t in threading.enumerate()}

        with client.websocket_connect("/ws/subtitles") as ws:
            resp = client.post("/api/start", json=harness.start_payload())
            assert resp.status_code == 200, resp.text
            assert resp.json()["ok"] is True
            assert resp.json()["status"]["running"] is True

            first1, final1, _seen1 = read_finalized_subtitle(ws)
            first2, final2, _seen2 = read_finalized_subtitle(ws)

            # Two-phase streaming: original is emitted immediately with an empty translation...
            assert first1 is not None and first2 is not None
            assert first1.get("update") is not True
            assert first1["type"] == "subtitle"
            assert first1["id"] == 1
            assert first1["original"] == "hello number 1"
            assert first1["translated"] == ""
            assert first1["lang_src"] == "en"
            assert first1["lang_tgt"] == "vi"
            assert first1["duration_ms"] == 1000
            assert first1["ts"].endswith("Z")
            assert "T" in first1["ts"]

            # ...then the same id is updated (update=true) once translation completes.
            assert final1["type"] == "subtitle"
            assert final1["update"] is True
            assert final1["id"] == 1
            assert final1["original"] == "hello number 1"
            assert final1["translated"] == "xin chào hello number 1"
            assert final1["lang_src"] == "en"
            assert final1["lang_tgt"] == "vi"
            assert final1["duration_ms"] == 1000

            assert first2["id"] == 2 and first2["original"] == "hello number 2" and first2["translated"] == ""
            assert final2["type"] == "subtitle"
            assert final2["update"] is True
            assert final2["id"] == 2
            assert final2["original"] == "hello number 2"
            assert final2["translated"] == "xin chào hello number 2"
            assert final2["duration_ms"] == 1200

            # auto source language -> STT called without a language param
            assert harness.stt.calls == 2
            assert harness.stt.languages == [None, None]
            # 1000 ms and 1200 ms of 16 kHz audio were passed to STT
            assert harness.stt.sample_counts == [16000, 19200]
            # translation called with (text, target)
            assert harness.translator.calls == [("hello number 1", "vi"), ("hello number 2", "vi")]

            status = client.get("/api/status").json()
            assert status["running"] is True
            assert status["chunks_processed"] == 2
            assert status["errors"] == 0
            assert status["subtitles"] == 2

            # TTS received both translated utterances and finished playing them.
            assert wait_until(lambda: len(harness.players) == 1 and len(harness.players[0].played) == 2)
            assert harness.players[0].played == ["xin chào hello number 1", "xin chào hello number 2"]
            assert len(harness.play_calls) == 2

            stop = client.post("/api/stop")
            assert stop.status_code == 200
            assert stop.json()["ok"] is True
            assert stop.json()["status"]["running"] is False
            assert client.get("/api/status").json()["running"] is False

            # Transcript survives stop and exports cleanly.
            exported = client.post("/api/export", json={"format": "json"})
            assert exported.status_code == 200
            assert exported.json()["count"] == 2
            srt = client.post("/api/export", json={"format": "srt"})
            assert "xin chào hello number 2" in srt.text

        # No leaked threads: our capture thread is gone and the thread count returned to baseline.
        assert wait_until(lambda: lvd_threads() == [], timeout=2.0)
        remaining = threading.enumerate()
        new_threads = [(t.name, t.daemon) for t in remaining if t.name not in baseline_names]
        assert new_threads == []
        assert len(remaining) <= baseline
        assert len(remaining) == baseline


def test_same_language_passes_through_without_translation(two_chunk_wav) -> None:
    harness = Harness(two_chunk_wav, speed=100.0, target_lang="en")
    with TestClient(harness.app) as client:
        baseline = len(threading.enumerate())
        with client.websocket_connect("/ws/subtitles") as ws:
            resp = client.post("/api/start", json=harness.start_payload(target_lang="en"))
            assert resp.status_code == 200, resp.text

            first, final, _seen = read_finalized_subtitle(ws)
            second, final2, _seen2 = read_finalized_subtitle(ws)

            # Detected language "en" == target "en": both slots are still emitted, no LLM call.
            assert first is not None and first["id"] == 1
            assert first["original"] == "hello number 1"
            assert first["translated"] == ""
            assert final["update"] is True and final["id"] == 1
            assert final["original"] == "hello number 1"
            assert final["translated"] == "hello number 1"
            assert final["lang_src"] == "en" and final["lang_tgt"] == "en"
            assert second["original"] == "hello number 2"
            assert final2["update"] is True and final2["id"] == 2
            assert final2["original"] == "hello number 2"
            assert final2["translated"] == "hello number 2"
            assert harness.translator.calls == []

            assert wait_until(lambda: len(harness.players) == 1 and len(harness.players[0].played) == 2)
            assert harness.players[0].played == ["hello number 1", "hello number 2"]

            assert client.post("/api/stop").status_code == 200

        assert wait_until(lambda: lvd_threads() == [], timeout=2.0)
        assert len(threading.enumerate()) <= baseline


def test_stop_during_live_capture_leaves_no_threads(two_chunk_wav) -> None:
    # Real-time pacing (1x): the 3.6 s WAV is still being captured when we stop.
    harness = Harness(two_chunk_wav, speed=1.0)
    with TestClient(harness.app) as client:
        baseline = len(threading.enumerate())
        with client.websocket_connect("/ws/subtitles") as ws:
            resp = client.post("/api/start", json=harness.start_payload())
            assert resp.status_code == 200, resp.text
            assert wait_until(lambda: "lvd-fake-capture" in lvd_threads(), timeout=1.0)
            time.sleep(0.1)
            assert client.post("/api/stop").status_code == 200
            assert client.get("/api/status").json()["running"] is False
            assert lvd_threads() == []
            # Starting again while the previous session is gone must return 409? No: a fresh start is fine,
            # but we only verify that the stopped pipeline is fully idle here.
            ws.send_json({"type": "ping"})
            assert ws.receive_json()["type"] == "pong"
        assert len(threading.enumerate()) <= baseline
        assert baseline == len(threading.enumerate())


def test_start_twice_is_rejected_while_running(two_chunk_wav) -> None:
    harness = Harness(two_chunk_wav, speed=10.0)
    with TestClient(harness.app) as client:
        resp = client.post("/api/start", json=harness.start_payload())
        assert resp.status_code == 200, resp.text
        second = client.post("/api/start", json=harness.start_payload())
        assert second.status_code == 409
        assert "already running" in second.json()["detail"].lower()
        assert client.post("/api/stop").status_code == 200
        assert wait_until(lambda: lvd_threads() == [], timeout=2.0)
