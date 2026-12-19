"""API tests: status/config/devices/start validation/stop/export/WebSocket ping."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.constants import (
    DUCKING_UNAVAILABLE_MESSAGE,
    FEEDBACK_LOOP_MESSAGE,
    UI_FEEDBACK_WARNING,
)
from app.export import export_transcript
from app.main import DubberRuntime, create_app

SECRET_STT = "super-secret-stt-key-123"
SECRET_LLM = "super-secret-llm-key-456"


def fake_devices() -> dict:
    return {
        "capture": [
            {
                "index": 10,
                "name": "Speakers (Realtek(R) Audio) [Loopback]",
                "channels": 2,
                "sample_rate": 48000,
                "loopback": True,
                "default": True,
            },
            {
                "index": 11,
                "name": "Headphones (USB) [Loopback]",
                "channels": 2,
                "sample_rate": 48000,
                "loopback": True,
                "default": False,
            },
        ],
        "playback": [
            {
                "index": 4,
                "name": "Speakers (Realtek(R) Audio)",
                "channels": 2,
                "sample_rate": 48000,
                "default": True,
            },
            {
                "index": 5,
                "name": "Headphones (USB)",
                "channels": 2,
                "sample_rate": 48000,
                "default": False,
            },
        ],
        "messages": [],
        "platform": "win32",
        "ducking_mode": "none",
        "ducking_available": False,
    }


def make_app(*, devices: dict | None = None, **settings_kwargs):
    kwargs = dict(
        stt_api_key=SECRET_STT,
        llm_api_key=SECRET_LLM,
        _env_file=None,
    )
    kwargs.update(settings_kwargs)
    from app.config import Settings

    settings = Settings(**kwargs)
    device_list = devices if devices is not None else fake_devices()
    runtime = DubberRuntime(settings, device_provider=lambda: device_list)
    app = create_app(settings, runtime)
    return app, runtime


def start_body(**overrides) -> dict:
    body = {
        "source_lang": "auto",
        "target_lang": "vi",
        "voice": "female",
        "speed": 1.0,
        "capture_device": 10,
        "playback_device": 5,
        "ducking": False,
        "interrupt_mode": True,
    }
    body.update(overrides)
    return body


def test_status_idle_contract() -> None:
    app, _ = make_app()
    with TestClient(app) as client:
        resp = client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["running"] is False
        assert data["uptime"] == 0.0
        assert data["chunks_processed"] == 0
        assert data["errors"] == 0


def test_config_never_exposes_api_keys() -> None:
    app, _ = make_app()
    with TestClient(app) as client:
        resp = client.get("/api/config")
        assert resp.status_code == 200
        raw = resp.text
        assert SECRET_STT not in raw
        assert SECRET_LLM not in raw
        assert "stt_api_key" not in raw
        assert "llm_api_key" not in raw
        data = resp.json()
        assert data["stt"]["configured"] is True
        assert data["llm"]["configured"] is True
        assert [v["id"] for v in data["voices"]] == ["vi-VN-HoaiMyNeural", "vi-VN-NamMinhNeural"]
        target_codes = [lang["code"] for lang in data["target_languages"]]
        assert "vi" in target_codes and "en" in target_codes and "ja" in target_codes
        source_codes = [lang["code"] for lang in data["source_languages"]]
        assert source_codes[0] == "auto" and "vi" in source_codes
        assert data["defaults"]["target_lang"] == "vi"
        assert data["vad"]["silence_dbfs"] == -40.0
        assert data["vad"]["silence_ms"] == 500
        assert data["vad"]["max_chunk_ms"] == 4000
        assert data["vad"]["min_chunk_ms"] == 800
        assert data["max_pending_chunks"] == 3
        assert data["tts_queue_max"] == 2


def test_config_reports_unconfigured_keys() -> None:
    with TestClient(make_app(stt_api_key="", llm_api_key="")[0]) as client:
        data = client.get("/api/config").json()
        assert data["stt"]["configured"] is False
        assert data["llm"]["configured"] is False


def test_devices_endpoint_lists_capture_and_playback() -> None:
    app, runtime = make_app()
    calls = {"n": 0}
    base_provider = runtime.device_provider

    def counting_provider():
        calls["n"] += 1
        return base_provider()

    runtime.device_provider = counting_provider
    with TestClient(app) as client:
        resp = client.get("/api/devices")
        assert resp.status_code == 200
        data = resp.json()
        assert [d["index"] for d in data["capture"]] == [10, 11]
        assert [d["index"] for d in data["playback"]] == [4, 5]
        assert calls["n"] == 1
        # cached start validation must not re-enumerate immediately
        client.post("/api/start", json=start_body(capture_device=10, playback_device=4))
        assert calls["n"] == 1


def test_start_blocks_same_capture_and_playback_device() -> None:
    # capture "Speakers ... [Loopback]" (index 10) == playback "Speakers ..." (index 4) after normalisation
    app, runtime = make_app()
    with TestClient(app) as client:
        resp = client.post("/api/start", json=start_body(capture_device=10, playback_device=4, ducking=False))
        assert resp.status_code == 400
        assert resp.json()["detail"] == FEEDBACK_LOOP_MESSAGE
        assert "same device" in resp.json()["detail"]
        assert runtime.running is False
        assert client.get("/api/status").json()["running"] is False


def test_start_same_device_with_ducking_requires_pycaw_mode() -> None:
    app, runtime = make_app(ducking_mode="none")
    with TestClient(app) as client:
        resp = client.post("/api/start", json=start_body(capture_device=10, playback_device=4, ducking=True))
        assert resp.status_code == 400
        assert resp.json()["detail"] == DUCKING_UNAVAILABLE_MESSAGE
        assert runtime.running is False


def test_start_rejects_unknown_devices() -> None:
    app, runtime = make_app()
    with TestClient(app) as client:
        resp = client.post("/api/start", json=start_body(capture_device=999))
        assert resp.status_code == 400
        assert "Unknown capture device" in resp.json()["detail"]
        resp = client.post("/api/start", json=start_body(playback_device=999))
        assert resp.status_code == 400
        assert "Unknown playback device" in resp.json()["detail"]
        assert runtime.running is False


def test_start_rejects_bad_language_and_speed() -> None:
    app, _ = make_app()
    with TestClient(app) as client:
        resp = client.post("/api/start", json=start_body(target_lang="xx"))
        assert resp.status_code == 400
        assert "Unsupported target language" in resp.json()["detail"]
        resp = client.post("/api/start", json=start_body(source_lang="klingon"))
        assert resp.status_code == 400
        assert "Unsupported source language" in resp.json()["detail"]
        resp = client.post("/api/start", json=start_body(speed=2.5))
        assert resp.status_code == 422
        resp = client.post("/api/start", json=start_body(speed=0.1))
        assert resp.status_code == 422


def test_stop_when_idle_is_idempotent() -> None:
    app, _ = make_app()
    with TestClient(app) as client:
        resp = client.post("/api/stop")
        assert resp.status_code == 200
        assert resp.json()["ok"] is True
        assert resp.json()["status"]["running"] is False


def test_websocket_ping_pong() -> None:
    app, _ = make_app()
    with TestClient(app) as client:
        with client.websocket_connect("/ws/subtitles") as ws:
            ws.send_json({"type": "ping"})
            reply = ws.receive_json()
            assert reply["type"] == "pong"
            assert "ts" in reply


def test_export_formats() -> None:
    app, runtime = make_app()
    runtime.transcript.extend(
        [
            {
                "type": "subtitle",
                "id": 1,
                "ts": "2026-01-01T10:00:01.000Z",
                "original": "Hello world",
                "translated": "Xin chào thế giới",
                "lang_src": "en",
                "lang_tgt": "vi",
                "duration_ms": 2000,
                "start_ts": 1767261601.0,
                "end_ts": 1767261603.0,
            },
            {
                "type": "subtitle",
                "id": 2,
                "ts": "2026-01-01T10:00:05.000Z",
                "original": "Good morning",
                "translated": "Chào buổi sáng",
                "lang_src": "en",
                "lang_tgt": "vi",
                "duration_ms": 1500,
                "start_ts": 1767261605.0,
                "end_ts": 1767261606.5,
            },
        ]
    )
    with TestClient(app) as client:
        txt = client.post("/api/export", json={"format": "txt"})
        assert txt.status_code == 200
        assert "attachment" in txt.headers["content-disposition"]
        assert ".txt" in txt.headers["content-disposition"]
        assert "Hello world" in txt.text and "Xin chào thế giới" in txt.text
        assert "Good morning" in txt.text and "Chào buổi sáng" in txt.text

        srt = client.post("/api/export", json={"format": "srt"})
        assert srt.status_code == 200
        assert ".srt" in srt.headers["content-disposition"]
        srt_text = srt.text
        assert "1\n" in srt_text and "2\n" in srt_text
        assert " --> " in srt_text
        assert srt_text.count(" --> ") == 2
        assert "Xin chào thế giới" in srt_text and "Chào buổi sáng" in srt_text
        assert "Hello world" not in srt_text  # translated only
        assert ",000 --> " in srt_text  # millisecond precision

        js = client.post("/api/export", json={"format": "json"})
        assert js.status_code == 200
        assert ".json" in js.headers["content-disposition"]
        payload = js.json()
        assert payload["count"] == 2
        assert len(payload["subtitles"]) == 2
        assert payload["subtitles"][0]["original"] == "Hello world"
        assert payload["subtitles"][0]["duration_ms"] == 2000
        assert payload["subtitles"][1]["id"] == 2

        bad = client.post("/api/export", json={"format": "pdf"})
        assert bad.status_code == 422


def test_export_empty_transcript() -> None:
    content, filename, media_type = export_transcript([], "srt")
    assert content == ""
    assert filename.endswith(".srt")
    assert "subrip" in media_type
    content, filename, media_type = export_transcript([], "json")
    assert json.loads(content)["subtitles"] == []
    assert filename.endswith(".json")


def test_index_serves_dashboard() -> None:
    app, _ = make_app()
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        html = resp.text
        assert "Live Voice Dubber" in html
        assert "statusPill" in html
        assert "/static/app.js" in html
        # exact UI warning constant is referenced by app.js
        js = client.get("/static/app.js")
        assert js.status_code == 200
        assert UI_FEEDBACK_WARNING in js.text or "Feedback loop risk" in js.text
        assert "Feedback loop risk" in js.text
