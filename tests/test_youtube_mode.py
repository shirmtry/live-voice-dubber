"""Tests for YouTube Mode preset planning (Virtual Cable detection and routing)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.audio.devices import is_same_device
from app.config import Settings
from app.constants import (
    YOUTUBE_MODE_BANNER,
    YOUTUBE_MODE_LATENCY_PROFILE,
    YOUTUBE_MODE_SPEED,
    YOUTUBE_MODE_TOAST_CABLE,
    YOUTUBE_MODE_TOAST_FALLBACK,
)
from app.main import DubberRuntime, create_app
from app.routing import plan_youtube_mode

SPEAKERS_CAP = {
    "index": 10,
    "name": "Speakers (Realtek(R) Audio) [Loopback]",
    "channels": 2,
    "sample_rate": 48000,
    "loopback": True,
    "default": True,
}
HEADPHONES_CAP = {
    "index": 11,
    "name": "Headphones (USB) [Loopback]",
    "channels": 2,
    "sample_rate": 48000,
    "loopback": True,
    "default": False,
}
SPEAKERS_PLAY = {"index": 4, "name": "Speakers (Realtek(R) Audio)", "channels": 2, "sample_rate": 48000, "default": True}
HEADPHONES_PLAY = {"index": 5, "name": "Headphones (USB)", "channels": 2, "sample_rate": 48000, "default": False}
CABLE_CAP = {
    "index": 12,
    "name": "CABLE Output (VB-Audio Virtual Cable)",
    "channels": 2,
    "sample_rate": 48000,
    "loopback": True,
    "default": False,
}
CABLE_PLAY = {
    "index": 6,
    "name": "CABLE Input (VB-Audio Virtual Cable)",
    "channels": 2,
    "sample_rate": 48000,
    "default": False,
}


def devices(capture=None, playback=None) -> dict:
    return {
        "capture": list(capture) if capture is not None else [dict(SPEAKERS_CAP), dict(HEADPHONES_CAP)],
        "playback": list(playback) if playback is not None else [dict(SPEAKERS_PLAY), dict(HEADPHONES_PLAY)],
        "messages": [],
    }


def devices_with_cable() -> dict:
    d = devices()
    d["capture"].append(dict(CABLE_CAP))
    d["playback"].append(dict(CABLE_PLAY))
    return d


# --------------------------------------------------------------------------- planning
def test_virtual_cable_found_routes_cable_to_headphones_without_ducking() -> None:
    settings = Settings(_env_file=None, ducking_mode="none")
    plan = plan_youtube_mode(devices_with_cable(), settings)

    assert plan["preset"] == "youtube"
    assert plan["virtual_cable"] is True
    assert plan["routing"] == "virtual-cable"
    # Capture = CABLE Output, playback = Headphones (real output), never CABLE Input.
    assert plan["capture_device"] == 12
    assert "CABLE Output" in plan["capture_name"]
    assert plan["playback_device"] == 5
    assert plan["playback_name"] == "Headphones (USB)"
    assert plan["ducking"] is False  # clean routing -> ducking not needed
    # Fixed YouTube preset values.
    assert plan["source_lang"] == "auto"
    assert plan["target_lang"] == "vi"
    assert plan["voice"] == settings.tts_voice_female == "vi-VN-HoaiMyNeural"
    assert plan["speed"] == YOUTUBE_MODE_SPEED == 1.15
    assert plan["latency_profile"] == YOUTUBE_MODE_LATENCY_PROFILE == "low-latency"
    assert plan["interrupt_mode"] is True
    assert plan["toast"] == YOUTUBE_MODE_TOAST_CABLE
    assert plan["banner"] == YOUTUBE_MODE_BANNER
    assert "only Vietnamese" in plan["banner"]
    assert "no Virtual Cable" not in plan["toast"]


def test_virtual_cable_is_preferred_even_when_pycaw_ducking_is_available() -> None:
    settings = Settings(_env_file=None, ducking_mode="pycaw")
    plan = plan_youtube_mode(devices_with_cable(), settings)
    assert plan["virtual_cable"] is True
    assert plan["ducking"] is False  # cable routing does not duck
    assert plan["ducking_available"] is True
    assert plan["playback_device"] == 5


def test_virtual_cable_without_headphones_uses_default_real_output() -> None:
    d = devices_with_cable()
    d["playback"] = [p for p in d["playback"] if p["index"] != 5]  # remove headphones
    settings = Settings(_env_file=None, ducking_mode="none")
    plan = plan_youtube_mode(d, settings)
    assert plan["virtual_cable"] is True
    assert plan["capture_device"] == 12
    assert plan["playback_device"] == 4  # Speakers (real output), not the cable
    assert plan["ducking"] is False


def test_no_virtual_cable_falls_back_to_speakers_plus_headphones_with_ducking() -> None:
    settings = Settings(_env_file=None, ducking_mode="pycaw")
    plan = plan_youtube_mode(devices(), settings)
    assert plan["virtual_cable"] is False
    assert plan["routing"] == "separate-devices"
    assert plan["capture_device"] == 10  # Speakers loopback
    assert "Speakers" in plan["capture_name"] and "Loopback" in plan["capture_name"]
    assert plan["playback_device"] == 5  # Headphones
    assert plan["ducking"] is True  # pycaw available -> duck the source
    assert plan["toast"] == YOUTUBE_MODE_TOAST_FALLBACK
    assert plan["banner"] is None
    assert plan["speed"] == 1.15 and plan["latency_profile"] == "low-latency"


def test_no_virtual_cable_without_pycaw_disables_ducking() -> None:
    settings = Settings(_env_file=None, ducking_mode="none")
    plan = plan_youtube_mode(devices(), settings)
    assert plan["virtual_cable"] is False
    assert plan["ducking"] is False
    assert plan["ducking_available"] is False
    assert plan["capture_device"] == 10 and plan["playback_device"] == 5
    assert plan["toast"] == YOUTUBE_MODE_TOAST_FALLBACK


def test_single_device_uses_same_device_ducking_fallback() -> None:
    d = devices(
        capture=[
            {
                "index": 10,
                "name": "Speakers (Realtek) [Loopback]",
                "channels": 2,
                "sample_rate": 48000,
                "loopback": True,
                "default": True,
            }
        ],
        playback=[{"index": 4, "name": "Speakers (Realtek)", "channels": 2, "sample_rate": 48000, "default": True}],
    )
    settings = Settings(_env_file=None, ducking_mode="pycaw")
    plan = plan_youtube_mode(d, settings)
    assert plan["virtual_cable"] is False
    assert plan["routing"] == "same-device-ducking"
    assert plan["capture_device"] == 10 and plan["playback_device"] == 4
    assert plan["ducking"] is True
    assert plan["banner"] is None


def test_cable_without_real_output_does_not_claim_virtual_cable_routing() -> None:
    d = devices(
        capture=[dict(SPEAKERS_CAP), dict(CABLE_CAP)],
        playback=[dict(CABLE_PLAY)],
    )
    settings = Settings(_env_file=None, ducking_mode="pycaw")
    plan = plan_youtube_mode(d, settings)
    assert plan["virtual_cable"] is False
    assert plan["banner"] is None
    assert plan["toast"] == YOUTUBE_MODE_TOAST_FALLBACK
    assert plan["capture_device"] == 10  # speakers loopback fallback


def test_fake_devices_are_ignored() -> None:
    d = devices(
        capture=[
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
        playback=[dict(HEADPHONES_PLAY)],
    )
    with pytest.raises(ValueError):
        plan_youtube_mode(d, Settings(_env_file=None))


def test_requires_capture_and_playback_devices() -> None:
    settings = Settings(_env_file=None)
    with pytest.raises(ValueError, match="capture"):
        plan_youtube_mode({"capture": [], "playback": [dict(HEADPHONES_PLAY)]}, settings)
    with pytest.raises(ValueError, match="playback"):
        plan_youtube_mode({"capture": [dict(SPEAKERS_CAP)], "playback": []}, settings)


def test_virtual_cable_loop_is_treated_as_same_device() -> None:
    # Playing TTS into CABLE Input while capturing CABLE Output would feed the dub back into capture.
    assert is_same_device(CABLE_CAP, CABLE_PLAY) is True
    assert is_same_device(CABLE_CAP, HEADPHONES_PLAY) is False
    assert is_same_device(SPEAKERS_CAP, SPEAKERS_PLAY) is True
    assert is_same_device(SPEAKERS_CAP, HEADPHONES_PLAY) is False


# --------------------------------------------------------------------------- API
def make_app(device_map: dict, ducking_mode: str = "none"):
    settings = Settings(_env_file=None, ducking_mode=ducking_mode)
    runtime = DubberRuntime(settings, device_provider=lambda: device_map)
    return create_app(settings, runtime), runtime


def test_youtube_mode_endpoint_returns_cable_routing_plan() -> None:
    app, _ = make_app(devices_with_cable())
    with TestClient(app) as client:
        res = client.get("/api/youtube-mode")
        assert res.status_code == 200
        plan = res.json()
        assert plan["preset"] == "youtube"
        assert plan["virtual_cable"] is True
        assert plan["capture_device"] == 12
        assert plan["playback_device"] == 5
        assert plan["ducking"] is False
        assert plan["source_lang"] == "auto"
        assert plan["target_lang"] == "vi"
        assert plan["voice"] == "vi-VN-HoaiMyNeural"
        assert plan["speed"] == 1.15
        assert plan["latency_profile"] == "low-latency"
        assert plan["interrupt_mode"] is True
        assert plan["toast"] == YOUTUBE_MODE_TOAST_CABLE
        assert plan["banner"] == YOUTUBE_MODE_BANNER


def test_youtube_mode_endpoint_fallback_plan_with_pycaw() -> None:
    app, _ = make_app(devices(), ducking_mode="pycaw")
    with TestClient(app) as client:
        plan = client.get("/api/youtube-mode").json()
        assert plan["virtual_cable"] is False
        assert plan["capture_device"] == 10
        assert plan["playback_device"] == 5
        assert plan["ducking"] is True
        assert plan["ducking_available"] is True
        assert plan["toast"] == YOUTUBE_MODE_TOAST_FALLBACK
        assert plan["banner"] is None


def test_youtube_mode_endpoint_reports_missing_devices() -> None:
    app, _ = make_app({"capture": [], "playback": [], "messages": []})
    with TestClient(app) as client:
        res = client.get("/api/youtube-mode")
        assert res.status_code == 400
        assert "capture device" in res.json()["detail"].lower()
