"""YouTube Mode: one-click routing preset for continuous YouTube speech.

Given the enumerated devices and settings, compute the controls the dashboard
should apply:

* Prefer clean Virtual Cable routing when both ends exist plus a real output
  device to listen on: capture ``CABLE Output``, play TTS to headphones (or the
  best real output), no ducking needed — the user hears only Vietnamese.
* Otherwise fall back to capturing the Speakers loopback and playing TTS to
  headphones (or another non-conflicting output), with pycaw ducking enabled
  when available.
"""
from __future__ import annotations

from typing import Any

from app.audio.devices import (
    is_headphones_name,
    is_same_device,
    is_virtual_cable_capture,
    is_virtual_cable_playback,
)
from app.constants import (
    DEFAULT_SOURCE_LANG,
    YOUTUBE_MODE_BANNER,
    YOUTUBE_MODE_LATENCY_PROFILE,
    YOUTUBE_MODE_SPEED,
    YOUTUBE_MODE_TOAST_CABLE,
    YOUTUBE_MODE_TOAST_FALLBACK,
    resolve_voice,
)


def _non_cable(devices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [d for d in devices if not is_virtual_cable_playback(d.get("name"))]


def _pick_real_playback(playback: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Best non-cable output to listen on: headphones, then default, then first."""
    real = _non_cable(playback)
    if not real:
        return None
    headphones = next((d for d in real if is_headphones_name(d.get("name"))), None)
    if headphones is not None:
        return headphones
    default = next((d for d in real if d.get("default")), None)
    return default or real[0]


def _pick_speakers_capture(capture: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Speakers loopback first, then the default loopback, then any non-cable loopback."""
    if not capture:
        return None
    speakers = next(
        (d for d in capture if "speaker" in str(d.get("name", "")).lower() and not is_virtual_cable_capture(d.get("name"))),
        None,
    )
    if speakers is not None:
        return speakers
    non_cable = [d for d in capture if not is_virtual_cable_capture(d.get("name"))]
    default = next((d for d in non_cable if d.get("default")), None)
    return default or (non_cable[0] if non_cable else capture[0])


def _pick_fallback_playback(
    capture: dict[str, Any],
    playback: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Headphones, then a default output that differs from the capture, then any differing output."""
    if not playback:
        return None
    real = _non_cable(playback) or list(playback)
    headphones = next((d for d in real if is_headphones_name(d.get("name")) and not is_same_device(capture, d)), None)
    if headphones is not None:
        return headphones
    default = next((d for d in real if d.get("default") and not is_same_device(capture, d)), None)
    if default is not None:
        return default
    differing = next((d for d in real if not is_same_device(capture, d)), None)
    if differing is not None:
        return differing
    return real[0]


def plan_youtube_mode(devices: dict[str, Any], settings: Any) -> dict[str, Any]:
    """Compute the YouTube Mode preset plan. Raises ValueError when no devices exist."""
    capture_devices = [d for d in (devices.get("capture") or []) if not d.get("fake")]
    playback_devices = [d for d in (devices.get("playback") or []) if not d.get("fake")]
    if not capture_devices:
        raise ValueError("No WASAPI loopback capture device is available for YouTube Mode.")
    if not playback_devices:
        raise ValueError("No playback output device is available for YouTube Mode.")

    ducking_available = str(getattr(settings, "ducking_mode", "none")).lower() == "pycaw"
    voice = resolve_voice("female", settings.tts_voice_female, settings.tts_voice_male)

    cable_capture = next((d for d in capture_devices if is_virtual_cable_capture(d.get("name"))), None)
    cable_playback = next((d for d in playback_devices if is_virtual_cable_playback(d.get("name"))), None)
    real_playback = _pick_real_playback(playback_devices)

    plan: dict[str, Any] = {
        "preset": "youtube",
        "source_lang": DEFAULT_SOURCE_LANG,
        "target_lang": "vi",
        "voice": voice,
        "speed": YOUTUBE_MODE_SPEED,
        "latency_profile": YOUTUBE_MODE_LATENCY_PROFILE,
        "interrupt_mode": True,
        "ducking_available": ducking_available,
    }

    if cable_capture is not None and cable_playback is not None and real_playback is not None:
        # Clean routing: capture the cable, play the dub to a real output.
        plan.update(
            {
                "capture_device": int(cable_capture["index"]),
                "playback_device": int(real_playback["index"]),
                "capture_name": str(cable_capture.get("name", "")),
                "playback_name": str(real_playback.get("name", "")),
                "ducking": False,
                "virtual_cable": True,
                "routing": "virtual-cable",
                "toast": YOUTUBE_MODE_TOAST_CABLE,
                "banner": YOUTUBE_MODE_BANNER,
            }
        )
        return plan

    # Fallback: capture the speakers loopback, play TTS on headphones / another output, duck if possible.
    capture = _pick_speakers_capture(capture_devices)
    assert capture is not None  # capture_devices is non-empty
    playback = _pick_fallback_playback(capture, playback_devices)
    assert playback is not None  # playback_devices is non-empty
    same = is_same_device(capture, playback)
    plan.update(
        {
            "capture_device": int(capture["index"]),
            "playback_device": int(playback["index"]),
            "capture_name": str(capture.get("name", "")),
            "playback_name": str(playback.get("name", "")),
            "ducking": bool(ducking_available),
            "virtual_cable": False,
            "routing": "same-device-ducking" if same else "separate-devices",
            "toast": YOUTUBE_MODE_TOAST_FALLBACK,
            "banner": None,
        }
    )
    return plan
