"""Device enumeration for WASAPI loopback capture and TTS playback.

* Capture devices come from ``PyAudioWPatch`` (WASAPI loopback endpoints).
* Playback devices come from ``sounddevice`` (indexes are valid for
  ``sounddevice.OutputStream(device=index)``).
* Everything is guarded so the API degrades gracefully (empty lists +
  explanatory message) on non-Windows platforms or when a library is missing.
"""
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import Any

from app.constants import (
    FAKE_CAPTURE_INDEX,
    FAKE_CAPTURE_NAME,
    HEADSET_PATTERN,
    VIRTUAL_CABLE_CAPTURE_PATTERN,
    VIRTUAL_CABLE_PLAYBACK_PATTERN,
)

log = logging.getLogger(__name__)

_LOOPBACK_SUFFIX_RE = re.compile(r"\s*(?:\[loopback\]|\(loopback\))\s*$", re.IGNORECASE)
_CABLE_CAPTURE_RE = re.compile(VIRTUAL_CABLE_CAPTURE_PATTERN, re.IGNORECASE)
_CABLE_PLAYBACK_RE = re.compile(VIRTUAL_CABLE_PLAYBACK_PATTERN, re.IGNORECASE)
_HEADSET_RE = re.compile(HEADSET_PATTERN, re.IGNORECASE)


def normalize_device_name(name: str | None) -> str:
    """Normalise a device name for cross-namespace (capture vs playback) comparison."""
    text = (name or "").strip().lower()
    text = _LOOPBACK_SUFFIX_RE.sub("", text)
    text = re.sub(r"\s+", " ", text)
    return text


def is_virtual_cable_capture(name: str | None) -> bool:
    """True for capture endpoints of a virtual audio cable (CABLE Output / VB-Audio)."""
    return bool(name) and bool(_CABLE_CAPTURE_RE.search(str(name)))


def is_virtual_cable_playback(name: str | None) -> bool:
    """True for playback endpoints of a virtual audio cable (CABLE Input / VB-Audio)."""
    return bool(name) and bool(_CABLE_PLAYBACK_RE.search(str(name)))


def is_headphones_name(name: str | None) -> bool:
    return bool(name) and bool(_HEADSET_RE.search(str(name)))


def is_same_device(capture: dict[str, Any] | None, playback: dict[str, Any] | None) -> bool:
    """True when the capture endpoint and playback endpoint would form a feedback loop.

    This covers both the same physical device (``[Loopback]`` suffix ignored) and
    the virtual-cable loop: capturing ``CABLE Output`` while playing TTS into
    ``CABLE Input`` feeds the dub straight back into the capture path.
    """
    if not capture or not playback:
        return False
    if capture.get("fake") or playback.get("fake"):
        return False
    capture_name = capture.get("name")
    playback_name = playback.get("name")
    if normalize_device_name(capture_name) == normalize_device_name(playback_name):
        return True
    return is_virtual_cable_capture(capture_name) and is_virtual_cable_playback(playback_name)


def find_device(devices: list[dict[str, Any]], index: int | None) -> dict[str, Any] | None:
    if index is None:
        return None
    try:
        wanted = int(index)
    except (TypeError, ValueError):
        return None
    for device in devices:
        if int(device.get("index", -10**9)) == wanted:
            return device
    return None


def _sort_devices(devices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(devices, key=lambda d: (not d.get("default", False), str(d.get("name", "")).lower()))


def _names_match(a: str, b: str) -> bool:
    """Loose device-name match (handles MME name truncation / host-API suffixes)."""
    if not a or not b:
        return False
    if a == b:
        return True
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    return len(shorter) >= 8 and longer.startswith(shorter)


def _enumerate_loopback_capture() -> tuple[list[dict[str, Any]], list[str], str]:
    """Return ``(capture_devices, messages, default_output_name)``."""
    capture: list[dict[str, Any]] = []
    messages: list[str] = []
    default_output_name = ""
    try:
        import pyaudiowpatch as pyaudio
    except Exception as exc:  # pragma: no cover - platform dependent
        messages.append(f"WASAPI loopback capture unavailable (PyAudioWPatch could not be loaded): {exc}")
        return capture, messages, default_output_name

    pa = None
    try:
        pa = pyaudio.PyAudio()
        default_loopback_index: int | None = None
        try:
            default_lb = pa.get_default_wasapi_loopback()
            if default_lb:
                default_loopback_index = int(default_lb["index"])
        except Exception:
            default_loopback_index = None

        try:
            wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_output = pa.get_device_info_by_index(int(wasapi["defaultOutputDevice"]))
            default_output_name = str(default_output.get("name", "") or "")
        except Exception:
            default_output_name = ""
        default_output_norm = normalize_device_name(default_output_name)

        for info in pa.get_loopback_device_info_generator():
            index = int(info["index"])
            name = str(info.get("name", f"Loopback device {index}"))
            is_default = index == default_loopback_index
            if not is_default and default_output_norm:
                is_default = _names_match(normalize_device_name(name), default_output_norm)
            capture.append(
                {
                    "index": index,
                    "name": name,
                    "channels": int(info.get("maxInputChannels", 2) or 2),
                    "sample_rate": int(round(float(info.get("defaultSampleRate", 48000)))),
                    "loopback": True,
                    "default": is_default,
                }
            )
        if not capture:
            messages.append("No WASAPI loopback devices were found. Play some audio and press Refresh.")
    except Exception as exc:  # pragma: no cover - platform dependent
        log.warning("Failed to enumerate WASAPI loopback devices: %s", exc)
        messages.append(f"WASAPI loopback enumeration failed: {exc}")
    finally:
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass
    return capture, messages, default_output_name


def _enumerate_playback(default_name_hint: str = "") -> tuple[list[dict[str, Any]], list[str]]:
    playback: list[dict[str, Any]] = []
    messages: list[str] = []
    try:
        import sounddevice as sd
    except Exception as exc:  # pragma: no cover - platform dependent
        messages.append(f"Playback device enumeration unavailable (sounddevice could not be loaded): {exc}")
        return playback, messages

    try:
        all_devices = list(sd.query_devices())
        hostapis = list(sd.query_hostapis())
        wasapi_idx: int | None = None
        for i, api in enumerate(hostapis):
            if "wasapi" in str(api.get("name", "")).lower():
                wasapi_idx = i
                break
        default_out_idx: int | None = None
        try:
            default_pair = sd.default.device
            if default_pair is not None and len(default_pair) >= 2 and default_pair[1] is not None:
                default_out_idx = int(default_pair[1])
        except Exception:
            default_out_idx = None

        default_out_name = ""
        if default_out_idx is not None and 0 <= default_out_idx < len(all_devices):
            default_out_name = normalize_device_name(str(all_devices[default_out_idx].get("name", "")))
        hint_norm = normalize_device_name(default_name_hint)

        for idx, dev in enumerate(all_devices):
            if int(dev.get("max_output_channels", 0) or 0) <= 0:
                continue
            name = str(dev.get("name", f"Output device {idx}"))
            if "loopback" in name.lower():
                continue
            if wasapi_idx is not None and int(dev.get("hostapi", -1)) != wasapi_idx:
                continue
            norm = normalize_device_name(name)
            is_default = idx == default_out_idx
            if not is_default and wasapi_idx is not None:
                is_default = _names_match(norm, default_out_name) or _names_match(norm, hint_norm)
            playback.append(
                {
                    "index": idx,
                    "name": name,
                    "channels": int(dev.get("max_output_channels", 2) or 2),
                    "sample_rate": int(round(float(dev.get("default_samplerate", 48000)))),
                    "default": is_default,
                }
            )
        if not playback:
            messages.append("No playback output devices were found.")
    except Exception as exc:  # pragma: no cover - platform dependent
        log.warning("Failed to enumerate playback devices: %s", exc)
        messages.append(f"Playback device enumeration failed: {exc}")
    return playback, messages


def enumerate_devices(settings: Any = None) -> dict[str, Any]:
    """Return ``{capture: [...], playback: [...], messages: [...]}`` for the UI."""
    capture, messages, default_output_name = _enumerate_loopback_capture()
    playback, playback_messages = _enumerate_playback(default_output_name)
    messages.extend(playback_messages)

    # Optional dev/demo source: replay a WAV file as if it were live loopback audio.
    wav_path = str(getattr(settings, "fake_capture_wav", "") or "").strip()
    if wav_path and Path(wav_path).is_file():
        capture.insert(
            0,
            {
                "index": FAKE_CAPTURE_INDEX,
                "name": FAKE_CAPTURE_NAME,
                "channels": 1,
                "sample_rate": 16000,
                "loopback": True,
                "fake": True,
                "default": False,
            },
        )

    ducking_mode = str(getattr(settings, "ducking_mode", "none") or "none")
    return {
        "capture": _sort_devices(capture),
        "playback": _sort_devices(playback),
        "messages": messages,
        "platform": sys.platform,
        "ducking_mode": ducking_mode,
        "ducking_available": ducking_mode == "pycaw",
    }
