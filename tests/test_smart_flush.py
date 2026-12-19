"""Tests for the smart VAD flush: wait briefly at the hard cap for a natural pause."""
from __future__ import annotations

import logging

import numpy as np
import pytest

from app.audio.vad import VADChunker, make_vad
from app.config import Settings
from app.constants import SMART_FLUSH_GRACE_MS, SMART_FLUSH_PAUSE_DBFS

SR = 16000
FRAME = 320  # 20 ms


def tone(duration_s: float, freq: float = 440.0, amp: float = 0.3, sr: int = SR) -> np.ndarray:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def silence(duration_s: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(round(duration_s * sr)), dtype=np.float32)


def quiet_dip(duration_s: float = 0.02) -> np.ndarray:
    """~-43 dBFS tone: below the -35 dBFS smart-pause threshold (a brief pause)."""
    return tone(duration_s, freq=220.0, amp=0.01)


def feed(chunker: VADChunker, signal: np.ndarray, block: int = FRAME) -> list:
    out = []
    for i in range(0, len(signal), block):
        out.extend(chunker.feed(signal[i : i + block]))
    return out


def test_waits_at_hard_cap_then_flushes_on_pause(caplog) -> None:
    caplog.set_level(logging.INFO, logger="app.audio.vad")
    chunker = VADChunker(smart_flush=True)  # cap 4000 ms, grace 300 ms, pause threshold -35 dBFS

    # Continuous speech reaches the 4000 ms hard cap -> NOT flushed immediately.
    assert feed(chunker, tone(4.0)) == []
    assert chunker.smart_pending is True
    assert chunker.in_speech_chunk is True

    # 100 ms more speech without a dip -> still waiting inside the grace window.
    assert feed(chunker, tone(0.1)) == []
    assert chunker.smart_pending is True

    # First 20 ms frame below -35 dBFS within the grace window -> smart pause flush.
    flushed = chunker.feed(silence(0.02))
    assert len(flushed) == 1
    chunk = flushed[0]
    assert chunk.duration_ms == 4100  # 4000 ms cap + 100 ms buffered before the pause
    assert chunk.samples.size == 4100 * 16
    assert chunk.start_s == pytest.approx(0.0)
    assert chunk.end_s == pytest.approx(4.1)
    assert chunker.smart_pending is False
    assert "[vad] flush reason=smart_pause at 4100ms" in caplog.text

    # The rest of the silence is ignored.
    assert feed(chunker, silence(0.6)) == []


def test_hard_cap_fallback_when_no_pause_within_grace(caplog) -> None:
    caplog.set_level(logging.INFO, logger="app.audio.vad")
    chunker = VADChunker(smart_flush=True)
    assert feed(chunker, tone(4.0)) == []
    assert chunker.smart_pending is True

    # 300 ms of continuous speech -> grace window expires with no dip -> hard-cap fallback.
    first = feed(chunker, tone(0.3))
    assert len(first) == 1
    assert first[0].duration_ms == 4000
    assert first[0].start_s == pytest.approx(0.0)
    assert first[0].end_s == pytest.approx(4.0)
    assert "[vad] flush reason=hard_cap at 4000ms" in caplog.text
    assert chunker.smart_pending is False
    assert chunker.in_speech_chunk is True  # grace audio carried over, nothing lost

    # The 300 ms of grace audio starts the next chunk: 300 ms + 800 ms = 1100 ms.
    second = feed(chunker, np.concatenate([tone(0.8), silence(0.5)]))
    assert len(second) == 1
    assert second[0].duration_ms == 1100
    assert second[0].start_s == pytest.approx(4.0)
    assert second[0].end_s == pytest.approx(5.1)


def test_pause_dip_early_in_grace_window_and_next_chunk_offset() -> None:
    chunker = VADChunker(smart_flush=True)
    assert feed(chunker, tone(4.0)) == []
    assert feed(chunker, tone(0.06)) == []  # 3 speech frames inside the grace window

    flushed = chunker.feed(quiet_dip(0.02))  # 4th grace frame is a -43 dBFS dip
    assert len(flushed) == 1
    assert flushed[0].duration_ms == 4060
    assert flushed[0].samples.size == 4060 * 16

    # The dip frame (4.06-4.08 s) is consumed; the next chunk starts right after it.
    chunker.feed(tone(1.0))
    tail = chunker.feed(silence(0.5))
    assert len(tail) == 1
    assert tail[0].duration_ms == 1000
    assert tail[0].start_s == pytest.approx(4.08)
    assert tail[0].end_s == pytest.approx(5.08)


def test_smart_flush_disabled_flushes_immediately_at_cap() -> None:
    chunker = VADChunker(smart_flush=False)
    first = feed(chunker, tone(4.0))
    assert len(first) == 1 and first[0].duration_ms == 4000
    assert chunker.smart_pending is False


def test_smart_flush_disabled_by_zero_grace() -> None:
    chunker = VADChunker(smart_flush=True, smart_grace_ms=0)
    first = feed(chunker, tone(4.0))
    assert len(first) == 1 and first[0].duration_ms == 4000
    assert chunker.smart_pending is False


def test_smart_pause_threshold_is_configurable() -> None:
    # With a -25 dBFS pause threshold, a -33.5 dBFS frame is not a "dip" -> hard-cap fallback.
    chunker = VADChunker(smart_flush=True, smart_pause_dbfs=-25.0, smart_grace_ms=100)
    assert feed(chunker, tone(4.0)) == []
    flushed = feed(chunker, tone(0.1, amp=0.03))  # 5 frames = 100 ms grace, never a dip
    assert len(flushed) == 1
    assert flushed[0].duration_ms == 4000


def test_silence_threshold_and_smart_pause_use_dbfs() -> None:
    chunker = VADChunker(smart_flush=True)
    # A dip is anything below -35 dBFS. A -37 dBFS dip is not "silence" (-40) but still a valid pause.
    assert feed(chunker, tone(4.0)) == []
    dip = tone(0.02, freq=300.0, amp=0.02)  # RMS ~0.0141 -> ~-37 dBFS
    flushed = chunker.feed(dip)
    assert len(flushed) == 1
    assert flushed[0].duration_ms == 4000


def test_settings_default_enables_smart_flush_for_the_app() -> None:
    settings = Settings(_env_file=None)
    assert settings.vad_smart_flush is True
    assert SMART_FLUSH_GRACE_MS == 300
    assert SMART_FLUSH_PAUSE_DBFS == -35.0
    cfg = settings.effective_vad_config("low-latency")
    assert cfg["smart_flush"] is True
    assert cfg["smart_grace_ms"] == 300
    assert cfg["smart_pause_dbfs"] == -35.0

    # The app-level chunker (built through make_vad) applies smart flush out of the box.
    vad = make_vad(cfg)  # low-latency: cap 2500 ms
    assert vad.smart_flush is True
    assert vad.feed(tone(2.5)) == []  # at the cap, waiting for a natural pause
    assert vad.smart_pending is True
    flushed = vad.feed(silence(0.02))
    assert len(flushed) == 1 and flushed[0].duration_ms == 2500


def test_smart_flush_can_be_disabled_by_env() -> None:
    settings = Settings(_env_file=None, vad_smart_flush=False)
    assert settings.vad_smart_flush is False
    vad = make_vad(settings.effective_vad_config("balanced"))
    assert vad.smart_flush is False
    first = vad.feed(tone(4.0))
    assert len(first) == 1 and first[0].duration_ms == 4000
