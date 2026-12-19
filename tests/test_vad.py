"""Unit tests for the RMS-based VAD chunker (20 ms frames, exact flush rules)."""
from __future__ import annotations

import numpy as np
import pytest

from app.audio.vad import VADChunker, VADChunk

SR = 16000
FRAME = 320  # 20 ms at 16 kHz


def tone(duration_s: float, freq: float = 440.0, amp: float = 0.3, sr: int = SR) -> np.ndarray:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def silence(duration_s: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(round(duration_s * sr)), dtype=np.float32)


def feed(chunker: VADChunker, signal: np.ndarray, block: int = FRAME) -> list[VADChunk]:
    out: list[VADChunk] = []
    for i in range(0, len(signal), block):
        out.extend(chunker.feed(signal[i : i + block]))
    return out


def test_chunk_flushed_exactly_after_500ms_silence() -> None:
    chunker = VADChunker()
    assert chunker.frame_samples == 320

    # 1.0 s tone followed by 480 ms of silence (24 frames) -> not flushed yet.
    signal = np.concatenate([tone(1.0), silence(0.48)])
    assert feed(chunker, signal) == []
    assert chunker.in_speech_chunk is True

    # One more 20 ms silent frame = 500 ms consecutive silence -> flush.
    flushed = chunker.feed(silence(0.02))
    assert len(flushed) == 1
    chunk = flushed[0]
    assert chunk.duration_ms == 1000
    assert chunk.samples.size == SR  # 1.0 s @ 16 kHz
    assert chunk.samples.dtype == np.float32
    assert chunk.start_s == pytest.approx(0.0)
    assert chunk.end_s == pytest.approx(1.0)
    assert chunker.in_speech_chunk is False

    # The remaining 300 ms of silence must not produce anything.
    assert chunker.feed(silence(0.30)) == []


def test_chunk_emitted_only_once_even_with_long_trailing_silence() -> None:
    chunker = VADChunker()
    flushed = feed(chunker, np.concatenate([tone(1.2), silence(2.0)]))
    assert len(flushed) == 1
    assert flushed[0].duration_ms == 1200
    assert flushed[0].end_s == pytest.approx(1.2)


def test_leading_silence_is_not_included() -> None:
    chunker = VADChunker()
    flushed = feed(chunker, np.concatenate([silence(0.5), tone(1.0), silence(0.6)]))
    assert len(flushed) == 1
    assert flushed[0].start_s == pytest.approx(0.5)
    assert flushed[0].end_s == pytest.approx(1.5)
    assert flushed[0].duration_ms == 1000


def test_chunks_shorter_than_800ms_are_discarded() -> None:
    chunker = VADChunker()
    assert feed(chunker, np.concatenate([tone(0.4), silence(0.6)])) == []

    # 39 frames = 780 ms -> still discarded.
    assert feed(chunker, np.concatenate([tone(0.78), silence(0.6)])) == []

    # 40 frames = 800 ms -> kept.
    flushed = feed(chunker, np.concatenate([tone(0.80), silence(0.6)]))
    assert len(flushed) == 1
    assert flushed[0].duration_ms == 800


def test_hard_cap_at_4000ms_splits_continuous_speech() -> None:
    chunker = VADChunker()
    first = feed(chunker, tone(4.0))
    assert len(first) == 1
    assert first[0].duration_ms == 4000
    assert first[0].start_s == pytest.approx(0.0)
    assert first[0].end_s == pytest.approx(4.0)

    # 100 ms more tone does not flush the remainder yet.
    assert chunker.feed(tone(0.1)) == []
    # 900 ms more tone brings the remainder to 1000 ms (>= 800 ms minimum).
    assert chunker.feed(tone(0.9)) == []
    remaining = chunker.feed(silence(0.5))
    assert len(remaining) == 1
    assert remaining[0].duration_ms == 1000
    assert remaining[0].start_s == pytest.approx(4.0)
    assert remaining[0].end_s == pytest.approx(5.0)


def test_remainder_after_hard_cap_shorter_than_minimum_is_discarded() -> None:
    chunker = VADChunker()
    assert len(feed(chunker, tone(4.1))) == 1  # cap at 4000 ms
    # Only 100 ms of speech remains before silence -> below the 800 ms minimum -> discarded.
    assert chunker.feed(silence(0.6)) == []


def test_full_5s_utterance_yields_4000ms_and_1000ms_chunks() -> None:
    chunker = VADChunker()
    flushed = feed(chunker, np.concatenate([tone(5.0), silence(0.6)]))
    assert [c.duration_ms for c in flushed] == [4000, 1000]
    assert [c.duration_ms for c in flushed] == [c.samples.size // (SR // 1000) for c in flushed]
    assert flushed[1].start_s == pytest.approx(4.0)


def test_silence_threshold_uses_dbfs() -> None:
    # Amplitude 0.005 is ~-46 dBFS -> below the -40 dBFS threshold -> treated as silence.
    chunker = VADChunker(silence_dbfs=-40.0)
    quiet = np.concatenate([tone(1.0, amp=0.005), silence(0.6)])
    assert feed(chunker, quiet) == []

    # Amplitude 0.05 is ~-26 dBFS -> speech for the default threshold.
    loud = np.concatenate([tone(1.0, amp=0.05), silence(0.6)])
    assert len(feed(VADChunker(silence_dbfs=-40.0), loud)) == 1
    # ...but silence for a -20 dBFS threshold.
    assert feed(VADChunker(silence_dbfs=-20.0), loud) == []


def test_flush_emits_pending_chunk_without_trailing_silence() -> None:
    chunker = VADChunker()
    assert feed(chunker, tone(1.0)) == []
    flushed = chunker.flush()
    assert len(flushed) == 1
    assert flushed[0].duration_ms == 1000
    assert chunker.flush() == []

    # Short pending audio is discarded on flush as well.
    chunker = VADChunker()
    feed(chunker, tone(0.3))
    assert chunker.flush() == []


def test_partial_frames_are_buffered_across_feed_calls() -> None:
    chunker = VADChunker()
    signal = np.concatenate([tone(1.0), silence(0.6)])
    # Feed in awkward 100-sample blocks; VAD still sees exact 20 ms frames.
    flushed = feed(chunker, signal, block=100)
    assert len(flushed) == 1
    assert flushed[0].duration_ms == 1000
    assert flushed[0].samples.size == 16000


def test_eight_hundred_ms_minimum_uses_ceil_safe_frame_counts() -> None:
    chunker = VADChunker(silence_ms=500, max_chunk_ms=4000, min_chunk_ms=800)
    assert chunker.min_frames == 40
    assert chunker.silence_frames_needed == 25
    assert chunker.max_frames == 200


def test_custom_silence_window_and_cap() -> None:
    chunker = VADChunker(silence_dbfs=-30.0, silence_ms=200, max_chunk_ms=2000, min_chunk_ms=400)
    # 1.2 s tone + 180 ms silence -> not yet flushed (needs 200 ms).
    assert feed(chunker, np.concatenate([tone(1.2, amp=0.2), silence(0.18)])) == []
    flushed = chunker.feed(silence(0.02))
    assert len(flushed) == 1 and flushed[0].duration_ms == 1200
    # Continuous tone caps at 2000 ms.
    capped = feed(chunker, tone(2.5, amp=0.2))
    assert [c.duration_ms for c in capped] == [2000]
