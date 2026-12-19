"""RMS-based voice activity chunker operating on 16 kHz mono float32 audio.

Rules (exact spec):
* RMS is computed over 20 ms frames (320 samples at 16 kHz).
* A frame is silence when RMS < ``silence_dbfs`` dBFS (default -40 dBFS).
* A chunk is flushed when >= ``silence_ms`` of consecutive silence follows
  speech, OR when the chunk reaches ``max_chunk_ms`` (hard cap, 4000 ms).
* Chunks shorter than ``min_chunk_ms`` (800 ms) are discarded.
* Leading silence is never included in a chunk; trailing silence is trimmed.

Smart flush (``smart_flush=True``, enabled by default through ``VAD_SMART_FLUSH``):
* When a chunk reaches the hard cap it is NOT flushed immediately. Instead the
  chunker keeps buffering for up to ``smart_grace_ms`` (300 ms) looking for a
  natural pause.
* Any 20 ms frame that dips below ``smart_pause_dbfs`` (-35 dBFS) inside that
  window triggers a flush right there (reason ``smart_pause``).
* If no dip appears within the grace window the chunk is flushed at the hard
  cap (reason ``hard_cap``) — the buffered grace frames become the start of the
  next chunk, so no audio is lost.

The low-level constructor defaults to ``smart_flush=False``; the application
always passes ``smart_flush`` from settings (env default ``true``).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from app.constants import (
    SMART_FLUSH_GRACE_MS,
    SMART_FLUSH_PAUSE_DBFS,
    TARGET_SAMPLE_RATE,
    VAD_FRAME_MS,
)

log = logging.getLogger("app.audio.vad")


@dataclass
class VADChunk:
    """A speech chunk with stream-relative timing (seconds / milliseconds)."""

    samples: np.ndarray
    start_s: float
    end_s: float
    duration_ms: int

    @property
    def duration_s(self) -> float:
        return self.duration_ms / 1000.0


class VADChunker:
    def __init__(
        self,
        sample_rate: int = TARGET_SAMPLE_RATE,
        frame_ms: int = VAD_FRAME_MS,
        silence_dbfs: float = -40.0,
        silence_ms: int = 500,
        max_chunk_ms: int = 4000,
        min_chunk_ms: int = 800,
        smart_flush: bool = False,
        smart_grace_ms: int = SMART_FLUSH_GRACE_MS,
        smart_pause_dbfs: float = SMART_FLUSH_PAUSE_DBFS,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.frame_ms = int(frame_ms)
        if self.sample_rate <= 0 or self.frame_ms <= 0:
            raise ValueError("sample_rate and frame_ms must be positive")
        self.frame_samples = self.sample_rate * self.frame_ms // 1000
        if self.frame_samples <= 0:
            raise ValueError("frame_ms is too small for the sample rate")

        self.silence_dbfs = float(silence_dbfs)
        self.silence_threshold = float(10.0 ** (self.silence_dbfs / 20.0))
        self.silence_ms = float(silence_ms)
        self.max_chunk_ms = float(max_chunk_ms)
        self.min_chunk_ms = float(min_chunk_ms)
        # >= configured silence (250 ms -> 13 frames = 260 ms at 20 ms frames)
        self.silence_frames_needed = max(1, int(math.ceil(self.silence_ms / self.frame_ms)))
        self.max_frames = max(1, int(round(self.max_chunk_ms / self.frame_ms)))
        self.min_frames = min(
            max(0, int(math.ceil(self.min_chunk_ms / self.frame_ms))),
            self.max_frames,
        )

        self.smart_flush = bool(smart_flush)
        self.smart_grace_ms = int(smart_grace_ms)
        self.smart_pause_dbfs = float(smart_pause_dbfs)
        self.smart_pause_threshold = float(10.0 ** (self.smart_pause_dbfs / 20.0))

        self._pending = np.zeros(0, dtype=np.float32)
        self._frame_index = 0          # total frames consumed since start
        self._in_chunk = False
        self._chunk_frames: list[np.ndarray] = []
        self._chunk_start_frame = 0
        self._silence_run = 0
        self._last_rms_db: float | None = None
        self._smart_active = False
        self._smart_frames_added = 0

    # ---- introspection (useful for debugging / tests / live reconfiguration) ----
    @property
    def frames_consumed(self) -> int:
        return self._frame_index

    @property
    def in_speech_chunk(self) -> bool:
        return self._in_chunk

    @property
    def smart_pending(self) -> bool:
        """True while the chunk is at the hard cap waiting for a pause (grace window)."""
        return self._smart_active

    def params(self) -> dict[str, float | int | bool]:
        """Current effective limits (used by status / tests)."""
        return {
            "silence_ms": int(self.silence_ms),
            "max_chunk_ms": int(self.max_chunk_ms),
            "min_chunk_ms": int(self.min_chunk_ms),
            "silence_dbfs": self.silence_dbfs,
            "smart_flush": self.smart_flush,
            "smart_grace_ms": self.smart_grace_ms,
            "smart_pause_dbfs": self.smart_pause_dbfs,
        }

    def update_limits(
        self,
        *,
        silence_ms: float | None = None,
        max_chunk_ms: float | None = None,
        min_chunk_ms: float | None = None,
        silence_dbfs: float | None = None,
        smart_flush: bool | None = None,
        smart_grace_ms: int | None = None,
        smart_pause_dbfs: float | None = None,
    ) -> dict[str, float | int | bool]:
        """Apply new limits to a live chunker without dropping the in-progress chunk."""
        if silence_ms is not None:
            self.silence_ms = float(silence_ms)
            self.silence_frames_needed = max(1, int(math.ceil(self.silence_ms / self.frame_ms)))
        if max_chunk_ms is not None:
            self.max_chunk_ms = float(max_chunk_ms)
            self.max_frames = max(1, int(round(self.max_chunk_ms / self.frame_ms)))
        if min_chunk_ms is not None:
            self.min_chunk_ms = float(min_chunk_ms)
        self.min_frames = min(max(0, int(math.ceil(self.min_chunk_ms / self.frame_ms))), self.max_frames)
        if silence_dbfs is not None:
            self.silence_dbfs = float(silence_dbfs)
            self.silence_threshold = float(10.0 ** (self.silence_dbfs / 20.0))
        if smart_flush is not None:
            self.smart_flush = bool(smart_flush)
        if smart_grace_ms is not None:
            self.smart_grace_ms = max(0, int(smart_grace_ms))
        if smart_pause_dbfs is not None:
            self.smart_pause_dbfs = float(smart_pause_dbfs)
            self.smart_pause_threshold = float(10.0 ** (self.smart_pause_dbfs / 20.0))
        return self.params()

    # ---- feeding ----
    def feed(self, samples: np.ndarray) -> list[VADChunk]:
        """Feed mono float32 samples; return any chunks flushed by this call."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return []
        if self._pending.size:
            buf = np.concatenate([self._pending, samples])
        else:
            buf = samples
        frame_len = self.frame_samples
        n_frames = buf.size // frame_len
        flushed: list[VADChunk] = []
        for i in range(n_frames):
            frame = buf[i * frame_len : (i + 1) * frame_len]
            chunk = self._push_frame(frame)
            if chunk is not None:
                flushed.append(chunk)
        self._pending = buf[n_frames * frame_len :].copy()
        return flushed

    def flush(self) -> list[VADChunk]:
        """Force-flush any in-progress chunk (called when capture stops)."""
        flushed: list[VADChunk] = []
        if self._in_chunk and self._chunk_frames:
            chunk = self._flush(reason="stream_end", trim_trailing_silence=True)
            if chunk is not None:
                flushed.append(chunk)
        self._reset_state()
        self._pending = np.zeros(0, dtype=np.float32)
        return flushed

    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self._frame_index = 0
        self._reset_state()

    # ---- internals ----
    def _reset_state(self) -> None:
        self._in_chunk = False
        self._chunk_frames = []
        self._silence_run = 0
        self._smart_active = False
        self._smart_frames_added = 0

    def _grace_frames(self) -> int:
        return max(1, int(round(self.smart_grace_ms / float(self.frame_ms))))

    def _push_frame(self, frame: np.ndarray) -> VADChunk | None:
        idx = self._frame_index
        self._frame_index += 1
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        self._last_rms_db = 20.0 * math.log10(rms) if rms > 0 else -120.0
        is_silence = rms < self.silence_threshold
        is_dip = rms < self.smart_pause_threshold

        if not self._in_chunk:
            if is_silence:
                return None
            self._in_chunk = True
            self._chunk_frames = []
            self._chunk_start_frame = idx
            self._silence_run = 0
            self._smart_active = False
            self._smart_frames_added = 0

        # ---- smart-flush look-ahead window (chunk already reached the hard cap) ----
        if self._smart_active:
            if is_dip:
                # Natural pause found: flush everything buffered before this frame.
                return self._flush(reason="smart_pause", trim_trailing_silence=False)
            self._chunk_frames.append(frame)
            self._smart_frames_added += 1
            if is_silence:
                self._silence_run += 1
                if self._silence_run >= self.silence_frames_needed:
                    return self._flush(reason="silence", trim_trailing_silence=True)
            else:
                self._silence_run = 0
            if self._smart_frames_added >= self._grace_frames():
                # No dip within the grace window -> fall back to the hard cap.
                return self._flush_hard_cap()
            return None

        # ---- normal buffering ----
        self._chunk_frames.append(frame)
        if is_silence:
            self._silence_run += 1
            if self._silence_run >= self.silence_frames_needed:
                return self._flush(reason="silence", trim_trailing_silence=True)
        else:
            self._silence_run = 0

        if len(self._chunk_frames) >= self.max_frames:
            if self.smart_flush and self.smart_grace_ms > 0:
                self._smart_active = True
                self._smart_frames_added = 0
                return None
            return self._flush_hard_cap()
        return None

    def _flush(self, reason: str = "silence", trim_trailing_silence: bool = True) -> VADChunk | None:
        frames = self._chunk_frames
        if trim_trailing_silence and self._silence_run > 0:
            frames = frames[: len(frames) - self._silence_run]
        start_frame = self._chunk_start_frame
        self._reset_state()
        return self._build_chunk(frames, start_frame, reason)

    def _flush_hard_cap(self) -> VADChunk | None:
        """Emit exactly ``max_frames``; carried grace frames seed the next chunk."""
        frames = self._chunk_frames
        start_frame = self._chunk_start_frame
        head = frames[: self.max_frames]
        carry = list(frames[self.max_frames :])
        self._reset_state()
        chunk = self._build_chunk(head, start_frame, "hard_cap")
        if carry:
            self._in_chunk = True
            self._chunk_frames = carry
            self._chunk_start_frame = start_frame + len(head)
            self._silence_run = 0
        return chunk

    def _build_chunk(
        self,
        frames: list[np.ndarray],
        start_frame: int,
        reason: str,
    ) -> VADChunk | None:
        count = len(frames)
        duration_ms = count * self.frame_ms
        if count == 0:
            return None
        if count < self.min_frames:
            log.debug("[vad] discard short chunk reason=short_chunk at %dms", duration_ms)
            return None
        samples = np.concatenate(frames).astype(np.float32, copy=False)
        start_s = start_frame * self.frame_ms / 1000.0
        end_s = (start_frame + count) * self.frame_ms / 1000.0
        if reason in ("smart_pause", "hard_cap"):
            log.info("[vad] flush reason=%s at %dms", reason, duration_ms)
        else:
            log.debug("[vad] flush reason=%s at %dms", reason, duration_ms)
        return VADChunk(
            samples=samples,
            start_s=start_s,
            end_s=end_s,
            duration_ms=duration_ms,
        )


def make_vad(config: dict, clock: Callable[[], float] | None = None) -> VADChunker:
    """Build a VADChunker from a settings dict (extra keys are ignored)."""
    allowed = (
        "sample_rate",
        "frame_ms",
        "silence_dbfs",
        "silence_ms",
        "max_chunk_ms",
        "min_chunk_ms",
        "smart_flush",
        "smart_grace_ms",
        "smart_pause_dbfs",
    )
    kwargs = {key: config[key] for key in allowed if key in config}
    return VADChunker(**kwargs)
