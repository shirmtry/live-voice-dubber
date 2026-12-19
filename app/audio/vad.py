"""RMS-based voice activity chunker operating on 16 kHz mono float32 audio.

Rules (exact spec):
* RMS is computed over 20 ms frames (320 samples at 16 kHz).
* A frame is silence when RMS < ``silence_dbfs`` dBFS (default -40 dBFS).
* A chunk is flushed when >= ``silence_ms`` of consecutive silence follows
  speech, OR when the chunk reaches ``max_chunk_ms`` (hard cap, 4000 ms).
* Chunks shorter than ``min_chunk_ms`` (800 ms) are discarded.
* Leading silence is never included in a chunk; trailing silence is trimmed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from app.constants import TARGET_SAMPLE_RATE, VAD_FRAME_MS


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
        self.silence_frames_needed = max(1, int(round(silence_ms / self.frame_ms)))
        self.max_frames = max(1, int(round(max_chunk_ms / self.frame_ms)))
        self.min_frames = max(0, int(round(min_chunk_ms / self.frame_ms)))
        # A chunk cannot be required to be both >= min and <= max; clamp min.
        self.min_frames = min(self.min_frames, self.max_frames)

        self._pending = np.zeros(0, dtype=np.float32)
        self._frame_index = 0          # total frames consumed since start
        self._in_chunk = False
        self._chunk_frames: list[np.ndarray] = []
        self._chunk_start_frame = 0
        self._silence_run = 0
        self._last_rms_db: float | None = None

    # ---- introspection (useful for debugging / tests) ----
    @property
    def frames_consumed(self) -> int:
        return self._frame_index

    @property
    def in_speech_chunk(self) -> bool:
        return self._in_chunk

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
            chunk = self._flush(trim_trailing_silence=True)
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

    def _push_frame(self, frame: np.ndarray) -> VADChunk | None:
        idx = self._frame_index
        self._frame_index += 1
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        self._last_rms_db = 20.0 * float(np.log10(rms)) if rms > 0 else -120.0
        is_silence = rms < self.silence_threshold

        if not self._in_chunk:
            if is_silence:
                return None
            self._in_chunk = True
            self._chunk_frames = []
            self._chunk_start_frame = idx
            self._silence_run = 0

        self._chunk_frames.append(frame)

        if is_silence:
            self._silence_run += 1
            if self._silence_run >= self.silence_frames_needed:
                return self._flush(trim_trailing_silence=True)
        else:
            self._silence_run = 0

        if len(self._chunk_frames) >= self.max_frames:
            return self._flush(trim_trailing_silence=True)
        return None

    def _flush(self, trim_trailing_silence: bool) -> VADChunk | None:
        frames = self._chunk_frames
        if trim_trailing_silence and self._silence_run > 0:
            frames = frames[: len(frames) - self._silence_run]
        start_frame = self._chunk_start_frame
        self._reset_state()
        count = len(frames)
        if count == 0 or count < self.min_frames:
            return None
        samples = np.concatenate(frames).astype(np.float32, copy=False)
        start_s = start_frame * self.frame_ms / 1000.0
        end_s = (start_frame + count) * self.frame_ms / 1000.0
        return VADChunk(
            samples=samples,
            start_s=start_s,
            end_s=end_s,
            duration_ms=count * self.frame_ms,
        )


def make_vad(config: dict, clock: Callable[[], float] | None = None) -> VADChunker:
    """Build a VADChunker from a settings dict (extra keys are ignored)."""
    allowed = ("sample_rate", "frame_ms", "silence_dbfs", "silence_ms", "max_chunk_ms", "min_chunk_ms")
    kwargs = {key: config[key] for key in allowed if key in config}
    return VADChunker(**kwargs)
