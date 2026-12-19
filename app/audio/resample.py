"""Audio format conversion: 48 kHz stereo int16 -> 16 kHz mono float32.

Uses ``scipy.signal.resample_poly`` (pure polyphase resampling, no librosa).
"""
from __future__ import annotations

import math
from typing import Union

import numpy as np
from scipy.signal import resample_poly

from app.constants import TARGET_SAMPLE_RATE

RawAudio = Union[bytes, bytearray, memoryview, np.ndarray]


def to_float_mono(data: RawAudio, channels: int = 2) -> np.ndarray:
    """Convert interleaved int16 audio (bytes or ndarray) to mono float32 in [-1, 1]."""
    channels = max(1, int(channels))
    if isinstance(data, (bytes, bytearray, memoryview)):
        raw = np.frombuffer(data, dtype=np.int16)
    else:
        raw = np.asarray(data)
        if raw.dtype == np.uint8:
            raw = (raw.astype(np.int16) - 128) << 8
        if raw.dtype != np.int16:
            raw = raw.astype(np.int16)
    if raw.size == 0:
        return np.zeros(0, dtype=np.float32)
    if channels > 1:
        usable = (raw.size // channels) * channels
        raw = raw[:usable].reshape(-1, channels)
        mono = raw.astype(np.float32).mean(axis=1)
    else:
        mono = raw.astype(np.float32)
    mono *= 1.0 / 32768.0
    return mono.astype(np.float32, copy=False)


def resample_mono(samples: np.ndarray, in_rate: int, out_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Resample a mono float32 signal from ``in_rate`` to ``out_rate``."""
    in_rate = int(in_rate)
    out_rate = int(out_rate)
    if in_rate <= 0 or out_rate <= 0:
        raise ValueError("Sample rates must be positive")
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size == 0 or in_rate == out_rate:
        return x.astype(np.float32, copy=False)
    divisor = math.gcd(in_rate, out_rate)
    up = out_rate // divisor
    down = in_rate // divisor
    y = resample_poly(x, up, down)
    return np.asarray(y, dtype=np.float32)


def resample_audio(
    data: RawAudio,
    in_rate: int = 48000,
    channels: int = 2,
    out_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """One-shot conversion: interleaved int16 stereo @48k -> mono float32 @16k."""
    mono = to_float_mono(data, channels)
    return resample_mono(mono, in_rate, out_rate)


class StreamingResampler:
    """Continuously converts int16 callback blocks to 16 kHz mono float32.

    Uses an exact overlap-save scheme around ``scipy.signal.resample_poly``:
    input is buffered and only output samples whose whole FIR support lies
    inside the known input are emitted, so concatenating ``process`` calls (and
    a final ``flush``) is sample-identical to one-shot resampling of the full
    stream. No per-callback boundary artefacts, no sample loss.
    """

    def __init__(
        self,
        in_rate: int = 48000,
        channels: int = 2,
        out_rate: int = TARGET_SAMPLE_RATE,
    ) -> None:
        self.in_rate = int(in_rate)
        self.out_rate = int(out_rate)
        self.channels = max(1, int(channels))
        if self.in_rate <= 0 or self.out_rate <= 0:
            raise ValueError("Sample rates must be positive")
        divisor = math.gcd(self.in_rate, self.out_rate)
        self.up = self.out_rate // divisor
        self.down = self.in_rate // divisor

        # Mirror scipy.signal.resample_poly's default filter geometry so slice
        # outputs line up exactly with a one-shot resample of the whole stream.
        half_len = 10 * max(self.up, self.down)
        n_pre_pad = self.down - (half_len % self.down)
        n_pre_remove = (half_len + n_pre_pad) // self.down
        self._n_pre_pad = n_pre_pad
        self._n_pre_remove = n_pre_remove
        # First slice-output index whose left filter support lies inside the slice.
        rhs = n_pre_pad + 2 * half_len - n_pre_remove * self.down - self.up
        self._j0 = max(0, rhs // self.down + 1)

        self._buf = np.zeros(0, dtype=np.float32)
        self._n_s = 0         # absolute output index of slice output j = 0
        self._next_out = 0    # next absolute output index to emit
        self._started = False

    def _resample_buffer(self) -> np.ndarray:
        if self.up == 1 and self.down == 1:
            return self._buf.copy()
        return np.asarray(resample_poly(self._buf, self.up, self.down), dtype=np.float32)

    def _rebase(self) -> None:
        """Drop input that is no longer needed as filter context for future outputs."""
        n_s_next = ((self._next_out - self._j0) // self.up) * self.up
        if n_s_next < self._n_s:
            n_s_next = self._n_s
        s_next = n_s_next * self.down // self.up
        drop = s_next - (self._n_s * self.down // self.up)
        drop = max(0, min(drop, self._buf.size))
        if drop:
            self._buf = self._buf[drop:].copy()
        self._n_s = n_s_next

    def process(self, data: RawAudio) -> np.ndarray:
        """Feed one callback block and return the resampled 16 kHz mono samples."""
        mono = to_float_mono(data, self.channels)
        if mono.size == 0:
            return np.zeros(0, dtype=np.float32)
        self._buf = np.concatenate([self._buf, mono]) if self._buf.size else mono.astype(np.float32, copy=True)

        length = self._buf.size
        # Largest slice output j whose right filter support is fully known.
        j_hi_calc = ((length - 1) * self.up + self._n_pre_pad - self._n_pre_remove * self.down) // self.down
        # Emit whole groups of `up` outputs so the next slice stays aligned.
        j_hi = ((j_hi_calc + 1) // self.up) * self.up - 1
        left_guard = 0 if not self._started else self._j0
        j_lo = max(0, self._next_out - self._n_s, left_guard)
        if j_hi < j_lo:
            return np.zeros(0, dtype=np.float32)

        y = self._resample_buffer()
        j_hi = min(j_hi, y.size - 1)
        j_hi = ((j_hi + 1) // self.up) * self.up - 1
        if j_hi < j_lo:
            return np.zeros(0, dtype=np.float32)

        out = np.asarray(y[j_lo : j_hi + 1], dtype=np.float32)
        self._next_out = self._n_s + j_hi + 1
        self._started = True
        self._rebase()
        return out

    def flush(self) -> np.ndarray:
        """Emit the remaining tail (computed with right zero-padding like one-shot)."""
        if self._buf.size == 0:
            return np.zeros(0, dtype=np.float32)
        y = self._resample_buffer()
        j_lo = max(0, self._next_out - self._n_s)
        out = np.asarray(y[j_lo:], dtype=np.float32) if j_lo < y.size else np.zeros(0, dtype=np.float32)
        self._next_out = self._n_s + y.size
        self._buf = np.zeros(0, dtype=np.float32)
        self._n_s = self._next_out
        return out

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        self._n_s = 0
        self._next_out = 0
        self._started = False
