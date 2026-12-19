"""Unit tests for the 48 kHz stereo int16 -> 16 kHz mono float32 conversion."""
from __future__ import annotations

import numpy as np
import pytest

from app.audio.resample import (
    StreamingResampler,
    resample_audio,
    resample_mono,
    to_float_mono,
)

IN_RATE = 48000
OUT_RATE = 16000
FREQ = 440.0
AMP = 0.5


def sine_signal(duration_s: float = 1.0, freq: float = FREQ, amp: float = AMP, sr: int = IN_RATE) -> np.ndarray:
    t = np.arange(int(round(duration_s * sr)), dtype=np.float64) / sr
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def stereo_int16(mono: np.ndarray) -> np.ndarray:
    stereo = np.stack([mono, mono], axis=1)
    return np.round(stereo * 32767.0).astype(np.int16)


def dominant_frequency(samples: np.ndarray, sr: int) -> float:
    window = np.hanning(samples.size)
    spectrum = np.abs(np.fft.rfft(samples.astype(np.float64) * window))
    freqs = np.fft.rfftfreq(samples.size, d=1.0 / sr)
    return float(freqs[int(np.argmax(spectrum))])


def test_48k_stereo_int16_to_16k_mono_float32_shape_and_dtype() -> None:
    pcm16 = stereo_int16(sine_signal(1.0))
    assert pcm16.shape == (48000, 2)
    assert pcm16.dtype == np.int16

    out = resample_audio(pcm16.tobytes(), in_rate=48000, channels=2, out_rate=16000)

    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float32
    assert out.shape == (16000,)  # 1 second at 16 kHz, mono
    assert out.ndim == 1
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 1.0


def test_resample_preserves_amplitude_and_frequency() -> None:
    pcm16 = stereo_int16(sine_signal(1.0, freq=FREQ, amp=AMP))
    out = resample_audio(pcm16.tobytes(), in_rate=IN_RATE, channels=2, out_rate=OUT_RATE)

    rms = float(np.sqrt(np.mean(np.square(out.astype(np.float64)))))
    expected_rms = AMP / np.sqrt(2.0)
    assert rms == pytest.approx(expected_rms, abs=0.01)
    assert dominant_frequency(out, OUT_RATE) == pytest.approx(FREQ, abs=2.0)


def test_accepts_int16_ndarray_and_bytes_identically() -> None:
    pcm16 = stereo_int16(sine_signal(0.5))
    from_bytes = resample_audio(pcm16.tobytes(), IN_RATE, 2, OUT_RATE)
    from_array = resample_audio(pcm16, IN_RATE, 2, OUT_RATE)
    assert from_bytes.shape == (8000,)
    assert from_array.shape == (8000,)
    np.testing.assert_allclose(from_bytes, from_array, atol=1e-6)


def test_downmix_averages_channels() -> None:
    mono = sine_signal(1.0, amp=0.8)
    stereo = np.stack([mono, np.zeros_like(mono)], axis=1)  # left only
    pcm16 = np.round(stereo * 32767.0).astype(np.int16)

    out = resample_audio(pcm16.tobytes(), in_rate=IN_RATE, channels=2, out_rate=OUT_RATE)
    rms = float(np.sqrt(np.mean(np.square(out.astype(np.float64)))))
    # Mono downmix halves the amplitude: 0.8 / 2 / sqrt(2).
    assert rms == pytest.approx(0.4 / np.sqrt(2.0), abs=0.01)


def test_to_float_mono_scaling() -> None:
    raw = np.array([32767, -32768, 0, 16384], dtype=np.int16)
    mono = to_float_mono(raw, channels=1)
    assert mono.dtype == np.float32
    np.testing.assert_allclose(mono, [32767 / 32768.0, -1.0, 0.0, 0.5], atol=1e-6)
    assert to_float_mono(b"", channels=2).size == 0


def test_mono_passthrough_when_rates_match() -> None:
    samples = sine_signal(0.25, sr=OUT_RATE).astype(np.float32)
    out = resample_mono(samples, OUT_RATE, OUT_RATE)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, samples)


def test_streaming_resampler_matches_oneshot_across_512_frame_callbacks() -> None:
    duration_s = 1.0
    pcm16 = stereo_int16(sine_signal(duration_s))
    raw_bytes = pcm16.tobytes()
    block_bytes = 512 * 2 * 2  # 512 frames * 2 channels * 2 bytes

    streamer = StreamingResampler(in_rate=IN_RATE, channels=2, out_rate=OUT_RATE)
    pieces = []
    for offset in range(0, len(raw_bytes), block_bytes):
        piece = streamer.process(raw_bytes[offset : offset + block_bytes])
        assert piece.dtype == np.float32
        assert piece.ndim == 1
        pieces.append(piece)
    pieces.append(streamer.flush())
    streamed = np.concatenate(pieces)

    oneshot = resample_audio(raw_bytes, in_rate=IN_RATE, channels=2, out_rate=OUT_RATE)
    assert streamed.shape == (16000,)
    assert oneshot.shape == (16000,)
    np.testing.assert_allclose(streamed, oneshot, atol=1e-5)
    assert dominant_frequency(streamed, OUT_RATE) == pytest.approx(FREQ, abs=2.0)


def test_streaming_resampler_handles_odd_block_sizes_without_sample_loss() -> None:
    pcm16 = stereo_int16(sine_signal(0.5))
    raw_bytes = pcm16.tobytes()
    streamer = StreamingResampler(IN_RATE, 2, OUT_RATE)
    pieces = [streamer.process(raw_bytes[i : i + 1000]) for i in range(0, len(raw_bytes), 1000)]
    pieces.append(streamer.flush())
    streamed = np.concatenate(pieces)
    assert streamed.shape == (8000,)
    oneshot = resample_audio(raw_bytes, in_rate=IN_RATE, channels=2, out_rate=OUT_RATE)
    np.testing.assert_allclose(streamed, oneshot, atol=1e-5)


@pytest.mark.parametrize("in_rate", [48000, 44100, 32000, 24000, 8000])
def test_streaming_resampler_exact_for_other_rates(in_rate: int) -> None:
    rng = np.random.default_rng(7)
    samples = (rng.standard_normal(9000) * 0.3).astype(np.float32)
    pcm16 = np.round(samples * 32767.0).astype(np.int16)
    # stereo interleave so channels > 1 is exercised
    stereo = np.stack([pcm16, pcm16], axis=1)
    raw = stereo.tobytes()

    streamer = StreamingResampler(in_rate=in_rate, channels=2, out_rate=OUT_RATE)
    pieces = [streamer.process(raw[i : i + 4096]) for i in range(0, len(raw), 4096)]
    pieces.append(streamer.flush())
    streamed = np.concatenate(pieces)
    oneshot = resample_audio(raw, in_rate=in_rate, channels=2, out_rate=OUT_RATE)
    assert streamed.shape == oneshot.shape
    assert streamed.dtype == np.float32
    np.testing.assert_allclose(streamed, oneshot, atol=1e-5)


def test_resample_empty_input() -> None:
    out = resample_audio(b"", IN_RATE, 2, OUT_RATE)
    assert out.size == 0 and out.dtype == np.float32


def test_invalid_rates_raise() -> None:
    with pytest.raises(ValueError):
        resample_mono(np.zeros(100, dtype=np.float32), 0, OUT_RATE)
