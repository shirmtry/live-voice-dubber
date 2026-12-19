"""Audio capture threads.

Two capture sources share the same tiny interface:

* :class:`LoopbackCapture` — real WASAPI loopback capture (PyAudioWPatch) in a
  dedicated thread with a 512-frame callback that only pushes raw bytes onto a
  bounded queue. The thread loop resamples to 16 kHz mono float32 and feeds the
  VAD chunker.
* :class:`FakeCapture` — developer / demo / test source that replays a WAV file
  through the exact same resample -> VAD path (optionally at ``speed`` x).

Both emit :class:`VADChunk` objects with stream-relative timing and expose
``stream_epoch`` (wall-clock time of stream start) so the orchestrator can
compute absolute ``start_ts`` / ``end_ts`` for each chunk.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.audio.resample import StreamingResampler, resample_mono, to_float_mono
from app.audio.vad import VADChunk, VADChunker, make_vad
from app.constants import CAPTURE_CHANNELS, CAPTURE_FRAMES_PER_BUFFER, SOURCE_SAMPLE_RATE, TARGET_SAMPLE_RATE

log = logging.getLogger(__name__)

ChunkCallback = Callable[[VADChunk], None]
ErrorCallback = Callable[[BaseException], None]


class BaseCapture(threading.Thread):
    """Common lifecycle for capture threads (start / stop / join, readiness)."""

    def __init__(self, name: str, on_chunk: ChunkCallback, vad_config: dict[str, Any] | None = None, on_error: ErrorCallback | None = None) -> None:
        super().__init__(name=name, daemon=True)
        self._on_chunk = on_chunk
        self._vad_config = dict(vad_config or {})
        self._on_error = on_error
        self._stop_event = threading.Event()
        self.ready = threading.Event()
        self.open_error: BaseException | None = None
        self.stream_epoch: float = time.time()
        self.chunks_emitted = 0

    # ---- control ----
    def stop(self) -> None:
        self._stop_event.set()

    @property
    def stopping(self) -> bool:
        return self._stop_event.is_set()

    # ---- helpers used by subclasses ----
    def _make_vad(self) -> VADChunker:
        config = dict(self._vad_config)
        config.setdefault("sample_rate", TARGET_SAMPLE_RATE)
        return make_vad(config)

    def _emit(self, chunk: VADChunk) -> None:
        self.chunks_emitted += 1
        try:
            self._on_chunk(chunk)
        except Exception:  # pragma: no cover - defensive
            log.exception("Chunk callback failed")

    def _report_runtime_error(self, exc: BaseException) -> None:
        if self._on_error is None:
            return
        try:
            self._on_error(exc)
        except Exception:  # pragma: no cover - defensive
            log.exception("Error callback failed")


class LoopbackCapture(BaseCapture):
    """WASAPI loopback capture (48000 Hz / 2 ch / int16 -> 16 kHz mono float32)."""

    def __init__(
        self,
        device_index: int,
        on_chunk: ChunkCallback,
        vad_config: dict[str, Any] | None = None,
        on_error: ErrorCallback | None = None,
        frames_per_buffer: int = CAPTURE_FRAMES_PER_BUFFER,
    ) -> None:
        super().__init__(name="lvd-capture", on_chunk=on_chunk, vad_config=vad_config, on_error=on_error)
        self.device_index = int(device_index)
        self.frames_per_buffer = int(frames_per_buffer)
        self._raw_queue: "queue.Queue[bytes]" = queue.Queue(maxsize=256)
        self._opened = False

    def run(self) -> None:  # noqa: C901 - lifecycle is inherently linear
        pa = None
        stream = None
        try:
            import pyaudiowpatch as pyaudio

            pa = pyaudio.PyAudio()
            info = pa.get_device_info_by_index(self.device_index)
            if not bool(info.get("isLoopbackDevice", False)):
                raise RuntimeError(
                    f"Device {self.device_index} ({info.get('name', 'unknown')}) is not a WASAPI loopback device."
                )
            rate = int(round(float(info.get("defaultSampleRate", SOURCE_SAMPLE_RATE))))
            channels = int(info.get("maxInputChannels", 0) or CAPTURE_CHANNELS)

            def _callback(in_data, frame_count, time_info, status):  # noqa: ANN001 - PortAudio signature
                if status:
                    log.debug("PortAudio callback status flags: %s", status)
                try:
                    self._raw_queue.put_nowait(in_data)
                except queue.Full:
                    # Capture outran processing: drop the oldest block, keep the newest.
                    try:
                        self._raw_queue.get_nowait()
                        self._raw_queue.put_nowait(in_data)
                    except Exception:
                        pass
                return (None, pyaudio.paContinue)

            stream = pa.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=rate,
                input=True,
                input_device_index=self.device_index,
                frames_per_buffer=self.frames_per_buffer,
                stream_callback=_callback,
                start=False,
            )
            self.stream_epoch = time.time()
            stream.start_stream()
            self._opened = True
            self.ready.set()
            log.info(
                "Loopback capture started: device=%s rate=%s channels=%s frames_per_buffer=%s",
                self.device_index,
                rate,
                channels,
                self.frames_per_buffer,
            )

            resampler = StreamingResampler(in_rate=rate, channels=channels, out_rate=TARGET_SAMPLE_RATE)
            vad = self._make_vad()

            while not self._stop_event.is_set():
                try:
                    raw = self._raw_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                samples = resampler.process(raw)
                if samples.size:
                    for chunk in vad.feed(samples):
                        self._emit(chunk)

            # Flush the resampler tail and anything left in the VAD buffer before exiting.
            tail = resampler.flush()
            if tail.size:
                for chunk in vad.feed(tail):
                    self._emit(chunk)
            for chunk in vad.flush():
                self._emit(chunk)
        except BaseException as exc:  # noqa: BLE001 - must capture everything to report/cleanup
            if not self._opened:
                self.open_error = exc
                log.warning("Failed to open loopback capture device %s: %s", self.device_index, exc)
            else:
                log.exception("Loopback capture failed at runtime")
                self._report_runtime_error(exc)
        finally:
            self.ready.set()
            if stream is not None:
                try:
                    stream.stop_stream()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass
            if pa is not None:
                try:
                    pa.terminate()
                except Exception:
                    pass


def read_wav_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file into mono float32 samples (resampled to 16 kHz)."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        frames = wf.getnframes()
        raw = wf.readframes(frames)
    if frames <= 0:
        return np.zeros(0, dtype=np.float32), TARGET_SAMPLE_RATE
    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        mono = _downmix_float(data, channels)
    elif width == 2:
        mono = to_float_mono(raw, channels)
    elif width == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        mono = _downmix_float(data, channels)
    else:
        raise ValueError(f"Unsupported WAV sample width: {width} bytes (use 8/16/32-bit PCM)")
    mono = np.asarray(mono, dtype=np.float32)
    if rate != TARGET_SAMPLE_RATE:
        mono = resample_mono(mono, rate, TARGET_SAMPLE_RATE)
    return mono, TARGET_SAMPLE_RATE


def _downmix_float(data: np.ndarray, channels: int) -> np.ndarray:
    channels = max(1, int(channels))
    if channels == 1:
        return data.astype(np.float32, copy=False)
    usable = (data.size // channels) * channels
    return data[:usable].reshape(-1, channels).mean(axis=1).astype(np.float32)


class FakeCapture(BaseCapture):
    """Replay a WAV file through the resample/VAD path (demo mode + smoke tests)."""

    def __init__(
        self,
        wav_path: str | Path,
        on_chunk: ChunkCallback,
        vad_config: dict[str, Any] | None = None,
        on_error: ErrorCallback | None = None,
        speed: float = 1.0,
        loop: bool = False,
        block_ms: int = 20,
    ) -> None:
        super().__init__(name="lvd-fake-capture", on_chunk=on_chunk, vad_config=vad_config, on_error=on_error)
        self.wav_path = Path(wav_path)
        self.speed = max(0.01, float(speed or 1.0))
        self.loop = bool(loop)
        self.block_samples = max(1, int(TARGET_SAMPLE_RATE * int(block_ms) / 1000))
        self.block_ms = int(block_ms)

    def run(self) -> None:
        try:
            samples, _rate = read_wav_mono(self.wav_path)
            vad = self._make_vad()
            self.stream_epoch = time.time()
            self.ready.set()
            log.info(
                "Fake capture started: file=%s duration=%.2fs speed=%.1fx",
                self.wav_path.name,
                samples.size / TARGET_SAMPLE_RATE,
                self.speed,
            )
            pos = 0
            while not self._stop_event.is_set():
                if pos >= samples.size:
                    if not self.loop or samples.size == 0:
                        break
                    pos = 0
                block = samples[pos : pos + self.block_samples]
                pos += block.size
                for chunk in vad.feed(block):
                    self._emit(chunk)
                # Pace like a real capture source (scaled by `speed`).
                if self.speed <= 100.0:
                    self._stop_event.wait(self.block_ms / 1000.0 / self.speed)
            for chunk in vad.flush():
                self._emit(chunk)
        except BaseException as exc:  # noqa: BLE001
            self.open_error = exc
            log.exception("Fake capture failed")
        finally:
            self.ready.set()
