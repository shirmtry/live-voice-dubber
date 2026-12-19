"""edge-tts synthesis + sounddevice playback with a small drop-oldest queue.

Behaviour (exact spec):
* Queue holds at most ``queue_max`` (2) waiting utterances; on overflow the
  OLDEST waiting utterance is dropped (a warning is logged).
* ``interrupt_mode=True`` (default): a newly submitted utterance stops the
  utterance currently being synthesized/played and starts immediately.
* ``interrupt_mode=False``: utterances are played sequentially.
* Optional ducking around playback via a ducker object (``duck()``/``restore()``).
* No TTS cache — every utterance is synthesized on demand.
"""
from __future__ import annotations

import asyncio
import io
import logging
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import numpy as np

from app.constants import speed_to_rate  # re-exported for convenience / tests

log = logging.getLogger(__name__)

SynthesizeFn = Callable[[str], Awaitable[tuple[np.ndarray, int]]]
PlayFn = Callable[[np.ndarray, int, asyncio.Event], Awaitable[None]]
ErrorFn = Callable[[str], None]
PlayStartFn = Callable[[str, dict[str, Any] | None, float], None]

PLAYBACK_BLOCK_SECONDS = 0.05  # 50 ms writes -> responsive interruption


@dataclass
class TTSItem:
    text: str
    seq: int
    meta: dict[str, Any] | None = None


class TTSPlayer:
    def __init__(
        self,
        voice: str,
        rate: str,
        device_index: int | None = None,
        queue_max: int = 2,
        interrupt_mode: bool = True,
        ducker: Any = None,
        synthesize: SynthesizeFn | None = None,
        play: PlayFn | None = None,
        on_error: ErrorFn | None = None,
        on_play_start: PlayStartFn | None = None,
    ) -> None:
        self.voice = voice
        self.rate = rate
        self.device_index = device_index
        self.queue_max = max(1, int(queue_max))
        self.interrupt_mode = bool(interrupt_mode)
        self._ducker = ducker
        self._synthesize_fn: SynthesizeFn = synthesize or self._edge_synthesize
        self._play_fn: PlayFn = play or self._sd_play
        self._on_error = on_error
        # Public (and settable after construction) so callers can hook playback start.
        self.on_play_start: PlayStartFn | None = on_play_start

        self._pending: deque[TTSItem] = deque()
        self._worker: asyncio.Task[None] | None = None
        self._interrupt: asyncio.Event | None = None
        self._stopping = False
        self._seq = 0
        self._idle = asyncio.Event()
        self._idle.set()

        # Observability (also used by tests)
        self.submitted_count = 0
        self.played: list[str] = []
        self.dropped: list[str] = []
        self.interrupted_count = 0
        self.error_count = 0

    # ------------------------------------------------------------------ public API
    async def start(self) -> None:
        """Reset the stopping flag so the player can accept utterances."""
        self._stopping = False
        self._idle.set()

    def submit(self, text: str, meta: dict[str, Any] | None = None) -> None:
        """Queue an utterance for synthesis + playback (non-blocking).

        ``meta`` is opaque caller data attached to the item and handed back to
        ``on_play_start(text, meta, play_start_ts)`` when playback begins.
        """
        cleaned = (text or "").strip()
        if not cleaned or self._stopping:
            return
        self._seq += 1
        self.submitted_count += 1
        item = TTSItem(text=cleaned, seq=self._seq, meta=dict(meta) if meta else None)
        if self.interrupt_mode:
            # Newest wins: drop waiting items and interrupt whatever is in flight.
            self._pending.clear()
            if self._interrupt is not None and not self._interrupt.is_set():
                self._interrupt.set()
                self.interrupted_count += 1
                log.info("Interrupting current TTS for newer utterance #%d", item.seq)
            self._pending.append(item)
        else:
            while len(self._pending) >= self.queue_max:
                dropped = self._pending.popleft()
                self.dropped.append(dropped.text)
                log.warning(
                    "TTS queue full (max=%d) — dropping oldest utterance #%d: %r",
                    self.queue_max,
                    dropped.seq,
                    dropped.text[:60],
                )
            self._pending.append(item)
        self._ensure_worker()

    async def wait_idle(self, timeout: float | None = None) -> bool:
        """Wait until the queue is empty and nothing is playing."""
        try:
            await asyncio.wait_for(self._idle.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def stop(self) -> None:
        """Cancel synthesis/playback, clear the queue and wait for the worker to exit."""
        self._stopping = True
        self._pending.clear()
        if self._interrupt is not None and not self._interrupt.is_set():
            self._interrupt.set()
            self.interrupted_count += 1
        worker = self._worker
        self._worker = None
        if worker is not None and not worker.done():
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
        self._interrupt = None
        self._idle.set()

    # ------------------------------------------------------------------ internals
    def _ensure_worker(self) -> None:
        if self._worker is None or self._worker.done():
            self._idle.clear()
            self._worker = asyncio.create_task(self._run_worker(), name="lvd-tts-worker")

    async def _run_worker(self) -> None:
        try:
            while True:
                if self._stopping or not self._pending:
                    self._interrupt = None
                    return
                item = self._pending.popleft()
                interrupt = asyncio.Event()
                self._interrupt = interrupt
                try:
                    await self._process_item(item, interrupt)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - one bad utterance must not kill TTS
                    if not self._stopping and not interrupt.is_set():
                        self.error_count += 1
                        log.exception("TTS failed for utterance #%d: %s", item.seq, exc)
                        self._notify_error(f"TTS error: {exc}")
                finally:
                    if self._interrupt is interrupt:
                        self._interrupt = None
        finally:
            self._idle.set()

    async def _process_item(self, item: TTSItem, interrupt: asyncio.Event) -> None:
        result = await self._synthesize_or_interrupt(item.text, interrupt)
        if result is None or interrupt.is_set() or self._stopping:
            return
        pcm, sample_rate = result
        if pcm is None or len(pcm) == 0:
            return

        ducked = False
        if self._ducker is not None:
            try:
                self._ducker.duck()
                ducked = True
            except Exception as exc:  # noqa: BLE001 - ducking is non-fatal
                log.warning("Ducking failed: %s", exc)
        try:
            if self.on_play_start is not None:
                try:
                    self.on_play_start(item.text, item.meta, time.time())
                except Exception:  # pragma: no cover - defensive
                    log.exception("TTS play-start callback failed")
            await self._play_fn(pcm, sample_rate, interrupt)
            if not interrupt.is_set():
                self.played.append(item.text)
        finally:
            if ducked:
                try:
                    self._ducker.restore()
                except Exception as exc:  # noqa: BLE001
                    log.warning("Restoring ducked audio failed: %s", exc)

    async def _synthesize_or_interrupt(self, text: str, interrupt: asyncio.Event) -> tuple[np.ndarray, int] | None:
        synth_task = asyncio.create_task(self._synthesize_fn(text), name="lvd-tts-synth")
        wait_task = asyncio.create_task(interrupt.wait(), name="lvd-tts-interrupt")
        try:
            done, _ = await asyncio.wait({synth_task, wait_task}, return_when=asyncio.FIRST_COMPLETED)
            if synth_task in done:
                return synth_task.result()
            return None  # interrupted before synthesis finished
        finally:
            for task in (synth_task, wait_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(synth_task, wait_task, return_exceptions=True)

    def _notify_error(self, message: str) -> None:
        if self._on_error is None:
            return
        try:
            self._on_error(message)
        except Exception:  # pragma: no cover - defensive
            log.exception("TTS error callback failed")

    # ------------------------------------------------------------------ real providers
    async def _edge_synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Synthesize ``text`` with edge-tts and decode the MP3 to float32 PCM."""
        import edge_tts
        import soundfile as sf

        communicate = edge_tts.Communicate(text, self.voice, rate=self.rate)
        buffer = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                buffer.write(chunk["data"])
        audio_bytes = buffer.getvalue()
        if not audio_bytes:
            raise RuntimeError("edge-tts returned no audio")
        pcm, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        return np.asarray(pcm, dtype=np.float32), int(sample_rate)

    async def _sd_play(self, pcm: np.ndarray, sample_rate: int, interrupt: asyncio.Event) -> None:
        """Play decoded PCM through ``sounddevice`` on the selected output device."""
        import sounddevice as sd
        import sys

        from app.audio.resample import resample_mono

        data = np.asarray(pcm, dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        channels = int(data.shape[1]) if data.ndim > 1 else 1

        def device_details() -> tuple[bool, float]:
            try:
                info = sd.query_devices(self.device_index) if self.device_index is not None else sd.query_devices(kind="output")
                hostapi = sd.query_hostapis(int(info.get("hostapi", 0)))
                is_wasapi = "wasapi" in str(hostapi.get("name", "")).lower()
                return is_wasapi, float(info.get("default_samplerate", 0.0) or 0.0)
            except Exception:
                return False, 0.0

        is_wasapi, native_rate = device_details()
        extra_settings = None
        if sys.platform == "win32" and is_wasapi:
            try:
                # TTS audio is 24 kHz mono; WASAPI shared mode wants Windows to
                # sample-rate-convert to the endpoint mix format.
                extra_settings = sd.WasapiSettings(auto_convert=True)
            except Exception:
                extra_settings = None

        play_rate = int(sample_rate)
        block = max(1, int(play_rate * PLAYBACK_BLOCK_SECONDS))

        def open_stream(rate: int, settings: Any) -> Any:
            return sd.OutputStream(
                samplerate=int(rate),
                channels=channels,
                dtype="float32",
                device=self.device_index,
                blocksize=max(1, int(rate * PLAYBACK_BLOCK_SECONDS)),
                extra_settings=settings,
            )

        try:
            stream = open_stream(play_rate, extra_settings)
        except Exception as open_error:
            # Some host APIs refuse rates that differ from the endpoint's native rate.
            if not native_rate or int(native_rate) <= 0 or int(native_rate) == play_rate:
                raise open_error
            target_rate = int(round(native_rate))
            resampled = [resample_mono(data[:, ch], play_rate, target_rate) for ch in range(channels)]
            length = min(len(channel) for channel in resampled)
            data = np.stack([channel[:length] for channel in resampled], axis=1).astype(np.float32)
            play_rate = target_rate
            block = max(1, int(play_rate * PLAYBACK_BLOCK_SECONDS))
            stream = open_stream(play_rate, None)

        stream.start()
        try:
            pos = 0
            total = data.shape[0]
            while pos < total and not interrupt.is_set() and not self._stopping:
                end = min(pos + block, total)
                await asyncio.to_thread(stream.write, np.ascontiguousarray(data[pos:end]))
                pos = end
        finally:
            with suppress(Exception):
                stream.abort()
            with suppress(Exception):
                stream.close()
