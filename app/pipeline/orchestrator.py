"""Asyncio pipeline: capture thread -> VAD chunks -> STT -> translate -> WS + TTS."""
from __future__ import annotations

import asyncio
import itertools
import logging
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

import numpy as np

from app.audio.capture import BaseCapture, FakeCapture, LoopbackCapture
from app.audio.vad import VADChunk
from app.constants import (
    DEFAULT_SOURCE_LANG,
    DEFAULT_SPEED,
    DEFAULT_TARGET_LANG,
    FAKE_CAPTURE_INDEX,
    normalize_lang,
)
from app.pipeline.tts import TTSPlayer
from app.ws.manager import ConnectionManager

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- helpers
def utc_iso(ts: float) -> str:
    """Format epoch seconds as ISO-8601 UTC with millisecond precision."""
    from datetime import datetime, timezone

    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class PipelineConfig:
    source_lang: str = DEFAULT_SOURCE_LANG
    target_lang: str = DEFAULT_TARGET_LANG
    voice: str = "vi-VN-HoaiMyNeural"
    speed: float = DEFAULT_SPEED
    capture_device: int = 0
    playback_device: int | None = None
    ducking: bool = False
    interrupt_mode: bool = True


@dataclass
class PipelineChunk:
    id: int
    start_ts: float
    end_ts: float
    duration_ms: int
    samples: np.ndarray


# Factory type aliases (dependency injection points for tests)
STTFactory = Callable[[Any], Any]
TranslatorFactory = Callable[[Any], Any]
TTSFactory = Callable[[PipelineConfig, Any, Any, Callable[[str], None]], Any]
DuckerFactory = Callable[[str, bool], Any]


class PipelineSession:
    """One start -> stop run of the dubbing pipeline."""

    def __init__(
        self,
        config: PipelineConfig,
        settings: Any,
        ws_manager: ConnectionManager,
        transcript: list[dict[str, Any]],
        *,
        stt_factory: STTFactory | None = None,
        translator_factory: TranslatorFactory | None = None,
        tts_factory: TTSFactory | None = None,
        ducker_factory: DuckerFactory | None = None,
    ) -> None:
        self.cfg = config
        self.settings = settings
        self.ws = ws_manager
        self.history = transcript

        self._stt_factory = stt_factory or _default_stt_factory
        self._translator_factory = translator_factory or _default_translator_factory
        self._tts_factory = tts_factory or _default_tts_factory
        self._ducker_factory = ducker_factory or _default_ducker_factory

        self.stt: Any = None
        self.translator: Any = None
        self.tts: Any = None
        self.ducker: Any = None

        self.started_at: float = 0.0
        self.stopped_at: float = 0.0
        self.chunks_processed: int = 0
        self.subtitles_emitted: int = 0
        self.skipped_chunks: int = 0
        self.errors: int = 0
        self.dropped_chunks: int = 0

        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[PipelineChunk | None] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._capture: BaseCapture | None = None
        self._chunk_seq = itertools.count(1)
        self._active = False
        self._stopping = False
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    # ------------------------------------------------------------------ properties
    @property
    def running(self) -> bool:
        return self._active and not self._stopping

    @property
    def capture_thread(self) -> BaseCapture | None:
        return self._capture

    def status(self) -> dict[str, Any]:
        now = time.time()
        uptime = max(0.0, (now - self.started_at) if self._active and self.started_at else 0.0)
        return {
            "running": self.running,
            "uptime": round(uptime, 2),
            "chunks_processed": self.chunks_processed,
            "errors": self.errors,
            "dropped_chunks": self.dropped_chunks,
            "skipped_chunks": self.skipped_chunks,
            "subtitles": self.subtitles_emitted,
            "source_lang": self.cfg.source_lang,
            "target_lang": self.cfg.target_lang,
            "voice": self.cfg.voice,
            "speed": self.cfg.speed,
            "capture_device": self.cfg.capture_device,
            "playback_device": self.cfg.playback_device,
            "ducking": self.cfg.ducking,
            "interrupt_mode": self.cfg.interrupt_mode,
        }

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue(maxsize=max(1, int(self.settings.max_pending_chunks)))
        self._stopping = False

        self.stt = self._stt_factory(self.settings)
        self.translator = self._translator_factory(self.settings)
        self.ducker = self._ducker_factory(self.settings.ducking_mode, bool(self.cfg.ducking))
        self.tts = self._tts_factory(self.cfg, self.settings, self.ducker, self._on_tts_error)
        self._active = True
        self.started_at = time.time()

        try:
            await self.tts.start()
            self._worker_task = asyncio.create_task(self._process_loop(), name="lvd-pipeline-worker")
            self._capture = self._build_capture()
            self._capture.start()
            await self._wait_capture_ready(self._capture, timeout=5.0)
            if self._capture.open_error is not None:
                raise RuntimeError(f"Failed to open capture device: {self._capture.open_error}")
        except BaseException:
            await self._shutdown()
            raise

        log.info(
            "Pipeline started: capture=%s playback=%s %s->%s voice=%s speed=%.2f ducking=%s interrupt=%s",
            self.cfg.capture_device,
            self.cfg.playback_device,
            self.cfg.source_lang,
            self.cfg.target_lang,
            self.cfg.voice,
            self.cfg.speed,
            self.cfg.ducking,
            self.cfg.interrupt_mode,
        )

    async def stop(self) -> None:
        await self._shutdown()

    async def _wait_capture_ready(self, capture: BaseCapture, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while not capture.ready.is_set():
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out while opening the capture device.")
            await asyncio.sleep(0.02)
        # If the capture thread died immediately after becoming ready, surface it.
        if capture.open_error is not None:
            raise RuntimeError(f"Failed to open capture device: {capture.open_error}")

    async def _shutdown(self) -> None:
        already_stopped = not self._active and self._capture is None and self._worker_task is None and self.tts is None
        self._stopping = True
        self._active = False

        # 1) Stop the capture thread and wait for it to exit (no leaked threads).
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.stop()
            deadline = time.monotonic() + 5.0
            while capture.is_alive() and time.monotonic() < deadline:
                capture.join(timeout=0.02)
                await asyncio.sleep(0)
            if capture.is_alive():
                log.warning("Capture thread %s did not stop within 5 s", capture.name)

        # 2) Cancel the pipeline worker.
        worker, self._worker_task = self._worker_task, None
        if worker is not None and not worker.done():
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker

        # 3) Drain pending chunks and clear buffers.
        if self._queue is not None:
            while True:
                try:
                    self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
        self._queue = None

        # 4) Stop TTS (cancels synthesis/playback, clears the TTS queue).
        tts, self.tts = self.tts, None
        if tts is not None:
            with suppress(Exception):
                await tts.stop()
        if self.ducker is not None:
            with suppress(Exception):
                self.ducker.restore()

        # 5) Cancel fire-and-forget notification tasks.
        for task in list(self._bg_tasks):
            task.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._bg_tasks.clear()

        self._loop = None
        if self.started_at and not self.stopped_at:
            self.stopped_at = time.time()
        if not already_stopped:
            log.info(
                "Pipeline stopped: chunks_processed=%d subtitles=%d errors=%d dropped=%d",
                self.chunks_processed,
                self.subtitles_emitted,
                self.errors,
                self.dropped_chunks,
            )

    # ------------------------------------------------------------------ capture wiring
    def _build_capture(self) -> BaseCapture:
        vad_config = dict(self.settings.vad_config())
        if int(self.cfg.capture_device) == FAKE_CAPTURE_INDEX:
            wav = str(getattr(self.settings, "fake_capture_wav", "") or "").strip()
            if not wav or not Path(wav).is_file():
                raise RuntimeError("Fake capture requested but FAKE_CAPTURE_WAV is not configured or missing.")
            return FakeCapture(
                wav,
                self._on_chunk_from_thread,
                vad_config=vad_config,
                on_error=self._on_capture_error,
                speed=float(getattr(self.settings, "fake_capture_speed", 1.0) or 1.0),
            )
        return LoopbackCapture(
            int(self.cfg.capture_device),
            self._on_chunk_from_thread,
            vad_config=vad_config,
            on_error=self._on_capture_error,
        )

    def _on_chunk_from_thread(self, chunk: VADChunk) -> None:
        """Called on the capture thread — bridge into the event loop thread-safely."""
        loop = self._loop
        if loop is None or self._stopping or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._enqueue_chunk, chunk)
        except RuntimeError:
            # Event loop closed during shutdown — nothing to do.
            pass

    def _enqueue_chunk(self, chunk: VADChunk) -> None:
        """Runs on the event loop: wrap chunk metadata and enqueue with drop-oldest."""
        queue = self._queue
        if queue is None or self._stopping:
            return
        capture = self._capture
        epoch = capture.stream_epoch if capture is not None else time.time()
        pipeline_chunk = PipelineChunk(
            id=next(self._chunk_seq),
            start_ts=epoch + chunk.start_s,
            end_ts=epoch + chunk.end_s,
            duration_ms=int(chunk.duration_ms),
            samples=chunk.samples,
        )
        if queue.full():
            try:
                dropped = queue.get_nowait()
                if dropped is not None:
                    self.dropped_chunks += 1
                    log.warning(
                        "Pending chunk queue full (max=%d) — dropping oldest chunk id=%s",
                        queue.maxsize,
                        dropped.id,
                    )
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(pipeline_chunk)
        except asyncio.QueueFull:  # pragma: no cover - defensive
            self.dropped_chunks += 1
            log.warning("Pending chunk queue full — dropping chunk id=%s", pipeline_chunk.id)

    def _on_capture_error(self, exc: BaseException) -> None:
        loop = self._loop
        if loop is None or self._stopping or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._spawn, self._emit_error(f"Audio capture error: {exc}"))
        except RuntimeError:
            pass

    def _on_tts_error(self, message: str) -> None:
        # Called from the TTS worker on the event loop thread.
        if self._stopping:
            return
        self._spawn(self._emit_error(message))

    # ------------------------------------------------------------------ processing
    async def _process_loop(self) -> None:
        queue = self._queue
        assert queue is not None
        try:
            while True:
                chunk = await queue.get()
                if chunk is None:
                    break
                try:
                    await self._process_chunk(chunk)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - one failed chunk must not stop the pipeline
                    self.errors += 1
                    log.exception("Chunk %s failed: %s", chunk.id, exc)
                    await self.ws.broadcast({"type": "error", "message": f"Chunk {chunk.id} failed: {exc}"})
        finally:
            pass

    async def _process_chunk(self, chunk: PipelineChunk) -> None:
        source_lang = self.cfg.source_lang or "auto"
        language_param = None if source_lang == "auto" else source_lang

        transcription = await self.stt.transcribe(chunk.samples, language=language_param)
        text = str(getattr(transcription, "text", "") or "").strip()
        if len(text) < 2:
            self.skipped_chunks += 1
            log.info("Chunk %s: empty/short transcript (%r) — skipped", chunk.id, text)
            return

        explicit_src = normalize_lang(source_lang) if source_lang != "auto" else None
        detected = normalize_lang(getattr(transcription, "language", None)) or explicit_src
        target = normalize_lang(self.cfg.target_lang) or self.cfg.target_lang

        if detected and target and detected == target:
            translated = text
            log.debug("Chunk %s: detected language == target (%s) — translation skipped", chunk.id, target)
        else:
            translated = await self.translator.translate(text, target)
            translated = str(translated or "").strip() or text

        payload: dict[str, Any] = {
            "type": "subtitle",
            "id": chunk.id,
            "ts": utc_iso(chunk.start_ts),
            "original": text,
            "translated": translated,
            "lang_src": detected or source_lang,
            "lang_tgt": target,
            "duration_ms": int(chunk.duration_ms),
        }
        record = dict(payload)
        record.pop("type", None)
        record["start_ts"] = round(float(chunk.start_ts), 3)
        record["end_ts"] = round(float(chunk.end_ts), 3)
        self.history.append(record)
        self.chunks_processed += 1
        self.subtitles_emitted += 1

        await self.ws.broadcast(payload)

        if translated and self.tts is not None:
            self.tts.submit(translated)

    # ------------------------------------------------------------------ misc
    def _spawn(self, coro: Awaitable[Any]) -> None:
        async def _runner() -> None:
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("Background pipeline task failed")

        try:
            task = asyncio.create_task(_runner())
        except RuntimeError:
            return
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _emit_error(self, message: str) -> None:
        if not self._stopping:
            await self.ws.broadcast({"type": "error", "message": message})


# --------------------------------------------------------------------------- default factories
def _default_stt_factory(settings: Any) -> Any:
    from app.pipeline.stt import WhisperClient

    return WhisperClient(
        base_url=settings.stt_base_url,
        api_key=settings.stt_api_key,
        model=settings.stt_model,
        timeout=settings.stt_timeout_s,
    )


def _default_translator_factory(settings: Any) -> Any:
    from app.pipeline.translate import Translator

    return Translator(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout=settings.llm_timeout_s,
    )


def _default_tts_factory(
    cfg: PipelineConfig,
    settings: Any,
    ducker: Any,
    on_error: Callable[[str], None],
) -> TTSPlayer:
    from app.constants import speed_to_rate

    return TTSPlayer(
        voice=cfg.voice,
        rate=speed_to_rate(cfg.speed),
        device_index=cfg.playback_device,
        queue_max=int(getattr(settings, "tts_queue_max", 2)),
        interrupt_mode=cfg.interrupt_mode,
        ducker=ducker,
        on_error=on_error,
    )


def _default_ducker_factory(mode: str, enabled: bool) -> Any:
    from app.pipeline.ducking import make_ducker

    return make_ducker(mode, enabled=enabled)
