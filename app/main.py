"""FastAPI application: lifespan, REST + WebSocket routes, static dashboard."""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.audio.devices import enumerate_devices, find_device, is_same_device
from app.config import Settings, get_settings
from app.constants import (
    APP_NAME,
    APP_VERSION,
    DEFAULT_SOURCE_LANG,
    DEFAULT_SPEED,
    DEFAULT_TARGET_LANG,
    DUCKING_UNAVAILABLE_MESSAGE,
    FEEDBACK_LOOP_MESSAGE,
    LATENCY_PROFILES,
    LATENCY_PROFILE_IDS,
    MAX_SPEED,
    MIN_SPEED,
    SOURCE_LANGUAGES,
    SUPPORTED_SOURCE_LANGS,
    SUPPORTED_TARGET_LANGS,
    TARGET_LANGUAGES,
    get_latency_profile,
    normalize_lang,
    resolve_voice,
)
from app.export import export_transcript
from app.pipeline.orchestrator import (
    PipelineConfig,
    PipelineSession,
    utc_iso,
)
from app.routing import plan_youtube_mode
from app.ws.manager import ConnectionManager

log = logging.getLogger("app")

STATIC_DIR = Path(__file__).resolve().parent / "static"


def configure_app_logging() -> None:
    """Ensure application INFO logs (timings, VAD flush reasons, ducking) reach the console.

    Uvicorn only configures its own loggers, so without this the ``app`` logger's
    INFO records would be dropped. Skipped when a host (uvicorn --log-config,
    pytest, another framework) already attached handlers to the root logger —
    records then propagate there instead.
    """
    app_logger = logging.getLogger("app")
    app_logger.setLevel(logging.INFO)
    if app_logger.handlers or logging.getLogger().handlers:
        return
    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", datefmt="%H:%M:%S")
    )
    app_logger.addHandler(handler)


# --------------------------------------------------------------------------- request models
class StartRequest(BaseModel):
    source_lang: str = DEFAULT_SOURCE_LANG
    target_lang: str = DEFAULT_TARGET_LANG
    voice: str = ""
    speed: float = Field(default=DEFAULT_SPEED, ge=MIN_SPEED, le=MAX_SPEED)
    capture_device: int
    playback_device: int
    ducking: bool = False
    interrupt_mode: bool = True
    latency_profile: str | None = None


class ExportRequest(BaseModel):
    format: Literal["txt", "srt", "json"]


class ProfileRequest(BaseModel):
    profile: str


# --------------------------------------------------------------------------- runtime
class DubberRuntime:
    """Holds the active pipeline session, transcript, timings and device cache."""

    def __init__(
        self,
        settings: Settings,
        ws_manager: ConnectionManager | None = None,
        device_provider: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.settings = settings
        self.ws = ws_manager or ConnectionManager()
        self.device_provider: Callable[[], dict[str, Any]] = device_provider or (
            lambda: enumerate_devices(self.settings)
        )
        self.session: PipelineSession | None = None
        self.transcript: list[dict[str, Any]] = []
        self.timings: list[dict[str, Any]] = []
        self.latency_profile: str = settings.latency_profile
        self._lock = asyncio.Lock()
        self._devices_cache: tuple[float, dict[str, Any]] | None = None
        self._last_status: dict[str, Any] = {
            "running": False,
            "uptime": 0.0,
            "chunks_processed": 0,
            "errors": 0,
            "dropped_chunks": 0,
            "skipped_chunks": 0,
            "subtitles": 0,
            "avg_latency_ms": None,
            "last_latency_ms": None,
            "avg_total_ms": None,
            "timings_count": 0,
            "ducking_active": False,
            "ducking_app": None,
        }

        # Injectable factories (used by the test-suite; None -> production defaults).
        self.stt_factory: Callable[[Any], Any] | None = None
        self.translator_factory: Callable[[Any], Any] | None = None
        self.tts_factory: Callable[[Any, Any, Any, Any], Any] | None = None
        self.ducker_factory: Callable[[Any, bool], Any] | None = None

    # ---- state ----
    @property
    def running(self) -> bool:
        return self.session is not None and self.session.running

    def get_devices(self, *, refresh: bool = True) -> dict[str, Any]:
        now = time.monotonic()
        if not refresh and self._devices_cache is not None and now - self._devices_cache[0] < 10.0:
            return self._devices_cache[1]
        devices = self.device_provider()
        self._devices_cache = (now, devices)
        return devices

    async def start(self, cfg: PipelineConfig) -> PipelineSession:
        async with self._lock:
            if self.session is not None and self.session.running:
                raise RuntimeError("Pipeline is already running.")
            self.transcript = []
            self.timings = []
            session = PipelineSession(
                cfg,
                self.settings,
                self.ws,
                self.transcript,
                timings=self.timings,
                stt_factory=self.stt_factory,
                translator_factory=self.translator_factory,
                tts_factory=self.tts_factory,
                ducker_factory=self.ducker_factory,
            )
            await session.start()
            self.session = session
            self.latency_profile = cfg.latency_profile
            self._devices_cache = None
            return session

    async def stop(self) -> None:
        async with self._lock:
            session = self.session
            self.session = None
            if session is None:
                self._last_status["running"] = False
                self._last_status["uptime"] = 0.0
                return
            snapshot = session.status()
            await session.stop()
            snapshot["running"] = False
            snapshot["uptime"] = 0.0
            snapshot["subtitles"] = len(self.transcript)
            snapshot["timings_count"] = len(self.timings)
            self._last_status = snapshot

    async def set_profile(self, profile_id: str) -> dict[str, Any]:
        """Change the latency profile (also applies live to a running session)."""
        profile = get_latency_profile(profile_id)
        if profile is None:
            raise ValueError(
                f"Unknown latency profile: {profile_id!r}. Expected one of {sorted(LATENCY_PROFILE_IDS)}."
            )
        resolved = str(profile["id"])
        async with self._lock:
            self.latency_profile = resolved
            session = self.session
            if session is not None and session.running:
                session.apply_profile(resolved)
        return self.status()

    def get_timings(self, limit: int = 5) -> dict[str, Any]:
        """Return the last ``limit`` per-chunk stage timings plus running averages."""
        items = self.timings[-limit:] if limit > 0 else []
        latencies = [float(t["latency_ms"]) for t in self.timings if t.get("latency_ms") is not None]
        totals = [float(t["total_ms"]) for t in self.timings if t.get("total_ms") is not None]
        return {
            "timings": [dict(t) for t in items],
            "count": len(self.timings),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "avg_total_ms": round(sum(totals) / len(totals), 1) if totals else None,
            "latency_profile": self.latency_profile,
        }

    async def shutdown(self) -> None:
        await self.stop()
        await self.ws.close_all()

    def status(self) -> dict[str, Any]:
        session = self.session
        if session is not None and session.running:
            payload = session.status()
        else:
            payload = dict(self._last_status)
            payload["running"] = False
            payload["uptime"] = 0.0
            payload["latency_profile"] = self.latency_profile
            payload["vad"] = self.settings.effective_vad_config(self.latency_profile)
            payload["timings_count"] = len(self.timings)
            if payload.get("ducking_active"):
                payload["ducking_active"] = False
                payload["ducking_app"] = None
        payload["subtitles"] = len(self.transcript)
        payload["ws_clients"] = self.ws.count
        return payload


def build_public_config(settings: Settings) -> dict[str, Any]:
    """Config payload for the UI — never contains API keys."""
    effective_vad = settings.effective_vad_config(settings.latency_profile)
    return {
        "app": APP_NAME,
        "version": APP_VERSION,
        "stt": {
            "base_url": settings.stt_base_url,
            "model": settings.stt_model,
            "configured": settings.stt_configured,
        },
        "llm": {
            "base_url": settings.llm_base_url,
            "model": settings.llm_model,
            "configured": settings.llm_configured,
        },
        "voices": [
            {"id": settings.tts_voice_female, "label": "HoaiMy (female)", "gender": "female"},
            {"id": settings.tts_voice_male, "label": "NamMinh (male)", "gender": "male"},
        ],
        "source_languages": SOURCE_LANGUAGES,
        "target_languages": TARGET_LANGUAGES,
        "defaults": {
            "source_lang": DEFAULT_SOURCE_LANG,
            "target_lang": DEFAULT_TARGET_LANG,
            "voice": settings.tts_voice_female,
            "speed": DEFAULT_SPEED,
            "ducking": False,
            "interrupt_mode": True,
            "latency_profile": settings.latency_profile,
        },
        "speed": {"min": MIN_SPEED, "max": MAX_SPEED, "step": 0.05, "default": DEFAULT_SPEED},
        "latency_profiles": [dict(profile) for profile in LATENCY_PROFILES],
        "default_latency_profile": settings.latency_profile,
        "vad": effective_vad,
        "vad_env": {
            "silence_dbfs": settings.vad_silence_dbfs,
            "silence_ms": settings.vad_silence_ms,
            "max_chunk_ms": settings.vad_max_chunk_ms,
            "min_chunk_ms": settings.vad_min_chunk_ms,
            "smart_flush": settings.vad_smart_flush,
            "smart_grace_ms": settings.vad_smart_grace_ms,
            "smart_pause_dbfs": settings.vad_smart_pause_dbfs,
        },
        "max_pending_chunks": settings.max_pending_chunks,
        "tts_queue_max": settings.tts_queue_max,
        "ducking_mode": settings.ducking_mode,
        "ducking_available": settings.ducking_mode == "pycaw",
        "ducking_level": settings.ducking_level,
        "ducking_fade_ms": settings.ducking_fade_ms,
        "fake_capture_available": bool(settings.fake_capture_wav) and Path(settings.fake_capture_wav).is_file(),
    }


# --------------------------------------------------------------------------- app factory
def create_app(settings: Settings | None = None, runtime: DubberRuntime | None = None) -> FastAPI:
    settings = settings or get_settings()
    runtime = runtime or DubberRuntime(settings)
    configure_app_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_app_logging()
        log.info(
            "%s %s starting — STT configured=%s, LLM configured=%s, ducking_mode=%s, profile=%s",
            APP_NAME,
            APP_VERSION,
            settings.stt_configured,
            settings.llm_configured,
            settings.ducking_mode,
            settings.latency_profile,
        )
        app.state.runtime = runtime
        try:
            yield
        finally:
            await runtime.shutdown()

    app = FastAPI(title=APP_NAME, version=APP_VERSION, lifespan=lifespan)
    app.state.runtime = runtime
    app.state.settings = settings

    # ---- static dashboard ----
    index_file = STATIC_DIR / "index.html"
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(index_file, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    # ---- config / devices ----
    @app.get("/api/config")
    async def api_config() -> dict[str, Any]:
        return build_public_config(settings)

    @app.get("/api/devices")
    async def api_devices(refresh: bool = True) -> dict[str, Any]:
        try:
            return runtime.get_devices(refresh=refresh)
        except Exception as exc:  # noqa: BLE001 - enumeration must never 500 the UI
            log.exception("Device enumeration failed")
            return {
                "capture": [],
                "playback": [],
                "messages": [f"Device enumeration failed: {exc}"],
                "ducking_mode": settings.ducking_mode,
                "ducking_available": settings.ducking_mode == "pycaw",
            }

    # ---- presets / profiles / telemetry ----
    @app.get("/api/youtube-mode")
    async def api_youtube_mode() -> dict[str, Any]:
        devices = runtime.get_devices(refresh=True)
        try:
            return plan_youtube_mode(devices, settings)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/profile")
    async def api_profile(req: ProfileRequest) -> dict[str, Any]:
        try:
            status = await runtime.set_profile(req.profile)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "ok": True,
            "latency_profile": runtime.latency_profile,
            "vad": status.get("vad"),
            "status": status,
        }

    @app.get("/api/timings")
    async def api_timings(limit: int = 5) -> dict[str, Any]:
        return runtime.get_timings(limit=max(1, min(int(limit), 100)))

    # ---- pipeline control ----
    @app.post("/api/start")
    async def api_start(req: StartRequest) -> dict[str, Any]:
        if runtime.running:
            raise HTTPException(status_code=409, detail="Pipeline is already running.")

        source_lang = normalize_lang(req.source_lang) or DEFAULT_SOURCE_LANG
        if source_lang not in SUPPORTED_SOURCE_LANGS:
            raise HTTPException(status_code=400, detail=f"Unsupported source language: {req.source_lang!r}")
        target_lang = normalize_lang(req.target_lang)
        if target_lang not in SUPPORTED_TARGET_LANGS:
            raise HTTPException(status_code=400, detail=f"Unsupported target language: {req.target_lang!r}")

        requested_profile = req.latency_profile if req.latency_profile is not None else runtime.latency_profile
        profile = get_latency_profile(requested_profile)
        if profile is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown latency profile: {requested_profile!r}. "
                f"Expected one of {sorted(LATENCY_PROFILE_IDS)}.",
            )

        devices = runtime.get_devices(refresh=False)
        capture_devices = list(devices.get("capture") or [])
        playback_devices = list(devices.get("playback") or [])

        capture = find_device(capture_devices, req.capture_device)
        if capture is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown capture device index {req.capture_device}. Refresh the device list and try again.",
            )
        playback = find_device(playback_devices, req.playback_device)
        if playback is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown playback device index {req.playback_device}. Refresh the device list and try again.",
            )

        # 🚨 Feedback-loop prevention (mandatory).
        if is_same_device(capture, playback):
            if not req.ducking:
                raise HTTPException(status_code=400, detail=FEEDBACK_LOOP_MESSAGE)
            if settings.ducking_mode != "pycaw":
                raise HTTPException(status_code=400, detail=DUCKING_UNAVAILABLE_MESSAGE)

        voice = resolve_voice(req.voice, settings.tts_voice_female, settings.tts_voice_male)
        cfg = PipelineConfig(
            source_lang=source_lang,
            target_lang=target_lang,
            voice=voice,
            speed=float(req.speed),
            capture_device=int(capture["index"]),
            playback_device=int(playback["index"]),
            ducking=bool(req.ducking),
            interrupt_mode=bool(req.interrupt_mode),
            latency_profile=str(profile["id"]),
        )
        try:
            await runtime.start(cfg)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            log.exception("Failed to start pipeline")
            raise HTTPException(status_code=500, detail=f"Failed to start pipeline: {exc}") from exc
        return {"ok": True, "status": runtime.status()}

    @app.post("/api/stop")
    async def api_stop() -> dict[str, Any]:
        await runtime.stop()
        return {"ok": True, "status": runtime.status()}

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        return runtime.status()

    # ---- transcript export ----
    @app.post("/api/export")
    async def api_export(req: ExportRequest) -> Response:
        content, filename, media_type = export_transcript(runtime.transcript, req.format)
        return Response(
            content=content,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "no-store",
                "X-Subtitle-Count": str(len(runtime.transcript)),
            },
        )

    # ---- WebSocket: live subtitles ----
    @app.websocket("/ws/subtitles")
    async def ws_subtitles(websocket: WebSocket) -> None:
        manager = runtime.ws
        await manager.connect(websocket)
        try:
            while True:
                try:
                    message = await websocket.receive_json()
                except WebSocketDisconnect:
                    break
                except Exception:  # noqa: BLE001 - ignore malformed frames, keep the socket open
                    continue
                if isinstance(message, dict) and message.get("type") == "ping":
                    await websocket.send_json({"type": "pong", "ts": utc_iso(time.time())})
        except WebSocketDisconnect:
            pass
        finally:
            await manager.disconnect(websocket)

    return app


app = create_app()
