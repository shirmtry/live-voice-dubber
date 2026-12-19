"""Optional ducking of the source app during TTS playback (pycaw).

Used as a fallback when TTS cannot be routed to a different output device.

Behaviour:
* **Dynamic source-app detection** — scans audio sessions via pycaw and picks
  the one with the highest peak level (playing state), falling back to the
  loudest volume. That is almost always the app producing the audio you are
  watching (Chrome/YouTube, Edge, a media player...). Only that session is
  ducked, not the whole system.
* **Session pointer cache** — the chosen session is cached and reused while it
  is still producing audio; a new scan happens only when the cached target goes
  silent or fails (so switching apps is picked up automatically).
* **Smooth fades** — 100 ms fade down to ``DUCKING_LEVEL`` (20 %) and 150 ms
  fade back up, performed on a dedicated worker thread (never blocks the event
  loop).
* **Quiet failure** — the first pycaw/COM error logs a single warning and
  silently disables ducking for the rest of the session (no error spam, never
  fatal).
* ``on_change(active, app_name)`` fires when ducking starts/stops — this drives
  the "🔉 Ducking: Chrome" badge in the dashboard.
"""
from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Callable

from app.constants import (
    DUCKING_FADE_MS,
    DUCKING_LEVEL,
    DUCKING_RESTORE_FADE_FACTOR,
)

log = logging.getLogger("app.pipeline.ducking")

PLAYING_MIN_PEAK = 1e-4
FADE_STEP_MS = 10


def display_app_name(process_name: str) -> str:
    """'chrome.exe' -> 'Chrome' (for the UI badge)."""
    name = (process_name or "").strip()
    if name.lower().endswith(".exe"):
        name = name[:-4]
    if not name:
        return "App"
    return name[0].upper() + name[1:]


@dataclass
class SessionInfo:
    """One audio session discovered through pycaw (or a test double)."""

    session: Any
    volume: Any
    pid: int
    name: str
    display: str
    volume_level: float
    peak: float
    peak_fn: Callable[[], float] | None = None

    def current_peak(self) -> float:
        if self.peak_fn is not None:
            try:
                return float(self.peak_fn())
            except Exception:
                return 0.0
        return float(self.peak)


def select_target(infos: list[SessionInfo]) -> SessionInfo | None:
    """Pick the most likely source app: loudest playing session, else loudest volume."""
    if not infos:
        return None
    playing = [info for info in infos if info.peak > PLAYING_MIN_PEAK]
    if playing:
        return max(playing, key=lambda info: (info.peak, info.volume_level))
    audible = [info for info in infos if info.volume_level > 0.0]
    if not audible:
        return None
    return max(audible, key=lambda info: info.volume_level)


def _session_peak(session: Any) -> float:
    """Peak meter value (0..1) for a pycaw AudioSession, 0.0 when unavailable."""
    try:
        ctl = getattr(session, "_ctl", None)
        if ctl is None:
            return 0.0
        from pycaw.pycaw import IAudioMeterInformation

        return float(ctl.QueryInterface(IAudioMeterInformation).GetPeakValue())
    except Exception:
        return 0.0


class NullDucker:
    """No-op ducker (DUCKING_MODE=none or ducking disabled)."""

    enabled = False
    active = False
    app_name: str | None = None
    on_change: Callable[[bool, str | None], None] | None = None

    def duck(self) -> None:
        return None

    def restore(self) -> None:
        return None

    def close(self) -> None:
        return None


class PycawDucker:
    """Session-targeted ducking with smooth fades on a dedicated worker thread."""

    enabled = True

    def __init__(
        self,
        level: float = DUCKING_LEVEL,
        fade_down_ms: int = DUCKING_FADE_MS,
        fade_up_ms: int | None = None,
        on_change: Callable[[bool, str | None], None] | None = None,
        *,
        session_scanner: Callable[[], list[SessionInfo]] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.level = max(0.0, min(1.0, float(level)))
        self.fade_down_ms = max(0, int(fade_down_ms))
        if fade_up_ms is None:
            fade_up_ms = int(round(self.fade_down_ms * DUCKING_RESTORE_FADE_FACTOR))
        self.fade_up_ms = max(0, int(fade_up_ms))
        self.on_change = on_change
        self.active = False
        self.app_name: str | None = None

        self._sleep = sleep
        self._own_pid = os.getpid()
        self._own_name = os.path.basename(sys.executable).lower()
        self._session_scanner = session_scanner

        self._commands: "queue.Queue[str | None]" = queue.Queue()
        self._state_lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._worker: threading.Thread | None = None
        self._closed = False
        self._disabled = False
        self._error_logged = False

        self._target: SessionInfo | None = None
        self._volume: Any = None
        self._original_volume: float | None = None
        # (False, None) means "not ducking" — start there so a failed first duck does not emit.
        self._last_emitted: tuple[bool, str | None] | None = (False, None)

    # ------------------------------------------------------------------ public API
    def duck(self) -> None:
        """Start (or refresh) ducking of the current source app. Non-blocking."""
        if self._disabled or self._closed:
            return
        self._ensure_worker()
        self._enqueue("duck")

    def restore(self) -> None:
        """Fade the ducked session back to its previous volume. Non-blocking."""
        if self._disabled or self._closed:
            return
        worker = self._worker
        if worker is None or not worker.is_alive():
            return
        self._enqueue("restore")

    def wait_idle(self, timeout: float = 2.0) -> bool:
        """Wait until all queued commands have been processed (tests / shutdown)."""
        return self._idle.wait(timeout)

    def close(self) -> None:
        """Restore the original volume immediately and stop the worker thread."""
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            self._commands.put(None)
        worker = self._worker
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=3.0)
        self._worker = None

    # ------------------------------------------------------------------ worker plumbing
    def _enqueue(self, command: str) -> None:
        with self._state_lock:
            self._idle.clear()
            self._commands.put(command)

    def _finish_if_idle(self) -> None:
        with self._state_lock:
            if self._commands.empty():
                self._idle.set()

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run, name="lvd-ducking", daemon=True)
        self._worker.start()

    def _run(self) -> None:
        while True:
            command = self._commands.get()
            self._idle.clear()
            if command is None:
                self._shutdown_restore()
                self._finish_if_idle()
                return
            # Coalesce bursts (e.g. duck -> restore -> duck): only act on the newest state.
            while True:
                try:
                    newer = self._commands.get_nowait()
                except queue.Empty:
                    break
                if newer is None:
                    self._shutdown_restore()
                    self._finish_if_idle()
                    return
                command = newer
            try:
                if command == "duck":
                    self._handle_duck()
                else:
                    self._handle_restore()
            finally:
                self._finish_if_idle()

    def _shutdown_restore(self) -> None:
        with suppress(Exception):
            self._restore_now()
        self._set_inactive()

    # ------------------------------------------------------------------ target resolution
    def _resolve_target(self) -> SessionInfo | None:
        cached = self._target
        if cached is not None:
            try:
                if cached.current_peak() > PLAYING_MIN_PEAK:
                    return cached  # still playing -> reuse cached session pointer
            except Exception:
                pass
            self._target = None  # went silent or invalid -> look again
        infos = self._scan_sessions()
        chosen = select_target(infos)
        if chosen is not None:
            self._target = chosen
            log.debug(
                "[ducking] source app: %s (pid=%s, peak=%.3f, volume=%.2f)",
                chosen.display,
                chosen.pid,
                chosen.peak,
                chosen.volume_level,
            )
        return chosen

    def _scan_sessions(self) -> list[SessionInfo]:
        if self._session_scanner is not None:
            return list(self._session_scanner())
        from pycaw.pycaw import AudioUtilities  # lazy: Windows-only COM dependency

        infos: list[SessionInfo] = []
        for session in AudioUtilities.GetAllSessions():
            try:
                proc = getattr(session, "Process", None)
                if proc is None:
                    continue  # system sounds / idle session without a process
                pid = int(getattr(proc, "pid", 0) or 0)
                if pid == self._own_pid:
                    continue  # never duck our own TTS process
                pname = str(proc.name() or "")
                if self._own_name and pname.lower() == self._own_name:
                    continue
                volume = session.SimpleAudioVolume
                if volume is None:
                    continue
                level = float(volume.GetMasterVolume())
                peak = _session_peak(session)
                infos.append(
                    SessionInfo(
                        session=session,
                        volume=volume,
                        pid=pid,
                        name=pname,
                        display=display_app_name(pname),
                        volume_level=level,
                        peak=peak,
                        peak_fn=lambda s=session: _session_peak(s),
                    )
                )
            except Exception as exc:  # noqa: BLE001 - skip broken sessions
                log.debug("[ducking] skipping audio session: %s", exc)
        return infos

    # ------------------------------------------------------------------ ducking actions
    def _handle_duck(self) -> None:
        if self._disabled:
            return
        try:
            target = self._resolve_target()
            if target is None:
                log.debug("[ducking] no playing audio session found — nothing to duck")
                return
            volume = target.volume
            switching = self._volume is not None and self._volume is not volume
            if switching and self.active:
                with suppress(Exception):
                    self._restore_now()  # restore the previously ducked app first
            current = float(volume.GetMasterVolume())
            if self._volume is not volume or self._original_volume is None or not self.active:
                # Fresh duck (or target switch): remember the pre-duck volume.
                self._volume = volume
                self._original_volume = current
            original = float(self._original_volume if self._original_volume is not None else current)
            target_level = min(self.level, original)
            app = target.display
            was_active = self.active
            was_app = self.app_name
            self._fade_volume(volume, current, target_level, self.fade_down_ms)
            self.active = True
            self.app_name = app
            if not was_active or was_app != app:
                log.info(
                    "[ducking] ducking %s to %.0f%% (was %.0f%%) over %dms",
                    app,
                    target_level * 100.0,
                    original * 100.0,
                    self.fade_down_ms,
                )
            self._emit_change(True, app)
        except Exception as exc:  # noqa: BLE001 - pycaw/COM failures must never break TTS
            self._fail(exc)

    def _handle_restore(self) -> None:
        if not self.active or self._volume is None or self._original_volume is None:
            self._set_inactive()
            return
        volume = self._volume
        original = float(self._original_volume)
        app = self.app_name or "source"
        try:
            current = float(volume.GetMasterVolume())
            self._fade_volume(volume, current, original, self.fade_up_ms)
            log.info("[ducking] restored %s to %.0f%%", app, original * 100.0)
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)
        finally:
            self._set_inactive()

    def _restore_now(self) -> None:
        if self._volume is not None and self._original_volume is not None:
            self._volume.SetMasterVolume(float(self._original_volume), None)

    def _set_inactive(self) -> None:
        self.active = False
        self.app_name = None
        self._original_volume = None
        self._emit_change(False, None)

    def _fade_volume(self, volume: Any, start: float, end: float, duration_ms: int) -> None:
        start = max(0.0, min(1.0, float(start)))
        end = max(0.0, min(1.0, float(end)))
        if duration_ms <= 0 or abs(end - start) < 1e-4:
            volume.SetMasterVolume(end, None)
            return
        steps = max(1, int(round(duration_ms / FADE_STEP_MS)))
        step_sleep = (duration_ms / 1000.0) / steps
        for step in range(1, steps + 1):
            value = start + (end - start) * (step / steps)
            volume.SetMasterVolume(max(0.0, min(1.0, value)), None)
            if step < steps and step_sleep > 0:
                self._sleep(step_sleep)

    def _fail(self, exc: BaseException) -> None:
        if not self._error_logged:
            self._error_logged = True
            log.warning("[ducking] pycaw ducking disabled after error: %s", exc)
        self._disabled = True
        self._set_inactive()

    def _emit_change(self, active: bool, app: str | None) -> None:
        state = (bool(active), app if active else None)
        if state == self._last_emitted:
            return
        self._last_emitted = state
        callback = self.on_change
        if callback is None:
            return
        try:
            callback(state[0], state[1])
        except Exception:  # pragma: no cover - defensive
            log.exception("[ducking] on_change callback failed")


def make_ducker(
    mode: str,
    enabled: bool = True,
    *,
    level: float = DUCKING_LEVEL,
    fade_down_ms: int = DUCKING_FADE_MS,
    fade_up_ms: int | None = None,
) -> Any:
    """Return a PycawDucker when mode == 'pycaw' and enabled, else NullDucker."""
    if enabled and str(mode).strip().lower() == "pycaw":
        return PycawDucker(level=level, fade_down_ms=fade_down_ms, fade_up_ms=fade_up_ms)
    return NullDucker()
