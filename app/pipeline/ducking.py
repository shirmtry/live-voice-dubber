"""Optional ducking of source app audio during TTS playback (pycaw).

Used only as a fallback when the user cannot route TTS to a different output
device. Every COM call is wrapped in try/except and is non-fatal.
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Any

from app.constants import DUCKING_LEVEL

log = logging.getLogger(__name__)


class NullDucker:
    """No-op ducker (DUCKING_MODE=none or ducking disabled)."""

    enabled = False

    def duck(self) -> None:
        return None

    def restore(self) -> None:
        return None


class PycawDucker:
    """Lower all *other* audio sessions to ~20% during TTS playback, then restore."""

    enabled = True

    def __init__(self, level: float = DUCKING_LEVEL) -> None:
        self.level = max(0.0, min(1.0, float(level)))
        self._saved: list[tuple[Any, float]] = []
        self._own_pid = os.getpid()
        self._own_name = os.path.basename(sys.executable).lower()

    def _iter_foreign_sessions(self) -> list[Any]:
        from pycaw.pycaw import AudioUtilities  # lazy: Windows-only COM dependency

        result: list[Any] = []
        for session in AudioUtilities.GetAllSessions():
            try:
                proc = getattr(session, "Process", None)
                if proc is None:
                    continue  # system sounds / idle session
                if int(getattr(proc, "pid", -1)) == self._own_pid:
                    continue  # never duck our own TTS process
                name = str(getattr(proc, "name", "") or "").lower()
                if self._own_name and name == self._own_name:
                    continue
                result.append(session)
            except Exception as exc:  # noqa: BLE001 - per-session failures are non-fatal
                log.debug("Skipping audio session: %s", exc)
        return result

    def duck(self) -> None:
        if self._saved:
            return
        try:
            for session in self._iter_foreign_sessions():
                try:
                    volume = session.SimpleAudioVolume
                    if volume is None:
                        continue
                    current = float(volume.GetMasterVolume())
                    if current <= 0.0:
                        continue
                    target = min(current, self.level)
                    volume.SetMasterVolume(target, None)
                    self._saved.append((volume, current))
                except Exception as exc:  # noqa: BLE001
                    log.debug("Could not duck session: %s", exc)
            if self._saved:
                log.info("Ducked %d audio session(s) to %.0f%%", len(self._saved), self.level * 100)
        except Exception as exc:  # noqa: BLE001 - pycaw/COM problems must never break TTS
            log.warning("Ducking unavailable: %s", exc)
            self._saved.clear()

    def restore(self) -> None:
        saved, self._saved = self._saved, []
        for volume, previous in saved:
            try:
                volume.SetMasterVolume(previous, None)
            except Exception as exc:  # noqa: BLE001
                log.debug("Could not restore session volume: %s", exc)
        if saved:
            log.info("Restored %d audio session(s)", len(saved))


def make_ducker(mode: str, enabled: bool = True) -> Any:
    """Return a PycawDucker when mode == 'pycaw' and enabled, else NullDucker."""
    if enabled and str(mode).strip().lower() == "pycaw":
        return PycawDucker()
    return NullDucker()
