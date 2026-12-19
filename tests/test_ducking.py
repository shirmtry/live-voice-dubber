"""Tests for the improved pycaw ducking: source-app targeting, caching, fades, quiet failure."""
from __future__ import annotations

import logging
import time

import pytest

from app.pipeline.ducking import (
    NullDucker,
    PycawDucker,
    SessionInfo,
    display_app_name,
    make_ducker,
    select_target,
)


class FakeVolume:
    def __init__(self, value: float = 1.0) -> None:
        self.value = float(value)
        self.history: list[float] = []

    def GetMasterVolume(self) -> float:
        return self.value

    def SetMasterVolume(self, value: float, context=None) -> None:  # noqa: ANN001
        self.value = float(value)
        self.history.append(float(value))


class FakeProcess:
    def __init__(self, pid: int, name: str) -> None:
        self.pid = pid
        self._name = name

    def name(self) -> str:
        return self._name


class FakeSession:
    def __init__(self, pid: int, name: str) -> None:
        self.Process = FakeProcess(pid, name)
        self.SimpleAudioVolume = None


def make_info(
    pid: int,
    name: str,
    *,
    volume: float = 1.0,
    peak: float = 0.0,
    peak_ref: list[float] | None = None,
    volume_obj: FakeVolume | None = None,
) -> SessionInfo:
    session = FakeSession(pid, name)
    vol = volume_obj if volume_obj is not None else FakeVolume(volume)
    session.SimpleAudioVolume = vol
    peak_fn = (lambda ref=peak_ref: ref[0]) if peak_ref is not None else None
    return SessionInfo(
        session=session,
        volume=vol,
        pid=pid,
        name=name,
        display=display_app_name(name),
        volume_level=volume,
        peak=peak_ref[0] if peak_ref is not None else peak,
        peak_fn=peak_fn,
    )


def make_ducker_for(infos_source, *, level: float = 0.2, fade_down_ms: int = 100, fade_up_ms: int = 150, sleeps=None):
    changes: list[tuple[bool, str | None]] = []
    scans: list[int] = []
    sleeps = sleeps if sleeps is not None else []

    def scanner():
        scans.append(1)
        return list(infos_source())

    ducker = PycawDucker(
        level=level,
        fade_down_ms=fade_down_ms,
        fade_up_ms=fade_up_ms,
        on_change=lambda active, app: changes.append((active, app)),
        session_scanner=scanner,
        sleep=sleeps.append,
    )
    return ducker, changes, sleeps, scans


# --------------------------------------------------------------------------- selection
def test_display_app_name() -> None:
    assert display_app_name("chrome.exe") == "Chrome"
    assert display_app_name("msedge.exe") == "Msedge"
    assert display_app_name("Spotify") == "Spotify"
    assert display_app_name("") == "App"


def test_select_target_prefers_loudest_playing_session() -> None:
    chrome = make_info(100, "chrome.exe", volume=0.5, peak=0.42)
    edge = make_info(200, "msedge.exe", volume=1.0, peak=0.05)
    spotify = make_info(300, "Spotify.exe", volume=1.0, peak=0.0)
    chosen = select_target([edge, spotify, chrome])
    assert chosen is not None and chosen.name == "chrome.exe" and chosen.display == "Chrome"


def test_select_target_falls_back_to_loudest_volume_when_no_peaks() -> None:
    quiet = make_info(100, "chrome.exe", volume=0.2, peak=0.0)
    loud = make_info(200, "Spotify.exe", volume=0.9, peak=0.0)
    muted = make_info(300, "muted.exe", volume=0.0, peak=0.0)
    chosen = select_target([quiet, muted, loud])
    assert chosen is not None and chosen.name == "Spotify.exe"
    assert select_target([]) is None
    assert select_target([muted]) is None


# --------------------------------------------------------------------------- fades
def test_duck_fades_down_to_20_percent_and_restore_fades_back_up() -> None:
    vol = FakeVolume(1.0)
    other_vol = FakeVolume(1.0)
    sleeps: list[float] = []
    chrome = make_info(2001, "chrome.exe", volume=1.0, peak=0.4, volume_obj=vol)
    edge = make_info(2002, "msedge.exe", volume=1.0, peak=0.05, volume_obj=other_vol)
    ducker, changes, sleeps, scans = make_ducker_for(lambda: [chrome, edge], level=0.2, fade_down_ms=100, fade_up_ms=150, sleeps=sleeps)

    ducker.duck()
    assert ducker.wait_idle(3.0)
    assert vol.value == pytest.approx(0.2, abs=1e-6)
    assert ducker.active is True
    assert ducker.app_name == "Chrome"
    assert changes == [(True, "Chrome")]
    # 100 ms fade in 10 ms steps: 10 SetMasterVolume calls, 9 sleeps of 10 ms between them.
    assert len(vol.history) == 10
    assert vol.history[0] == pytest.approx(0.92, abs=1e-6)  # 1.0 + (0.2 - 1.0) * (1/10)
    assert vol.history[-1] == pytest.approx(0.2, abs=1e-6)
    assert len(sleeps) == 9
    assert all(abs(s - 0.01) < 1e-9 for s in sleeps)
    assert len(scans) == 1
    # Only the playing app (Chrome) is ducked, not the other session.
    assert other_vol.value == 1.0 and other_vol.history == []

    # Restore: 150 ms fade back up in 15 steps.
    sleeps.clear()
    vol.history.clear()
    ducker.restore()
    assert ducker.wait_idle(3.0)
    assert vol.value == pytest.approx(1.0, abs=1e-6)
    assert ducker.active is False and ducker.app_name is None
    assert changes == [(True, "Chrome"), (False, None)]
    assert len(vol.history) == 15
    assert vol.history[0] == pytest.approx(0.2 + (1.0 - 0.2) * (1 / 15), abs=1e-6)
    assert len(sleeps) == 14
    assert all(abs(s - 0.01) < 1e-9 for s in sleeps)
    ducker.close()


def test_does_not_raise_a_quiet_source_above_level() -> None:
    vol = FakeVolume(0.1)
    chrome = make_info(3001, "chrome.exe", volume=0.1, peak=0.2, volume_obj=vol)
    ducker, changes, sleeps, scans = make_ducker_for(lambda: [chrome], level=0.2, fade_down_ms=0, fade_up_ms=0)

    ducker.duck()
    assert ducker.wait_idle(2.0)
    assert vol.value == pytest.approx(0.1)  # min(level=0.2, original=0.1) -> stays at 0.1
    assert ducker.active is True
    ducker.restore()
    assert ducker.wait_idle(2.0)
    assert vol.value == pytest.approx(0.1)
    ducker.close()


def test_repeated_duck_keeps_original_volume_and_does_not_reemit() -> None:
    vol = FakeVolume(1.0)
    chrome = make_info(3101, "chrome.exe", volume=1.0, peak=0.3, volume_obj=vol)
    ducker, changes, sleeps, scans = make_ducker_for(lambda: [chrome], level=0.2, fade_down_ms=0, fade_up_ms=0)

    ducker.duck()
    assert ducker.wait_idle(2.0)
    assert vol.value == pytest.approx(0.2)
    ducker.duck()  # second utterance starts while still ducked
    assert ducker.wait_idle(2.0)
    assert vol.value == pytest.approx(0.2)
    assert changes == [(True, "Chrome")]  # no flicker

    ducker.restore()
    assert ducker.wait_idle(2.0)
    assert vol.value == pytest.approx(1.0)  # original 1.0 restored, not 0.2
    assert changes == [(True, "Chrome"), (False, None)]
    ducker.close()


# --------------------------------------------------------------------------- caching / switching
def test_session_pointer_is_cached_and_rescanned_when_it_goes_silent() -> None:
    chrome_vol = FakeVolume(1.0)
    chrome_peak = [0.4]
    chrome = make_info(4001, "chrome.exe", volume=1.0, peak_ref=chrome_peak, volume_obj=chrome_vol)
    sessions = [chrome]
    ducker, changes, sleeps, scans = make_ducker_for(lambda: sessions, level=0.2, fade_down_ms=0, fade_up_ms=0)

    ducker.duck()
    assert ducker.wait_idle(2.0)
    assert len(scans) == 1
    ducker.restore()
    assert ducker.wait_idle(2.0)
    assert len(scans) == 1

    # Cached pointer still playing -> reused without a new scan.
    ducker.duck()
    assert ducker.wait_idle(2.0)
    assert len(scans) == 1
    assert ducker.app_name == "Chrome"
    ducker.restore()
    assert ducker.wait_idle(2.0)

    # Chrome goes silent; Edge starts playing -> rescan picks the new source app.
    chrome_peak[0] = 0.0
    edge_vol = FakeVolume(0.9)
    edge = make_info(4002, "msedge.exe", volume=0.9, peak=0.5, volume_obj=edge_vol)
    sessions.append(edge)
    ducker.duck()
    assert ducker.wait_idle(2.0)
    assert len(scans) == 2
    assert ducker.app_name == "Msedge"
    assert edge_vol.value == pytest.approx(0.2)  # min(level 0.2, original 0.9)
    assert chrome_vol.value == pytest.approx(1.0)  # untouched (was already restored)
    assert changes[-1] == (True, "Msedge")

    ducker.restore()
    assert ducker.wait_idle(2.0)
    assert edge_vol.value == pytest.approx(0.9)
    assert changes[-1] == (False, None)
    ducker.close()


def test_no_playing_session_is_a_quiet_noop() -> None:
    silent = make_info(5001, "chrome.exe", volume=0.0, peak=0.0)
    ducker, changes, sleeps, scans = make_ducker_for(lambda: [silent], level=0.2, fade_down_ms=0, fade_up_ms=0)

    ducker.duck()
    assert ducker.wait_idle(2.0)
    assert ducker.active is False
    assert ducker._disabled is False
    assert changes == []
    assert silent.volume.value == 0.0 and silent.volume.history == []
    assert len(scans) == 1
    ducker.close()


# --------------------------------------------------------------------------- failure handling
def test_pycaw_errors_log_once_and_disable_silently(caplog) -> None:
    caplog.set_level(logging.WARNING, logger="app.pipeline.ducking")
    calls: list[int] = []

    def broken_scanner():
        calls.append(1)
        raise RuntimeError("COM exploded")

    changes: list[tuple[bool, str | None]] = []
    ducker = PycawDucker(
        on_change=lambda active, app: changes.append((active, app)),
        session_scanner=broken_scanner,
        sleep=lambda s: None,
    )
    ducker.duck()
    assert ducker.wait_idle(2.0)
    assert ducker._disabled is True
    assert ducker.active is False
    assert changes == []  # failed first duck does not emit a bogus badge event

    # Further calls are ignored: no more scans, no error spam.
    ducker.duck()
    ducker.restore()
    time.sleep(0.05)
    assert len(calls) == 1
    warnings = [r for r in caplog.records if "disabled after error" in r.getMessage()]
    assert len(warnings) == 1
    assert "COM exploded" in warnings[0].getMessage()
    ducker.close()


def test_restore_failure_also_disables_once(caplog) -> None:
    caplog.set_level(logging.WARNING, logger="app.pipeline.ducking")

    class BrokenRestoreVolume(FakeVolume):
        def __init__(self) -> None:
            super().__init__(1.0)
            self.fail = False

        def SetMasterVolume(self, value: float, context=None) -> None:  # noqa: ANN001
            if self.fail:
                raise RuntimeError("device removed")
            super().SetMasterVolume(value, context)

    vol = BrokenRestoreVolume()
    chrome = make_info(6001, "chrome.exe", volume=1.0, peak=0.3, volume_obj=vol)
    ducker, changes, sleeps, scans = make_ducker_for(lambda: [chrome], level=0.2, fade_down_ms=0, fade_up_ms=0)
    ducker.duck()
    assert ducker.wait_idle(2.0)
    assert vol.value == pytest.approx(0.2)
    vol.fail = True
    ducker.restore()
    assert ducker.wait_idle(2.0)
    assert ducker._disabled is True
    assert ducker.active is False
    assert changes == [(True, "Chrome"), (False, None)]
    ducker.restore()
    time.sleep(0.05)
    warnings = [r for r in caplog.records if "disabled after error" in r.getMessage()]
    assert len(warnings) == 1
    ducker.close()


def test_close_restores_immediately_and_stops_worker_thread() -> None:
    import threading

    vol = FakeVolume(1.0)
    chrome = make_info(7001, "chrome.exe", volume=1.0, peak=0.3, volume_obj=vol)
    ducker, changes, sleeps, scans = make_ducker_for(lambda: [chrome], level=0.2, fade_down_ms=0, fade_up_ms=0)
    ducker.duck()
    assert ducker.wait_idle(2.0)
    assert vol.value == pytest.approx(0.2)
    assert any(t.name == "lvd-ducking" for t in threading.enumerate())
    ducker.close()
    assert vol.value == pytest.approx(1.0)  # restored without waiting for a restore() call
    assert not any(t.name == "lvd-ducking" for t in threading.enumerate())
    assert changes[-1] == (False, None)
    # After close, calls are ignored (worker is not restarted).
    ducker.duck()
    assert ducker._worker is None


def test_make_ducker_and_null_ducker() -> None:
    assert isinstance(make_ducker("none", True), NullDucker)
    assert isinstance(make_ducker("pycaw", False), NullDucker)
    pycaw = make_ducker("pycaw", True, level=0.3, fade_down_ms=120)
    assert isinstance(pycaw, PycawDucker)
    assert pycaw.level == 0.3 and pycaw.fade_down_ms == 120 and pycaw.fade_up_ms == 180
    pycaw.close()

    null = NullDucker()
    null.duck()
    null.restore()
    null.close()
    assert null.active is False and null.app_name is None and null.enabled is False
