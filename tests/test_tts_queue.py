"""Tests for TTS queue semantics: drop-oldest, interrupt mode, ducking, error isolation."""
from __future__ import annotations

import asyncio

import numpy as np

from app.pipeline.tts import TTSPlayer


def build_player(
    *,
    interrupt_mode: bool = True,
    queue_max: int = 2,
    play_duration: float = 0.12,
    synth_delays: dict[str, float] | None = None,
    ducker=None,
):
    events: dict = {"started": asyncio.Event(), "log": [], "errors": []}

    async def synthesize(text: str) -> tuple[np.ndarray, int]:
        delay = (synth_delays or {}).get(text, 0.0)
        if delay:
            await asyncio.sleep(delay)
        if text == "BAD":
            raise RuntimeError("edge-tts failed")
        return np.zeros((240, 1), dtype=np.float32), 24000

    async def play(pcm: np.ndarray, sample_rate: int, interrupt: asyncio.Event) -> None:
        events["started"].set()
        events["log"].append("play")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + play_duration
        while loop.time() < deadline:
            if interrupt.is_set():
                return
            await asyncio.sleep(0.004)

    player = TTSPlayer(
        voice="vi-VN-HoaiMyNeural",
        rate="+0%",
        device_index=None,
        queue_max=queue_max,
        interrupt_mode=interrupt_mode,
        ducker=ducker,
        synthesize=synthesize,
        play=play,
        on_error=events["errors"].append,
    )
    return player, events


def test_interrupt_mode_stops_current_tts_and_plays_newest() -> None:
    async def scenario() -> tuple[TTSPlayer, dict]:
        player, events = build_player(interrupt_mode=True, play_duration=0.15)
        await player.start()
        player.submit("OLD")
        await asyncio.wait_for(events["started"].wait(), timeout=1.0)
        await asyncio.sleep(0.02)  # OLD is mid-playback
        player.submit("NEW")
        assert await player.wait_idle(timeout=3.0)
        await player.stop()
        return player, events

    player, _ = asyncio.run(scenario())
    assert player.played == ["NEW"]
    assert player.interrupted_count >= 1


def test_interrupt_mode_cancels_inflight_synthesis() -> None:
    async def scenario() -> TTSPlayer:
        player, _events = build_player(
            interrupt_mode=True,
            play_duration=0.02,
            synth_delays={"SLOW": 0.6, "FAST": 0.0},
        )
        await player.start()
        player.submit("SLOW")
        await asyncio.sleep(0.05)  # SLOW is still being synthesized
        player.submit("FAST")
        assert await player.wait_idle(timeout=3.0)
        await player.stop()
        return player

    player = asyncio.run(scenario())
    assert player.played == ["FAST"]


def test_sequential_mode_drops_oldest_when_queue_overflows() -> None:
    async def scenario() -> TTSPlayer:
        player, events = build_player(interrupt_mode=False, queue_max=2, play_duration=0.10)
        await player.start()
        player.submit("A")
        await asyncio.wait_for(events["started"].wait(), timeout=1.0)  # A is playing
        player.submit("B")
        player.submit("C")
        player.submit("D")  # waiting [B, C] is full -> B is dropped, waiting [C, D]
        player.submit("E")  # waiting [C, D] is full -> C is dropped, waiting [D, E]
        assert await player.wait_idle(timeout=5.0)
        await player.stop()
        return player

    player = asyncio.run(scenario())
    assert player.played == ["A", "D", "E"]
    assert player.dropped == ["B", "C"]
    assert player.submitted_count == 5


def test_sequential_mode_plays_in_order_without_overflow() -> None:
    async def scenario() -> TTSPlayer:
        player, events = build_player(interrupt_mode=False, queue_max=2, play_duration=0.04)
        await player.start()
        player.submit("one")
        await asyncio.wait_for(events["started"].wait(), timeout=1.0)
        player.submit("two")
        player.submit("three")
        assert await player.wait_idle(timeout=3.0)
        await player.stop()
        return player

    player = asyncio.run(scenario())
    assert player.played == ["one", "two", "three"]
    assert player.dropped == []


def test_ducking_wraps_playback_and_restores() -> None:
    class RecordingDucker:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def duck(self) -> None:
            self.calls.append("duck")

        def restore(self) -> None:
            self.calls.append("restore")

    async def scenario() -> tuple[TTSPlayer, dict, RecordingDucker]:
        ducker = RecordingDucker()
        player, events = build_player(interrupt_mode=True, play_duration=0.03, ducker=ducker)
        events["log"].clear()
        ducker.calls.clear()

        # Record ordering relative to playback.
        original_play = player._play_fn

        async def tracking_play(pcm, sr, interrupt):
            ducker.calls.append("play")
            await original_play(pcm, sr, interrupt)

        player._play_fn = tracking_play
        await player.start()
        player.submit("dub me")
        assert await player.wait_idle(timeout=2.0)
        await player.stop()
        return player, events, ducker

    player, _events, ducker = asyncio.run(scenario())
    assert player.played == ["dub me"]
    assert ducker.calls == ["duck", "play", "restore"]


def test_ducker_errors_are_non_fatal() -> None:
    class BrokenDucker:
        def duck(self) -> None:
            raise RuntimeError("pycaw failed")

        def restore(self) -> None:
            raise RuntimeError("pycaw failed again")

    async def scenario() -> TTSPlayer:
        player, _ = build_player(play_duration=0.02, ducker=BrokenDucker())
        await player.start()
        player.submit("still works")
        assert await player.wait_idle(timeout=2.0)
        await player.stop()
        return player

    player = asyncio.run(scenario())
    assert player.played == ["still works"]


def test_tts_failure_is_reported_and_does_not_block_next_utterance() -> None:
    async def scenario() -> tuple[TTSPlayer, dict]:
        player, events = build_player(interrupt_mode=False, queue_max=2, play_duration=0.02)
        await player.start()
        player.submit("BAD")
        player.submit("GOOD")
        assert await player.wait_idle(timeout=3.0)
        await player.stop()
        return player, events

    player, events = asyncio.run(scenario())
    assert player.played == ["GOOD"]
    assert player.error_count == 1
    assert len(events["errors"]) == 1
    assert "edge-tts failed" in events["errors"][0]


def test_stop_cancels_current_and_clears_queue() -> None:
    async def scenario() -> tuple[TTSPlayer, dict]:
        player, events = build_player(interrupt_mode=False, queue_max=2, play_duration=1.0)
        await player.start()
        player.submit("A")
        await asyncio.wait_for(events["started"].wait(), timeout=1.0)
        player.submit("B")
        player.submit("C")
        await player.stop()
        idle = await player.wait_idle(timeout=1.0)
        assert idle
        assert player._worker is None
        return player, events

    player, _ = asyncio.run(scenario())
    assert player.played == []  # A was interrupted, B/C were never played


def test_blank_utterances_are_ignored() -> None:
    async def scenario() -> TTSPlayer:
        player, _ = build_player()
        await player.start()
        player.submit("")
        player.submit("   \n ")
        await asyncio.sleep(0.02)
        assert await player.wait_idle(timeout=1.0)
        return player

    player = asyncio.run(scenario())
    assert player.submitted_count == 0
    assert player.played == []
    assert player._worker is None
