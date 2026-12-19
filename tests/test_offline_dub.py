"""Tests for scripts/offline_dub.py helpers and (when ffmpeg exists) the full mux flow."""
from __future__ import annotations

import shutil
import subprocess

import httpx
import numpy as np
import pytest

from app.config import Settings
from scripts import offline_dub as od


# --------------------------------------------------------------------------- pure helpers
def test_format_duration() -> None:
    assert od.format_duration(0) == "0:00"
    assert od.format_duration(522) == "8:42"
    assert od.format_duration(59.6) == "1:00"
    assert od.format_duration(3600) == "1:00:00"
    assert od.format_duration(3723) == "1:02:03"


def test_format_size() -> None:
    assert od.format_size(0) == "0.0 MB"
    assert od.format_size(int(12.3 * 1024 * 1024)) == "12.3 MB"


def test_is_url() -> None:
    assert od.is_url("https://www.youtube.com/watch?v=abc123")
    assert od.is_url("https://youtu.be/abc123")
    assert od.is_url("youtube.com/watch?v=abc123")
    assert not od.is_url(r"C:\videos\clip.mp4")
    assert not od.is_url("clip.mp4")


def test_parse_args_defaults_and_overrides() -> None:
    args = od.parse_args(["https://youtu.be/abc123"])
    assert args.input == "https://youtu.be/abc123"
    assert args.target == "vi"
    assert args.voice == "HoaiMy"
    assert args.out == "output.mp4"
    assert args.replace_original is False
    assert args.duck_level == 0.15
    assert args.speed == 1.0
    assert args.source_lang == "auto"

    args = od.parse_args(
        [
            "clip.mp4",
            "--target",
            "en",
            "--voice",
            "NamMinh",
            "--out",
            "dub.mp4",
            "--replace-original",
            "--duck-level",
            "0.2",
            "--speed",
            "1.15",
            "--source-lang",
            "en",
        ]
    )
    assert args.target == "en" and args.voice == "NamMinh" and args.out == "dub.mp4"
    assert args.replace_original is True and args.duck_level == 0.2
    assert args.speed == 1.15 and args.source_lang == "en"


def test_resolve_voice_aliases() -> None:
    settings = Settings(_env_file=None)
    assert od.resolve_voice_name("HoaiMy", settings) == "vi-VN-HoaiMyNeural"
    assert od.resolve_voice_name("hoaimy", settings) == "vi-VN-HoaiMyNeural"
    assert od.resolve_voice_name("NamMinh", settings) == "vi-VN-NamMinhNeural"
    assert od.resolve_voice_name("vi-VN-CustomNeural", settings) == "vi-VN-CustomNeural"


def test_parse_segments_from_verbose_json() -> None:
    payload = {
        "text": "Hello world. Second sentence.",
        "segments": [
            {"start": 0.0, "end": 1.2, "text": " Hello world."},
            {"start": 1.3, "end": 2.0, "text": " Second sentence."},
            {"start": 2.1, "end": 2.2, "text": "   "},
        ],
    }
    segments = od._parse_segments(payload, 3.0)
    assert [(s.start, s.end, s.text) for s in segments] == [
        (0.0, 1.2, "Hello world."),
        (1.3, 2.0, "Second sentence."),
    ]
    # No segments list -> single segment spanning the piece.
    single = od._parse_segments({"text": "Only text"}, 2.5)
    assert len(single) == 1 and single[0].start == 0.0 and single[0].end == 2.5 and single[0].text == "Only text"
    assert od._parse_segments({"text": ""}, 2.5) == []


# --------------------------------------------------------------------------- dub track / wav
def test_build_dub_track_places_segments_without_overlap() -> None:
    sr = 8000

    def line(start: float, duration: float, freq: float) -> od.DubLine:
        t = np.arange(int(sr * duration)) / sr
        pcm = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        return od.DubLine(start=start, text="x", pcm=pcm, sample_rate=sr, duration_s=duration)

    lines = [
        line(1.0, 0.5, 440.0),
        line(2.0, 0.4, 660.0),
        line(2.2, 0.3, 880.0),  # overlaps the tail of the second line -> shifted to 2.45 s
    ]
    track, end_s = od.build_dub_track(lines, total_duration_s=3.0, sample_rate=sr, margin_s=0.05)

    assert track.dtype == np.float32
    assert track.shape == (int(3.0 * sr),)
    assert end_s == pytest.approx(3.0)

    def peak(a: float, b: float) -> float:
        return float(np.max(np.abs(track[int(a * sr) : int(b * sr)])))

    assert peak(0.0, 0.99) == 0.0
    assert peak(1.0, 1.5) > 0.2  # first line at 1.0 s
    assert peak(1.55, 1.99) == 0.0
    assert peak(2.0, 2.4) > 0.2  # second line at 2.0 s
    assert peak(2.40, 2.45) == 0.0  # 50 ms margin before the shifted line
    assert peak(2.45, 2.75) > 0.2  # third line shifted to max(2.2, 2.0+0.4+0.05)
    assert peak(2.8, 2.99) == 0.0


def test_build_dub_track_extends_beyond_video_duration() -> None:
    sr = 8000
    pcm = np.full(int(sr * 1.0), 0.2, dtype=np.float32)
    lines = [od.DubLine(start=5.0, text="late", pcm=pcm, sample_rate=sr, duration_s=1.0)]
    track, end_s = od.build_dub_track(lines, total_duration_s=4.0, sample_rate=sr, margin_s=0.05)
    assert end_s == pytest.approx(6.0)
    assert track.shape == (int(6.0 * sr),)
    assert float(np.max(track[: 5 * sr])) == 0.0
    assert float(np.max(track[5 * sr : 6 * sr])) == pytest.approx(0.2, abs=1e-4)


def test_build_dub_track_resamples_to_track_rate() -> None:
    lines = [
        od.DubLine(
            start=0.0,
            text="x",
            pcm=np.full((2400, 1), 0.1, dtype=np.float32),
            sample_rate=24000,
            duration_s=0.1,
        )
    ]
    track, _end = od.build_dub_track(lines, total_duration_s=0.2, sample_rate=48000, margin_s=0.05)
    assert track.shape == (int(0.2 * 48000),)
    assert track.dtype == np.float32 and track.ndim == 1
    assert abs(float(track[100])) > 0.05  # 0.1 s line resampled to 4800 samples @ 48 kHz
    assert float(np.max(np.abs(track[6000:]))) == 0.0


def test_write_and_read_wav_roundtrip(tmp_path) -> None:
    sr = 16000
    t = np.arange(sr // 4) / sr
    signal = (0.4 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    path = tmp_path / "tone.wav"
    od.write_wav(path, signal, sr)
    back = od.read_wav_mono(path)
    assert back.dtype == np.float32 and back.shape == signal.shape
    np.testing.assert_allclose(back, signal, atol=1e-3)


# --------------------------------------------------------------------------- ffmpeg commands
def test_build_mux_command_mix_and_replace_modes(tmp_path) -> None:
    media = tmp_path / "in.mp4"
    dub = tmp_path / "dub.wav"
    out = tmp_path / "out.mp4"

    mix = od.build_mux_command("ffmpeg", media, dub, out, replace_original=False, duck_level=0.15)
    assert mix[0] == "ffmpeg" and "-y" in mix
    assert "-filter_complex" in mix
    graph = mix[mix.index("-filter_complex") + 1]
    assert "[0:a]volume=0.150[bg]" in graph
    assert "amix=inputs=2" in graph and "normalize=0" in graph and "duration=longest" in graph
    assert "-c:v" in mix and mix[mix.index("-c:v") + 1] == "copy"
    assert "0:v:0?" in mix and "[a]" in mix
    assert "-c:a" in mix and mix[mix.index("-c:a") + 1] == "aac"
    assert mix[-1] == str(out)
    assert str(dub) in mix

    replace = od.build_mux_command("ffmpeg", media, dub, out, replace_original=True, video_copy=False)
    assert "-filter_complex" not in replace
    assert replace[replace.index("-c:v") + 1] == "libx264"
    assert "1:a:0" in replace and "[a]" not in replace


# --------------------------------------------------------------------------- transcription clients
def _settings() -> Settings:
    return Settings(
        _env_file=None,
        stt_api_key="test-key",
        llm_api_key="test-key",
        stt_base_url="https://stt.test/v1",
        stt_model="whisper-test",
    )


def test_transcribe_audio_uses_verbose_json_segments() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "text": "Hello. More.",
                "segments": [
                    {"start": 0.5, "end": 1.4, "text": " Hello."},
                    {"start": 1.5, "end": 2.2, "text": " More."},
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    samples = np.zeros(int(1.5 * 16000), dtype=np.float32)
    samples[1000:5000] = 0.2
    segments = od.transcribe_audio(samples, _settings(), "en", client=client)

    assert len(requests) == 1
    assert str(requests[0].url) == "https://stt.test/v1/audio/transcriptions"
    assert b"verbose_json" in requests[0].content
    assert b"\r\n\r\nen\r\n" in requests[0].content  # language hint forwarded
    assert [(s.start, s.end, s.text) for s in segments] == [(0.5, 1.4, "Hello."), (1.5, 2.2, "More.")]


def test_transcribe_audio_falls_back_to_vad_segmented_json() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if b"verbose_json" in request.content:
            return httpx.Response(400, json={"error": "response_format verbose_json is not supported"})
        return httpx.Response(200, json={"text": f"segment {len(requests)}"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    sr = 16000

    def tone(duration: float, freq: float) -> np.ndarray:
        t = np.arange(int(duration * sr)) / sr
        return (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)

    samples = np.concatenate(
        [tone(1.2, 440.0), np.zeros(int(0.6 * sr), np.float32), tone(1.2, 660.0), np.zeros(int(0.6 * sr), np.float32)]
    )
    segments = od.transcribe_audio(samples, _settings(), "auto", client=client)

    assert len(requests) == 3  # 1 rejected verbose_json attempt + 2 json VAD chunks
    assert b"verbose_json" in requests[0].content
    assert b"verbose_json" not in requests[1].content
    assert b"\r\n\r\njson\r\n" in requests[1].content  # response_format=json form field
    assert b'name="language"' not in requests[1].content  # auto -> language omitted
    assert len(segments) == 2
    assert (segments[0].start, segments[0].end) == (pytest.approx(0.0), pytest.approx(1.2))
    assert (segments[1].start, segments[1].end) == (pytest.approx(1.8), pytest.approx(3.0))
    assert segments[0].text == "segment 2" and segments[1].text == "segment 3"


# --------------------------------------------------------------------------- full flow (ffmpeg)
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe are not installed on PATH")
def test_run_end_to_end_with_fakes_and_real_ffmpeg(tmp_path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    assert ffmpeg and ffprobe
    media = tmp_path / "input.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=10:duration=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=48000:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(media),
        ],
        check=True,
        capture_output=True,
    )
    settings = Settings(_env_file=None, stt_api_key="test-key", llm_api_key="test-key")

    def fake_transcribe(samples, settings_, source_lang):
        assert samples.size > 1000  # 16 kHz mono audio extracted by ffmpeg
        return [od.Segment(0.3, 1.1, "Hello world"), od.Segment(1.5, 2.4, "Second line")]

    def fake_translate(segments, settings_, target_lang):
        assert target_lang == "vi"
        return [od.Segment(s.start, s.end, f"dịch {i + 1}") for i, s in enumerate(segments)]

    def fake_synth(segments, voice, rate):
        assert voice == "vi-VN-HoaiMyNeural"
        t = np.arange(int(48000 * 0.5)) / 48000
        pcm = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32).reshape(-1, 1)
        return [
            od.DubLine(start=s.start, text=s.text, pcm=pcm, sample_rate=48000, duration_s=0.5) for s in segments
        ]

    # Default: mix the dub over the original (ducked to 15%).
    out = tmp_path / "output.mp4"
    result = od.run(
        od.parse_args([str(media), "--out", str(out)]),
        settings=settings,
        transcriber=fake_transcribe,
        translator=fake_translate,
        synthesizer=fake_synth,
    )
    assert result == out and out.is_file() and out.stat().st_size > 5000
    assert od.ffprobe_duration(ffprobe, out) == pytest.approx(3.0, abs=0.35)
    assert od.ffprobe_has_audio(ffprobe, out) is True

    # --replace-original: dub-only audio track.
    out_replace = tmp_path / "output_replace.mp4"
    od.run(
        od.parse_args([str(media), "--out", str(out_replace), "--replace-original"]),
        settings=settings,
        transcriber=fake_transcribe,
        translator=fake_translate,
        synthesizer=fake_synth,
    )
    assert out_replace.is_file() and out_replace.stat().st_size > 5000
    assert od.ffprobe_duration(ffprobe, out_replace) == pytest.approx(3.0, abs=0.35)
    assert od.ffprobe_has_audio(ffprobe, out_replace) is True

    # Audio-only input file (no video stream) still produces a valid MP4.
    audio_only = tmp_path / "input.m4a"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:sample_rate=48000:duration=3",
            "-c:a",
            "aac",
            str(audio_only),
        ],
        check=True,
        capture_output=True,
    )
    out_audio = tmp_path / "output_audio.mp4"
    od.run(
        od.parse_args([str(audio_only), "--out", str(out_audio), "--duck-level", "0.1"]),
        settings=settings,
        transcriber=fake_transcribe,
        translator=fake_translate,
        synthesizer=fake_synth,
    )
    assert out_audio.is_file() and out_audio.stat().st_size > 5000
    assert od.ffprobe_has_audio(ffprobe, out_audio) is True
    assert od.ffprobe_duration(ffprobe, out_audio) == pytest.approx(3.0, abs=0.35)


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe are not installed on PATH")
def test_run_rejects_missing_keys(tmp_path) -> None:
    media = tmp_path / "whatever.mp4"
    args = od.parse_args([str(media), "--out", str(tmp_path / "out.mp4")])
    with pytest.raises(od.OfflineDubError, match="STT_API_KEY"):
        od.run(args, settings=Settings(_env_file=None, stt_api_key="", llm_api_key="k"))
    with pytest.raises(od.OfflineDubError, match="LLM_API_KEY"):
        od.run(args, settings=Settings(_env_file=None, stt_api_key="k", llm_api_key=""))
