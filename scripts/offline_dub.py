#!/usr/bin/env python3
"""Offline dubbing CLI — YouTube URL (or local media) -> Vietnamese dub MP4.

Higher quality than the live mode: Whisper verbose_json segment timestamps,
translation of each segment, edge-tts synthesis, then ffmpeg mixing the dub
over the original audio (ducked) or replacing it completely.

Usage:
  python scripts/offline_dub.py <youtube_url_or_file> [--target vi] [--voice HoaiMy]
                                [--out output.mp4] [--replace-original] [--duck-level 0.15]
                                [--speed 1.0] [--source-lang auto]

Environment (.env): STT_BASE_URL / STT_API_KEY / STT_MODEL and
LLM_BASE_URL / LLM_API_KEY / LLM_MODEL are reused from the web app.

External tools: ffmpeg + ffprobe on PATH; yt-dlp (pip package) for URLs.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx  # noqa: E402
import numpy as np  # noqa: E402

from app.audio.vad import make_vad  # noqa: E402
from app.config import Settings  # noqa: E402
from app.constants import (  # noqa: E402
    TARGET_SAMPLE_RATE,
    language_name,
    normalize_lang,
    resolve_voice,
    speed_to_rate,
)
from app.pipeline.stt import encode_wav  # noqa: E402
from app.pipeline.translate import Translator  # noqa: E402

SAMPLE_RATE = TARGET_SAMPLE_RATE
DUB_SAMPLE_RATE = 48000
TRANSCRIBE_PIECE_SECONDS = 240.0
SEGMENT_MARGIN_S = 0.05
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class OfflineDubError(RuntimeError):
    """User-facing error for the offline dubbing script."""


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class DubLine:
    start: float
    text: str
    pcm: np.ndarray
    sample_rate: int
    duration_s: float


# --------------------------------------------------------------------------- pure helpers
def is_url(value: str) -> bool:
    text = (value or "").strip()
    return bool(re.match(r"^https?://", text, re.IGNORECASE)) or "youtube.com/" in text or "youtu.be/" in text


def format_duration(seconds: float) -> str:
    """522 -> '8:42'; 3723 -> '1:02:03'."""
    total = max(0, int(round(float(seconds or 0.0))))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_size(num_bytes: int) -> str:
    return f"{max(0, int(num_bytes)) / (1024 * 1024):.1f} MB"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="offline_dub.py",
        description="Offline dubbing: YouTube URL or local media -> translated dub MP4.",
    )
    parser.add_argument("input", help="YouTube URL or path to a local audio/video file")
    parser.add_argument("--target", default="vi", help="Target language code (default: vi)")
    parser.add_argument("--voice", default="HoaiMy", help="Voice: HoaiMy, NamMinh or a full edge-tts voice id")
    parser.add_argument("--out", default="output.mp4", help="Output MP4 path (default: output.mp4)")
    parser.add_argument(
        "--replace-original",
        action="store_true",
        help="Replace the original audio completely (default: mix the dub over the original ducked to --duck-level)",
    )
    parser.add_argument("--duck-level", type=float, default=0.15, help="Original-audio volume when mixing (default 0.15)")
    parser.add_argument("--speed", type=float, default=1.0, help="TTS speed multiplier (default 1.0)")
    parser.add_argument("--source-lang", default="auto", help="Source language hint (default: auto detect)")
    return parser.parse_args(argv)


def resolve_voice_name(value: str, settings: Settings) -> str:
    return resolve_voice(value, settings.tts_voice_female, settings.tts_voice_male)


def build_dub_track(
    lines: Sequence[DubLine],
    total_duration_s: float,
    sample_rate: int = DUB_SAMPLE_RATE,
    margin_s: float = SEGMENT_MARGIN_S,
) -> tuple[np.ndarray, float]:
    """Place TTS lines at their segment timestamps without overlapping each other.

    Returns ``(mono float32 track, end_seconds)``. The track is at least
    ``total_duration_s`` long (padded with silence) so it lines up with the video.
    """
    from app.audio.resample import resample_mono

    placed: list[tuple[int, np.ndarray]] = []
    cursor = 0.0
    for line in sorted(lines, key=lambda item: item.start):
        pcm = np.asarray(line.pcm, dtype=np.float32)
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=1).astype(np.float32)
        if pcm.size == 0:
            continue
        if int(line.sample_rate) != int(sample_rate):
            pcm = resample_mono(pcm, int(line.sample_rate), int(sample_rate))
        start_s = max(float(line.start), cursor)
        start_idx = max(0, int(round(start_s * sample_rate)))
        placed.append((start_idx, pcm))
        cursor = start_s + pcm.size / float(sample_rate) + max(0.0, margin_s)

    end_s = max([float(total_duration_s or 0.0)] + [idx / float(sample_rate) + pcm.size / float(sample_rate) for idx, pcm in placed])
    total_samples = max(1, int(round(end_s * sample_rate)))
    track = np.zeros(total_samples, dtype=np.float32)
    for idx, pcm in placed:
        end_idx = min(track.size, idx + pcm.size)
        if end_idx > idx:
            track[idx:end_idx] += pcm[: end_idx - idx]
    np.clip(track, -1.0, 1.0, out=track)
    return track, end_s


def write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    pcm = np.round(np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def read_wav_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if width != 2:
        raise OfflineDubError(f"Expected 16-bit PCM WAV, got sample width {width}")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        usable = (data.size // channels) * channels
        data = data[:usable].reshape(-1, channels).mean(axis=1).astype(np.float32)
    if rate != SAMPLE_RATE:
        from app.audio.resample import resample_mono

        data = resample_mono(data, rate, SAMPLE_RATE)
    return data.astype(np.float32)


def build_mux_command(
    ffmpeg: str,
    media: Path,
    dub_wav: Path,
    out: Path,
    *,
    replace_original: bool,
    duck_level: float = 0.15,
    video_copy: bool = True,
) -> list[str]:
    """ffmpeg command: dub-only audio track, or dub mixed over the ducked original."""
    base = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(media), "-i", str(dub_wav)]
    if video_copy:
        video_args = ["-map", "0:v:0?", "-c:v", "copy"]
    else:
        video_args = ["-map", "0:v:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
    tail: list[str] = []
    if not replace_original:
        level = max(0.0, min(1.0, float(duck_level)))
        tail += [
            "-filter_complex",
            f"[0:a]volume={level:.3f}[bg];[bg][1:a]amix=inputs=2:duration=longest:normalize=0[a]",
        ]
    tail += video_args
    tail += ["-map", "1:a:0" if replace_original else "[a]"]
    tail += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(out)]
    return base + tail


# --------------------------------------------------------------------------- external tools
def require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise OfflineDubError(
            f"'{name}' was not found on PATH. Install FFmpeg (https://ffmpeg.org/download.html) and reopen the terminal."
        )
    return path


def run_cmd(cmd: Sequence[str], what: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(cmd), check=True, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
    except FileNotFoundError as exc:
        raise OfflineDubError(f"{what}: command not found: {cmd[0]}") from exc
    except subprocess.CalledProcessError as exc:
        tail = (exc.stderr or exc.stdout or "").strip().splitlines()[-8:]
        raise OfflineDubError(f"{what} failed (exit {exc.returncode}): " + " | ".join(tail)) from exc


def ffprobe_duration(ffprobe: str, path: Path) -> float:
    try:
        result = run_cmd(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            what="ffprobe",
        )
        return float(result.stdout.strip().splitlines()[0])
    except Exception:
        return 0.0


def ffprobe_has_audio(ffprobe: str, path: Path) -> bool:
    try:
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except Exception:
        return False
    return result.returncode == 0 and bool(result.stdout.strip())


def download_media(url: str, workdir: Path) -> Path:
    """Download a YouTube (or other yt-dlp supported) URL as MP4 for dubbing."""
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise OfflineDubError("yt-dlp is not installed. Run: pip install -r requirements.txt") from exc
    options: dict[str, Any] = {
        "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=720]+bestaudio/best[ext=mp4]/best",
        "outtmpl": str(workdir / "source.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "restrictfilenames": True,
    }
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            ydl.extract_info(url, download=True)
    except Exception as exc:  # noqa: BLE001 - surface a concise message
        raise OfflineDubError(f"yt-dlp download failed: {exc}") from exc
    candidates = sorted(workdir.glob("source.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    finals = [
        p
        for p in candidates
        if not re.search(r"\.f\d+\.", p.name) and not p.name.endswith((".part", ".ytdl"))
    ]
    chosen = (finals or candidates)
    if not chosen:
        raise OfflineDubError("yt-dlp finished but no downloaded file was found.")
    return chosen[0]


def extract_audio_16k(ffmpeg: str, media: Path, wav_path: Path) -> None:
    run_cmd(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(media),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ],
        what="ffmpeg audio extraction",
    )


# --------------------------------------------------------------------------- transcription
def _stt_headers(settings: Settings) -> dict[str, str]:
    return {"Authorization": f"Bearer {settings.stt_api_key}"} if settings.stt_api_key else {}


def _stt_form(settings: Settings, response_format: str, source_lang: str) -> dict[str, str]:
    form = {"model": settings.stt_model, "response_format": response_format}
    lang = normalize_lang(source_lang)
    if lang and lang != "auto":
        form["language"] = lang
    return form


def _post_audio(
    client: httpx.Client,
    settings: Settings,
    wav_bytes: bytes,
    filename: str,
    response_format: str,
    source_lang: str,
    *,
    allow_format_fallback: bool = False,
) -> httpx.Response | None:
    """POST one WAV to the STT endpoint; retries once on 429/5xx.

    Returns None when ``allow_format_fallback`` is set and the provider rejects
    the requested response format (HTTP 400/422), so the caller can fall back
    to VAD-segmented ``json`` requests.
    """
    url = f"{settings.stt_base_url}/audio/transcriptions"
    data = _stt_form(settings, response_format, source_lang)
    headers = _stt_headers(settings)
    last_response: httpx.Response | None = None
    for attempt in (1, 2):
        try:
            response = client.post(url, headers=headers, data=data, files={"file": (filename, wav_bytes, "audio/wav")})
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt == 1:
                time.sleep(0.5)
                continue
            raise OfflineDubError(f"STT request error: {exc}") from exc
        if response.status_code == 200:
            return response
        if allow_format_fallback and response.status_code in (400, 422):
            return None
        if response.status_code in _RETRYABLE_STATUS and attempt == 1:
            last_response = response
            time.sleep(0.5)
            continue
        if response.status_code == 413:
            raise OfflineDubError(f"STT rejected the audio as too large (HTTP 413): {response.text[:200]}")
        raise OfflineDubError(f"STT failed (HTTP {response.status_code}): {response.text[:300]}")
    raise OfflineDubError(f"STT failed (HTTP {last_response.status_code if last_response else '?'})")


def _parse_segments(payload: dict[str, Any], piece_duration_s: float) -> list[Segment]:
    segments: list[Segment] = []
    raw_segments = payload.get("segments")
    if isinstance(raw_segments, list) and raw_segments:
        for item in raw_segments:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "") or "").strip()
            try:
                start = float(item.get("start", 0.0) or 0.0)
                end = float(item.get("end", start) or start)
            except (TypeError, ValueError):
                continue
            if len(text) >= 2:
                segments.append(Segment(start=max(0.0, start), end=max(end, start + 0.01), text=text))
        return segments
    text = str(payload.get("text") or "").strip()
    if len(text) >= 2:
        segments.append(Segment(0.0, piece_duration_s, text))
    return segments


def _transcribe_piece(
    client: httpx.Client,
    settings: Settings,
    piece: np.ndarray,
    source_lang: str,
) -> list[Segment] | None:
    """Transcribe one piece with verbose_json; None when the provider rejects verbose_json."""
    wav_bytes = encode_wav(piece, SAMPLE_RATE)
    response = _post_audio(
        client, settings, wav_bytes, "piece.wav", "verbose_json", source_lang, allow_format_fallback=True
    )
    if response is None:
        return None
    try:
        payload = response.json()
    except ValueError as exc:
        raise OfflineDubError("STT provider returned invalid JSON") from exc
    piece_duration = piece.size / float(SAMPLE_RATE)
    return _parse_segments(payload, piece_duration)


def _transcribe_piece_vad(
    client: httpx.Client,
    settings: Settings,
    piece: np.ndarray,
    source_lang: str,
) -> list[Segment]:
    """Fallback when verbose_json is unavailable: VAD-segment, then json per chunk."""
    vad = make_vad(
        {
            "sample_rate": SAMPLE_RATE,
            "silence_dbfs": settings.vad_silence_dbfs,
            "silence_ms": 400,
            "max_chunk_ms": 15000,
            "min_chunk_ms": 800,
            "smart_flush": True,
            "smart_grace_ms": 300,
            "smart_pause_dbfs": -35.0,
        }
    )
    chunks = vad.feed(piece) + vad.flush()
    segments: list[Segment] = []
    for chunk in chunks:
        wav_bytes = encode_wav(chunk.samples, SAMPLE_RATE)
        response = _post_audio(client, settings, wav_bytes, "chunk.wav", "json", source_lang)
        if response is None:  # pragma: no cover - allow_format_fallback is False here
            continue
        try:
            payload = response.json()
        except ValueError:
            continue
        text = str(payload.get("text") or "").strip()
        if len(text) >= 2:
            segments.append(Segment(chunk.start_s, chunk.end_s, text))
    return segments


def transcribe_audio(
    samples: np.ndarray,
    settings: Settings,
    source_lang: str = "auto",
    *,
    client: httpx.Client | None = None,
) -> list[Segment]:
    """Transcribe long audio in pieces, returning absolute-time segments."""
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        return []
    own_client = client is None
    http = client or httpx.Client(timeout=httpx.Timeout(180.0))
    piece_samples = int(TRANSCRIBE_PIECE_SECONDS * SAMPLE_RATE)
    segments: list[Segment] = []
    use_vad_fallback = False
    try:
        for start in range(0, samples.size, piece_samples):
            piece = samples[start : start + piece_samples]
            offset = start / float(SAMPLE_RATE)
            pieces: list[Segment] | None = None
            if not use_vad_fallback:
                pieces = _transcribe_piece(http, settings, piece, source_lang)
                if pieces is None:
                    print("      verbose_json not supported by the STT provider — falling back to VAD segments")
                    use_vad_fallback = True
            if pieces is None:
                pieces = _transcribe_piece_vad(http, settings, piece, source_lang)
            for seg in pieces:
                segments.append(Segment(start=seg.start + offset, end=seg.end + offset, text=seg.text))
    finally:
        if own_client:
            http.close()
    return segments


# --------------------------------------------------------------------------- translation / TTS
async def translate_segments(
    segments: Sequence[Segment],
    settings: Settings,
    target_lang: str,
    concurrency: int = 3,
) -> list[Segment]:
    """Translate every segment with the same LLM client/settings as the live app."""
    if not segments:
        return []
    translator = Translator(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout=settings.llm_timeout_s,
    )
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def _one(segment: Segment) -> Segment:
        async with semaphore:
            translated = await translator.translate(segment.text, target_lang)
        translated = (translated or "").strip() or segment.text
        return Segment(start=segment.start, end=segment.end, text=translated)

    return list(await asyncio.gather(*(_one(seg) for seg in segments)))


async def _synthesize_audio(text: str, voice: str, rate_str: str) -> tuple[np.ndarray, int]:
    """edge-tts -> decoded float32 PCM (with one retry for flaky service connections)."""
    import edge_tts
    import soundfile as sf

    last_exc: Exception | None = None
    for attempt in (1, 2):
        try:
            communicate = edge_tts.Communicate(text, voice, rate=rate_str)
            buffer = io.BytesIO()
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    buffer.write(chunk["data"])
            audio_bytes = buffer.getvalue()
            if not audio_bytes:
                raise RuntimeError("edge-tts returned no audio")
            pcm, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
            return np.asarray(pcm, dtype=np.float32), int(sample_rate)
        except Exception as exc:  # noqa: BLE001 - retry once, then report
            last_exc = exc
            if attempt == 1:
                await asyncio.sleep(0.6)
    raise OfflineDubError(f"edge-tts synthesis failed: {last_exc}")


async def synthesize_segments(
    segments: Sequence[Segment],
    voice: str,
    rate: str = "+0%",
    concurrency: int = 3,
) -> list[DubLine]:
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def _one(segment: Segment) -> tuple[np.ndarray, int]:
        async with semaphore:
            return await _synthesize_audio(segment.text, voice, rate)

    results = list(await asyncio.gather(*(_one(seg) for seg in segments))) if segments else []
    lines: list[DubLine] = []
    for segment, (pcm, sample_rate) in zip(segments, results):
        duration_s = pcm.shape[0] / float(sample_rate) if sample_rate else 0.0
        lines.append(
            DubLine(start=segment.start, text=segment.text, pcm=pcm, sample_rate=sample_rate, duration_s=duration_s)
        )
    return lines


# --------------------------------------------------------------------------- mux
def mux_media(
    ffmpeg: str,
    ffprobe: str,
    media: Path,
    dub_wav: Path,
    out: Path,
    *,
    replace_original: bool,
    duck_level: float,
) -> None:
    mode_replace = bool(replace_original) or not ffprobe_has_audio(ffprobe, media)
    cmd = build_mux_command(
        ffmpeg, media, dub_wav, out, replace_original=mode_replace, duck_level=duck_level, video_copy=True
    )
    try:
        run_cmd(cmd, "ffmpeg mux")
    except OfflineDubError:
        # Some containers/codecs cannot be stream-copied into MP4 -> re-encode video as H.264.
        cmd = build_mux_command(
            ffmpeg, media, dub_wav, out, replace_original=mode_replace, duck_level=duck_level, video_copy=False
        )
        run_cmd(cmd, "ffmpeg mux (re-encode)")


# --------------------------------------------------------------------------- main
def run(
    args: argparse.Namespace,
    *,
    settings: Settings | None = None,
    ffmpeg: str | None = None,
    ffprobe: str | None = None,
    transcriber: Callable[[np.ndarray, Settings, str], list[Segment]] | None = None,
    translator: Callable[[Sequence[Segment], Settings, str], Any] | None = None,
    synthesizer: Callable[[Sequence[Segment], str, str], Any] | None = None,
) -> Path:
    """Run the full offline dubbing flow; returns the output path."""
    settings = settings or Settings()
    if not settings.stt_configured:
        raise OfflineDubError("STT_API_KEY is not configured. Copy .env.example to .env and add your keys.")
    if not settings.llm_configured:
        raise OfflineDubError("LLM_API_KEY is not configured. Copy .env.example to .env and add your keys.")

    ffmpeg = ffmpeg or require_tool("ffmpeg")
    ffprobe = ffprobe or require_tool("ffprobe")
    target_lang = normalize_lang(args.target) or "vi"
    voice = resolve_voice_name(args.voice, settings)
    rate_str = speed_to_rate(args.speed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    transcriber = transcriber or transcribe_audio
    translator = translator or (lambda segs, s, lang: asyncio.run(translate_segments(segs, s, lang)))
    synthesizer = synthesizer or (lambda segs, v, r: asyncio.run(synthesize_segments(segs, v, r)))

    with tempfile.TemporaryDirectory(prefix="lvd-offline-") as tmp:
        work = Path(tmp)
        if is_url(args.input):
            print(f"[0/5] Downloading {args.input} with yt-dlp ...")
            media = download_media(args.input, work)
        else:
            media = Path(args.input)
            if not media.is_file():
                raise OfflineDubError(f"Input file not found: {media}")
        duration = ffprobe_duration(ffprobe, media)

        audio_wav = work / "audio16k.wav"
        extract_audio_16k(ffmpeg, media, audio_wav)
        samples = read_wav_mono(audio_wav)

        print(
            f"[1/5] Transcribing {format_duration(duration or samples.size / SAMPLE_RATE)} of audio "
            f"with {settings.stt_model} ..."
        )
        segments = transcriber(samples, settings, args.source_lang)
        if not segments:
            raise OfflineDubError("No speech segments were transcribed — nothing to dub.")
        print(f"      {len(segments)} segment(s) detected")

        print(f"[2/5] Translating {len(segments)} segment(s) to {language_name(target_lang)} ...")
        translated = list(translator(segments, settings, target_lang))
        print(f"[3/5] Synthesizing speech with {voice} ({rate_str}) ...")
        lines = list(synthesizer(translated, voice, rate_str))

        print("[4/5] Building dub track ...")
        track, dub_end = build_dub_track(lines, duration, DUB_SAMPLE_RATE)
        dub_wav = work / "dub.wav"
        write_wav(dub_wav, track, DUB_SAMPLE_RATE)
        print(f"      {len(lines)} line(s), track length {format_duration(dub_end)}")

        mode_text = "replacing original audio" if args.replace_original else f"mixing over original at {args.duck_level:.0%}"
        print(f"[5/5] Muxing with ffmpeg ({mode_text}) ...")
        mux_media(
            ffmpeg, ffprobe, media, dub_wav, out, replace_original=args.replace_original, duck_level=args.duck_level
        )

    size = out.stat().st_size if out.exists() else 0
    out_duration = ffprobe_duration(ffprobe, out)
    print(f"Done: {out} ({format_size(size)}, {format_duration(out_duration)})")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args)
        return 0
    except OfflineDubError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Cancelled.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
