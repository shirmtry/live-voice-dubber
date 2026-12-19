"""Transcript export renderers (.txt bilingual / .srt translated / .json full)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Iterable

FORMATS: dict[str, dict[str, str]] = {
    "txt": {"extension": "txt", "media_type": "text/plain; charset=utf-8"},
    "srt": {"extension": "srt", "media_type": "application/x-subrip; charset=utf-8"},
    "json": {"extension": "json", "media_type": "application/json; charset=utf-8"},
}


def format_clock(ts: float) -> str:
    """Local wall-clock ``HH:MM:SS`` for a POSIX timestamp."""
    return datetime.fromtimestamp(float(ts)).strftime("%H:%M:%S")


def format_srt_time(ts: float) -> str:
    """Local ``HH:MM:SS,mmm`` SRT timestamp for a POSIX timestamp."""
    dt = datetime.fromtimestamp(float(ts))
    millis = int(dt.microsecond / 1000)
    return f"{dt.strftime('%H:%M:%S')},{millis:03d}"


def render_txt(records: Iterable[dict[str, Any]]) -> str:
    """Bilingual transcript: each entry shows original and translated lines."""
    lines: list[str] = []
    for record in records:
        clock = format_clock(record.get("start_ts", 0.0))
        src = record.get("lang_src", "?")
        tgt = record.get("lang_tgt", "?")
        lines.append(f"[{clock}] [{src}] {record.get('original', '')}")
        lines.append(f"[{clock}] [{tgt}] {record.get('translated', '')}")
        lines.append("")
    return "\n".join(lines) + ("\n" if lines else "")


def render_srt(records: Iterable[dict[str, Any]]) -> str:
    """Translated-only SRT with timestamps derived from each chunk's ``start_ts``."""
    blocks: list[str] = []
    for index, record in enumerate(records, start=1):
        start = float(record.get("start_ts", 0.0))
        duration_s = max(0.0, float(record.get("duration_ms", 0) or 0) / 1000.0)
        end = start + duration_s
        if end <= start:
            end = start + 0.5
        text = str(record.get("translated", "") or "").strip()
        blocks.append(f"{index}\n{format_srt_time(start)} --> {format_srt_time(end)}\n{text}\n")
    return "\n".join(blocks)


def render_json(records: Iterable[dict[str, Any]]) -> str:
    """Full metadata export."""
    items = list(records)
    payload = {
        "app": "live-voice-dubber",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "count": len(items),
        "subtitles": items,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def export_transcript(records: Iterable[dict[str, Any]], fmt: str) -> tuple[str, str, str]:
    """Return ``(content, filename, media_type)`` for the requested format."""
    key = (fmt or "").strip().lower()
    if key not in FORMATS:
        raise ValueError(f"Unsupported export format: {fmt!r} (expected txt, srt or json)")
    items = list(records)
    if key == "txt":
        content = render_txt(items)
    elif key == "srt":
        content = render_srt(items)
    else:
        content = render_json(items)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = FORMATS[key]
    return content, f"live-voice-dubber-{stamp}.{meta['extension']}", meta["media_type"]
