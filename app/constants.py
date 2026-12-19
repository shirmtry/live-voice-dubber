"""Shared constants and small pure helpers (no third-party imports)."""
from __future__ import annotations

APP_NAME = "Live Voice Dubber"
APP_VERSION = "1.1.0"

# ---- Audio format constants ----
SOURCE_SAMPLE_RATE = 48000          # typical WASAPI loopback rate
TARGET_SAMPLE_RATE = 16000          # Whisper / VAD rate
CAPTURE_CHANNELS = 2                # typical WASAPI loopback channel count
CAPTURE_FRAMES_PER_BUFFER = 512     # frames per PyAudio callback
VAD_FRAME_MS = 20                   # VAD analysis frame
VAD_FRAME_SAMPLES = TARGET_SAMPLE_RATE * VAD_FRAME_MS // 1000  # 320 samples

# ---- Languages (ISO-639-1 codes) ----
LANGUAGES: list[tuple[str, str]] = [
    ("en", "English"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("zh", "Chinese"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
]
LANG_NAMES: dict[str, str] = dict(LANGUAGES)
SUPPORTED_SOURCE_LANGS: set[str] = {"auto", *LANG_NAMES}
SUPPORTED_TARGET_LANGS: set[str] = set(LANG_NAMES)
DEFAULT_SOURCE_LANG = "auto"
DEFAULT_TARGET_LANG = "vi"

SOURCE_LANGUAGES: list[dict[str, str]] = [
    {"code": "auto", "name": "Auto"},
    *[{"code": code, "name": name} for code, name in LANGUAGES],
]
TARGET_LANGUAGES: list[dict[str, str]] = [
    {"code": code, "name": name} for code, name in LANGUAGES
]

# ---- Messages (shared with the UI / tests) ----
FEEDBACK_LOOP_MESSAGE = (
    "⚠️ Capture and playback use the same device. Route TTS to headphones or a "
    "virtual cable to avoid a feedback loop."
)
UI_FEEDBACK_WARNING = (
    "⚠️ Feedback loop risk — route TTS to a different device."
)
DUCKING_UNAVAILABLE_MESSAGE = (
    "Ducking fallback requested, but DUCKING_MODE is not set to 'pycaw'. Route TTS "
    "to a different device or enable pycaw ducking in .env."
)

# ---- Fake capture (developer / demo mode) ----
FAKE_CAPTURE_INDEX = -1
FAKE_CAPTURE_NAME = "Fake Capture (WAV demo)"

# ---- Latency profiles (override VAD silence / max-chunk at runtime, no restart) ----
LATENCY_PROFILES: list[dict[str, object]] = [
    {
        "id": "balanced",
        "label": "Balanced",
        "description": "Default — waits for clear pauses, best accuracy",
        "vad_silence_ms": 500,
        "vad_max_chunk_ms": 4000,
    },
    {
        "id": "low-latency",
        "label": "Low-latency",
        "description": "Faster for continuous speech (~2 s behind the source)",
        "vad_silence_ms": 300,
        "vad_max_chunk_ms": 2500,
    },
    {
        "id": "ultra-low",
        "label": "Ultra-low",
        "description": "Fastest response — more chunks, highest API usage",
        "vad_silence_ms": 250,
        "vad_max_chunk_ms": 1800,
    },
]
LATENCY_PROFILE_IDS: set[str] = {str(p["id"]) for p in LATENCY_PROFILES}
DEFAULT_LATENCY_PROFILE = "balanced"


def get_latency_profile(profile_id: str | None) -> dict[str, object] | None:
    """Return the latency profile dict for ``profile_id`` (or None if unknown)."""
    key = (profile_id or "").strip().lower()
    for profile in LATENCY_PROFILES:
        if profile["id"] == key:
            return profile
    return None


# ---- YouTube Mode preset ----
YOUTUBE_MODE_SPEED = 1.15
YOUTUBE_MODE_LATENCY_PROFILE = "low-latency"
YOUTUBE_MODE_TOAST_CABLE = (
    "🎬 YouTube Mode active — audio routed via Virtual Cable, you will hear only Vietnamese"
)
YOUTUBE_MODE_TOAST_FALLBACK = (
    "YouTube Mode (no Virtual Cable) — English audio will duck to 20% while Vietnamese plays"
)
YOUTUBE_MODE_BANNER = "✅ Audio routed via Virtual Cable — you hear only Vietnamese"

# ---- TTS ----
MIN_SPEED = 0.8
MAX_SPEED = 1.5
DEFAULT_SPEED = 1.0
DUCKING_LEVEL = 0.2
DUCKING_FADE_MS = 100
DUCKING_RESTORE_FADE_FACTOR = 1.5  # 100 ms down -> 150 ms back up
SMART_FLUSH_GRACE_MS = 300
SMART_FLUSH_PAUSE_DBFS = -35.0


def normalize_lang(code: str | None) -> str | None:
    """Normalise a language tag to its ISO-639-1 base code ("vi-VN" -> "vi")."""
    if not code:
        return None
    base = code.strip().lower().replace("_", "-").split("-")[0]
    return base or None


def language_name(code: str) -> str:
    """Human-readable English name for a language code (falls back to the code)."""
    normalized = normalize_lang(code) or code
    return LANG_NAMES.get(normalized, code)


def resolve_voice(voice: str | None, female_voice: str, male_voice: str) -> str:
    """Resolve UI voice values / aliases to an edge-tts voice id."""
    aliases = {
        "female": female_voice,
        "male": male_voice,
        "hoaimy": female_voice,
        "hoai-my": female_voice,
        "namminh": male_voice,
        "nam-minh": male_voice,
    }
    value = (voice or "").strip()
    if not value:
        return female_voice
    lowered = value.lower()
    if lowered in aliases:
        return aliases[lowered]
    return value


def speed_to_rate(speed: float) -> str:
    """Map a playback speed multiplier to an edge-tts rate string.

    1.2 -> "+20%", 0.9 -> "-10%", 1.0 -> "+0%".
    ``round`` avoids float artefacts such as (1.2 - 1.0) * 100 == 19.999999999999996.
    """
    pct = int(round((float(speed) - 1.0) * 100))
    return f"{pct:+d}%"


# ---- Device-name patterns (Virtual Cable / headset detection) ----
VIRTUAL_CABLE_CAPTURE_PATTERN = r"cable output|vb-audio"
VIRTUAL_CABLE_PLAYBACK_PATTERN = r"cable input|vb-audio"
HEADSET_PATTERN = r"headphone|earphone|headset|earbud|airpods|buds"
