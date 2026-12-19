# Live Voice Dubber

Real-time Windows system audio translator and live voice dubber, tuned for **continuous speech** such as
YouTube videos: capture whatever your PC is playing with WASAPI loopback, transcribe it with Whisper,
translate it with an LLM, synthesize a dub with `edge-tts`, play the dub back, and follow along with a
live bilingual subtitle dashboard.

```
[Windows audio output]
        │
        ▼
[WASAPI loopback capture] ──(PyAudioWPatch, dedicated thread, 512-frame callbacks)
        │  48 kHz · stereo · int16  →  resample_poly  →  16 kHz · mono · float32
        ▼
[VAD chunker]  20 ms RMS frames · silence flush · hard cap + smart-flush pause search · drop < 800 ms
        │  {id, start_ts, end_ts, duration_ms}  →  asyncio.Queue (max 3 pending, drop oldest)
        ▼
[STT: Whisper API] ──► WS subtitle (original, translated="")  ← shows up immediately
        │
        ▼
[Translation: LLM API] ──► WS subtitle update (same id, update=true) ──► [TTS: edge-tts + sounddevice]
                                    │                                            │
                        [WebSocket → dashboard]                       [Playback → different device]
                        bilingual subtitles, latency badge           (or pycaw ducking fallback)
```

- **Backend:** Python 3.10+, FastAPI, WebSocket, httpx, numpy/scipy
- **Frontend:** single-page dark TailwindCSS dashboard (CDN, no build step), vanilla JS + WebSocket
- **Extras:** one-click **🎬 YouTube Mode**, latency profiles, smart VAD flush, smooth session ducking,
  and a standalone **offline dubbing** CLI (`scripts/offline_dub.py`)
- **No database, no auth, no Docker** — just `uvicorn` on localhost

---

## ⚠️ Windows-only

Live Voice Dubber relies on **`PyAudioWPatch` + WASAPI loopback**, which is **Windows-only**. That is
how it captures whatever your PC is playing without installing a virtual audio cable.

- **macOS / Linux are out of scope.** On those systems you would need a virtual audio device
  (BlackHole on macOS, a PulseAudio/PipeWire monitor source on Linux) and a different capture backend.
- Device enumeration degrades gracefully on non-Windows platforms (empty lists + explanatory message),
  but live system-audio capture is not supported there.

---

## ✨ Features

- **🎬 YouTube Mode** — one click configures the whole pipeline for a YouTube video (Auto → Vietnamese,
  HoaiMy voice, 1.15× speed, Low-latency profile, interrupt ON) and picks the best routing:
  Virtual Cable capture when `CABLE Output` + `CABLE Input` exist (you hear only Vietnamese), otherwise
  Speakers loopback → Headphones with source-app ducking.
- **⚡ Latency profiles** — `Balanced` (500 ms / 4000 ms), `Low-latency` (300 ms / 2500 ms) and
  `Ultra-low` (250 ms / 1800 ms) override the VAD values from `.env` at runtime (no restart, even while
  the pipeline is running). Effective values are shown under the dropdown.
- **Streaming subtitles (two-phase)** — as soon as STT returns, the original appears with an animated
  `•••` placeholder; when translation finishes the same card (matched by `id`) is updated in place with
  `update: true`. Target end-to-end latency is ~2 s with the Low-latency profile.
- **Latency badges + live stats** — each card gets a `(1.8s)` badge measured from chunk end to TTS
  playback start; the stats bar (`Chunks`, `Avg latency`, `Errors`, `Dropped`) refreshes every 2 s from
  `/api/status`. Per-stage timings (`stt`, `translate`, `tts`, `total`) are logged per chunk and the last
  5 are exposed at `/api/timings`.
- **Smart VAD flush** — when a chunk hits the hard cap it is not cut immediately: the chunker listens up
  to 300 ms for any dip below −35 dBFS and flushes at that natural pause (or falls back to the hard cap
  without losing audio when no pause appears). Avoids mid-sentence cuts on continuous speech.
- **Feedback-loop prevention** — the UI compares capture and playback devices live and blocks Start when
  they would loop (same endpoint, including `CABLE Output` → `CABLE Input`); the backend enforces the
  same rule.
- **Smooth, targeted ducking (pycaw)** — finds the app that is actually playing (highest peak meter),
  caches its session pointer, fades only that app to 20 % in 100 ms and back up in 150 ms on a worker
  thread. A `🔉 Ducking: Chrome` badge appears in the header while active. The first pycaw error logs
  once and silently disables ducking.
- **Resilient pipeline** — translation retries once on 429/5xx then falls back to `[EN] original`;
  pass-through when the detected language already equals the target; TTS queue of 2 (drop-oldest) with
  interrupt mode; no TTS cache.
- **Dashboard** — device pickers, latency profile, YouTube Mode button, toasts, auto-reconnecting
  WebSocket, persisted settings (`localStorage`), export to `.txt` (bilingual), `.srt` (translated with
  timestamps) and `.json` (full metadata).
- **Offline dubbing CLI** — `scripts/offline_dub.py` turns a YouTube URL or local file into an MP4 with
  a Vietnamese dub track (mix over ducked original or fully replace), using segment timestamps from
  Whisper `verbose_json` for much better sync than live mode.

---

## ✅ Prerequisites

| Requirement | Notes |
|---|---|
| **Windows 10 / 11** | WASAPI loopback capture |
| **Python 3.10+** | Tested on Python 3.11 |
| **`gh` CLI, authenticated** | Only needed if you plan to push to GitHub: `gh auth login` (token needs `repo` scope) |
| **Groq API key (free tier)** | For STT (Whisper) and translation (LLM), or any OpenAI-compatible provider |
| **Internet access** | STT/LLM HTTP APIs and `edge-tts` (Microsoft Edge speech service) |
| **FFmpeg + `ffprobe`** | Only for `scripts/offline_dub.py` (must be on `PATH`) |
| **`yt-dlp`** | Installed with `requirements.txt`; only used by the offline script for URLs |

---

## 🚀 Setup

```powershell
git clone https://github.com/shirmtry/live-voice-dubber.git
cd live-voice-dubber
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# edit .env with real keys (see "API keys" below)
uvicorn app.main:app --reload --port 8000
```

Then open **http://localhost:8000**.

> **Tests:** `pip install -r requirements-dev.txt` (adds `pytest`), then `pytest`.

---

## 🎬 YouTube Mode (recommended for YouTube)

Press **🎬 YouTube Mode** at the top of the controls (stop the pipeline first if it is running). It
applies: Source = Auto, Target = Vietnamese, Voice = HoaiMy (female), Speed = 1.15, Latency Profile =
Low-latency, Interrupt = ON, plus one of two device routings:

1. **Virtual Cable detected** — a capture device matching `CABLE Output` / `VB-Audio` **and** a playback
   device matching `CABLE Input` / `VB-Audio` both exist, plus a real output to listen on:
   - Capture = `CABLE Output`, Playback = **Headphones** (or the best real output), Ducking = OFF
     (clean routing, no ducking needed).
   - Green banner: **“✅ Audio routed via Virtual Cable — you hear only Vietnamese”**.
   - Toast: *“🎬 YouTube Mode active — audio routed via Virtual Cable, you will hear only Vietnamese”*.
   - To make YouTube itself play into the cable, set Windows' default output to `CABLE Input` (or use
     the per-app volume mixer for your browser); the cable's output is then captured here and the dub
     comes out of your headphones.
2. **No Virtual Cable** — fallback routing:
   - Capture = **Speakers loopback**, Playback = **Headphones** (or another non-conflicting output),
     Ducking = ON when `DUCKING_MODE=pycaw` is available.
   - Toast: *“YouTube Mode (no Virtual Cable) — English audio will duck to 20% while Vietnamese plays”*.

The dashboard shows the current routing live: the green banner appears whenever capture is a virtual
cable input endpoint and playback is a real output; the red feedback banner appears whenever capture
and playback would loop.

**Typical YouTube workflow**

1. Open the dashboard, press **🎬 YouTube Mode**, check the toast/banner, press **Start dubbing**.
2. Start a YouTube video (playing on the captured device).
3. Originals appear as soon as Whisper returns (~1 s); translations fill in ~0.5 s later; the Vietnamese
   dub plays to your headphones with `(x.xs)` latency badges (chunk end → TTS start) and a live
   `🔉 Ducking: Chrome` badge when ducking is active.
4. Choose **Ultra-low** in Latency Profile for even faster feedback (more chunks, higher API usage);
   the switch is applied immediately, even while running.

---

## 🎧 Device routing guide (avoiding the feedback loop)

WASAPI loopback records everything the selected **output device** plays. If the dub is played back to
that same device, the app hears its own voice, transcribes it, translates it, plays it again… forever.

**Golden rule: capture device ≠ playback device.**

Typical setup — you listen on headphones, the PC's main output is speakers, or vice versa:

| Purpose | Dropdown | Example |
|---|---|---|
| Capture | **Capture Device (WASAPI loopback)** | `Speakers (Realtek(R) Audio) [Loopback]` |
| Dub playback | **Playback Device (TTS output)** | `Headphones (…)` |

1. Play something on the device you selected for **capture** (e.g. a YouTube video while Windows'
   default output is your speakers).
2. Send the dub to **another physical output**, e.g. headphones, a USB headset, or a virtual audio cable
   (`VB-CABLE`, `VoiceMeeter`, …). You hear the original through one device and the dub through the other.
3. **Defaults on first load:** capture = the loopback of the Windows default output; playback = a
   headphone/headset device that differs from the capture device, otherwise the default output if it
   differs, otherwise the first non-conflicting output. The defaults are still editable and persisted in
   `localStorage`.
4. If both dropdowns resolve to the same device (host-API suffixes such as `[Loopback]` are ignored when
   comparing, and `CABLE Output` → `CABLE Input` is treated as a loop too), the UI shows the red banner
   **“⚠️ Feedback loop risk — route TTS to a different device.”** and **Start** is disabled. The backend
   returns HTTP 400 with the same warning if called directly.
5. **Single-device fallback (ducking):**
   - Set `DUCKING_MODE=pycaw` in `.env` and restart.
   - Select the same device for capture and playback and tick **Duck source audio during TTS**.
   - While TTS plays, the app playing audio (Chrome/Edge/…) is lowered to 20 % and faded back up
     afterwards. Other sessions are untouched. This reduces (not eliminates) loop risk: the app's own
     TTS signal is skipped when ducking, so a quiet residue can still be captured. Use headphones or a
     virtual cable whenever possible.

> Tip: when you switch your Windows default output (e.g. plug in headphones), press **⟳** next to the
> capture dropdown to refresh the list — loopback endpoints follow the active outputs.

---

## 🔑 API keys

Copy `.env.example` to `.env` and fill in the keys. `.env` is git-ignored — never commit it.

### Groq (free tier, default)

1. Sign in at <https://console.groq.com> and open **API Keys** → **Create API Key**.
2. Put the key in `.env`:

```dotenv
STT_BASE_URL=https://api.groq.com/openai/v1
STT_API_KEY=your_groq_api_key
STT_MODEL=whisper-large-v3-turbo

LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=your_groq_api_key
LLM_MODEL=llama-3.3-70b-versatile
```

Groq's free tier includes `whisper-large-v3-turbo` and `llama-3.3-70b-versatile`. Rate limits apply; a
429 triggers one retry (translation falls back to `[EN] original` if it still fails, STT errors are
reported as non-fatal WebSocket `error` events).

### Swapping to AgentRouter / OpenAI / any OpenAI-compatible provider

The app only uses two OpenAI-compatible endpoints: `POST {STT_BASE_URL}/audio/transcriptions` (multipart
form, `response_format=json`) and `POST {LLM_BASE_URL}/chat/completions`. Point the URLs/models at your
provider — no code changes needed:

```dotenv
# OpenAI example
STT_BASE_URL=https://api.openai.com/v1
STT_API_KEY=your_openai_api_key
STT_MODEL=whisper-1

LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your_openai_api_key
LLM_MODEL=gpt-4o-mini
```

```dotenv
# AgentRouter / any compatible gateway example
STT_BASE_URL=https://agentrouter.example.com/v1
STT_API_KEY=your_agentrouter_api_key
STT_MODEL=whisper-large-v3-turbo

LLM_BASE_URL=https://agentrouter.example.com/v1
LLM_API_KEY=your_agentrouter_api_key
LLM_MODEL=llama-3.3-70b-versatile
```

STT and translation may use different providers/keys. Restart the server after editing `.env`. The
dashboard shows a banner if either key is missing (the `/api/config` endpoint never returns keys).

---

## ⚙️ Configuration reference (`.env`)

| Variable | Default | Description |
|---|---|---|
| `STT_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible base URL for Whisper |
| `STT_API_KEY` | *(empty)* | Bearer token for STT |
| `STT_MODEL` | `whisper-large-v3-turbo` | Transcription model |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible base URL for chat completions |
| `LLM_API_KEY` | *(empty)* | Bearer token for translation |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Translation model |
| `TTS_VOICE_FEMALE` | `vi-VN-HoaiMyNeural` | Female voice shown as “HoaiMy (female)” |
| `TTS_VOICE_MALE` | `vi-VN-NamMinhNeural` | Male voice shown as “NamMinh (male)” |
| `VAD_SILENCE_DBFS` | `-40` | Frames with RMS below this are silence |
| `VAD_SILENCE_MS` | `500` | Silence needed to flush (overridden by the latency profile) |
| `VAD_MAX_CHUNK_MS` | `4000` | Hard cap for a chunk (overridden by the latency profile) |
| `VAD_MIN_CHUNK_MS` | `800` | Shorter chunks are discarded |
| `VAD_SMART_FLUSH` | `true` | At the hard cap, wait up to `VAD_SMART_GRACE_MS` for a natural pause |
| `VAD_SMART_GRACE_MS` | `300` | Look-ahead window after the hard cap (optional env) |
| `VAD_SMART_PAUSE_DBFS` | `-35` | A frame below this level inside the grace window flushes the chunk (optional env) |
| `LATENCY_PROFILE` | `balanced` | Default profile: `balanced` \| `low-latency` \| `ultra-low` |
| `MAX_PENDING_CHUNKS` | `3` | Pending STT queue size (oldest dropped on overflow) |
| `TTS_QUEUE_MAX` | `2` | Waiting TTS utterances (oldest dropped on overflow) |
| `DUCKING_MODE` | `none` | `none` or `pycaw` (enables the ducking fallback) |
| `DUCKING_LEVEL` | `0.2` | Volume the source app is ducked to (20 %) |
| `DUCKING_FADE_MS` | `100` | Fade-down duration in ms (fade-up is 1.5× = 150 ms) |
| `FAKE_CAPTURE_WAV` | *(unset)* | Developer/demo mode: path to a WAV file replayed as a “Fake Capture (WAV demo)” device |
| `FAKE_CAPTURE_SPEED` | `1.0` | Playback speed multiplier for the fake capture |

**Latency profiles** (selected in the UI; override `VAD_SILENCE_MS` / `VAD_MAX_CHUNK_MS` at runtime):

| Profile | Silence flush | Hard cap | Notes |
|---|---|---|---|
| `balanced` (default) | 500 ms | 4000 ms | Best accuracy, waits for clear pauses |
| `low-latency` | 300 ms | 2500 ms | YouTube Mode default, ~2 s behind the source |
| `ultra-low` | 250 ms | 1800 ms | Fastest feedback, more chunks / API calls |

Speed slider mapping: `rate = f"{int(round((speed - 1.0) * 100)):+d}%"` → `1.2` → `+20%`, `0.9` → `-10%`.

---

## 🧠 How it works

### Audio format pipeline

- Capture: WASAPI loopback at the endpoint's native format — typically **48 000 Hz, 2 channels, int16** —
  with **512 frames per PyAudio callback**. The callback only copies raw bytes onto a bounded queue;
  resampling and VAD run on the capture thread.
- Conversion: `StreamingResampler` (`scipy.signal.resample_poly`) produces **16 000 Hz, mono, float32**
  with exact overlap-save slicing, so consecutive callbacks form one seamless stream (identical to
  one-shot resampling of the whole stream).
- WASAPI loopback can stop delivering callbacks while the output endpoint is idle; the capture loop
  treats such idle gaps as silence so speech buffered in the VAD still flushes at a natural pause.
- For STT the chunk is encoded as **16-bit PCM mono 16 kHz WAV** in an in-memory `BytesIO`.

### VAD and chunking

- RMS per **20 ms** frame (320 samples at 16 kHz). Frame is silence when RMS < `VAD_SILENCE_DBFS`
  (default −40 dBFS).
- A chunk starts on the first speech frame (leading silence is excluded) and is flushed when
  **≥ silence_ms** of consecutive silence follows speech **or** the hard cap is reached.
- Trailing silence is trimmed; chunks shorter than **800 ms** are discarded.
- **Smart flush** (`VAD_SMART_FLUSH=true`, default): when the chunk reaches `max_chunk_ms` it is kept
  buffered while the chunker listens up to **300 ms** for a **20 ms frame below −35 dBFS**.
  - Dip found → flush at the pause (`[vad] flush reason=smart_pause at 2340ms`), cutting between words
    instead of mid-word.
  - No dip within 300 ms → flush exactly `max_chunk_ms` (`[vad] flush reason=hard_cap at 4000ms`); the
    buffered grace audio becomes the start of the next chunk, so nothing is lost.
- Metadata per chunk: `{id, start_ts, end_ts, duration_ms}`. The capture thread hands chunks to the
  event loop with `loop.call_soon_threadsafe`; the asyncio queue holds at most `MAX_PENDING_CHUNKS` (3)
  items — the oldest pending chunk is dropped with a warning.
- Changing the latency profile calls `VADChunker.update_limits()` on the live chunker from the capture
  loop (thread-safe pending config), so the in-progress chunk is kept.

### Streaming subtitles, latency and timings

1. STT returns → the original is broadcast immediately as
   `{"type":"subtitle", ..., "translated": ""}`. The UI renders the original and an animated `•••`
   placeholder.
2. Translation returns (or is skipped when detected language == target) → the same `id` is broadcast
   with `update: true` and the translation. The UI updates the existing card in place with a short
   fade-in.
3. TTS synthesis/playback runs asynchronously. When playback actually starts, the server:
   - logs `[chunk 12] stt=820ms translate=650ms tts=480ms total=1950ms` (per-stage timings),
   - broadcasts `{"type":"latency","id":12,"latency_ms":1830,...}` with the badge value measured from
     **chunk `end_ts` → TTS playback start**,
   - stores the timing (the last 5 are served by `GET /api/timings`).
4. `GET /api/status` exposes `avg_latency_ms`, `last_latency_ms`, `avg_total_ms`, `timings_count`,
   `dropped_chunks`, `latency_profile`, the effective `vad` values and `ducking_active` / `ducking_app`;
   the dashboard's stats bar polls it every 2 s.

Per-stage log lines and VAD flush reasons are printed to the server console (application INFO logs are
attached to stderr when uvicorn runs without a root logging config).

### STT, translation, TTS

- **STT** — `POST {STT_BASE_URL}/audio/transcriptions` with `model`, `response_format=json`, `file=chunk.wav`
  and `language=<ISO-639-1>` only when the source language is not `auto`. Transcripts shorter than
  2 characters are skipped. One retry on 429/5xx.
- **Translation** — `POST {LLM_BASE_URL}/chat/completions` with `temperature=0.2`, `max_tokens=400` and the
  fixed system prompt:

  ```text
  You are a professional live dubbing translator.
  Translate the user's text to {target_lang}.
  Output ONLY the translation — no quotes, no explanations, no notes.
  Keep it concise and natural for spoken dubbing: short sentences, natural rhythm, preserve tone and meaning.
  Do not add content not in the source.
  ```

  If the detected source language equals the target language, translation is skipped (both subtitle slots
  are still emitted). One retry on 429/5xx with 500 ms backoff; on failure the original text is emitted
  with an `[EN] ` prefix and the failure is logged.
- **TTS** — `edge-tts` synthesis (MP3 decoded with `soundfile`) played through
  `sounddevice.OutputStream` on the selected playback device. On Windows/WASAPI,
  `WasapiSettings(auto_convert=True)` lets the endpoint resample the 24 kHz mono speech to its mix rate;
  other host APIs fall back to resampling before playback. The queue holds 2 waiting utterances
  (drop-oldest); `interrupt_mode` (default on) stops the current utterance as soon as a new one arrives.
  Nothing is cached. Playback writes 50 ms blocks so interruption is responsive.
- **Ducking** — with `DUCKING_MODE=pycaw`, `PycawDucker` scans audio sessions, picks the one with the
  highest peak meter (the app currently playing — Chrome, Edge, a player…), caches that session pointer
  while it stays audible, and only lowers that app: 100 ms fade to `DUCKING_LEVEL` (20 %), 150 ms fade
  back to the remembered volume. Fades run on a dedicated `lvd-ducking` worker thread (coalescing rapid
  duck/restore bursts) so the event loop never blocks. Every COM call is guarded; the first error logs
  one warning and disables ducking for the session. State changes are pushed as
  `{"type":"ducking","active":true,"app":"Chrome"}` for the header badge.

### Lifecycle

- FastAPI **lifespan** context manager (no deprecated `@app.on_event`).
- Capture runs in a dedicated thread (`lvd-capture`); the pipeline worker, TTS worker and ducking worker
  are separate tasks/threads; chunks cross from the capture thread to asyncio through
  `call_soon_threadsafe`.
- **Stop**: sets the capture stop event, closes the PyAudio stream, joins the capture thread (≤ 5 s),
  cancels the pipeline worker, drains the pending chunk queue, cancels TTS synthesis/playback, clears
  the TTS queue, closes the ducking worker (restoring the source volume immediately) and restores state.
  The test-suite asserts that `threading.enumerate()` returns to its baseline after start → stop (no
  leaked threads).

---

## 🔌 API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Dashboard (TailwindCSS dark mode) |
| `GET` | `/api/devices` | `{capture: [{index, name, channels, sample_rate, default}], playback: [...], messages: [...], ducking_mode, ducking_available}` |
| `GET` | `/api/config` | Public configuration (models, voices, languages, latency profiles, effective VAD, limits — **never keys**) |
| `GET` | `/api/youtube-mode` | YouTube Mode routing plan: preset values, chosen capture/playback devices, `virtual_cable`, `ducking`, `toast`, `banner` |
| `POST` | `/api/start` | `{source_lang, target_lang, voice, speed, capture_device, playback_device, ducking, interrupt_mode, latency_profile?}` |
| `POST` | `/api/stop` | Stops the pipeline cleanly |
| `POST` | `/api/profile` | `{profile: "balanced" \| "low-latency" \| "ultra-low"}` — changes the latency profile (applies live when running) |
| `GET` | `/api/status` | `{running, uptime, chunks_processed, errors, dropped_chunks, skipped_chunks, subtitles, avg_latency_ms, last_latency_ms, avg_total_ms, timings_count, latency_profile, vad, ducking_active, ducking_app, ws_clients, ...}` |
| `GET` | `/api/timings?limit=5` | Last N per-chunk timings (`stt_ms`, `translate_ms`, `tts_ms`, `total_ms`, `latency_ms`, `ts`, `latency_profile`) + averages |
| `WS` | `/ws/subtitles` | Live subtitle, latency and ducking events |
| `POST` | `/api/export` | `{format: "txt" \| "srt" \| "json"}` → file download |

**WebSocket protocol**

```jsonc
// client → server (every 20 s)
{"type": "ping"}

// server → client: first emit right after STT (translation pending)
{"type": "subtitle", "id": 12, "ts": "2025-01-01T12:00:00.000Z",
 "original": "Hello world", "translated": "",
 "lang_src": "en", "lang_tgt": "vi", "duration_ms": 2200}

// server → client: translation finished — same id, update=true, UI fills the card in place
{"type": "subtitle", "id": 12, "ts": "2025-01-01T12:00:00.000Z",
 "original": "Hello world", "translated": "Xin chào thế giới",
 "lang_src": "en", "lang_tgt": "vi", "duration_ms": 2200, "update": true}

// server → client: TTS playback started (latency badge = chunk end → TTS start)
{"type": "latency", "id": 12, "latency_ms": 1830.4, "total_ms": 1950.2,
 "stt_ms": 820.1, "translate_ms": 650.0, "tts_ms": 480.1,
 "chunk_end_ts": 1767261603.0, "tts_start_ts": 1767261604.83}

// server → client: source-app ducking state for the header badge
{"type": "ducking", "active": true, "app": "Chrome"}

// server → client: non-fatal errors, pipeline continues
{"type": "error", "message": "Chunk 3 failed: ..."}
{"type": "pong", "ts": "..."}
```

**Start validation**

- `400` and the exact warning
  `⚠️ Capture and playback use the same device. Route TTS to headphones or a virtual cable to avoid a feedback loop.`
  when capture and playback resolve to the same device without an active ducking fallback.
- `400` for unknown device indexes, unsupported languages, unknown latency profiles, or same-device
  ducking when `DUCKING_MODE=none`.
- `409` when the pipeline is already running.

**Export formats**

- `.txt` — bilingual transcript, one timestamped line per original and translated utterance.
- `.srt` — translated lines only; `HH:MM:SS,mmm` timestamps derived from each chunk's `start_ts`
  and `duration_ms` (monotonic, directly sliceable into a video player).
- `.json` — full metadata, including `id`, `ts`, `original`, `translated`, `lang_src`, `lang_tgt`,
  `duration_ms`, `start_ts`, `end_ts`, `stt_ms`, `translate_ms`, `tts_ms`, `total_ms`, `latency_ms`.

---

## 📼 Offline dubbing (higher quality than live)

`scripts/offline_dub.py` is a standalone CLI (not part of the web app) that dubs a YouTube video or a
local media file into an MP4 with a Vietnamese audio track. It uses segment timestamps from Whisper
`verbose_json`, so the dub lines up with the original speech instead of chasing a live stream.

```powershell
# YouTube URL -> MP4 with Vietnamese dub mixed over the original (ducked to 15%)
python scripts/offline_dub.py "https://www.youtube.com/watch?v=VIDEO_ID" --out video_vi.mp4

# Local file, replace the original audio completely
python scripts/offline_dub.py .\lecture.mp4 --out lecture_vi.mp4 --replace-original

# Other options
python scripts/offline_dub.py .\clip.mkv --target vi --voice NamMinh --speed 1.15 --duck-level 0.1 --out clip_vi.mp4
```

| Option | Default | Meaning |
|---|---|---|
| `input` | — | YouTube (or yt-dlp supported) URL, or a local audio/video file |
| `--target` | `vi` | Target language code |
| `--voice` | `HoaiMy` | `HoaiMy`, `NamMinh`, or a full edge-tts voice id |
| `--out` | `output.mp4` | Output MP4 path |
| `--replace-original` | off | Dub-only audio track instead of mixing |
| `--duck-level` | `0.15` | Volume of the original audio under the dub when mixing |
| `--speed` | `1.0` | TTS speed multiplier |
| `--source-lang` | `auto` | Source language hint (auto = omit `language`) |

**Flow**

1. URL → `yt-dlp` downloads the best MP4 video + audio (≤ 1080p) into a temp folder.
2. `ffmpeg` extracts 16 kHz mono WAV; the audio is split into 4-minute pieces for the STT endpoint.
3. Whisper `verbose_json` provides segment timestamps. If a provider rejects `verbose_json`
   (HTTP 400/422), the script automatically falls back to VAD segmentation with `json` transcripts.
4. Every segment is translated with the same `.env` LLM settings, then synthesized with `edge-tts`
   (one retry per segment for flaky service connections).
5. TTS lines are placed on a 48 kHz track at their original timestamps; if a dub line is longer than the
   gap before the next segment, the next line starts right after it (no overlapping speech).
6. `ffmpeg` muxes: by default the original audio is ducked to `--duck-level` and mixed under the dub
   (`amix`, no clipping via `normalize=0`); with `--replace-original` only the dub track is kept. Video is
   stream-copied (automatic H.264 re-encode fallback if the container/codec cannot be copied into MP4).
7. Prints `Done: output.mp4 (12.3 MB, 8:42)`.

**Requirements:** `.env` with working STT + LLM keys, `ffmpeg` and `ffprobe` on `PATH` (`yt-dlp` comes from
`requirements.txt`). Sync is limited by segment boundaries; use `--speed` around `1.05–1.15` if the dub
tends to run long, and `--replace-original` for a clean Vietnamese-only track.

---

## 🗂 Project structure

```text
app/
  main.py                  # FastAPI app factory + lifespan + REST/WS routes
  config.py                # pydantic-settings from .env + effective VAD config
  constants.py             # languages, voices, latency profiles, YouTube preset, messages
  routing.py               # YouTube Mode routing plan + Virtual Cable detection
  export.py                # txt / srt / json renderers
  audio/
    capture.py             # LoopbackCapture (PyAudioWPatch WASAPI) + FakeCapture (WAV demo)
    resample.py            # 48k stereo int16 → 16k mono float32 (one-shot + exact streaming)
    vad.py                 # RMS-based VAD chunker + smart flush + live limit updates
    devices.py             # loopback capture + playback enumeration, same-device/cable-loop checks
  pipeline/
    stt.py                 # Whisper-compatible client + WAV encoding
    translate.py           # OpenAI-compatible chat client with fixed prompt
    tts.py                 # edge-tts + sounddevice + drop-oldest queue + interrupt mode
    ducking.py             # pycaw session targeting, caching, smooth fades, quiet failure
    orchestrator.py        # streaming subtitles, timings, latency events, capture→STT→translate→TTS
  ws/
    manager.py             # WebSocket connection manager
  static/
    index.html             # TailwindCSS dark dashboard
    app.js                 # WebSocket client, YouTube Mode, profiles, stats, transcript, export
scripts/
  offline_dub.py           # standalone offline dubbing CLI (yt-dlp + Whisper + LLM + edge-tts + ffmpeg)
tests/
  test_vad.py              # sine → silence chunk boundaries, hard cap, min length, dBFS threshold
  test_smart_flush.py      # smart pause vs hard-cap fallback, carried audio, log lines, env default
  test_resample.py         # 48k stereo int16 → 16k mono float32 shape/dtype/amplitude/streaming
  test_translate_prompt.py # exact system prompt + client retry/fallback behaviour
  test_rate_mapping.py     # speed → edge-tts rate
  test_stt_client.py       # multipart request, language omission, retries
  test_tts_queue.py        # drop-oldest, interrupt mode, ducking, error isolation
  test_ducking.py          # source-app selection, pointer cache, fades, quiet failure, close()
  test_api.py              # status/config/devices/start validation/export/WS ping
  test_ws_update.py        # two-phase subtitle update (same id + update=true), latency, timings
  test_latency_profile.py  # profile definitions, VAD limits, live profile switching
  test_youtube_mode.py     # Virtual Cable detection, routing plans, loop detection
  test_offline_dub.py      # offline CLI helpers, transcription fallback, ffmpeg mux flow
  test_smoke_pipeline.py   # fake WAV capture → WS subtitles → TTS → stop → no leaked threads
```

---

## 🧪 Verification

```powershell
# 1) Syntax check (Python + JS)
python -m py_compile (Get-ChildItem -Recurse -Filter *.py app,scripts | ForEach-Object { $_.FullName })
node --check app\static\app.js

# 2) Import check + route list
python -c "from app.main import app; print(len(app.routes))"

# 3) Unit + integration tests (155 tests)
pytest

# 4) Run the server
uvicorn app.main:app --port 8000
#    GET http://localhost:8000/api/status     → {"running": false, "latency_profile": "balanced", "vad": {...}, ...}
#    GET http://localhost:8000/api/devices    → capture (WASAPI loopback) + playback lists
#    GET http://localhost:8000/api/youtube-mode → routing plan for the current devices
#    GET http://localhost:8000/api/timings    → last 5 per-chunk stage timings
```

The pytest suite includes:

- `test_ws_update.py` — starts the pipeline with a fake WAV capture, asserts the two-phase WS protocol
  (initial subtitle with `id=1, translated=""`, then `id=1, update=true, translated=...`), the `latency`
  event, the `[chunk 1] stt=…ms translate=…ms tts=…ms total=…ms` log line, the ducking badge events and
  `/api/timings` returning only the last 5 entries.
- `test_latency_profile.py` — profile definitions, VAD limits per profile, and `POST /api/profile`
  switching the profile of a running session (the capture thread's live chunker picks up the new limits).
- `test_youtube_mode.py` — mocked devices with and without `CABLE Output` / `CABLE Input` produce the
  expected routing plan, toast and banner.
- `test_smart_flush.py` — continuous sine at the hard cap triggers `smart_pause` on a dip or `hard_cap`
  fallback after the 300 ms grace window without losing audio.
- `test_smoke_pipeline.py` — end-to-end fake-capture run, stop, and `threading.enumerate()` back to
  baseline.

### Demo / developer mode (no audio hardware needed)

Set `FAKE_CAPTURE_WAV=C:\path\to\demo.wav` in `.env` (16-bit PCM WAV; any common sample rate) and
restart. A **“Fake Capture (WAV demo)”** entry appears in the capture dropdown; it replays the WAV
through the real resample → VAD → STT → translate → TTS pipeline.

---

## 🛠 Troubleshooting

### “No WASAPI loopback devices were found” / empty device lists

- Confirm you are on **Windows 10/11** and that at least one output device is enabled in
  *Settings → System → Sound*.
- Play audio for a few seconds, then press **⟳** to refresh. Turn off exclusive-mode access in the
  device's *Advanced* properties if another app is holding the endpoint in exclusive mode.
- `pip install -r requirements.txt` must have installed `PyAudioWPatch` (not plain `PyAudio`). Verify with
  `python -c "import pyaudiowpatch; print(pyaudiowpatch.__file__)"`.
- If the loopback device opens but no chunks appear, check that the audio is actually rendered to the
  selected capture endpoint (the loopback list mirrors the Windows output endpoints one-to-one).
- On macOS/Linux the capture list is intentionally empty — see the Windows-only note above.

### YouTube Mode did not pick the Virtual Cable

- The cable ends must be named like `CABLE Output (VB-Audio Virtual Cable)` (capture) and
  `CABLE Input (VB-Audio Virtual Cable)` (playback). Install VB-CABLE, reboot if needed, then press
  **⟳** in the dashboard before clicking YouTube Mode again.
- A real output device (headphones or speakers) must exist for listening, otherwise YouTube Mode falls
  back to Speakers loopback → Headphones.
- Remember to point your browser/YouTube at `CABLE Input` (Windows default output or per-app volume
  mixer) so the audio actually travels through the cable.

### “Feedback loop risk” warning / Start is disabled

- The capture and playback dropdowns point at the same physical device (the `[Loopback]` suffix is ignored
  when comparing), or capture is a virtual cable output while playback is the matching cable input. Pick
  headphones, a headset, another output, or a different virtual cable for **Playback Device**.
- If you genuinely have only one device: set `DUCKING_MODE=pycaw` in `.env`, restart, and tick
  *Duck source audio during TTS* on the same device. Start is then allowed with ducking active.
- Calling `POST /api/start` directly with the same device returns HTTP 400 with the warning message.

### Ducking is not working / badge never appears

- `DUCKING_MODE=pycaw` must be set in `.env` (the checkbox is disabled otherwise).
- The badge shows the app chosen by peak meter. If nothing is audible when TTS starts, there is nothing
  to duck; if pycaw/COM fails, the server logs one `[ducking] pycaw ducking disabled after error: …`
  warning and silently stops ducking for that session.
- Sessions on non-default output devices are not listed by pycaw; keep the video playing on the default
  output when relying on ducking.

### Latency feels higher than ~2 s

- Select **Low-latency** (or **Ultra-low**) in the Latency Profile dropdown — and check the hint underneath
  shows `Silence 300 ms · Max chunk 2500 ms` (or `250 / 1800`).
- Latency = trailing silence wait + STT + translation + TTS synthesis/queue. Slow LLM or Whisper responses
  dominate; check `/api/timings` for the per-stage breakdown (e.g. `translate_ms`, `tts_ms`).
- TTS speed 1.15× (YouTube Mode default) shortens long translations; `interrupt_mode` ON keeps playback
  from lagging behind on continuous speech.

### `edge-tts` voice not found / `NoAudioReceived` / `ConnectionClosedBeforeAudio`

- Check the voice IDs in `.env` (defaults `vi-VN-HoaiMyNeural`, `vi-VN-NamMinhNeural`). List voices with
  `python -m edge_tts --list-voices` and confirm the ID exists.
- `edge-tts` uses Microsoft Edge's online speech service over a WebSocket. Corporate proxies, VPNs, DNS
  filters, or temporary rate limiting can close the connection (`close code 1006`). Retry, switch networks,
  or upgrade the package: `pip install -U edge-tts`. The offline script retries each segment once.
- Voice-not-found and connection errors surface as non-fatal `TTS error: …` WebSocket events (toast +
  error counter); the subtitle pipeline keeps running.

### Whisper HTTP 413 (chunk too large)

- Live chunks are capped at the latency profile's `max_chunk_ms` (1800–4000 ms → ≈ 60–125 KB WAV at
  16 kHz mono 16-bit), far below Groq's 25 MB upload limit. A 413 usually means a proxy or a custom
  gateway applies a tighter request-size limit: lower `VAD_MAX_CHUNK_MS` / choose a faster profile, or
  point `STT_BASE_URL` at the provider directly.
- Check `GET /api/status` → `errors` and the dashboard toasts for the exact upstream message.

### Offline script: `ffmpeg` / `ffprobe` / `yt-dlp` errors

- `'ffmpeg' was not found on PATH` — install FFmpeg (e.g. `winget install Gyan.FFmpeg`) and reopen the
  terminal so `ffmpeg` and `ffprobe` resolve.
- `yt-dlp download failed` — update it (`pip install -U yt-dlp`); age-restricted or region-locked videos
  may need cookies (not handled by the script).
- `No speech segments were transcribed` — the media may be silent or the STT key/model wrong; check the
  printed HTTP error.

### Other issues

- **401 / 403 from STT or LLM** — missing or wrong API key in `.env`; the dashboard shows a banner when
  keys are not configured. Restart after editing `.env`.
- **No audio from TTS** — make sure the playback device is not muted and that Windows allows the app to
  use it; per-app output devices (Windows 10/11 *Volume mixer*) can override the chosen endpoint.
- **Browser can't reach the UI** — use `http://localhost:8000` exactly as printed by uvicorn; the default
  bind address is localhost.
- **Tailwind styles missing** — the dashboard loads Tailwind Play CDN from `cdn.tailwindcss.com`; if you
  are offline the page still works but is unstyled. For an offline build, download the Tailwind CLI and
  replace the CDN `<script>` with a compiled stylesheet in `app/static/`.

---

## 📄 License

MIT — see [LICENSE](LICENSE).
