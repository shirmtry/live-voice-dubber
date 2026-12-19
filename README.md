# Live Voice Dubber

Real-time Windows system audio translator and live voice dubber. Capture **any** audio playing on your
PC â€” YouTube, Google Meet, Zoom, movies, games â€” transcribe it with Whisper, translate it with an LLM,
synthesize a dub with `edge-tts`, play the dub back, and follow along with a live bilingual subtitle
dashboard.

```
[Windows audio output]
        â”‚
        â–¼
[WASAPI loopback capture] â”€â”€(PyAudioWPatch, dedicated thread, 512-frame callbacks)
        â”‚  48 kHz Â· stereo Â· int16  â†’  resample_poly  â†’  16 kHz Â· mono Â· float32
        â–¼
[VAD chunker]  20 ms RMS frames Â· -40 dBFS silence Â· flush on 500 ms silence or 4000 ms cap Â· drop < 800 ms
        â”‚  {id, start_ts, end_ts, duration_ms}  â†’  asyncio.Queue (max 3 pending, drop oldest)
        â–¼
[STT: Whisper API] â”€â”€â–º [Translation: LLM API] â”€â”€â”¬â”€â”€â–º [WebSocket] bilingual subtitles â†’ dashboard
                                                â””â”€â”€â–º [TTS: edge-tts + sounddevice] â†’ chosen playback device
```

- **Backend:** Python 3.10+, FastAPI, WebSocket, httpx, numpy/scipy
- **Frontend:** single-page dark TailwindCSS dashboard (CDN, no build step), vanilla JS + WebSocket
- **No database, no auth, no Docker** â€” just `uvicorn` on localhost

---

## âš ï¸ Windows-only

Live Voice Dubber relies on **`PyAudioWPatch` + WASAPI loopback**, which is **Windows-only**. That is
how it captures whatever your PC is playing without installing a virtual audio cable.

- **macOS / Linux are out of scope.** On those systems you would need a virtual audio device
  (BlackHole on macOS, a PulseAudio/PipeWire monitor source on Linux) and a different capture backend.
- Device enumeration degrades gracefully on non-Windows platforms (empty lists + explanatory message),
  but live system-audio capture is not supported there.

---

## âœ¨ Features

- **Capture anything**: WASAPI loopback of any render endpoint (not only the default one).
- **Feedback-loop prevention** (mandatory): the UI compares the capture device with the TTS playback
  device live and blocks **Start** when they are the same device. A backend check enforces the same rule.
- **Ducking fallback**: if you only have one output device, enable `DUCKING_MODE=pycaw` and tick
  *Duck source audio during TTS* â€” source app sessions are lowered to 20 % while TTS plays and restored
  afterwards (best-effort, never fatal).
- **VAD chunking**: RMS over 20 ms frames, configurable silence threshold, 500 ms silence flush,
  4000 ms hard cap, 800 ms minimum chunk.
- **Auto or fixed source language**: `auto` omits the Whisper `language` parameter so the model detects it.
- **Pass-through**: when the detected language already equals the target language, translation is skipped.
- **Resilient translation**: one retry on 429/5xx; on failure the original text is passed through with an
  `[EN] ` prefix and the pipeline keeps going.
- **Live TTS**: `edge-tts` voices `vi-VN-HoaiMyNeural` (female) and `vi-VN-NamMinhNeural` (male),
  0.8Ã—â€“1.5Ã— speed, drop-oldest queue of 2, optional interrupt mode (on by default).
- **Dashboard**: status pill, device pickers, live bilingual subtitle stream with smart auto-scroll,
  toasts, auto-reconnecting WebSocket, persisted settings (`localStorage`), and transcript export to
  `.txt` (bilingual), `.srt` (translated with timestamps) and `.json` (full metadata).

---

## âœ… Prerequisites

| Requirement | Notes |
|---|---|
| **Windows 10 / 11** | WASAPI loopback capture |
| **Python 3.10+** | Tested on Python 3.11 |
| **`gh` CLI, authenticated** | Only needed if you plan to push to GitHub: `gh auth login` (token needs `repo` scope) |
| **Groq API key (free tier)** | For STT (Whisper) and translation (LLM), or any OpenAI-compatible provider |
| **Internet access** | STT/LLM HTTP APIs and `edge-tts` (Microsoft Edge speech service) |

---

## ðŸš€ Setup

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

## ðŸŽ§ Device routing guide (avoiding the feedback loop)

WASAPI loopback records everything the selected **output device** plays. If the dub is played back to
that same device, the app hears its own voice, transcribes it, translates it, plays it againâ€¦ forever.

**Golden rule: capture device â‰  playback device.**

Typical setup â€” you listen on headphones, the PC's main output is speakers, or vice versa:

| Purpose | Dropdown | Example |
|---|---|---|
| Capture | **Capture Device (WASAPI loopback)** | `Speakers (Realtek(R) Audio) [Loopback]` |
| Dub playback | **Playback Device (TTS output)** | `Headphones (â€¦)` |

1. Play something on the device you selected for **capture** (e.g. a YouTube video while Windows'
   default output is your speakers).
2. Send the dub to **another physical output**, e.g. headphones, a USB headset, or a virtual audio cable
   (`VB-CABLE`, `VoiceMeeter`, â€¦). You hear the original through one device and the dub through the other.
3. **Defaults on first load:** capture = the loopback of the Windows default output; playback = a
   headphone/headset device that differs from the capture device, otherwise the default output if it
   differs, otherwise the first non-conflicting output. The defaults are still editable and persisted in
   `localStorage`.
4. If both dropdowns resolve to the same device (host-API suffixes such as `[Loopback]` are ignored when
   comparing), the UI shows the red banner **â€œâš ï¸ Feedback loop risk â€” route TTS to a different device.â€**
   and **Start** is disabled. The backend returns HTTP 400 with the same warning if called directly.
5. **Single-device fallback (ducking):**
   - Set `DUCKING_MODE=pycaw` in `.env` and restart.
   - Select the same device for capture and playback and tick **Duck source audio during TTS**.
   - While TTS plays, all *other* audio sessions are lowered to ~20 % (`pycaw`), then restored.
     This reduces (not eliminates) loop risk: the app's own TTS signal is skipped when ducking, so a
     quiet residue can still be captured. Use headphones or a virtual cable whenever possible.

> Tip: when you switch your Windows default output (e.g. plug in headphones), press **âŸ³** next to the
> capture dropdown to refresh the list â€” loopback endpoints follow the active outputs.

---

## ðŸ”‘ API keys

Copy `.env.example` to `.env` and fill in the keys. `.env` is git-ignored â€” never commit it.

### Groq (free tier, default)

1. Sign in at <https://console.groq.com> and open **API Keys** â†’ **Create API Key**.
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
provider â€” no code changes needed:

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
STT_API_KEY=your_openai_api_key
STT_MODEL=whisper-large-v3-turbo

LLM_BASE_URL=https://agentrouter.example.com/v1
LLM_API_KEY=your_openai_api_key
LLM_MODEL=llama-3.3-70b-versatile
```

STT and translation may use different providers/keys. Restart the server after editing `.env`. The
dashboard shows a banner if either key is missing (the `/api/config` endpoint never returns keys).

---

## âš™ï¸ Configuration reference (`.env`)

| Variable | Default | Description |
|---|---|---|
| `STT_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible base URL for Whisper |
| `STT_API_KEY` | *(empty)* | Bearer token for STT |
| `STT_MODEL` | `whisper-large-v3-turbo` | Transcription model |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible base URL for chat completions |
| `LLM_API_KEY` | *(empty)* | Bearer token for translation |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Translation model |
| `TTS_VOICE_FEMALE` | `vi-VN-HoaiMyNeural` | Female voice shown as â€œHoaiMy (female)â€ |
| `TTS_VOICE_MALE` | `vi-VN-NamMinhNeural` | Male voice shown as â€œNamMinh (male)â€ |
| `VAD_SILENCE_DBFS` | `-40` | Frames with RMS below this are silence |
| `VAD_SILENCE_MS` | `500` | Consecutive silence needed to flush a chunk |
| `VAD_MAX_CHUNK_MS` | `4000` | Hard cap for a chunk |
| `VAD_MIN_CHUNK_MS` | `800` | Shorter chunks are discarded |
| `MAX_PENDING_CHUNKS` | `3` | Pending STT queue size (oldest dropped on overflow) |
| `TTS_QUEUE_MAX` | `2` | Waiting TTS utterances (oldest dropped on overflow) |
| `DUCKING_MODE` | `none` | `none` or `pycaw` (enables the ducking fallback) |
| `FAKE_CAPTURE_WAV` | *(unset)* | Developer/demo mode: path to a WAV file replayed as a â€œFake Capture (WAV demo)â€ device |
| `FAKE_CAPTURE_SPEED` | `1.0` | Playback speed multiplier for the fake capture |

Speed slider mapping: `rate = f"{int(round((speed - 1.0) * 100)):+d}%"` â†’ `1.2` â†’ `+20%`, `0.9` â†’ `-10%`.

---

## ðŸ§  How it works

### Audio format pipeline

- Capture: WASAPI loopback at the endpoint's native format â€” typically **48 000 Hz, 2 channels, int16** â€”
  with **512 frames per PyAudio callback**. The callback only copies raw bytes onto a bounded queue;
  resampling and VAD run on the capture thread.
- Conversion: `StreamingResampler` (`scipy.signal.resample_poly`) produces **16 000 Hz, mono, float32**
  with exact overlap-save slicing, so consecutive callbacks form one seamless stream (identical to
  one-shot resampling of the whole stream).
- For STT the chunk is encoded as **16-bit PCM mono 16 kHz WAV** in an in-memory `BytesIO`.

### VAD and chunking

- RMS per **20 ms** frame (320 samples at 16 kHz). Frame is silence when RMS < `VAD_SILENCE_DBFS`
  (default âˆ’40 dBFS).
- A chunk starts on the first speech frame (leading silence is excluded) and is flushed when
  **â‰¥ 500 ms** of consecutive silence follows speech **or** the chunk reaches **4000 ms**.
- Trailing silence is trimmed; chunks shorter than **800 ms** are discarded.
- Metadata per chunk: `{id, start_ts, end_ts, duration_ms}`.
- The capture thread hands chunks to the event loop with `loop.call_soon_threadsafe`; the asyncio queue
  holds at most `MAX_PENDING_CHUNKS` (3) items â€” the oldest pending chunk is dropped with a warning.

### STT, translation, TTS

- **STT** â€” `POST {STT_BASE_URL}/audio/transcriptions` with `model`, `response_format=json`, `file=chunk.wav`
  and `language=<ISO-639-1>` only when the source language is not `auto`. Transcripts shorter than
  2 characters are skipped. One retry on 429/5xx.
- **Translation** â€” `POST {LLM_BASE_URL}/chat/completions` with `temperature=0.2`, `max_tokens=400` and the
  fixed system prompt:

  ```text
  You are a professional live dubbing translator.
  Translate the user's text to {target_lang}.
  Output ONLY the translation â€” no quotes, no explanations, no notes.
  Keep it concise and natural for spoken dubbing: short sentences, natural rhythm, preserve tone and meaning.
  Do not add content not in the source.
  ```

  If the detected source language equals the target language, translation is skipped (both subtitle slots
  are still emitted). One retry on 429/5xx with 500 ms backoff; on failure the original text is emitted
  with an `[EN] ` prefix and the failure is logged.
- **TTS** â€” `edge-tts` synthesis (MP3 decoded with `soundfile`) played through
  `sounddevice.OutputStream` on the selected playback device. On Windows/WASAPI,
  `WasapiSettings(auto_convert=True)` lets the endpoint resample the 24 kHz mono speech to its mix rate;
  other host APIs fall back to resampling before playback. The queue holds 2 waiting utterances
  (drop-oldest); `interrupt_mode` (default on) stops the current utterance as soon as a new one arrives.
  Nothing is cached. Playback writes 50 ms blocks so interruption is responsive.
- **Ducking** â€” with `DUCKING_MODE=pycaw`, `PycawDucker` lowers every other audio session's volume to
  20 % before playback and restores the saved levels afterwards. All COM calls are wrapped in
  `try/except`; failures are logged and never interrupt playback.

### Lifecycle

- FastAPI **lifespan** context manager (no deprecated `@app.on_event`).
- Capture runs in a dedicated thread (`lvd-capture`); the pipeline worker and TTS worker are asyncio
  tasks; chunks cross from the capture thread to asyncio through `call_soon_threadsafe`.
- **Stop**: sets the capture stop event, closes the PyAudio stream, joins the capture thread (â‰¤ 5 s),
  cancels the pipeline worker, drains the pending chunk queue, cancels TTS synthesis/playback, clears
  the TTS queue, restores ducked volumes. The test-suite asserts that `threading.enumerate()` returns to
  its baseline after start â†’ stop (no leaked threads).

---

## ðŸ”Œ API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Dashboard (TailwindCSS dark mode) |
| `GET` | `/api/devices` | `{capture: [{index, name, channels, sample_rate, default}], playback: [...], messages: [...], ducking_mode, ducking_available}` |
| `GET` | `/api/config` | Public configuration (models, voices, languages, limits â€” **never keys**) |
| `POST` | `/api/start` | `{source_lang, target_lang, voice, speed, capture_device, playback_device, ducking, interrupt_mode}` |
| `POST` | `/api/stop` | Stops the pipeline cleanly |
| `GET` | `/api/status` | `{running, uptime, chunks_processed, errors, dropped_chunks, skipped_chunks, subtitles, ws_clients, ...}` |
| `WS` | `/ws/subtitles` | Live subtitle stream |
| `POST` | `/api/export` | `{format: "txt" \| "srt" \| "json"}` â†’ file download |

**WebSocket protocol**

```jsonc
// client â†’ server (every 20 s)
{"type": "ping"}

// server â†’ client
{"type": "subtitle", "id": 1, "ts": "2025-01-01T12:00:00.000Z",
 "original": "Hello world", "translated": "Xin chÃ o tháº¿ giá»›i",
 "lang_src": "en", "lang_tgt": "vi", "duration_ms": 2200}
{"type": "error", "message": "Chunk 3 failed: ..."}   // non-fatal, pipeline continues
{"type": "pong", "ts": "..."}
```

**Start validation**

- `400` and the exact warning
  `âš ï¸ Capture and playback use the same device. Route TTS to headphones or a virtual cable to avoid a feedback loop.`
  when capture and playback resolve to the same device without an active ducking fallback.
- `400` for unknown device indexes, unsupported languages, or same-device ducking when `DUCKING_MODE=none`.
- `409` when the pipeline is already running.

**Export formats**

- `.txt` â€” bilingual transcript, one timestamped line per original and translated utterance.
- `.srt` â€” translated lines only; `HH:MM:SS,mmm` timestamps derived from each chunk's `start_ts`
  and `duration_ms` (monotonic, directly sliceable into a video player).
- `.json` â€” full metadata, including `id`, `ts`, `original`, `translated`, `lang_src`, `lang_tgt`,
  `duration_ms`, `start_ts`, `end_ts`.

---

## ðŸ—‚ Project structure

```text
app/
  main.py                  # FastAPI app factory + lifespan + REST/WS routes
  config.py                # pydantic-settings from .env
  constants.py             # languages, voices, messages, speedâ†’rate mapping
  export.py                # txt / srt / json renderers
  audio/
    capture.py             # LoopbackCapture (PyAudioWPatch WASAPI) + FakeCapture (WAV demo)
    resample.py            # 48k stereo int16 â†’ 16k mono float32 (one-shot + exact streaming)
    vad.py                 # RMS-based VAD chunker
    devices.py             # loopback capture + playback device enumeration
  pipeline/
    stt.py                 # Whisper-compatible client + WAV encoding
    translate.py           # OpenAI-compatible chat client with fixed prompt
    tts.py                 # edge-tts + sounddevice + drop-oldest queue + interrupt mode
    ducking.py             # pycaw fallback ducking
    orchestrator.py        # capture â†’ STT â†’ translate â†’ WS + TTS pipeline session
  ws/
    manager.py             # WebSocket connection manager
  static/
    index.html             # TailwindCSS dark dashboard
    app.js                 # WebSocket client, device pickers, transcript, export
tests/
  test_vad.py              # sine â†’ silence chunk boundaries, hard cap, min length, dBFS threshold
  test_resample.py         # 48k stereo int16 â†’ 16k mono float32 shape/dtype/amplitude/streaming
  test_translate_prompt.py # exact system prompt + client retry/fallback behaviour
  test_rate_mapping.py     # speed â†’ edge-tts rate
  test_stt_client.py       # multipart request, language omission, retries
  test_tts_queue.py        # drop-oldest, interrupt mode, ducking, error isolation
  test_api.py              # status/config/devices/start validation/export/WS ping
  test_smoke_pipeline.py   # fake WAV capture â†’ WS subtitles â†’ TTS â†’ stop â†’ no leaked threads
```

---

## ðŸ§ª Verification

```powershell
# 1) Syntax check
python -m py_compile (Get-ChildItem -Recurse -Filter *.py app | ForEach-Object { $_.FullName })

# 2) Import check + route list
python -c "from app.main import app; print(len(app.routes))"

# 3) Unit + integration tests
pytest

# 4) Run the server
uvicorn app.main:app --port 8000
#    GET http://localhost:8000/api/status   â†’ {"running": false, ...}
#    GET http://localhost:8000/api/devices  â†’ capture (WASAPI loopback) + playback lists
```

The pytest suite includes an end-to-end smoke test (`tests/test_smoke_pipeline.py`) that starts the
pipeline in fake-capture mode (a generated WAV with two speech chunks), receives both bilingual
subtitles over `/ws/subtitles`, confirms TTS received the translations, stops the pipeline, and asserts
that no `lvd-*` threads remain and `threading.enumerate()` is back to its baseline length.

### Demo / developer mode (no audio hardware needed)

Set `FAKE_CAPTURE_WAV=C:\path\to\demo.wav` in `.env` (16-bit PCM WAV; any common sample rate) and
restart. A **â€œFake Capture (WAV demo)â€** entry appears in the capture dropdown; it replays the WAV
through the real resample â†’ VAD â†’ STT â†’ translate â†’ TTS pipeline.

---

## ðŸ›  Troubleshooting

### â€œNo WASAPI loopback devices were foundâ€ / empty device lists

- Confirm you are on **Windows 10/11** and that at least one output device is enabled in
  *Settings â†’ System â†’ Sound*.
- Play audio for a few seconds, then press **âŸ³** to refresh. Turn off exclusive-mode access in the
  device's *Advanced* properties if another app is holding the endpoint in exclusive mode.
- `pip install -r requirements.txt` must have installed `PyAudioWPatch` (not plain `PyAudio`). Verify with
  `python -c "import pyaudiowpatch; print(pyaudiowpatch.__file__)"`.
- If the loopback device opens but no chunks appear, check that the audio is actually rendered to the
  selected capture endpoint (the loopback list mirrors the Windows output endpoints one-to-one).
- On macOS/Linux the capture list is intentionally empty â€” see the Windows-only note above.

### â€œFeedback loop riskâ€ warning / Start is disabled

- The capture and playback dropdowns point at the same physical device (the `[Loopback]` suffix is ignored
  when comparing). Pick headphones, a headset, another output, or a virtual cable for **Playback Device**.
- If you genuinely have only one device: set `DUCKING_MODE=pycaw` in `.env`, restart, and tick
  *Duck source audio during TTS* on the same device. Start is then allowed with ducking active.
- Calling `POST /api/start` directly with the same device returns HTTP 400 with the warning message.

### `edge-tts` voice not found / `NoAudioReceived` / `ConnectionClosedBeforeAudio`

- Check the voice IDs in `.env` (defaults `vi-VN-HoaiMyNeural`, `vi-VN-NamMinhNeural`). List voices with
  `python -m edge_tts --list-voices` and confirm the ID exists.
- `edge-tts` uses Microsoft Edge's online speech service over a WebSocket. Corporate proxies, VPNs, DNS
  filters, or temporary rate limiting can close the connection (`close code 1006`). Retry, switch networks,
  or upgrade the package: `pip install -U edge-tts`.
- Voice not found errors surface as non-fatal `TTS error: â€¦` WebSocket events (toast + error counter); the
  subtitle pipeline keeps running.

### Whisper HTTP 413 (chunk too large)

- Chunks are capped at `VAD_MAX_CHUNK_MS=4000` (â‰ˆ 125 KB WAV at 16 kHz mono 16-bit), far below Groq's
  25 MB upload limit. A 413 usually means a proxy or a custom gateway applies a tighter request-size
  limit: lower `VAD_MAX_CHUNK_MS` (e.g. `2500`) and raise `VAD_MIN_CHUNK_MS` if needed, or point
  `STT_BASE_URL` at the provider directly.
- Check `GET /api/status` â†’ `errors` and the dashboard toasts for the exact upstream message.

### Other issues

- **401 / 403 from STT or LLM** â€” missing or wrong API key in `.env`; the dashboard shows a banner when
  keys are not configured. Restart after editing `.env`.
- **No audio from TTS** â€” make sure the playback device is not muted and that Windows allows the app to
  use it; per-app output devices (Windows 10/11 *Volume mixer*) can override the chosen endpoint.
- **Browser can't reach the UI** â€” use `http://localhost:8000` exactly as printed by uvicorn; the default
  bind address is localhost.
- **Tailwind styles missing** â€” the dashboard loads Tailwind Play CDN from `cdn.tailwindcss.com`; if you
  are offline the page still works but is unstyled. For an offline build, download the Tailwind CLI and
  replace the CDN `<script>` with a compiled stylesheet in `app/static/`.

---

## ðŸ“„ License

MIT â€” see [LICENSE](LICENSE).
