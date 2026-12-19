/* Live Voice Dubber — dashboard client (vanilla JS + WebSocket, no build step). */
(() => {
  'use strict';

  const STORAGE_KEY = 'lvd.settings.v1';
  const PING_INTERVAL_MS = 20000;
  const WS_RETRY_START_MS = 1000;
  const WS_RETRY_MAX_MS = 30000;
  const STATUS_POLL_MS = 2000;
  const MAX_DOM_CARDS = 400;
  const FEEDBACK_WARNING = '⚠️ Feedback loop risk — route TTS to a different device.';
  const FEEDBACK_FALLBACK_NOTE = 'Ducking fallback is active: source audio is lowered to 20% while TTS plays and restored afterwards.';
  const ROUTING_BANNER_TEXT = '✅ Audio routed via Virtual Cable — you hear only Vietnamese';
  const HEADSET_RE = /headphone|earphone|headset|earbud|airpods|buds/i;
  const VIRTUAL_CABLE_CAPTURE_RE = /cable output|vb-audio/i;
  const VIRTUAL_CABLE_PLAYBACK_RE = /cable input|vb-audio/i;

  const $ = (id) => document.getElementById(id);

  const els = {
    wsIndicator: $('wsIndicator'),
    wsDot: $('wsDot'),
    wsText: $('wsText'),
    duckingBadge: $('duckingBadge'),
    duckingApp: $('duckingApp'),
    statusPill: $('statusPill'),
    statusDot: $('statusDot'),
    statusText: $('statusText'),
    keysBanner: $('keysBanner'),
    selProfile: $('selProfile'),
    profileHint: $('profileHint'),
    btnYoutubeMode: $('btnYoutubeMode'),
    btnStart: $('btnStart'),
    btnStop: $('btnStop'),
    statChunks: $('statChunks'),
    statLatency: $('statLatency'),
    statErrors: $('statErrors'),
    statDropped: $('statDropped'),
    selSourceLang: $('selSourceLang'),
    selTargetLang: $('selTargetLang'),
    selVoice: $('selVoice'),
    rngSpeed: $('rngSpeed'),
    lblSpeed: $('lblSpeed'),
    selCapture: $('selCapture'),
    selPlayback: $('selPlayback'),
    btnRefreshDevices: $('btnRefreshDevices'),
    chkDucking: $('chkDucking'),
    chkInterrupt: $('chkInterrupt'),
    routingBanner: $('routingBanner'),
    feedbackBanner: $('feedbackBanner'),
    duckFallbackNote: $('duckFallbackNote'),
    deviceMessages: $('deviceMessages'),
    statSubtitles: $('statSubtitles'),
    btnJumpLatest: $('btnJumpLatest'),
    stream: $('subtitleStream'),
    emptyState: $('emptyState'),
    btnCopyAll: $('btnCopyAll'),
    btnTxt: $('btnTxt'),
    btnSrt: $('btnSrt'),
    btnJson: $('btnJson'),
    toastContainer: $('toastContainer'),
  };

  const state = {
    config: null,
    devices: { capture: [], playback: [] },
    devicesLoaded: false,
    deviceMessages: [],
    running: false,
    starting: false,
    stopping: false,
    status: 'idle', // idle | running | error
    subtitles: [], // records in display order (updated in place)
    subtitleById: new Map(),
    cardById: new Map(),
    cardOrder: [],
    pendingLatency: new Map(),
    autoScroll: true,
    ws: null,
    wsRetryMs: WS_RETRY_START_MS,
    wsRetryTimer: null,
    pingTimer: null,
    statusPollTimer: null,
    errorCount: 0,
    server: { chunks: 0, errors: 0, dropped: 0, avgLatencyMs: null, duckingActive: false, duckingApp: null },
    loadRetryTimer: null,
  };

  let saved = loadSavedSettings();

  // ------------------------------------------------------------------ storage
  function loadSavedSettings() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return {};
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === 'object' ? parsed : {};
    } catch (err) {
      return {};
    }
  }

  function saveSettings() {
    try {
      const cap = selectedDevice('capture');
      const play = selectedDevice('playback');
      const data = {
        source_lang: els.selSourceLang.value,
        target_lang: els.selTargetLang.value,
        voice: els.selVoice.value,
        speed: Number(els.rngSpeed.value),
        latency_profile: els.selProfile.value,
        ducking: !!els.chkDucking.checked,
        interrupt_mode: !!els.chkInterrupt.checked,
        capture_name: cap ? cap.name : '',
        capture_index: cap ? cap.index : null,
        playback_name: play ? play.name : '',
        playback_index: play ? play.index : null,
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
      saved = data;
    } catch (err) {
      /* storage unavailable (private mode / quota) — settings just won't persist */
    }
  }

  // ------------------------------------------------------------------ http helper
  async function fetchJSON(url, options = {}) {
    const opts = { ...options };
    opts.headers = { 'Content-Type': 'application/json', ...(options.headers || {}) };
    const res = await fetch(url, opts);
    const text = await res.text();
    let body = null;
    if (text) {
      try {
        body = JSON.parse(text);
      } catch (err) {
        body = text;
      }
    }
    if (!res.ok) {
      let message = `Request failed (HTTP ${res.status})`;
      if (body && typeof body === 'object' && body.detail !== undefined) {
        const detail = body.detail;
        if (typeof detail === 'string') {
          message = detail;
        } else if (Array.isArray(detail) && detail.length) {
          message = detail.map((d) => (d && d.msg ? d.msg : JSON.stringify(d))).join('; ');
        } else if (detail && typeof detail === 'object') {
          message = detail.message || JSON.stringify(detail);
        }
      } else if (typeof body === 'string' && body.trim()) {
        message = body.trim().slice(0, 300);
      }
      const error = new Error(message);
      error.status = res.status;
      throw error;
    }
    return body;
  }

  // ------------------------------------------------------------------ toasts
  function toast(message, kind = 'info', timeoutMs = 4200) {
    const palette = {
      info: 'border-zinc-700 bg-zinc-900 text-zinc-100',
      success: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-100',
      error: 'border-red-500/50 bg-red-500/10 text-red-100',
    };
    const node = document.createElement('div');
    node.className = `toast-enter pointer-events-auto flex items-start gap-2 rounded-xl border px-4 py-3 text-sm shadow-2xl shadow-black/50 ${palette[kind] || palette.info}`;
    node.setAttribute('role', kind === 'error' ? 'alert' : 'status');
    const icon = document.createElement('span');
    icon.setAttribute('aria-hidden', 'true');
    icon.textContent = kind === 'success' ? '✓' : kind === 'error' ? '⚠️' : 'ℹ️';
    const text = document.createElement('span');
    text.className = 'break-words leading-snug';
    text.textContent = String(message);
    node.append(icon, text);
    els.toastContainer.appendChild(node);
    const remove = () => {
      node.classList.remove('toast-enter');
      node.classList.add('toast-leave');
      setTimeout(() => node.remove(), 260);
    };
    setTimeout(remove, timeoutMs);
    node.addEventListener('click', remove);
  }

  // ------------------------------------------------------------------ status pill / badges
  function setPill(status) {
    state.status = status;
    const dot = { idle: 'bg-zinc-500', running: 'bg-emerald-400 animate-pulse', error: 'bg-red-500' };
    const pill = {
      idle: 'border-zinc-700 bg-zinc-900 text-zinc-300',
      running: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300',
      error: 'border-red-500/40 bg-red-500/10 text-red-300',
    };
    const label = { idle: 'Idle', running: 'Running', error: 'Error' };
    els.statusDot.className = `h-2 w-2 rounded-full ${dot[status] || dot.idle}`;
    els.statusPill.className = `inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-sm font-medium ${pill[status] || pill.idle}`;
    els.statusText.textContent = label[status] || 'Idle';
  }

  function setWsIndicator(kind) {
    const map = {
      open: { dot: 'bg-emerald-400', text: 'WS connected', box: 'border-emerald-500/30 text-emerald-300' },
      connecting: { dot: 'bg-amber-400 animate-pulse', text: 'WS connecting…', box: 'border-zinc-800 text-zinc-400' },
      closed: { dot: 'bg-red-500', text: 'WS offline — retrying', box: 'border-red-500/30 text-red-300' },
    };
    const conf = map[kind] || map.connecting;
    els.wsDot.className = `h-1.5 w-1.5 rounded-full ${conf.dot}`;
    els.wsIndicator.className = `inline-flex items-center gap-1.5 rounded-full border bg-zinc-900/70 px-2.5 py-1 text-[11px] font-medium ${conf.box}`;
    els.wsText.textContent = conf.text;
  }

  function setDuckingBadge(active, app) {
    state.server.duckingActive = !!active;
    state.server.duckingApp = active ? app || 'App' : null;
    if (active) {
      els.duckingApp.textContent = app || 'App';
      els.duckingBadge.classList.remove('hidden');
    } else {
      els.duckingBadge.classList.add('hidden');
    }
  }

  // ------------------------------------------------------------------ device helpers
  function normalizeName(name) {
    return String(name || '')
      .trim()
      .toLowerCase()
      .replace(/\s*(?:\[loopback\]|\(loopback\))\s*$/i, '')
      .replace(/\s+/g, ' ')
      .trim();
  }

  function isVirtualCableLoop(cap, play) {
    return VIRTUAL_CABLE_CAPTURE_RE.test(cap.name || '') && VIRTUAL_CABLE_PLAYBACK_RE.test(play.name || '');
  }

  function isSameDevice(cap, play) {
    if (!cap || !play) return false;
    if (cap.fake || play.fake) return false;
    if (normalizeName(cap.name) === normalizeName(play.name)) return true;
    // Playing TTS into a virtual cable input while capturing its output loops too.
    return isVirtualCableLoop(cap, play);
  }

  function isVirtualCableRouting() {
    const cap = selectedDevice('capture');
    const play = selectedDevice('playback');
    if (!cap || !play || cap.fake || play.fake) return false;
    return VIRTUAL_CABLE_CAPTURE_RE.test(cap.name || '') && !VIRTUAL_CABLE_PLAYBACK_RE.test(play.name || '');
  }

  function selectedDevice(kind) {
    const select = kind === 'capture' ? els.selCapture : els.selPlayback;
    if (!select || select.value === '') return null;
    const index = Number(select.value);
    return state.devices[kind].find((d) => Number(d.index) === index) || null;
  }

  function fillSelect(select, items, selected) {
    select.innerHTML = '';
    if (!items.length) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'No devices found';
      opt.disabled = true;
      opt.selected = true;
      select.appendChild(opt);
      select.disabled = true;
      return;
    }
    select.disabled = false;
    for (const dev of items) {
      const opt = document.createElement('option');
      opt.value = String(dev.index);
      const badges = [];
      if (dev.default) badges.push('default');
      if (dev.fake) badges.push('demo');
      opt.textContent = badges.length ? `${dev.name} — ${badges.join(', ')}` : dev.name;
      select.appendChild(opt);
    }
    if (selected) select.value = String(selected.index);
  }

  function pickCapture() {
    const caps = state.devices.capture;
    if (!caps.length) return null;
    if (saved.capture_name) {
      const byName = caps.find((d) => d.name === saved.capture_name);
      if (byName) return byName;
    }
    return caps.find((d) => d.default) || caps[0];
  }

  function pickPlayback(cap) {
    const plays = state.devices.playback;
    if (!plays.length) return null;
    if (saved.playback_name) {
      const byName = plays.find((d) => d.name === saved.playback_name);
      if (byName) return byName;
    }
    const differs = (d) => !isSameDevice(cap, d);
    return (
      plays.find((d) => differs(d) && HEADSET_RE.test(d.name)) ||
      plays.find((d) => differs(d) && d.default) ||
      plays.find((d) => differs(d)) ||
      plays[0]
    );
  }

  function renderDeviceSelects() {
    const cap = pickCapture();
    fillSelect(els.selCapture, state.devices.capture, cap);
    const play = pickPlayback(cap);
    fillSelect(els.selPlayback, state.devices.playback, play);
    saveSettings();
  }

  function renderDeviceMessages() {
    const msgs = state.deviceMessages.slice();
    if (!state.devices.capture.length) msgs.push('No WASAPI loopback capture devices found.');
    if (!state.devices.playback.length) msgs.push('No playback output devices found.');
    if (msgs.length) {
      els.deviceMessages.textContent = msgs.join(' ');
      els.deviceMessages.classList.remove('hidden');
    } else {
      els.deviceMessages.textContent = '';
      els.deviceMessages.classList.add('hidden');
    }
  }

  function updateFeedbackWarning() {
    const cap = selectedDevice('capture');
    const play = selectedDevice('playback');
    const same = isSameDevice(cap, play);
    const duckOk = !!(state.config && state.config.ducking_available && els.chkDucking.checked);

    // Green banner when YouTube-Mode-style Virtual Cable routing is active.
    const cableRouting = isVirtualCableRouting();
    els.routingBanner.textContent = ROUTING_BANNER_TEXT;
    els.routingBanner.classList.toggle('hidden', !cableRouting);

    els.feedbackBanner.classList.toggle('hidden', !same);
    if (same) {
      els.feedbackBanner.textContent = FEEDBACK_WARNING;
    }

    if (same && duckOk) {
      els.duckFallbackNote.textContent = FEEDBACK_FALLBACK_NOTE;
      els.duckFallbackNote.classList.remove('hidden');
    } else if (same && !(state.config && state.config.ducking_available)) {
      els.duckFallbackNote.textContent = 'Ducking fallback unavailable: set DUCKING_MODE=pycaw in .env, or pick a different playback device.';
      els.duckFallbackNote.classList.remove('hidden');
    } else {
      els.duckFallbackNote.textContent = '';
      els.duckFallbackNote.classList.add('hidden');
    }
  }

  function updateUiState() {
    const hasCapture = state.devices.capture.length > 0;
    const hasPlayback = state.devices.playback.length > 0;
    const cap = selectedDevice('capture');
    const play = selectedDevice('playback');
    const same = isSameDevice(cap, play);
    const duckFallback = same && els.chkDucking.checked && !!(state.config && state.config.ducking_available);

    const canStart =
      state.devicesLoaded &&
      hasCapture &&
      hasPlayback &&
      !!cap &&
      !!play &&
      !state.running &&
      !state.starting &&
      !state.stopping &&
      (!same || duckFallback);

    els.btnStart.disabled = !canStart;
    els.btnStop.disabled = !state.running || state.stopping;
    updateFeedbackWarning();
  }

  function updateStats() {
    state.server.errors = Math.max(state.server.errors || 0, state.errorCount || 0);
    els.statChunks.textContent = String(state.server.chunks || 0);
    els.statErrors.textContent = String(state.server.errors || 0);
    els.statDropped.textContent = String(state.server.dropped || 0);
    const avg = state.server.avgLatencyMs;
    els.statLatency.textContent =
      avg === null || avg === undefined || Number.isNaN(Number(avg)) ? '—' : `${(Number(avg) / 1000).toFixed(1)}s`;
    els.statSubtitles.textContent = String(state.subtitles.length);
  }

  // ------------------------------------------------------------------ config-driven UI
  function populateLanguages() {
    const cfg = state.config;
    els.selSourceLang.innerHTML = '';
    for (const lang of cfg.source_languages || []) {
      const opt = document.createElement('option');
      opt.value = lang.code;
      opt.textContent = lang.name;
      els.selSourceLang.appendChild(opt);
    }
    els.selTargetLang.innerHTML = '';
    for (const lang of cfg.target_languages || []) {
      const opt = document.createElement('option');
      opt.value = lang.code;
      opt.textContent = lang.name;
      els.selTargetLang.appendChild(opt);
    }
    const defaults = cfg.defaults || {};
    els.selSourceLang.value = defaults.source_lang || 'auto';
    els.selTargetLang.value = defaults.target_lang || 'vi';

    if (saved.source_lang && Array.from(els.selSourceLang.options).some((o) => o.value === saved.source_lang)) {
      els.selSourceLang.value = saved.source_lang;
    }
    if (saved.target_lang && Array.from(els.selTargetLang.options).some((o) => o.value === saved.target_lang)) {
      els.selTargetLang.value = saved.target_lang;
    }
  }

  function populateVoices() {
    const cfg = state.config;
    els.selVoice.innerHTML = '';
    for (const voice of cfg.voices || []) {
      const opt = document.createElement('option');
      opt.value = voice.id;
      opt.textContent = voice.label;
      els.selVoice.appendChild(opt);
    }
    const defaults = cfg.defaults || {};
    els.selVoice.value = defaults.voice || (cfg.voices && cfg.voices[0] ? cfg.voices[0].id : '');
    if (saved.voice && Array.from(els.selVoice.options).some((o) => o.value === saved.voice)) {
      els.selVoice.value = saved.voice;
    }
  }

  function currentProfile() {
    const profiles = (state.config && state.config.latency_profiles) || [];
    return profiles.find((p) => p.id === els.selProfile.value) || profiles[0] || null;
  }

  function populateProfiles() {
    const cfg = state.config;
    els.selProfile.innerHTML = '';
    for (const profile of cfg.latency_profiles || []) {
      const opt = document.createElement('option');
      opt.value = profile.id;
      opt.textContent = `${profile.label} — silence ${profile.vad_silence_ms} ms · max chunk ${profile.vad_max_chunk_ms} ms`;
      opt.title = profile.description || '';
      els.selProfile.appendChild(opt);
    }
    const defaults = cfg.defaults || {};
    let selected = defaults.latency_profile || cfg.default_latency_profile || 'balanced';
    if (saved.latency_profile && Array.from(els.selProfile.options).some((o) => o.value === saved.latency_profile)) {
      selected = saved.latency_profile;
    }
    els.selProfile.value = selected;
    updateProfileHint();
  }

  function updateProfileHint() {
    const profile = currentProfile();
    if (!profile) {
      els.profileHint.textContent = '';
      return;
    }
    const vad = (state.config && state.config.vad) || {};
    const dbfs = vad.silence_dbfs !== undefined && vad.silence_dbfs !== null ? `${vad.silence_dbfs} dBFS` : '-40 dBFS';
    const smart = cfgSmartFlushEnabled() ? 'on' : 'off';
    els.profileHint.textContent = `Silence ${profile.vad_silence_ms} ms · Max chunk ${profile.vad_max_chunk_ms} ms · Threshold ${dbfs} · Smart flush ${smart}`;
  }

  function cfgSmartFlushEnabled() {
    const vad = (state.config && state.config.vad) || {};
    return vad.smart_flush !== false;
  }

  function populateCheckboxes() {
    const defaults = state.config.defaults || {};
    const duckAvail = !!state.config.ducking_available;
    els.chkDucking.disabled = !duckAvail;
    els.chkDucking.checked = duckAvail && saved.ducking !== undefined ? !!saved.ducking : !!defaults.ducking && duckAvail;
    els.chkInterrupt.checked = saved.interrupt_mode !== undefined ? !!saved.interrupt_mode : defaults.interrupt_mode !== false;
  }

  function populateSpeed() {
    const speedCfg = state.config.speed || { min: 0.8, max: 1.5, step: 0.05, default: 1.0 };
    els.rngSpeed.min = String(speedCfg.min);
    els.rngSpeed.max = String(speedCfg.max);
    els.rngSpeed.step = String(speedCfg.step);
    const candidate = Number(saved.speed);
    const value =
      Number.isFinite(candidate) && candidate >= speedCfg.min && candidate <= speedCfg.max ? candidate : speedCfg.default;
    els.rngSpeed.value = String(value);
    updateSpeedLabel();
  }

  function updateSpeedLabel() {
    els.lblSpeed.textContent = `${Number(els.rngSpeed.value).toFixed(2)}×`;
  }

  function renderKeysBanner() {
    const cfg = state.config;
    const missing = [];
    if (cfg.stt && !cfg.stt.configured) missing.push('STT (Whisper)');
    if (cfg.llm && !cfg.llm.configured) missing.push('Translation (LLM)');
    if (!missing.length) {
      els.keysBanner.classList.add('hidden');
      els.keysBanner.textContent = '';
      return;
    }
    els.keysBanner.textContent = `⚠️ API keys not configured: ${missing.join(' and ')}. Copy .env.example to .env, add your keys, and restart the server.`;
    els.keysBanner.classList.remove('hidden');
  }

  // ------------------------------------------------------------------ data loading
  async function loadDevices({ manual = false } = {}) {
    try {
      const data = await fetchJSON('/api/devices', { method: 'GET', cache: 'no-store' });
      state.devices = {
        capture: Array.isArray(data.capture) ? data.capture : [],
        playback: Array.isArray(data.playback) ? data.playback : [],
      };
      state.deviceMessages = Array.isArray(data.messages) ? data.messages : [];
      state.devicesLoaded = true;
      renderDeviceSelects();
      renderDeviceMessages();
      updateUiState();
      if (manual) toast('Device list refreshed', 'info');
    } catch (err) {
      state.devicesLoaded = false;
      updateUiState();
      toast(`Failed to load devices: ${err.message}`, 'error');
    }
  }

  async function loadConfig() {
    const cfg = await fetchJSON('/api/config', { method: 'GET', cache: 'no-store' });
    state.config = cfg;
    populateLanguages();
    populateVoices();
    populateProfiles();
    populateCheckboxes();
    populateSpeed();
    renderKeysBanner();
    updateUiState();
  }

  function applyStatus(status, { fromPoll = false } = {}) {
    if (!status || typeof status !== 'object') return;
    const serverRunning = !!status.running;
    state.running = serverRunning;
    if (typeof status.chunks_processed === 'number') state.server.chunks = status.chunks_processed;
    if (typeof status.errors === 'number') state.server.errors = Math.max(state.server.errors || 0, status.errors);
    if (typeof status.dropped_chunks === 'number') state.server.dropped = status.dropped_chunks;
    if (status.avg_latency_ms !== undefined) state.server.avgLatencyMs = status.avg_latency_ms;
    if (status.ducking_active !== undefined) {
      setDuckingBadge(!!status.ducking_active, status.ducking_app || null);
    }
    if (serverRunning) {
      setPill('running');
    } else if (!fromPoll || state.status === 'running') {
      setPill('idle');
    }
    updateStats();
    updateUiState();
  }

  async function pollStatus() {
    try {
      const status = await fetchJSON('/api/status', { method: 'GET', cache: 'no-store' });
      applyStatus(status, { fromPoll: true });
    } catch (err) {
      /* server may be restarting; WS reconnect handles recovery */
    }
  }

  async function loadInitialData() {
    clearTimeout(state.loadRetryTimer);
    try {
      await loadConfig();
    } catch (err) {
      toast(`Failed to load configuration: ${err.message}`, 'error');
    }
    try {
      const status = await fetchJSON('/api/status', { method: 'GET', cache: 'no-store' });
      applyStatus(status);
    } catch (err) {
      /* ignore — poll will retry */
    }
    await loadDevices({ manual: false });

    if (!state.config || !state.devicesLoaded) {
      state.loadRetryTimer = setTimeout(loadInitialData, 4000);
      return;
    }
    if (!state.statusPollTimer) {
      state.statusPollTimer = setInterval(pollStatus, STATUS_POLL_MS);
    }
  }

  // ------------------------------------------------------------------ subtitles
  function formatClock(ts) {
    const date = new Date(ts);
    if (Number.isNaN(date.getTime())) return '--:--:--';
    const pad = (n) => String(n).padStart(2, '0');
    return `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
  }

  function formatDuration(ms) {
    const seconds = Number(ms) / 1000;
    return Number.isFinite(seconds) && seconds > 0 ? `${seconds.toFixed(1)}s` : '';
  }

  function formatLatency(ms) {
    const seconds = Number(ms) / 1000;
    return Number.isFinite(seconds) && seconds >= 0 ? `(${seconds.toFixed(1)}s)` : '';
  }

  function scrollToBottom() {
    els.stream.scrollTop = els.stream.scrollHeight;
    els.btnJumpLatest.classList.add('hidden');
  }

  function renderTranslation(card, record, animate) {
    const slot = card.querySelector('[data-role="translated"]');
    if (!slot) return;
    if (record.translated) {
      if (slot.dataset.filled === '1' && slot.textContent === record.translated) return;
      slot.textContent = record.translated;
      slot.dataset.filled = '1';
      if (animate) {
        slot.classList.remove('fill-in');
        void slot.offsetWidth; // restart the fill-in animation
        slot.classList.add('fill-in');
      }
    } else {
      slot.dataset.filled = '0';
      slot.innerHTML = '';
      const dots = document.createElement('span');
      dots.className = 'inline-flex items-center gap-1 text-base font-normal text-zinc-500';
      dots.setAttribute('aria-label', 'Translating');
      dots.title = 'Waiting for translation…';
      const pulse = document.createElement('span');
      pulse.className = 'animate-pulse tracking-[0.3em]';
      pulse.textContent = '•••';
      dots.appendChild(pulse);
      slot.appendChild(dots);
    }
  }

  function setLatencyBadge(card, latencyMs) {
    const badge = card.querySelector('[data-role="latency"]');
    if (!badge) return;
    const text = formatLatency(latencyMs);
    if (!text) return;
    badge.textContent = text;
    badge.classList.remove('hidden');
  }

  function createCard(record) {
    els.emptyState.classList.add('hidden');

    const card = document.createElement('article');
    card.className = 'rounded-xl border border-zinc-800 bg-zinc-900/70 p-3 shadow-sm';
    card.dataset.id = String(record.id);

    const meta = document.createElement('div');
    meta.className = 'flex flex-wrap items-center gap-1.5 text-[11px] font-medium uppercase tracking-wide text-zinc-500';

    const time = document.createElement('span');
    time.className = 'font-mono normal-case text-zinc-400';
    time.dataset.role = 'time';
    time.textContent = `[${formatClock(record.ts)}]`;

    const latency = document.createElement('span');
    latency.dataset.role = 'latency';
    latency.className = 'hidden font-mono normal-case text-zinc-500';
    latency.title = 'Latency: chunk end → TTS playback start';

    const lang = document.createElement('span');
    lang.dataset.role = 'lang';
    lang.className = 'rounded bg-zinc-800 px-1.5 py-0.5 text-zinc-400';
    lang.textContent = `${record.lang_src || '?'} → ${record.lang_tgt || '?'}`;

    const dur = document.createElement('span');
    dur.dataset.role = 'duration';
    dur.className = 'rounded bg-zinc-800 px-1.5 py-0.5 text-zinc-500';
    dur.textContent = formatDuration(record.duration_ms);

    meta.append(time, latency, lang);
    if (dur.textContent) meta.appendChild(dur);

    const original = document.createElement('p');
    original.className = 'mt-1.5 break-words text-sm text-zinc-400';
    original.dataset.role = 'original';
    original.textContent = record.original || '';

    const translated = document.createElement('p');
    translated.className = 'mt-1 break-words text-lg font-medium leading-snug text-zinc-100';
    translated.dataset.role = 'translated';

    card.append(meta, original, translated);
    els.stream.appendChild(card);
    state.cardById.set(record.id, card);
    state.cardOrder.push(record.id);

    renderTranslation(card, record, false);
    const pending = state.pendingLatency.get(record.id);
    if (pending !== undefined) {
      state.pendingLatency.delete(record.id);
      setLatencyBadge(card, pending);
    }

    while (state.cardOrder.length > MAX_DOM_CARDS) {
      const oldId = state.cardOrder.shift();
      const oldCard = state.cardById.get(oldId);
      if (oldCard) oldCard.remove();
      state.cardById.delete(oldId);
    }
  }

  function updateCard(record, animate) {
    const card = state.cardById.get(record.id);
    if (!card) return;
    const time = card.querySelector('[data-role="time"]');
    if (time && record.ts) time.textContent = `[${formatClock(record.ts)}]`;
    const original = card.querySelector('[data-role="original"]');
    if (original && record.original) original.textContent = record.original;
    const lang = card.querySelector('[data-role="lang"]');
    if (lang) lang.textContent = `${record.lang_src || '?'} → ${record.lang_tgt || '?'}`;
    const dur = card.querySelector('[data-role="duration"]');
    if (dur) dur.textContent = formatDuration(record.duration_ms);
    renderTranslation(card, record, animate);
  }

  function handleSubtitleMessage(sub) {
    if (sub.id === undefined || sub.id === null) return;
    const id = sub.id;
    const isUpdate = sub.update === true;
    let record = state.subtitleById.get(id) || null;

    if (!record) {
      record = {
        id,
        ts: sub.ts,
        original: sub.original || '',
        translated: sub.translated || '',
        lang_src: sub.lang_src || '',
        lang_tgt: sub.lang_tgt || '',
        duration_ms: sub.duration_ms || 0,
        latency_ms: sub.latency_ms,
      };
      state.subtitleById.set(id, record);
      state.subtitles.push(record);
      createCard(record);
    } else {
      if (sub.ts) record.ts = sub.ts;
      if (sub.original) record.original = sub.original;
      if (sub.translated) record.translated = sub.translated;
      if (sub.lang_src) record.lang_src = sub.lang_src;
      if (sub.lang_tgt) record.lang_tgt = sub.lang_tgt;
      if (sub.duration_ms !== undefined && sub.duration_ms !== null) record.duration_ms = sub.duration_ms;
      updateCard(record, isUpdate);
    }

    updateStats();
    if (state.autoScroll) {
      scrollToBottom();
    } else if (!isUpdate) {
      els.btnJumpLatest.classList.remove('hidden');
    }
  }

  function handleLatencyMessage(msg) {
    if (msg.id === undefined || msg.id === null) return;
    const latencyMs = Number(msg.latency_ms);
    if (!Number.isFinite(latencyMs)) return;
    const record = state.subtitleById.get(msg.id);
    if (record) {
      record.latency_ms = latencyMs;
      record.total_ms = msg.total_ms;
      record.stt_ms = msg.stt_ms;
      record.translate_ms = msg.translate_ms;
      record.tts_ms = msg.tts_ms;
    }
    const card = state.cardById.get(msg.id);
    if (card) setLatencyBadge(card, latencyMs);
    else state.pendingLatency.set(msg.id, latencyMs);
  }

  function clearSubtitles() {
    state.subtitles = [];
    state.subtitleById.clear();
    state.cardById.clear();
    state.cardOrder = [];
    state.pendingLatency.clear();
    state.errorCount = 0;
    state.server.chunks = 0;
    state.server.errors = 0;
    state.server.dropped = 0;
    state.server.avgLatencyMs = null;
    state.autoScroll = true;
    els.stream.querySelectorAll('article').forEach((node) => node.remove());
    els.emptyState.classList.remove('hidden');
    els.btnJumpLatest.classList.add('hidden');
    updateStats();
  }

  // ------------------------------------------------------------------ WebSocket
  function handleWsMessage(msg) {
    if (!msg || typeof msg !== 'object') return;
    switch (msg.type) {
      case 'subtitle':
        handleSubtitleMessage(msg);
        break;
      case 'latency':
        handleLatencyMessage(msg);
        break;
      case 'ducking':
        setDuckingBadge(!!msg.active, msg.app || null);
        break;
      case 'error':
        state.errorCount += 1;
        state.server.errors = Math.max(state.server.errors || 0, state.errorCount);
        updateStats();
        toast(msg.message || 'Pipeline error', 'error');
        if (!state.running) setPill('error');
        break;
      default:
        break; // {"type":"pong"} — keepalive ack, nothing to do
    }
  }

  function startPing(ws) {
    stopPing();
    state.pingTimer = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(JSON.stringify({ type: 'ping' }));
        } catch (err) {
          /* socket closing */
        }
      }
    }, PING_INTERVAL_MS);
  }

  function stopPing() {
    if (state.pingTimer) {
      clearInterval(state.pingTimer);
      state.pingTimer = null;
    }
  }

  function scheduleReconnect() {
    if (state.wsRetryTimer) return;
    const delay = state.wsRetryMs;
    state.wsRetryMs = Math.min(state.wsRetryMs * 2, WS_RETRY_MAX_MS);
    state.wsRetryTimer = setTimeout(() => {
      state.wsRetryTimer = null;
      connectWebSocket();
    }, delay);
  }

  function connectWebSocket() {
    clearTimeout(state.wsRetryTimer);
    state.wsRetryTimer = null;
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    let ws;
    try {
      ws = new WebSocket(`${proto}://${window.location.host}/ws/subtitles`);
    } catch (err) {
      setWsIndicator('closed');
      scheduleReconnect();
      return;
    }
    state.ws = ws;
    setWsIndicator('connecting');

    ws.onopen = () => {
      if (state.ws !== ws) return;
      state.wsRetryMs = WS_RETRY_START_MS;
      setWsIndicator('open');
      startPing(ws);
    };

    ws.onmessage = (event) => {
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch (err) {
        return;
      }
      handleWsMessage(msg);
    };

    ws.onclose = () => {
      if (state.ws !== ws) return;
      state.ws = null;
      stopPing();
      setWsIndicator('closed');
      scheduleReconnect();
    };

    ws.onerror = () => {
      try {
        ws.close();
      } catch (err) {
        /* ignore */
      }
    };
  }

  // ------------------------------------------------------------------ YouTube Mode
  function applyYoutubePlan(plan) {
    const setSelectValue = (select, value) => {
      if (value === null || value === undefined) return false;
      const str = String(value);
      if (!Array.from(select.options).some((o) => o.value === str)) return false;
      select.value = str;
      return true;
    };
    if (!setSelectValue(els.selSourceLang, plan.source_lang)) return false;
    if (!setSelectValue(els.selTargetLang, plan.target_lang)) return false;
    if (!setSelectValue(els.selVoice, plan.voice)) return false;
    if (!setSelectValue(els.selProfile, plan.latency_profile)) return false;
    const speed = Number(plan.speed);
    if (Number.isFinite(speed)) els.rngSpeed.value = String(speed);
    updateSpeedLabel();
    updateProfileHint();
    els.chkInterrupt.checked = plan.interrupt_mode !== false;
    const duckAvail = !!(state.config && state.config.ducking_available);
    els.chkDucking.disabled = !duckAvail;
    els.chkDucking.checked = !!plan.ducking && duckAvail;
    if (!setSelectValue(els.selCapture, plan.capture_device)) return false;
    if (!setSelectValue(els.selPlayback, plan.playback_device)) return false;
    saveSettings();
    updateUiState();
    return true;
  }

  async function activateYoutubeMode() {
    if (state.running || state.starting) {
      toast('Stop dubbing before switching to YouTube Mode.', 'info');
      return;
    }
    try {
      const plan = await fetchJSON('/api/youtube-mode', { method: 'GET', cache: 'no-store' });
      let applied = applyYoutubePlan(plan);
      if (!applied) {
        await loadDevices({ manual: false });
        applied = applyYoutubePlan(plan);
      }
      if (!applied) throw new Error('Device list changed — refresh devices and try again.');
      toast(plan.toast, plan.virtual_cable ? 'success' : 'info', 6500);
      if (!plan.virtual_cable && !plan.ducking_available) {
        toast('Ducking unavailable (DUCKING_MODE=none) — playing TTS on a separate output device instead.', 'info', 6500);
      }
    } catch (err) {
      toast(err.message || 'YouTube Mode failed', 'error');
    }
  }

  async function pushProfileIfRunning() {
    if (!state.running) return;
    const profileId = els.selProfile.value;
    const profile = currentProfile();
    try {
      await fetchJSON('/api/profile', { method: 'POST', body: JSON.stringify({ profile: profileId }) });
      if (profile) {
        toast(
          `Latency profile: ${profile.label} — silence ${profile.vad_silence_ms} ms, max chunk ${profile.vad_max_chunk_ms} ms`,
          'info',
          3200
        );
      }
    } catch (err) {
      toast(`Failed to apply latency profile: ${err.message}`, 'error');
    }
  }

  // ------------------------------------------------------------------ start / stop
  function buildPayload(cap, play) {
    return {
      source_lang: els.selSourceLang.value,
      target_lang: els.selTargetLang.value,
      voice: els.selVoice.value,
      speed: Number(els.rngSpeed.value),
      capture_device: Number(cap.index),
      playback_device: Number(play.index),
      ducking: !!els.chkDucking.checked,
      interrupt_mode: !!els.chkInterrupt.checked,
      latency_profile: els.selProfile.value,
    };
  }

  async function startPipeline() {
    if (state.starting || state.running) return;
    const cap = selectedDevice('capture');
    const play = selectedDevice('playback');
    if (!cap || !play) {
      toast('Select both a capture device and a playback device first.', 'error');
      return;
    }
    const duckOk = !!(state.config && state.config.ducking_available && els.chkDucking.checked);
    if (isSameDevice(cap, play) && !duckOk) {
      updateFeedbackWarning();
      toast(FEEDBACK_WARNING, 'error');
      return;
    }

    state.starting = true;
    updateUiState();
    try {
      const res = await fetchJSON('/api/start', { method: 'POST', body: JSON.stringify(buildPayload(cap, play)) });
      clearSubtitles();
      state.running = true;
      state.starting = false;
      if (res && res.status) applyStatus({ ...res.status, running: true });
      else setPill('running');
      toast('Dubbing started', 'success');
    } catch (err) {
      state.starting = false;
      state.running = false;
      setPill('error');
      toast(err.message || 'Failed to start dubbing', 'error');
    } finally {
      state.starting = false;
      updateUiState();
    }
  }

  async function stopPipeline() {
    if (!state.running || state.stopping) return;
    state.stopping = true;
    updateUiState();
    try {
      const res = await fetchJSON('/api/stop', { method: 'POST', body: '{}' });
      state.running = false;
      toast('Dubbing stopped', 'info');
      if (res && res.status) applyStatus({ ...res.status, running: false });
      else setPill('idle');
    } catch (err) {
      setPill('error');
      toast(err.message || 'Failed to stop dubbing', 'error');
    } finally {
      state.stopping = false;
      updateUiState();
    }
  }

  // ------------------------------------------------------------------ export
  async function writeClipboard(text) {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return;
    }
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', 'readonly');
    area.style.position = 'fixed';
    area.style.top = '-1000px';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand('copy');
    area.remove();
    if (!ok) throw new Error('Clipboard unavailable');
  }

  async function copyAll() {
    if (!state.subtitles.length) {
      toast('No subtitles to copy yet', 'info');
      return;
    }
    const text = state.subtitles
      .map((s) => s.translated || '')
      .filter(Boolean)
      .join('\n');
    if (!text) {
      toast('Translations are still loading…', 'info');
      return;
    }
    try {
      await writeClipboard(text);
      toast(`Copied ${text.split('\n').length} translated line(s) to clipboard`, 'success');
    } catch (err) {
      toast('Clipboard unavailable — use Download .txt instead', 'error');
    }
  }

  async function downloadExport(format) {
    try {
      const res = await fetch('/api/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ format }),
      });
      if (!res.ok) {
        let message = `Export failed (HTTP ${res.status})`;
        try {
          const body = await res.json();
          if (body && typeof body.detail === 'string') message = body.detail;
        } catch (err) {
          /* keep default message */
        }
        throw new Error(message);
      }
      const countHeader = res.headers.get('X-Subtitle-Count');
      if (countHeader === '0' && state.subtitles.length === 0) {
        toast('Nothing to export yet — start dubbing first', 'info');
        return;
      }
      const blob = await res.blob();
      let filename = `live-voice-dubber.${format}`;
      const disposition = res.headers.get('Content-Disposition') || '';
      const match = /filename="?([^";]+)"?/i.exec(disposition);
      if (match) filename = match[1];
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
      toast(`Downloaded ${filename}`, 'success');
    } catch (err) {
      toast(err.message || 'Export failed', 'error');
    }
  }

  // ------------------------------------------------------------------ events
  function bindEvents() {
    els.btnYoutubeMode.addEventListener('click', activateYoutubeMode);
    els.btnStart.addEventListener('click', startPipeline);
    els.btnStop.addEventListener('click', stopPipeline);
    els.btnRefreshDevices.addEventListener('click', () => loadDevices({ manual: true }));

    els.selProfile.addEventListener('change', async () => {
      updateProfileHint();
      saveSettings();
      await pushProfileIfRunning();
    });

    els.rngSpeed.addEventListener('input', () => {
      updateSpeedLabel();
      saveSettings();
    });
    [els.selSourceLang, els.selTargetLang, els.selVoice].forEach((select) => {
      select.addEventListener('change', () => saveSettings());
    });
    [els.chkDucking, els.chkInterrupt].forEach((box) => {
      box.addEventListener('change', () => {
        saveSettings();
        updateUiState();
      });
    });
    [els.selCapture, els.selPlayback].forEach((select) => {
      select.addEventListener('change', () => {
        saveSettings();
        updateUiState();
      });
    });

    els.stream.addEventListener('scroll', () => {
      const nearBottom = els.stream.scrollHeight - els.stream.scrollTop - els.stream.clientHeight < 48;
      state.autoScroll = nearBottom;
      els.btnJumpLatest.classList.toggle('hidden', nearBottom || state.subtitles.length === 0);
    });
    els.btnJumpLatest.addEventListener('click', () => {
      state.autoScroll = true;
      scrollToBottom();
    });

    els.btnCopyAll.addEventListener('click', copyAll);
    els.btnTxt.addEventListener('click', () => downloadExport('txt'));
    els.btnSrt.addEventListener('click', () => downloadExport('srt'));
    els.btnJson.addEventListener('click', () => downloadExport('json'));

    window.addEventListener('beforeunload', () => {
      stopPing();
      clearTimeout(state.wsRetryTimer);
      if (state.statusPollTimer) clearInterval(state.statusPollTimer);
      if (state.ws) {
        try {
          state.ws.close();
        } catch (err) {
          /* ignore */
        }
      }
    });
  }

  function init() {
    bindEvents();
    updateSpeedLabel();
    updateStats();
    setPill('idle');
    connectWebSocket();
    loadInitialData();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
