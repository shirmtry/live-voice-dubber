/* Live Voice Dubber — dashboard client (vanilla JS + WebSocket, no build step). */
(() => {
  'use strict';

  const STORAGE_KEY = 'lvd.settings.v1';
  const PING_INTERVAL_MS = 20000;
  const WS_RETRY_START_MS = 1000;
  const WS_RETRY_MAX_MS = 30000;
  const STATUS_POLL_MS = 5000;
  const MAX_DOM_CARDS = 400;
  const FEEDBACK_WARNING = '⚠️ Feedback loop risk — route TTS to a different device.';
  const FEEDBACK_FALLBACK_NOTE = 'Ducking fallback is active: source audio is lowered to 20% while TTS plays and restored afterwards.';
  const HEADSET_RE = /headphone|earphone|headset|earbud|airpods|buds/i;

  const $ = (id) => document.getElementById(id);

  const els = {
    wsIndicator: $('wsIndicator'),
    wsDot: $('wsDot'),
    wsText: $('wsText'),
    statusPill: $('statusPill'),
    statusDot: $('statusDot'),
    statusText: $('statusText'),
    keysBanner: $('keysBanner'),
    btnStart: $('btnStart'),
    btnStop: $('btnStop'),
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
    feedbackBanner: $('feedbackBanner'),
    duckFallbackNote: $('duckFallbackNote'),
    deviceMessages: $('deviceMessages'),
    statSubtitles: $('statSubtitles'),
    statErrors: $('statErrors'),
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
    subtitles: [],
    autoScroll: true,
    ws: null,
    wsRetryMs: WS_RETRY_START_MS,
    wsRetryTimer: null,
    pingTimer: null,
    statusPollTimer: null,
    errorCount: 0,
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

  // ------------------------------------------------------------------ status pill / ws indicator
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

  // ------------------------------------------------------------------ device helpers
  function normalizeName(name) {
    return String(name || '')
      .trim()
      .toLowerCase()
      .replace(/\s*(?:\[loopback\]|\(loopback\))\s*$/i, '')
      .replace(/\s+/g, ' ')
      .trim();
  }

  function isSameDevice(cap, play) {
    if (!cap || !play) return false;
    if (cap.fake || play.fake) return false;
    return normalizeName(cap.name) === normalizeName(play.name);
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
    els.statSubtitles.textContent = String(state.subtitles.length);
    els.statErrors.textContent = String(state.errorCount);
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
    const value = Number.isFinite(candidate) && candidate >= speedCfg.min && candidate <= speedCfg.max ? candidate : speedCfg.default;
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
    populateCheckboxes();
    populateSpeed();
    renderKeysBanner();
    updateUiState();
  }

  function applyStatus(status, { fromPoll = false } = {}) {
    if (!status || typeof status !== 'object') return;
    const serverRunning = !!status.running;
    state.running = serverRunning;
    if (typeof status.errors === 'number') {
      state.errorCount = Math.max(state.errorCount, status.errors);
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

  function scrollToBottom() {
    els.stream.scrollTop = els.stream.scrollHeight;
    els.btnJumpLatest.classList.add('hidden');
  }

  function addSubtitle(sub) {
    state.subtitles.push(sub);
    els.emptyState.classList.add('hidden');

    const card = document.createElement('article');
    card.className = 'rounded-xl border border-zinc-800 bg-zinc-900/70 p-3 shadow-sm';

    const meta = document.createElement('div');
    meta.className = 'flex flex-wrap items-center gap-1.5 text-[11px] font-medium uppercase tracking-wide text-zinc-500';

    const time = document.createElement('span');
    time.className = 'font-mono normal-case text-zinc-400';
    time.textContent = `[${formatClock(sub.ts)}]`;

    const lang = document.createElement('span');
    lang.className = 'rounded bg-zinc-800 px-1.5 py-0.5 text-zinc-400';
    lang.textContent = `${sub.lang_src || '?'} → ${sub.lang_tgt || '?'}`;

    meta.append(time, lang);
    const durText = formatDuration(sub.duration_ms);
    if (durText) {
      const dur = document.createElement('span');
      dur.className = 'rounded bg-zinc-800 px-1.5 py-0.5 text-zinc-500';
      dur.textContent = durText;
      meta.appendChild(dur);
    }

    const original = document.createElement('p');
    original.className = 'mt-1.5 break-words text-sm text-zinc-400';
    original.textContent = sub.original || '';

    const translated = document.createElement('p');
    translated.className = 'mt-1 break-words text-lg font-medium leading-snug text-zinc-100';
    translated.textContent = sub.translated || '';

    card.append(meta, original, translated);
    els.stream.appendChild(card);

    const cards = els.stream.querySelectorAll('article');
    if (cards.length > MAX_DOM_CARDS) {
      cards[0].remove();
    }

    updateStats();
    if (state.autoScroll) {
      scrollToBottom();
    } else {
      els.btnJumpLatest.classList.remove('hidden');
    }
  }

  function clearSubtitles() {
    state.subtitles = [];
    state.errorCount = 0;
    state.autoScroll = true;
    els.stream.querySelectorAll('article').forEach((node) => node.remove());
    els.emptyState.classList.remove('hidden');
    els.btnJumpLatest.classList.add('hidden');
    updateStats();
  }

  // ------------------------------------------------------------------ WebSocket
  function handleWsMessage(msg) {
    if (!msg || typeof msg !== 'object') return;
    if (msg.type === 'subtitle') {
      addSubtitle(msg);
    } else if (msg.type === 'error') {
      state.errorCount += 1;
      updateStats();
      toast(msg.message || 'Pipeline error', 'error');
      if (!state.running) setPill('error');
    }
    // {"type":"pong"} — keepalive ack, nothing to do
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
      setPill('running');
      toast('Dubbing started', 'success');
      applyStatus(res && res.status ? { ...res.status, running: true } : { running: true });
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
      setPill('idle');
      toast('Dubbing stopped', 'info');
      applyStatus(res && res.status ? { ...res.status, running: false } : { running: false });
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
    const text = state.subtitles.map((s) => s.translated || '').filter(Boolean).join('\n');
    try {
      await writeClipboard(text);
      toast(`Copied ${state.subtitles.length} translated line(s) to clipboard`, 'success');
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
    els.btnStart.addEventListener('click', startPipeline);
    els.btnStop.addEventListener('click', stopPipeline);
    els.btnRefreshDevices.addEventListener('click', () => loadDevices({ manual: true }));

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
