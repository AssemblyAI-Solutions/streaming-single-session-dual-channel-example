// Notion dual-channel streaming PoC.
//
// Architecture:
//   - Capture mic via getUserMedia, system audio via getDisplayMedia.
//   - AudioContext at 16 kHz so the browser handles high-quality resampling.
//   - For each channel:
//       * A `channel-processor` AudioWorklet emits 50 ms Int16 PCM frames.
//       * A separate Silero VAD (MicVAD from @ricky0123/vad-web) consumes the
//         same MediaStream and, via onFrameProcessed, gives us a stream of
//         per-Silero-frame speech probabilities (32 ms windows for v5).
//   - The main thread keeps a running "is-speaking" flag per channel that
//     thresholds the latest Silero probability (with a short hangover).
//   - For each paired 50 ms slot we choose:
//        mic-only  → forward mic PCM
//        sys-only  → forward system PCM
//        both      → mix (sum/2) and forward, tag slot as "mixed"
//        neither   → forward silence (keeps audio-time aligned to wall-clock)
//   - Timeline of {startMs, endMs, source} maps AAI's word/turn timestamps
//     back to the source channel.
//   - Diarization labels are prefixed with the channel: "mic:A", "sys:B",
//     "mix:A" — makes the demo legible.

const SAMPLE_RATE = 16000;
const FRAME_SAMPLES = 800; // 50 ms

// VAD tuning. Silero v5's own internal speech-start threshold defaults to 0.5
// but its speech-end threshold is 0.35 — between-word probability dips often
// sit in that 0.35–0.5 band. Using 0.35 here keeps us latched-on across the
// natural inter-word valleys.
const SILERO_PROB_THRESHOLD = 0.35;

// Hangover has to outlast Silero's own redemption window (~8 * 32 ms = 256 ms)
// AND cover normal mid-sentence pauses. 600 ms keeps us latched across pauses
// between words while still releasing fast enough on real turn ends.
const SILERO_HANGOVER_MS = 600;

const els = {
  start: document.getElementById('start'),
  stop: document.getElementById('stop'),
  status: document.getElementById('status'),
  micActivity: document.getElementById('mic-activity'),
  sysActivity: document.getElementById('sys-activity'),
  micLevel: document.getElementById('mic-level'),
  sysLevel: document.getElementById('sys-level'),
  transcript: document.getElementById('transcript'),
  partial: document.getElementById('partial'),
  stats: document.getElementById('stats'),
};

let audioCtx = null;
let micStream = null;
let systemStream = null;
let micWorklet = null;
let sysWorklet = null;
let micVad = null;
let sysVad = null;
let ws = null;
let sessionId = null;

// Per-channel state owned by the main thread.
//  - `lastSpeechProb` / `maxProbSeen`: Silero per-frame probability — current
//    and max ever observed (max powers the watchdog).
//  - `hangoverUntil` keeps us latched-on briefly after probability drops below
//    threshold, so inter-word valleys don't fragment a phrase.
//  - `isSpeaking` flips on Silero's confirmed onSpeechStart/onSpeechEnd.
//  - `maxRmsDb` records the loudest 50 ms frame seen on the framing worklet
//    side — powers the "is this channel actually receiving audio?" watchdog.
//  - `vadStream` holds the *cloned* MediaStream we hand to Silero so its
//    internal source node doesn't conflict with our framing source node.
const channelState = {
  mic: { lastSpeechProb: 0, maxProbSeen: 0, hangoverUntil: 0, isSpeaking: false, maxRmsDb: -140, vadStream: null },
  system: { lastSpeechProb: 0, maxProbSeen: 0, hangoverUntil: 0, isSpeaking: false, maxRmsDb: -140, vadStream: null },
};

// Most-recent decision for the live debug indicator.
let lastDecision = 'silent';
let watchdogTimer = null;

let micQueue = [];
let sysQueue = [];

let timeline = [];
let sentSamples = 0;

let pairTimer = null;
let stats = { mic: 0, system: 0, mixed: 0, silent: 0 };

function setStatus(msg) { els.status.textContent = msg; }

function updateStats() {
  const total = stats.mic + stats.system + stats.mixed + stats.silent || 1;
  const pct = (n) => ((n / total) * 100).toFixed(0) + '%';
  const micP = channelState.mic.lastSpeechProb.toFixed(2);
  const sysP = channelState.system.lastSpeechProb.toFixed(2);
  els.stats.textContent =
    `frames: ${total} | mic ${pct(stats.mic)} · sys ${pct(stats.system)} · mixed ${pct(stats.mixed)} · silent ${pct(stats.silent)}` +
    ` | VAD prob mic=${micP} sys=${sysP} | now: ${lastDecision}`;
}

function paintLevel(meter, db) {
  if (!meter) return;
  const clamped = Math.max(-60, Math.min(0, db));
  const pct = ((clamped + 60) / 60) * 100;
  meter.style.width = pct.toFixed(1) + '%';
}

async function fetchTempToken() {
  const r = await fetch('/api/token?expires_in_seconds=600');
  if (!r.ok) {
    const t = await r.text();
    throw new Error(`token endpoint failed: ${r.status} ${t}`);
  }
  const data = await r.json();
  return data.token;
}

function buildAaiWsUrl(token) {
  const params = new URLSearchParams({
    token,
    sample_rate: String(SAMPLE_RATE),
    encoding: 'pcm_s16le',
    speech_model: 'u3-rt-pro',
    speaker_labels: 'true',
    format_turns: 'true',
  });
  return `wss://streaming.assemblyai.com/v3/ws?${params.toString()}`;
}

// Build a Silero VAD instance bound to a given MediaStream, sharing our AudioContext.
// @ricky0123/vad-web v0.0.30 only exposes MicVAD, which takes ownership of an
// AudioContext + MediaStream — but it accepts a custom getStream() and reuses
// the AudioContext we pass in. We override pause/resume so it never disturbs
// the stream that our framing worklet is also consuming.
async function makeChannelVad(stream, label) {
  if (!window.vad || !window.vad.MicVAD) {
    throw new Error('Silero VAD bundle did not load (window.vad missing)');
  }
  // CRITICAL: clone the audio tracks. The WebAudio spec only allows one live
  // consumer per MediaStreamTrack; the second `createMediaStreamSource` on
  // the same stream silently produces silence in Chromium. Without this, our
  // framing worklet works (it grabbed the source first) but Silero's
  // internal source node sees a dead stream → prob stays at 0 forever.
  const clonedTracks = stream.getAudioTracks().map((t) => t.clone());
  const vadStream = new MediaStream(clonedTracks);
  channelState[label].vadStream = vadStream;

  const vad = await window.vad.MicVAD.new({
    audioContext: audioCtx,
    getStream: async () => vadStream,
    pauseStream: async () => {},
    resumeStream: async (s) => s,
    model: 'v5',
    baseAssetPath: '/vendor/vad/',
    onnxWASMBasePath: '/vendor/ort/',
    // We do our own thresholding off `onFrameProcessed`, but provide the
    // standard callbacks too so we can light up the UI dots at the same
    // moment Silero confirms a speech segment.
    onSpeechStart: () => {
      channelState[label].isSpeaking = true;
      els[label === 'mic' ? 'micActivity' : 'sysActivity'].classList.add('active');
    },
    onSpeechEnd: () => {
      channelState[label].isSpeaking = false;
      els[label === 'mic' ? 'micActivity' : 'sysActivity'].classList.remove('active');
    },
    onVADMisfire: () => {
      channelState[label].isSpeaking = false;
      els[label === 'mic' ? 'micActivity' : 'sysActivity'].classList.remove('active');
    },
    onFrameProcessed: (probs) => {
      const state = channelState[label];
      state.lastSpeechProb = probs.isSpeech;
      if (probs.isSpeech > state.maxProbSeen) state.maxProbSeen = probs.isSpeech;
      if (probs.isSpeech > SILERO_PROB_THRESHOLD) {
        state.hangoverUntil = performance.now() + SILERO_HANGOVER_MS;
      }
    },
  });
  await vad.start();
  return vad;
}

function isChannelActive(label) {
  const state = channelState[label];
  const now = performance.now();
  return (
    state.isSpeaking ||
    state.lastSpeechProb > SILERO_PROB_THRESHOLD ||
    now < state.hangoverUntil
  );
}

async function start() {
  els.start.disabled = true;
  els.stop.disabled = false;
  setStatus('requesting microphone…');

  // Disable mic noise suppression: it can attenuate quieter speech below
  // Silero's threshold, and AssemblyAI handles realistic background noise
  // well. Keep echo cancellation on so speakers don't loop back into the mic.
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: true,
      noiseSuppression: false,
      autoGainControl: true,
      channelCount: 1,
    },
  });

  setStatus('requesting screen + system audio (check "Share audio")…');
  systemStream = await navigator.mediaDevices.getDisplayMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    video: true,
  });
  systemStream.getVideoTracks().forEach((t) => t.stop());
  if (systemStream.getAudioTracks().length === 0) {
    throw new Error('No system audio track. Re-share the screen and check "Share audio" in the picker.');
  }

  setStatus('fetching streaming token…');
  const token = await fetchTempToken();

  setStatus('opening AssemblyAI streaming session…');
  await openAaiSocket(token);

  setStatus('setting up audio graph…');
  audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE, latencyHint: 'interactive' });
  await audioCtx.audioWorklet.addModule('/channel-processor.js');

  const micSource = audioCtx.createMediaStreamSource(micStream);
  const sysSource = audioCtx.createMediaStreamSource(systemStream);

  micWorklet = new AudioWorkletNode(audioCtx, 'channel-processor', {
    numberOfInputs: 1, numberOfOutputs: 0,
    processorOptions: { label: 'mic' },
  });
  sysWorklet = new AudioWorkletNode(audioCtx, 'channel-processor', {
    numberOfInputs: 1, numberOfOutputs: 0,
    processorOptions: { label: 'system' },
  });

  micWorklet.port.onmessage = (e) => {
    micQueue.push(e.data);
    paintLevel(els.micLevel, e.data.rmsDb);
    if (e.data.rmsDb > channelState.mic.maxRmsDb) channelState.mic.maxRmsDb = e.data.rmsDb;
  };
  sysWorklet.port.onmessage = (e) => {
    sysQueue.push(e.data);
    paintLevel(els.sysLevel, e.data.rmsDb);
    if (e.data.rmsDb > channelState.system.maxRmsDb) channelState.system.maxRmsDb = e.data.rmsDb;
  };

  micSource.connect(micWorklet);
  sysSource.connect(sysWorklet);

  setStatus('loading Silero VAD…');
  [micVad, sysVad] = await Promise.all([
    makeChannelVad(micStream, 'mic'),
    makeChannelVad(systemStream, 'system'),
  ]);

  pairTimer = setInterval(drainPairs, 20);

  // After 3 s of streaming, sanity-check that both pipelines are actually live.
  // A common gotcha: user shared a screen with no audio playing (or didn't
  // check "Share audio"), so the sys track is silent. Another: Silero never
  // produces a non-zero probability, which means we're double-sourcing the
  // MediaStream and Silero sees silence.
  watchdogTimer = setTimeout(() => {
    const issues = [];
    if (channelState.mic.maxRmsDb < -70) issues.push('mic audio looks silent (check OS input + device)');
    if (channelState.system.maxRmsDb < -70) issues.push('system audio looks silent (re-share with "Share audio", or play sound in the shared tab — full-screen capture on macOS does NOT include audio)');
    if (channelState.mic.maxProbSeen < 0.1 && channelState.mic.maxRmsDb > -60) issues.push('Silero VAD on mic never fired even though mic has audio (stream-source conflict?)');
    if (channelState.system.maxProbSeen < 0.1 && channelState.system.maxRmsDb > -60) issues.push('Silero VAD on system never fired even though system has audio (stream-source conflict?)');
    if (issues.length) {
      console.warn('watchdog:', issues);
      setStatus('warn: ' + issues.join(' | '));
    }
  }, 3000);

  setStatus('streaming…');
}

function drainPairs() {
  while (micQueue.length && sysQueue.length) {
    const m = micQueue.shift();
    const s = sysQueue.shift();
    forwardSlot(m, s);
  }
  const MAX_DRIFT = 10;
  if (micQueue.length > sysQueue.length + MAX_DRIFT) {
    micQueue.splice(0, micQueue.length - sysQueue.length - MAX_DRIFT);
  } else if (sysQueue.length > micQueue.length + MAX_DRIFT) {
    sysQueue.splice(0, sysQueue.length - micQueue.length - MAX_DRIFT);
  }
}

function forwardSlot(mic, sys) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;

  const micActive = isChannelActive('mic');
  const sysActive = isChannelActive('system');

  let pcm;
  let source;
  if (micActive && sysActive) {
    pcm = mixInt16(new Int16Array(mic.pcm), new Int16Array(sys.pcm));
    source = 'mixed';
  } else if (micActive) {
    pcm = new Int16Array(mic.pcm);
    source = 'mic';
  } else if (sysActive) {
    pcm = new Int16Array(sys.pcm);
    source = 'system';
  } else {
    pcm = new Int16Array(FRAME_SAMPLES);
    source = 'silent';
  }

  const startMs = (sentSamples * 1000) / SAMPLE_RATE;
  sentSamples += FRAME_SAMPLES;
  const endMs = (sentSamples * 1000) / SAMPLE_RATE;
  timeline.push({ startMs, endMs, source });
  stats[source]++;
  lastDecision = source;

  ws.send(pcm.buffer);

  if (timeline.length > 4000) timeline.splice(0, 2000);
  updateStats();
}

function mixInt16(a, b) {
  const out = new Int16Array(a.length);
  for (let i = 0; i < a.length; i++) {
    let v = (a[i] + b[i]) >> 1;
    if (v > 32767) v = 32767;
    else if (v < -32768) v = -32768;
    out[i] = v;
  }
  return out;
}

function openAaiSocket(token) {
  return new Promise((resolve, reject) => {
    const url = buildAaiWsUrl(token);
    ws = new WebSocket(url);
    ws.binaryType = 'arraybuffer';
    ws.onmessage = (event) => {
      let msg;
      try { msg = JSON.parse(event.data); } catch { return; }
      handleAaiMessage(msg, resolve);
    };
    ws.onerror = (err) => { console.error('AAI WS error', err); reject(new Error('AssemblyAI WebSocket error (see console)')); };
    ws.onclose = (ev) => { setStatus(`session closed (${ev.code})`); console.log('WS close', ev.code, ev.reason); };
  });
}

function handleAaiMessage(msg, resolveOpen) {
  switch (msg.type) {
    case 'Begin':
      sessionId = msg.id;
      setStatus(`session ${sessionId} ready`);
      if (resolveOpen) resolveOpen();
      break;
    case 'Turn':
      renderTurn(msg);
      break;
    case 'Termination':
      setStatus('session terminated');
      break;
    default:
      console.log('AAI msg', msg);
  }
}

function lookupSource(audioMs) {
  let lo = 0, hi = timeline.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const slot = timeline[mid];
    if (audioMs < slot.startMs) hi = mid - 1;
    else if (audioMs >= slot.endMs) lo = mid + 1;
    else return slot.source;
  }
  return null;
}

function dominantSourceForTurn(turn) {
  const counts = { mic: 0, system: 0, mixed: 0, silent: 0 };
  const words = Array.isArray(turn.words) ? turn.words : [];
  if (words.length === 0) {
    const t = typeof turn.audio_start === 'number' ? turn.audio_start : null;
    if (t == null) return 'unknown';
    return lookupSource(t) || 'unknown';
  }
  for (const w of words) {
    const mid = (w.start + w.end) / 2;
    const src = lookupSource(mid);
    if (src && counts[src] != null) counts[src]++;
  }
  let best = 'unknown';
  let bestCount = -1;
  for (const k of Object.keys(counts)) {
    if (counts[k] > bestCount) { bestCount = counts[k]; best = k; }
  }
  if (best === 'silent') {
    const nonSilent = Object.entries(counts).filter(([k]) => k !== 'silent');
    nonSilent.sort((a, b) => b[1] - a[1]);
    if (nonSilent[0] && nonSilent[0][1] > 0) best = nonSilent[0][0];
  }
  return best;
}

function shortSourcePrefix(s) {
  switch (s) {
    case 'mic': return 'mic';
    case 'system': return 'sys';
    case 'mixed': return 'mix';
    case 'silent': return 'sil';
    default: return '?';
  }
}

// AAI's per-word objects carry a `speaker` letter (A/B/C/...) when speaker_labels=true.
// We want each rendered label to read like "mic:A" / "sys:B" so the demo's
// channel→speaker grouping is visible at a glance.
function buildSpeakerLabels(turn, dominantSource) {
  const words = Array.isArray(turn.words) ? turn.words : [];
  const labels = new Set();
  for (const w of words) {
    if (!w.speaker) continue;
    // Prefer the source channel of the slot the word actually fell in,
    // so a "mixed" turn that's mostly sys still labels its sys-side words "sys:X".
    const mid = (w.start + w.end) / 2;
    const src = lookupSource(mid) || dominantSource;
    labels.add(`${shortSourcePrefix(src)}:${w.speaker}`);
  }
  if (labels.size > 0) return Array.from(labels).join(',');
  if (turn.speaker) return `${shortSourcePrefix(dominantSource)}:${turn.speaker}`;
  return `${shortSourcePrefix(dominantSource)}:—`;
}

function renderTurn(turn) {
  const text = turn.transcript || '';
  if (!turn.end_of_turn) {
    els.partial.textContent = text;
    return;
  }
  els.partial.textContent = '';
  if (!text.trim()) return;

  const source = dominantSourceForTurn(turn);
  const speakerLabel = buildSpeakerLabels(turn, source);

  const row = document.createElement('div');
  row.className = `turn turn-${source}`;

  const meta = document.createElement('span');
  meta.className = 'turn-meta';
  meta.textContent = `[${speakerLabel}]`;

  const body = document.createElement('span');
  body.className = 'turn-text';
  body.textContent = ' ' + text;

  row.appendChild(meta);
  row.appendChild(body);
  els.transcript.appendChild(row);
  els.transcript.scrollTop = els.transcript.scrollHeight;
}

async function stop() {
  els.start.disabled = false;
  els.stop.disabled = true;
  setStatus('stopping…');

  if (pairTimer) { clearInterval(pairTimer); pairTimer = null; }
  if (watchdogTimer) { clearTimeout(watchdogTimer); watchdogTimer = null; }

  if (micVad) { try { await micVad.destroy(); } catch {} micVad = null; }
  if (sysVad) { try { await sysVad.destroy(); } catch {} sysVad = null; }

  // Stop the cloned tracks we handed to MicVAD.
  for (const label of ['mic', 'system']) {
    const vs = channelState[label].vadStream;
    if (vs) { vs.getTracks().forEach((t) => t.stop()); channelState[label].vadStream = null; }
  }

  if (ws && ws.readyState === WebSocket.OPEN) {
    try { ws.send(JSON.stringify({ type: 'Terminate' })); } catch {}
    setTimeout(() => { try { ws.close(); } catch {} }, 300);
  }

  if (micWorklet) { try { micWorklet.disconnect(); } catch {} micWorklet = null; }
  if (sysWorklet) { try { sysWorklet.disconnect(); } catch {} sysWorklet = null; }
  if (audioCtx) { audioCtx.close().catch(() => {}); audioCtx = null; }
  if (micStream) { micStream.getTracks().forEach((t) => t.stop()); micStream = null; }
  if (systemStream) { systemStream.getTracks().forEach((t) => t.stop()); systemStream = null; }

  micQueue = [];
  sysQueue = [];
  timeline = [];
  sentSamples = 0;
  stats = { mic: 0, system: 0, mixed: 0, silent: 0 };
  channelState.mic = { lastSpeechProb: 0, maxProbSeen: 0, hangoverUntil: 0, isSpeaking: false, maxRmsDb: -140, vadStream: null };
  channelState.system = { lastSpeechProb: 0, maxProbSeen: 0, hangoverUntil: 0, isSpeaking: false, maxRmsDb: -140, vadStream: null };

  setStatus('idle');
}

els.start.addEventListener('click', () => {
  start().catch((err) => {
    console.error(err);
    setStatus('error: ' + err.message);
    stop();
  });
});
els.stop.addEventListener('click', stop);
