# Dual-channel streaming with per-channel diarization on a single AssemblyAI session

This is a browser-based proof of concept that captures **microphone** and **system audio** as two independent channels, but transcribes them with **one** AssemblyAI Universal-3 Pro streaming session — preserving per-channel diarization without paying for two concurrent streams.

The technique works for any application that needs to capture and diarize a local speaker plus a remote audio source — meeting-notes products, live-transcription tools for screen-shared calls, etc.

---

## The problem

A common need: capture two channels of conversation (your mic and whatever's playing through your speakers), and get a **diarized** transcript that attributes each utterance to the correct source.

The naive options aren't great:

| Approach | Per-channel attribution? | Diarization quality | Sessions billed |
|---|---|---|---|
| One session per channel | Yes (trivially) | Best | **2 ×** |
| Mix both channels to mono, one session | No — speakers from mic and system are blended | Degraded by acoustic mismatch | 1 × |
| Open/close session based on VAD | Partial | **Broken** — diarization needs continuous embeddings across the whole session |  ≤ 1 × |

This repo demonstrates a fourth option that gets per-channel diarization *and* a single billed session *and* preserves diarization quality.

---

## The approach

**One mono stream is sent to AssemblyAI.** What that stream contains, moment-to-moment, is decided by the client:

```
mic talking, system quiet     →  send mic's 50 ms PCM frame
system talking, mic quiet     →  send system's 50 ms PCM frame
both talking at once          →  send (mic + system) / 2 as a mixed frame
both silent                   →  send 50 ms of silence
```

So the single mono stream going to AAI is a **time-domain quilt** of whichever source was relevant. AAI transcribes and diarizes it like one continuous conversation. The model never sees mixed audio except during real overlap — most of the time it sees clean single-source audio.

As frames are sent, the client also records a local timeline: *"from session-time 1200 ms to 1250 ms I sent mic, 1250 to 1300 I sent system, …"*

When AAI returns transcripts with word-level timestamps, the client looks each word's timestamp up in the timeline and stamps it with its source channel. AAI has no idea any of this is happening.

The result: **streaming diarization scoped per source channel from one billed session.**

---

## Architecture

```
microphone ──┬─→ original MediaStream ─→ Framer (Float32 → 16 kHz Int16 PCM, 50 ms chunks)
             └─→ cloned MediaStream   ─→ Silero VAD ─→ "is this speech right now?"

system     ──┬─→ original MediaStream ─→ Framer (Float32 → 16 kHz Int16 PCM, 50 ms chunks)
audio        └─→ cloned MediaStream   ─→ Silero VAD ─→ "is this speech right now?"

                                       ┌─────────────┐
                  mic-pcm + sys-pcm ──→ │   pairing   │
                  mic-vad + sys-vad ──→ │   + slot    │ ── one 50 ms PCM frame ──┐
                                       │   decision  │                          │
                                       └─────────────┘                          │
                                                                                ▼
                                                          AssemblyAI v3 streaming WebSocket
                                                                                │
                                                                                ▼
                                       Turn messages with words[]·start/end ─────┐
                                                                                 │
                                                       timeline lookup           │
                                              (word's audioMs → source channel)  │
                                                                                 ▼
                                                  rendered: [mic:A] / [sys:B] / [mix:A]
```

### Why the clone?

Chromium has a longstanding quirk: if you create two `MediaStreamAudioSourceNode`s from the same `MediaStream`, the second one silently produces silence. Our framing worklet and Silero each need to read from the same capture, so we hand Silero an independent `MediaStream` produced by `stream.clone()` (which clones the underlying `MediaStreamTrack`s). Same hardware, same audio in both branches; the browser is just happy because they're distinct stream objects.

This is the single biggest gotcha — if you wire it without cloning, the level meter and AAI transcripts will work (the framer got the source first) but VAD probabilities will stay pinned at 0 and your channel switcher will be flying blind.

---

## How it works, in detail

### 1. Capture

```js
const micStream = await navigator.mediaDevices.getUserMedia({
  audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: true, channelCount: 1 },
});
const systemStream = await navigator.mediaDevices.getDisplayMedia({
  audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  video: true, // required by Chromium; we discard the video track immediately
});
systemStream.getVideoTracks().forEach((t) => t.stop());
```

User has to check **"Share audio"** in Chrome's screen-share dialog. On macOS, the *Entire Screen* option doesn't capture audio — only tab/window options do.

`noiseSuppression: false` on mic — Chrome's NS can attenuate quieter speech below Silero's threshold, and AAI's models are robust to background noise, so the trade-off favors letting the original signal through.

### 2. One AudioContext at 16 kHz

```js
audioCtx = new AudioContext({ sampleRate: 16000, latencyHint: 'interactive' });
```

Setting the context's sample rate to 16 kHz means the browser's resampler handles 48 kHz → 16 kHz conversion for both input streams using a high-quality polyphase filter. We avoid hand-rolling FIR anti-alias + decimation, which is where most naive implementations introduce aliasing.

### 3. Framing worklet

`public/channel-processor.js` is an `AudioWorkletProcessor` instantiated once per channel. It frames the incoming Float32 audio into fixed 800-sample (50 ms) windows, converts to 16-bit little-endian PCM, computes RMS for the UI level meter, and posts each frame to the main thread.

50 ms is the minimum chunk size AAI v3 accepts.

### 4. Silero VAD per channel

```js
const clonedStream = new MediaStream(stream.getAudioTracks().map((t) => t.clone()));
const vad = await window.vad.MicVAD.new({
  audioContext: audioCtx,
  getStream: async () => clonedStream,
  pauseStream: async () => {},
  resumeStream: async (s) => s,
  model: 'v5',
  baseAssetPath: '/vendor/vad/',
  onnxWASMBasePath: '/vendor/ort/',
  onFrameProcessed: (probs) => { /* track lastSpeechProb */ },
  onSpeechStart: () => { /* set isSpeaking flag */ },
  onSpeechEnd:   () => { /* clear isSpeaking flag */ },
});
```

Silero v5 runs in its own AudioWorklet under the shared AudioContext, executing ONNX inference via `onnxruntime-web` on roughly every 32 ms (512-sample) frame.

`onFrameProcessed` gives us per-frame speech probability (0–1). We threshold at **0.35** and apply a **600 ms hangover** so inter-word probability dips don't fragment a phrase. We also OR-in `isSpeaking` (toggled by `onSpeechStart`/`onSpeechEnd`) as a debounced fallback — belt and suspenders against the threshold-based path missing a syllable.

### 5. The switcher

Every 20 ms, a drain loop pairs the most recent mic and system PCM frames and decides:

```js
const micActive = isChannelActive('mic');
const sysActive = isChannelActive('system');

if (micActive && sysActive) { pcm = mixInt16(mic.pcm, sys.pcm); source = 'mixed'; }
else if (micActive)         { pcm = mic.pcm;                    source = 'mic'; }
else if (sysActive)         { pcm = sys.pcm;                    source = 'system'; }
else                        { pcm = silence;                    source = 'silent'; }

timeline.push({ startMs, endMs, source });
sentSamples += FRAME_SAMPLES;
ws.send(pcm.buffer);
```

The mix is a sum-then-halve (`(a + b) >> 1`) which avoids clipping at the cost of 6 dB attenuation — diarization tolerates attenuation much better than hard clipping.

Silence is sent (rather than skipping the slot) so the AAI session's audio-time stays glued to wall-clock. That makes the timeline → channel lookup a simple binary search on monotonic ranges.

### 6. AAI session

```js
const params = new URLSearchParams({
  token,
  sample_rate: '16000',
  encoding: 'pcm_s16le',
  speech_model: 'u3-rt-pro',
  speaker_labels: 'true',
  format_turns: 'true',
});
const ws = new WebSocket(`wss://streaming.assemblyai.com/v3/ws?${params}`);
```

The temp token is fetched from the local backend (`/api/token`) so the AssemblyAI API key never enters the browser.

### 7. Attribution

When a `Turn` message arrives with `words[]`, we walk each word, take the midpoint of its `start`/`end` timestamps, binary-search the timeline for the matching slot, and emit a label like `mic:A` or `sys:B`. A turn that bridges a channel switch shows multiple labels, e.g. `[sys:C, mix:B, mic:B]`, which is exactly the cross-channel evidence the demo is meant to expose.

---

## Run it locally

```bash
git clone <this repo>
cd <repo dir>
cp .env.example .env       # paste your AssemblyAI API key
npm install
npm run dev                # http://localhost:3000
```

Open Chrome (this *will not* work in Safari or on mobile — see "Caveats" below), click **Start capture**, grant mic permission, then in the screen-share picker choose any tab or window with audio and **check the "Share audio" box**. Talk, play audio in the shared tab, watch the transcript.

### Required env vars

| Var | Required | Notes |
|---|---|---|
| `ASSEMBLYAI_API_KEY` | yes | Server-side only; used to mint temp tokens for the browser |
| `PORT` | no | Defaults to 3000 |

---

## Files

| File | What it does |
|---|---|
| `server.js` | Express server. Serves `public/`, plus `/vendor/vad` and `/vendor/ort` from `node_modules` for Silero + ONNX Runtime. Exposes `/api/token` to mint AAI streaming temp tokens. |
| `public/index.html` | UI: start/stop, per-channel level + activity dots, stats line (live VAD probabilities + current routing decision), transcript. |
| `public/app.js` | Capture, AudioContext setup, framing-worklet wiring, Silero per channel, pairing/switching loop, AAI WebSocket, timeline → channel attribution, rendering. |
| `public/channel-processor.js` | `AudioWorkletProcessor` that frames a mono input into 50 ms Int16 PCM windows and posts them to the main thread. |

---

## Caveats and known limits

- **Browser support: desktop Chromium only.** Requires `getDisplayMedia({ audio: true })`, which is missing on iOS Safari entirely and lacks system-audio support on Android browsers.
- **Echo bleed.** If the shared tab is also playing through the user's speakers and the mic picks it up, both VADs trigger simultaneously → switcher routes to `mixed`. Mitigation: wear headphones, or implement an adaptive echo canceller against the system stream. The current `echoCancellation: true` on the mic handles the *playback* path but not acoustic spill from external speakers.
- **VAD startup lag.** Silero needs to load (~15 MB cold: ORT WASM + v5 model) before VAD is functional. If the user starts speaking in the first 1–2 seconds, the first words may not be routed correctly. The watchdog (3 s after start) warns if VAD or audio is still silent.
- **Streaming diarization assigns single letters (A/B/C/…)** without prior knowledge that mic-side and system-side speakers are disjoint. We prefix the letter with the channel (`mic:A`, `sys:B`) at render time so labels are unambiguous even if AAI reuses a letter across channels.
- **Mobile / native.** The technique transfers to native cleanly — ReplayKit on iOS, `MediaProjection` + `AudioPlaybackCapture` on Android — but the web app itself is desktop-only.

---

## License

MIT.
