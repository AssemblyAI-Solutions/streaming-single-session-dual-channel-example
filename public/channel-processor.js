// AudioWorkletProcessor that frames a mono input stream (at the AudioContext
// sample rate, which we set to 16 kHz) into fixed 50 ms windows of 16-bit
// little-endian PCM and posts each frame to the main thread.
//
// VAD lives on the main thread now (Silero via @ricky0123/vad-web). This
// worklet just handles deterministic 50 ms framing, Float32→Int16 conversion,
// and per-frame RMS for the UI level meter.

const FRAME_SAMPLES = 800; // 50 ms at 16 kHz

class ChannelProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.label = opts.label || 'channel';
    this.buffer = new Float32Array(FRAME_SAMPLES);
    this.bufferIndex = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channel = input[0];
    if (!channel) return true;

    for (let i = 0; i < channel.length; i++) {
      this.buffer[this.bufferIndex++] = channel[i];
      if (this.bufferIndex >= FRAME_SAMPLES) {
        this.flushFrame();
        this.bufferIndex = 0;
      }
    }
    return true;
  }

  flushFrame() {
    let sumSquares = 0;
    for (let i = 0; i < FRAME_SAMPLES; i++) {
      const s = this.buffer[i];
      sumSquares += s * s;
    }
    const rms = Math.sqrt(sumSquares / FRAME_SAMPLES);
    const rmsDb = rms > 1e-7 ? 20 * Math.log10(rms) : -140;

    const pcm = new Int16Array(FRAME_SAMPLES);
    for (let i = 0; i < FRAME_SAMPLES; i++) {
      let s = this.buffer[i];
      if (s > 1) s = 1;
      else if (s < -1) s = -1;
      pcm[i] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
    }

    this.port.postMessage(
      {
        label: this.label,
        pcm: pcm.buffer,
        rmsDb,
        frameMs: 50,
      },
      [pcm.buffer]
    );
  }
}

registerProcessor('channel-processor', ChannelProcessor);
