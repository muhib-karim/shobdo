/**
 * AudioWorkletProcessor for 16 kHz mono mic resampling + Stage-1 energy/ZCR VAD forwarding 320-sample (20 ms) frames.
 * License: Apache-2.0
 */

const FRAME_16K = 320;

class ShobdoMicVadProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(FRAME_16K);
    this.fill = 0;
    this.phase = 0.0;
    this.step = sampleRate / 16000.0;
  }

  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch || !ch.length) return true;
    while (this.phase < ch.length) {
      const i0 = Math.floor(this.phase);
      const i1 = Math.min(ch.length - 1, i0 + 1);
      const frac = this.phase - i0;
      this.buf[this.fill++] = ch[i0] * (1.0 - frac) + ch[i1] * frac;
      this.phase += this.step;
      if (this.fill >= FRAME_16K) {
        let sq = 0.0;
        for (let k = 0; k < FRAME_16K; k++) sq += this.buf[k] * this.buf[k];
        const rms = Math.sqrt(sq / FRAME_16K);
        const frame = this.buf.slice(0);
        this.port.postMessage({ type: "MIC_FRAME", pcm: frame, rms }, [frame.buffer]);
        this.fill = 0;
      }
    }
    this.phase -= ch.length;
    return true;
  }
}

if (typeof registerProcessor === "function") {
  registerProcessor("shobdo-mic-vad", ShobdoMicVadProcessor);
}
