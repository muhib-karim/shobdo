/**
 * AudioWorkletProcessor for <150 ms first-audio 24 kHz streaming TTS playback with 3s ring buffer & 8 ms crossfade.
 * License: Apache-2.0
 */

const RING_SAMPLES = 72000; // 3.0 s @ 24 kHz
const XFADE = 192;          // 8 ms @ 24 kHz

class ShobdoTTSRingProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ring = new Float32Array(RING_SAMPLES);
    this.readPos = 0;
    this.writePos = 0;
    this.available = 0;
    this.port.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === "CLEAR") {
        this.readPos = this.writePos = this.available = 0;
        return;
      }
      if (msg.type === "PUSH" && msg.pcm instanceof Float32Array) {
        const src = msg.pcm;
        const n = Math.min(src.length, RING_SAMPLES - this.available);
        for (let i = 0; i < n; i++) {
          let val = src[i];
          if (i < XFADE && this.available > 0) val *= (i + 1) / XFADE;
          this.ring[this.writePos] = val;
          this.writePos = (this.writePos + 1) % RING_SAMPLES;
        }
        this.available += n;
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0]?.[0];
    if (!out) return true;
    for (let i = 0; i < out.length; i++) {
      if (this.available > 0) {
        out[i] = this.ring[this.readPos];
        this.readPos = (this.readPos + 1) % RING_SAMPLES;
        this.available--;
      } else {
        out[i] = 0.0;
      }
    }
    return true;
  }
}

if (typeof registerProcessor === "function") {
  registerProcessor("shobdo-tts-ring", ShobdoTTSRingProcessor);
}
