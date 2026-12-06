/**
 * Browser/Worker ONNX Runtime Web runner for Shobdo Read (DBNet-Lite + SVTR-CTC + confidence-gated Sense <fix>).
 * Worker-safe (no window/document). License: Apache-2.0
 */

import { resizeAndNormalizeLineRgb, validateImageLimits } from "./read_canvas.js";
import { ctcDecodeWithConf, shouldRouteToSenseFix, sortReadingOrder, unclipBoxAnisotropic } from "./read_postprocess.js";

export class ReadONNXEngine {
  constructor(ort, detSession, recSession, { confThreshold = 0.92 } = {}) {
    this.ort = ort;
    this.detSession = detSession;
    this.recSession = recSession;
    this.confThreshold = confThreshold;
  }

  async recognizeLineRgb(rgb, width, height) {
    const { data, height: h, width: w } = resizeAndNormalizeLineRgb(rgb, width, height, 48, 640);
    const out = await this.recSession.run({ line_img: new this.ort.Tensor("float32", data, [1, 3, h, w]) });
    const lp = out.log_probs.data;
    const [_, tSteps, vocab] = out.log_probs.dims;
    const frames = [];
    for (let t = 0; t < tSteps; t++) {
      let bestId = 0, bestLp = -Infinity;
      const off = t * vocab;
      for (let v = 0; v < vocab; v++) {
        if (lp[off + v] > bestLp) { bestLp = lp[off + v]; bestId = v; }
      }
      frames.push([bestId, Math.exp(bestLp)]);
    }
    const { text, conf } = ctcDecodeWithConf(frames);
    return { text, conf, needsSenseFix: shouldRouteToSenseFix(text, conf, this.confThreshold) };
  }

  async recognizeDocument(rgb, width, height, byteSize, boxes = null, senseFixFn = null) {
    validateImageLimits(width, height, byteSize);
    const lineBoxes = boxes || [[0, 0, width, height]];
    const results = [];
    for (const rawBox of lineBoxes) {
      const box = unclipBoxAnisotropic(rawBox);
      const x0 = Math.max(0, Math.floor(box[0])), y0 = Math.max(0, Math.floor(box[1]));
      const x1 = Math.min(width, Math.ceil(box[2])), y1 = Math.min(height, Math.ceil(box[3]));
      const cw = Math.max(1, x1 - x0), ch = Math.max(1, y1 - y0);
      const crop = new Uint8Array(cw * ch * 3);
      for (let y = 0; y < ch; y++) {
        const srcOff = ((y0 + y) * width + x0) * 3;
        crop.set(rgb.subarray(srcOff, srcOff + cw * 3), y * cw * 3);
      }
      const rec = await this.recognizeLineRgb(crop, cw, ch);
      const finalText = rec.needsSenseFix && senseFixFn ? await senseFixFn(rec.text) : rec.text;
      results.push({ box: [x0, y0, x1, y1], rawText: rec.text, text: finalText, conf: rec.conf, senseFixed: Boolean(rec.needsSenseFix && senseFixFn) });
    }
    return sortReadingOrder(results);
  }
}
