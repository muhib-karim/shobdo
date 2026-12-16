/**
 * Browser/Worker ONNX Runtime Web runner for Shobdo Read (DBNet-Lite + SVTR-CTC + confidence-gated Sense <fix>).
 * License: Apache-2.0
 */

import { resizeAndNormalizeLineRgb, validateImageLimits } from "./read_canvas.js";
import { ctcDecodeWithConf, shouldRouteToSenseFix, sortReadingOrder, unclipBoxAnisotropic } from "./read_postprocess.js";

function resizeRgbToChw(rgb, inW, inH, outW = 512, outH = 512) {
  const plane = outH * outW, data = new Float32Array(3 * plane);
  for (let y = 0; y < outH; y++) {
    const sy = ((y + 0.5) * inH) / outH - 0.5, y0 = Math.max(0, Math.min(inH - 1, Math.floor(sy))), y1 = Math.min(inH - 1, y0 + 1), wy = Math.max(0, Math.min(1, sy - y0));
    for (let x = 0; x < outW; x++) {
      const sx = ((x + 0.5) * inW) / outW - 0.5, x0 = Math.max(0, Math.min(inW - 1, Math.floor(sx))), x1 = Math.min(inW - 1, x0 + 1), wx = Math.max(0, Math.min(1, sx - x0));
      const i00 = (y0 * inW + x0) * 3, i01 = (y0 * inW + x1) * 3, i10 = (y1 * inW + x0) * 3, i11 = (y1 * inW + x1) * 3, pix = y * outW + x;
      for (let c = 0; c < 3; c++) {
        const v = rgb[i00 + c] * (1 - wx) * (1 - wy) + rgb[i01 + c] * wx * (1 - wy) + rgb[i10 + c] * (1 - wx) * wy + rgb[i11 + c] * wx * wy;
        data[c * plane + pix] = (v / 255.0 - 0.5) / 0.5;
      }
    }
  }
  return data;
}

export function extractLineBoxesFromProbMap(probData, pH, pW, origW, origH, thresh = 0.35, minBandH = 4) {
  if (!probData || pH <= 0 || pW <= 0) return [];
  const rowSpans = Array.from({ length: pH }, (_, r) => {
    let x0 = -1, x1 = -1;
    for (let c = 0, off = r * pW; c < pW; c++) if (probData[off + c] >= thresh) { if (x0 < 0) x0 = c; x1 = c + 1; }
    return x0 >= 0 ? [x0, x1] : null;
  });
  const boxes = [], sx = origW / pW, sy = origH / pH;
  for (let r = 0; r < pH; ) {
    if (!rowSpans[r]) { r++; continue; }
    const y0 = r; let [x0, x1] = rowSpans[r];
    while (r < pH && rowSpans[r]) { x0 = Math.min(x0, rowSpans[r][0]); x1 = Math.max(x1, rowSpans[r][1]); r++; }
    if ((r - y0) >= minBandH && (x1 - x0) >= minBandH) boxes.push([x0 * sx, y0 * sy, x1 * sx, r * sy]);
  }
  return boxes;
}

export class ReadONNXEngine {
  constructor(ort, detSession, recSession, opts = {}) {
    this.ort = ort; this.detSession = detSession; this.recSession = recSession;
    this.meta = opts?.meta || (Array.isArray(opts?.symbols) ? opts : null);
    this.symbols = opts?.symbols || this.meta?.symbols || null;
    this.confThreshold = opts?.confThreshold ?? 0.92; this.detSize = opts?.detSize || 512; this.detThresh = opts?.detThresh ?? 0.35;
  }
  async detectLines(rgb, width, height) {
    if (!this.detSession) return [[0, 0, width, height]];
    const sz = this.detSize, out = await this.detSession.run({ image: new this.ort.Tensor("float32", resizeRgbToChw(rgb, width, height, sz, sz), [1, 3, sz, sz]) });
    const pT = out.prob_map || Object.values(out)[0];
    if (!pT?.data || !pT?.dims || pT.dims.length < 2) return [[0, 0, width, height]];
    const boxes = extractLineBoxesFromProbMap(pT.data, pT.dims[pT.dims.length - 2], pT.dims[pT.dims.length - 1], width, height, this.detThresh);
    return boxes.length ? boxes : [[0, 0, width, height]];
  }
  async recognizeLineRgb(rgb, width, height) {
    const { data, height: h, width: w } = resizeAndNormalizeLineRgb(rgb, width, height, 48, 640);
    const out = await this.recSession.run({ line_img: new this.ort.Tensor("float32", data, [1, 3, h, w]) }), lp = out.log_probs.data, [, tSteps, vocab] = out.log_probs.dims;
    const frames = Array.from({ length: tSteps }, (_, t) => {
      let bId = 0, bLp = -Infinity, off = t * vocab;
      for (let v = 0; v < vocab; v++) if (lp[off + v] > bLp) { bLp = lp[off + v]; bId = v; }
      return [bId, Math.exp(bLp)];
    });
    const { text, conf } = ctcDecodeWithConf(frames, 0, this.symbols);
    return { text, conf, needsSenseFix: shouldRouteToSenseFix(text, conf, this.confThreshold) };
  }
  async recognizeDocument(rgb, width, height, byteSize, boxes = null, senseFixFn = null) {
    validateImageLimits(width, height, byteSize);
    const results = [];
    for (const rawBox of (boxes ?? (await this.detectLines(rgb, width, height)))) {
      const b = unclipBoxAnisotropic(rawBox), x0 = Math.max(0, Math.floor(b[0])), y0 = Math.max(0, Math.floor(b[1])), x1 = Math.min(width, Math.ceil(b[2])), y1 = Math.min(height, Math.ceil(b[3]));
      const cw = Math.max(1, x1 - x0), ch = Math.max(1, y1 - y0), crop = new Uint8Array(cw * ch * 3);
      for (let y = 0; y < ch; y++) crop.set(rgb.subarray(((y0 + y) * width + x0) * 3, ((y0 + y) * width + x0 + cw) * 3), y * cw * 3);
      const rec = await this.recognizeLineRgb(crop, cw, ch), finalText = rec.needsSenseFix && senseFixFn ? await senseFixFn(rec.text) : rec.text;
      results.push({ box: [x0, y0, x1, y1], rawText: rec.text, text: finalText, conf: rec.conf, senseFixed: Boolean(rec.needsSenseFix && senseFixFn) });
    }
    return sortReadingOrder(results);
  }
}
