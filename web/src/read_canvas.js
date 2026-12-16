/**
 * 1:1 zero-dependency ESM mirror of shobdo_read/postprocess.py H=48 bilinear RGB resize/normalize + image limits.
 * Worker-safe (no window/document). License: Apache-2.0
 */
export const MAX_IMAGE_PIXELS = 16_000_000, MAX_IMAGE_BYTES = 10_000_000;
export function validateImageLimits(w, h, bytes) {
  if (w <= 0 || h <= 0) throw new Error(`Invalid image dimensions: ${w}x${h}`);
  if (w * h > MAX_IMAGE_PIXELS) throw new Error(`Image exceeds 16 MP safety cap: ${w}x${h}`);
  if (bytes > MAX_IMAGE_BYTES) throw new Error(`Image exceeds 10 MB safety cap: ${bytes} bytes`);
}
export function resizeAndNormalizeLineRgb(rgb, inW, inH, targetH = 48, maxW = 640) {
  if (inW <= 0 || inH <= 0) throw new Error("Input dimensions must be positive");
  const outW = Math.max(8, Math.min(maxW, Math.round((inW * targetH) / inH))), outH = targetH, plane = outH * outW, data = new Float32Array(3 * plane);
  for (let y = 0; y < outH; y++) {
    const sy = ((y + 0.5) * inH) / outH - 0.5, y0 = Math.max(0, Math.min(inH - 1, Math.floor(sy))), y1 = Math.min(inH - 1, y0 + 1), wy = Math.max(0.0, Math.min(1.0, sy - y0));
    for (let x = 0; x < outW; x++) {
      const sx = ((x + 0.5) * inW) / outW - 0.5, x0 = Math.max(0, Math.min(inW - 1, Math.floor(sx))), x1 = Math.min(inW - 1, x0 + 1), wx = Math.max(0.0, Math.min(1.0, sx - x0));
      const i00 = (y0 * inW + x0) * 3, i01 = (y0 * inW + x1) * 3, i10 = (y1 * inW + x0) * 3, i11 = (y1 * inW + x1) * 3, pix = y * outW + x;
      for (let c = 0; c < 3; c++) data[c * plane + pix] = ((rgb[i00 + c] * (1 - wx) * (1 - wy) + rgb[i01 + c] * wx * (1 - wy) + rgb[i10 + c] * (1 - wx) * wy + rgb[i11 + c] * wx * wy) / 255.0 - 0.5) / 0.5;
    }
  }
  return { data, height: outH, width: outW };
}
export function rgbaToRgb(rgba, w, h) {
  const out = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { out[j] = rgba[i]; out[j + 1] = rgba[i + 1]; out[j + 2] = rgba[i + 2]; }
  return out;
}
