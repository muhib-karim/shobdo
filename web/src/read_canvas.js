/**
 * 1:1 zero-dependency ESM mirror of shobdo_read/postprocess.py H=48 bilinear RGB resize/normalize + image limits.
 * Worker-safe (no window/document). License: Apache-2.0
 */

export const MAX_IMAGE_PIXELS = 16_000_000;
export const MAX_IMAGE_BYTES = 10_000_000;

export function validateImageLimits(width, height, byteSize) {
  if (width <= 0 || height <= 0) throw new Error(`Invalid image dimensions: ${width}x${height}`);
  if (width * height > MAX_IMAGE_PIXELS) throw new Error(`Image exceeds 16 MP safety cap: ${width}x${height}`);
  if (byteSize > MAX_IMAGE_BYTES) throw new Error(`Image exceeds 10 MB safety cap: ${byteSize} bytes`);
}

export function resizeAndNormalizeLineRgb(rgb, inW, inH, targetH = 48, maxW = 640) {
  if (inW <= 0 || inH <= 0) throw new Error("Input dimensions must be positive");
  const scale = targetH / inH;
  const outW = Math.max(8, Math.min(maxW, Math.round(inW * scale)));
  const outH = targetH;
  const plane = outH * outW;
  const data = new Float32Array(3 * plane);
  for (let y = 0; y < outH; y++) {
    const sy = ((y + 0.5) * inH) / outH - 0.5;
    const y0 = Math.max(0, Math.min(inH - 1, Math.floor(sy)));
    const y1 = Math.min(inH - 1, y0 + 1);
    const wy = Math.max(0.0, Math.min(1.0, sy - y0));
    for (let x = 0; x < outW; x++) {
      const sx = ((x + 0.5) * inW) / outW - 0.5;
      const x0 = Math.max(0, Math.min(inW - 1, Math.floor(sx)));
      const x1 = Math.min(inW - 1, x0 + 1);
      const wx = Math.max(0.0, Math.min(1.0, sx - x0));
      const i00 = (y0 * inW + x0) * 3;
      const i01 = (y0 * inW + x1) * 3;
      const i10 = (y1 * inW + x0) * 3;
      const i11 = (y1 * inW + x1) * 3;
      const pix = y * outW + x;
      for (let c = 0; c < 3; c++) {
        const v =
          rgb[i00 + c] * (1.0 - wx) * (1.0 - wy) +
          rgb[i01 + c] * wx * (1.0 - wy) +
          rgb[i10 + c] * (1.0 - wx) * wy +
          rgb[i11 + c] * wx * wy;
        data[c * plane + pix] = (v / 255.0 - 0.5) / 0.5;
      }
    }
  }
  return { data, height: outH, width: outW };
}

export function rgbaToRgb(rgba, width, height) {
  const out = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    out[j] = rgba[i]; out[j + 1] = rgba[i + 1]; out[j + 2] = rgba[i + 2];
  }
  return out;
}
