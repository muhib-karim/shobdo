"""Shobdo Read local Bangla OCR ONNX Runtime wrapper (DBNet-Lite + SVTR-LCNet)."""

from __future__ import annotations

import io
import json
from pathlib import Path

from shobdo_read.config import MAX_IMAGE_BYTES
from shobdo_read.postprocess import (
    resize_and_normalize_line_rgb,
    should_route_to_sense_fix,
    sort_reading_order,
    unclip_box_anisotropic,
    validate_image_limits,
)
from shobdo_read.vocab import ctc_decode_with_conf

DEFAULT_CONF_THRESHOLD = 0.92


def _extract_boxes_from_prob_map(pmap, thresh: float = 0.35, min_band_h: int = 4) -> list[tuple[float, float, float, float]]:
    """Extract multi-line text boxes via horizontal row-band projection + horizontal span clustering."""
    h = len(pmap)
    w = len(pmap[0]) if h else 0
    if h == 0 or w == 0:
        return []
    row_spans: list[tuple[int, int] | None] = []
    for r in range(h):
        row = pmap[r]
        xs = [c for c in range(w) if row[c] >= thresh]
        row_spans.append((xs[0], xs[-1] + 1) if xs else None)
    boxes: list[tuple[float, float, float, float]] = []
    r = 0
    while r < h:
        if row_spans[r] is None:
            r += 1
            continue
        y0 = r
        x0, x1 = row_spans[r]  # type: ignore[misc]
        while r < h and row_spans[r] is not None:
            rx0, rx1 = row_spans[r]  # type: ignore[misc]
            if rx0 < x0:
                x0 = rx0
            if rx1 > x1:
                x1 = rx1
            r += 1
        y1 = r
        if (y1 - y0) >= min_band_h and (x1 - x0) >= min_band_h:
            boxes.append(unclip_box_anisotropic((float(x0), float(y0), float(x1), float(y1))))
    if not boxes:
        return [(0.0, 0.0, float(w), float(h))]
    return boxes


class ReadONNX:
    """Local CPU ONNX Runtime inference wrapper for Shobdo Read Bangla OCR."""

    def __init__(self, models_dir: str | Path = "web/models", threads: int = 1, conf_threshold: float = DEFAULT_CONF_THRESHOLD):
        self.models_dir = Path(models_dir)
        self.conf_threshold = float(conf_threshold)
        meta_path = self.models_dir / "shobdo-read-meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
        self.det = ort.InferenceSession(str(self.models_dir / self.meta.get("det_file", "shobdo-read-det-int8.onnx")), opts, providers=["CPUExecutionProvider"])
        self.rec = ort.InferenceSession(str(self.models_dir / self.meta.get("rec_file", "shobdo-read-rec-int8.onnx")), opts, providers=["CPUExecutionProvider"])

    def read_image(self, image_or_bytes, sense=None, conf_threshold: float | None = None) -> list[dict]:
        import numpy as np
        from PIL import Image

        raw_len = 0
        if isinstance(image_or_bytes, (bytes, bytearray)):
            raw_len = len(image_or_bytes)
            if raw_len > MAX_IMAGE_BYTES:
                raise ValueError(f"Image exceeds 10 MB safety cap: {raw_len:,} bytes")
            raw_img = Image.open(io.BytesIO(image_or_bytes))
        elif isinstance(image_or_bytes, (str, Path)):
            p = Path(image_or_bytes)
            raw_len = p.stat().st_size
            if raw_len > MAX_IMAGE_BYTES:
                raise ValueError(f"Image exceeds 10 MB safety cap: {raw_len:,} bytes")
            raw_img = Image.open(p)
        else:
            raw_img = image_or_bytes

        # Enforce 16 MP / 10 MB safety limits BEFORE full RGB pixel decoding (decompression-bomb guard)
        w, h = raw_img.size
        validate_image_limits(w, h, raw_len)
        img = raw_img.convert("RGB")
        det_img = img.resize((512, 512))
        det_arr = (np.asarray(det_img, dtype=np.float32) / 255.0 - 0.5) / 0.5
        det_in = np.transpose(det_arr, (2, 0, 1))[None, ...]
        pmap = self.det.run(None, {"image": det_in})[0][0, 0]
        p_h, p_w = int(pmap.shape[-2]), int(pmap.shape[-1])
        boxes = _extract_boxes_from_prob_map(pmap.tolist())

        eff_thresh = float(self.conf_threshold if conf_threshold is None else conf_threshold)
        results: list[dict] = []
        sx, sy = w / float(p_w), h / float(p_h)
        for x0, y0, x1, y1 in boxes:
            bx0 = max(0, int(x0 * sx))
            by0 = max(0, int(y0 * sy))
            bx1 = min(w, max(bx0 + 1, int(x1 * sx)))
            by1 = min(h, max(by0 + 1, int(y1 * sy)))
            crop = img.crop((bx0, by0, bx1, by1))
            cw, ch = crop.size
            flat_rgb = [v for pix in crop.getdata() for v in pix]
            chw, out_h, out_w = resize_and_normalize_line_rgb(flat_rgb, cw, ch, target_h=48, max_w=640)
            rec_in = np.asarray(chw, dtype=np.float32).reshape(1, 3, out_h, out_w)
            lp = self.rec.run(None, {"line_img": rec_in})[0][0]
            ids = np.argmax(lp, axis=-1).tolist()
            probs = np.exp(np.max(lp, axis=-1)).tolist()
            text, conf = ctc_decode_with_conf(list(zip(ids, probs)))
            if sense is not None and text and should_route_to_sense_fix(text, conf, threshold=eff_thresh):
                text = sense.run(text, mode="<fix>")
            results.append({"text": text, "conf": conf, "box": [bx0, by0, bx1, by1]})
        return sort_reading_order(results)


__all__ = ["DEFAULT_CONF_THRESHOLD", "ReadONNX"]
