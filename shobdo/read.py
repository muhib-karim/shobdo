"""Shobdo Read local Bangla OCR ONNX Runtime wrapper (DBNet-Lite + SVTR-LCNet)."""

from __future__ import annotations

import io
import json
from pathlib import Path

from shobdo_read.postprocess import (
    resize_and_normalize_line_rgb,
    should_route_to_sense_fix,
    sort_reading_order,
    unclip_box_anisotropic,
    validate_image_limits,
)
from shobdo_read.vocab import ctc_decode_with_conf


def _extract_boxes_from_prob_map(pmap, thresh: float = 0.35) -> list[tuple[float, float, float, float]]:
    h = len(pmap)
    w = len(pmap[0]) if h else 0
    xs, ys = [], []
    for r in range(h):
        row = pmap[r]
        for c in range(w):
            if row[c] >= thresh:
                xs.append(c)
                ys.append(r)
    if not xs:
        return [(0.0, 0.0, float(w), float(h))]
    return [unclip_box_anisotropic((float(min(xs)), float(min(ys)), float(max(xs) + 1), float(max(ys) + 1)))]


class ReadONNX:
    """Local CPU ONNX Runtime inference wrapper for Shobdo Read Bangla OCR."""

    def __init__(self, models_dir: str | Path = "web/models", threads: int = 1):
        self.models_dir = Path(models_dir)
        meta_path = self.models_dir / "shobdo-read-meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
        self.det = ort.InferenceSession(str(self.models_dir / self.meta.get("det_file", "shobdo-read-det-int8.onnx")), opts, providers=["CPUExecutionProvider"])
        self.rec = ort.InferenceSession(str(self.models_dir / self.meta.get("rec_file", "shobdo-read-rec-int8.onnx")), opts, providers=["CPUExecutionProvider"])

    def read_image(self, image_or_bytes, sense=None) -> list[dict]:
        import numpy as np
        from PIL import Image

        raw_len = 0
        if isinstance(image_or_bytes, (bytes, bytearray)):
            raw_len = len(image_or_bytes)
            img = Image.open(io.BytesIO(image_or_bytes)).convert("RGB")
        elif isinstance(image_or_bytes, (str, Path)):
            p = Path(image_or_bytes)
            raw_len = p.stat().st_size
            img = Image.open(p).convert("RGB")
        else:
            img = image_or_bytes.convert("RGB")

        w, h = img.size
        validate_image_limits(w, h, raw_len)
        det_img = img.resize((512, 512))
        det_arr = (np.asarray(det_img, dtype=np.float32) / 255.0 - 0.5) / 0.5
        det_in = np.transpose(det_arr, (2, 0, 1))[None, ...]
        pmap = self.det.run(None, {"image": det_in})[0][0, 0]
        boxes = _extract_boxes_from_prob_map(pmap.tolist())

        results: list[dict] = []
        sx, sy = w / 512.0, h / 512.0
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
            if sense is not None and text and should_route_to_sense_fix(text, conf):
                text = sense.run(text, mode="<fix>")
            results.append({"text": text, "conf": conf, "box": [bx0, by0, bx1, by1]})
        return sort_reading_order(results)


__all__ = ["ReadONNX"]
