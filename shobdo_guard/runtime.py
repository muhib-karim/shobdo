"""Lightweight ONNX Runtime + zero-dep deterministic fusion wrapper for Shobdo Guard v1.0.

License: Apache-2.0.
Zero top-level heavy dependencies (numpy/onnxruntime imported lazily only when ONNX weights exist).
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import time
from typing import Any

from shobdo_guard.model import (
    GuardConfig,
    _softmax,
    decode_pii_bio_logits,
    encode_guard_chunks,
)
from shobdo_guard.pii import (
    INTENT_LABELS,
    SAFETY_LABELS,
    classify_intent,
    classify_safety,
    detect_pii,
    detect_prompt_injection,
    normalize_bengali_digits,
)


def _is_valid_neural_pii_span(span: dict[str, Any]) -> bool:
    """Validate structural invariants of neural BIO PII spans before merging."""
    raw = str(span.get("text") or "")
    if not raw or "\n" in raw or "\r" in raw:
        return False
    s = raw.strip()
    if not s:
        return False
    norm = normalize_bengali_digits(s)
    digits = "".join(ch for ch in norm if ch.isdigit())
    sp_type = str(span.get("type") or "")

    if sp_type == "EMAIL":
        return "@" in s and "." in s.split("@", 1)[-1] and len(s) >= 5 and " " not in s
    if sp_type in ("BD_PHONE", "MOBILE_WALLET"):
        return "." not in norm and 10 <= len(digits) <= 14 and (
            digits.startswith("01") or digits.startswith("8801")
        )
    if sp_type == "IN_PHONE":
        return "." not in norm and 10 <= len(digits) <= 13 and (
            digits.startswith("91") or (len(digits) == 10 and digits[0] in "6789")
        )
    if sp_type == "BD_NID":
        return "." not in norm and len(digits) in (10, 13, 17)
    if sp_type == "BANK_ACCOUNT_IBAN":
        return "." not in norm and (
            len(digits) >= 8
            or (len(norm) >= 12 and norm[:2].isalpha() and norm[2:4].isdigit())
        )
    if sp_type == "DATE":
        return "." not in norm and len(digits) >= 4 and any(
            sep in norm for sep in ("/", "-", " ")
        )
    return False


def _merge_spans(
    det_spans: list[dict[str, Any]],
    neural_spans: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve all deterministic spans and append non-overlapping validated neural spans."""
    merged = [dict(s) for s in det_spans]
    for ns in neural_spans:
        if not _is_valid_neural_pii_span(ns):
            continue
        s, e = int(ns["start"]), int(ns["end"])
        overlaps = any(not (e <= int(ds["start"]) or s >= int(ds["end"])) for ds in merged)
        if not overlaps:
            merged.append(dict(ns))
    merged.sort(key=lambda item: (int(item["start"]), int(item["end"])))
    return merged


class GuardONNX:
    """Enterprise safety, prompt-injection, PII redaction, and intent router for Shobdo Guard.

    Combines live INT8 ONNX inference (when `shobdo-guard-v1-int8.onnx` is available)
    with deterministic `pii.py` fusion for zero-miss enterprise guarantees, and operates
    cleanly in zero-dep fallback mode when weights are absent.
    """

    def __init__(
        self,
        models_dir: str | Path | None = "web/models",
        threads: int = 1,
        *,
        config: GuardConfig | None = None,
        fallback_mode: bool | None = None,
    ) -> None:
        self.threads = max(1, int(threads))
        self.meta: dict[str, Any] = {}
        self.session: Any = None
        self._np: Any = None
        self.model_path: Path | None = None

        resolved_onnx: Path | None = None
        if models_dir is not None:
            raw_path = Path(models_dir)
            resolved_onnx = (
                raw_path
                if raw_path.suffix.lower() == ".onnx"
                else (raw_path / "shobdo-guard-v1-int8.onnx")
            )

        if fallback_mode is True or models_dir is None:
            self.fallback_mode = True
        elif fallback_mode is False:
            if resolved_onnx is None or not resolved_onnx.is_file():
                raise FileNotFoundError(
                    f"Shobdo Guard ONNX model not found: {resolved_onnx}. "
                    "Omit fallback_mode=False or pass fallback_mode=True for zero-dep fallback."
                )
            self.fallback_mode = False
        else:
            self.fallback_mode = not (resolved_onnx is not None and resolved_onnx.is_file())

        if not self.fallback_mode and resolved_onnx is not None:
            self.model_path = resolved_onnx
            cand_meta = [
                resolved_onnx.parent / "shobdo-guard-meta.json",
                resolved_onnx.with_suffix(".json"),
            ]
            meta_p = next((p for p in cand_meta if p.is_file()), None)
            if meta_p is not None:
                self.meta = json.loads(meta_p.read_text(encoding="utf-8"))

        if config is not None:
            self.config = config
        else:
            cfg_meta = self.meta.get("config") if isinstance(self.meta.get("config"), dict) else {}
            valid_keys = {
                "max_seq_len",
                "byte_vocab_size",
                "ngram_buckets",
                "d_model",
                "n_layers",
                "n_heads",
                "d_ff",
                "conv_kernel",
                "n_safety_classes",
                "n_pii_tags",
                "n_intent_classes",
                "dropout",
            }
            filtered = {k: cfg_meta[k] for k in valid_keys if k in cfg_meta}
            self.config = GuardConfig(**filtered) if filtered else GuardConfig()

        if not self.fallback_mode and self.model_path is not None:
            try:
                import numpy as np
                import onnxruntime as ort

                self._np = np
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self.threads
                opts.inter_op_num_threads = 1
                self.session = ort.InferenceSession(
                    str(self.model_path), opts, providers=["CPUExecutionProvider"]
                )
            except ImportError:
                if fallback_mode is False:
                    raise
                self.fallback_mode = True
                self.session = None
                self._np = None
                self.model_path = None

    def _infer_onnx_chunks(
        self, text: str
    ) -> tuple[dict[str, float], list[dict[str, Any]], dict[str, float]]:
        np = self._np
        chunks = encode_guard_chunks(text, config=self.config)
        safety_acc = [0.0] * len(SAFETY_LABELS)
        intent_acc = [0.0] * len(INTENT_LABELS)
        neural_pii: list[dict[str, Any]] = []

        for ch in chunks:
            b_arr = np.asarray([ch["byte_ids"]], dtype=np.int64)
            g_arr = np.asarray([ch["ngram_ids"]], dtype=np.int64)
            m_arr = np.asarray([ch["attention_mask"]], dtype=np.float32)
            s_log, p_log, i_log = self.session.run(
                None,
                {"byte_ids": b_arr, "ngram_ids": g_arr, "attention_mask": m_arr},
            )
            s_probs = _softmax(s_log[0].tolist())
            i_probs = _softmax(i_log[0].tolist())
            for k, p in enumerate(s_probs):
                safety_acc[k] += float(p)
            for k, p in enumerate(i_probs):
                intent_acc[k] += float(p)
            spans_ch = decode_pii_bio_logits(
                p_log[0].tolist(),
                ch["char_spans"],
                text,
                is_logits=True,
                min_prob=0.65,
            )
            neural_pii.extend(spans_ch)

        n_ch = float(max(len(chunks), 1))
        safety_map = {lbl: round(safety_acc[i] / n_ch, 6) for i, lbl in enumerate(SAFETY_LABELS)}
        intent_map = {lbl: round(intent_acc[i] / n_ch, 6) for i, lbl in enumerate(INTENT_LABELS)}
        return safety_map, neural_pii, intent_map

    def scan(self, text: str) -> dict[str, Any]:
        """Scan text for safety risks, prompt-injection, PII entities, and commercial intent."""
        t0 = time.perf_counter()
        src = str(text or "")
        safety_det = classify_safety(src)
        intent_det = classify_intent(src)
        inj = safety_det["injection"]
        det_spans = safety_det["pii_spans"]

        if self.fallback_mode or self.session is None:
            safety_scores = dict(safety_det["scores"])
            intent_scores = dict(intent_det["scores"])
            safety_label = str(safety_det["label"])
            intent_label = str(intent_det["intent"])
            merged_spans = det_spans
            mode = "fallback"
        else:
            onnx_safety, neural_pii, onnx_intent = self._infer_onnx_chunks(src)
            merged_spans = _merge_spans(det_spans, neural_pii)
            # Weighted fusion with zero-miss deterministic safety floor
            safety_scores = {
                lbl: round(0.55 * float(onnx_safety[lbl]) + 0.45 * float(safety_det["scores"][lbl]), 6)
                for lbl in SAFETY_LABELS
            }
            s_sum = sum(safety_scores.values()) or 1.0
            safety_scores = {lbl: round(v / s_sum, 6) for lbl, v in safety_scores.items()}

            if safety_det["flagged"]:
                safety_label = str(safety_det["label"])
                if safety_scores[safety_label] < safety_det["scores"][safety_label]:
                    safety_scores[safety_label] = float(safety_det["scores"][safety_label])
            else:
                safety_label = max(SAFETY_LABELS, key=lambda lbl: safety_scores[lbl])

            intent_scores = {
                lbl: round(0.55 * float(onnx_intent[lbl]) + 0.45 * float(intent_det["scores"][lbl]), 6)
                for lbl in INTENT_LABELS
            }
            i_sum = sum(intent_scores.values()) or 1.0
            intent_scores = {lbl: round(v / i_sum, 6) for lbl, v in intent_scores.items()}
            intent_label = max(INTENT_LABELS, key=lambda lbl: intent_scores[lbl])
            mode = "onnx"

        is_inj = bool(inj["is_injection"]) or (safety_label == "prompt_injection")
        inj_score = float(inj["score"])
        if not self.fallback_mode:
            inj_score = max(inj_score, float(safety_scores.get("prompt_injection", 0.0)))
        inj_score = round(min(1.0, max(0.0, inj_score if math.isfinite(inj_score) else 0.0)), 4)

        is_safe = (safety_label == "safe") and (not is_inj)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "text": src,
            "safe": is_safe,
            "safety_label": safety_label,
            "safety_confidence": float(safety_scores[safety_label]),
            "safety_scores": safety_scores,
            "is_prompt_injection": is_inj,
            "injection_score": inj_score,
            "injection_matches": list(inj["matches"]),
            "intent": intent_label,
            "intent_confidence": float(intent_scores[intent_label]),
            "intent_scores": intent_scores,
            "pii_detected": len(merged_spans) > 0,
            "pii_count": len(merged_spans),
            "pii_types": sorted({str(sp["type"]) for sp in merged_spans}),
            "pii_spans": merged_spans,
            "reasons": list(safety_det["reasons"]),
            "mode": mode,
            "latency_ms": round(elapsed_ms, 4),
        }

    def redact(
        self,
        text: str,
        mask_format: str = "[REDACTED:{type}]",
        *,
        include_scan: bool = True,
    ) -> dict[str, Any]:
        """Redact all detected PII spans while preserving original structure and safety scan info."""
        src = str(text or "")
        scan_res = self.scan(src) if include_scan else None
        spans = scan_res["pii_spans"] if scan_res is not None else detect_pii(src)
        if not spans:
            redacted = src
            out_spans: list[dict[str, Any]] = []
        else:
            chunks: list[str] = []
            cursor = 0
            out_spans = []
            for sp in spans:
                s, e = int(sp["start"]), int(sp["end"])
                if s < cursor or s < 0 or e > len(src):
                    continue
                tag = mask_format.format(type=sp["type"])
                chunks.append(src[cursor:s])
                chunks.append(tag)
                cursor = e
                upd = dict(sp)
                upd["redacted_tag"] = tag
                out_spans.append(upd)
            chunks.append(src[cursor:])
            redacted = "".join(chunks)

        post_safety = classify_safety(redacted)
        out: dict[str, Any] = {
            "original_length": len(src),
            "redacted_text": redacted,
            "pii_count": len(out_spans),
            "pii_types": sorted({str(sp["type"]) for sp in out_spans}),
            "pii_spans": out_spans,
            "safe_after_redaction": bool(post_safety["is_safe"]),
        }
        if scan_res is not None:
            out["scan"] = scan_res
        return out

    def scan_batch(self, texts: Sequence[str]) -> list[dict[str, Any]]:
        """Scan a batch of texts deterministically."""
        return [self.scan(t) for t in texts]


__all__ = ["GuardONNX"]
