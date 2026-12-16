"""Selective MatMul-only INT8 ONNX exporter for Shobdo Bridge v1.0 (<15 MB total, 0 ConvInteger)."""

from __future__ import annotations

from collections.abc import Iterable
import math
from pathlib import Path
from typing import Any

from shobdo_bridge.config import (
    BRIDGE_ONNX_OPSET, MAX_BRIDGE_AUDIO_BYTES, MAX_BRIDGE_PARITY_ERR, MAX_BRIDGE_TEXT_BYTES,
    MAX_BRIDGE_TOTAL_BYTES, MAX_BRIDGE_VISION_BYTES, BridgeConfig, encode_bridge_text, estimate_bridge_param_counts,
)

PROTECTED_HEAD_KEYWORDS: tuple[str, ...] = ("emb_proj",)


def _core():
    from shobdo import _core
    return _core


def _canonicalize_onnx(onnx_path: Path) -> None:
    _core().dedup_canonicalize_onnx(onnx_path)


def _sanitize_finite_json(obj: Any) -> Any:
    return _core().sanitize_finite_json(obj)


def validate_bridge_tower_ops(tower_name: str, op_types: Iterable[str], *, size_bytes: int) -> dict[str, Any]:
    caps = {"audio": MAX_BRIDGE_AUDIO_BYTES, "vision": MAX_BRIDGE_VISION_BYTES, "text": MAX_BRIDGE_TEXT_BYTES}
    if tower_name not in caps:
        raise ValueError(f"Unknown Bridge tower {tower_name!r}")
    res = _core().validate_edge_onnx_ops(f"Bridge {tower_name}", op_types, size_bytes=size_bytes, max_bytes=caps[tower_name], include_conv_and_hist=False)
    return {**res, "tower": tower_name}


def build_bridge_meta_dict(
    config: BridgeConfig, *, towers: dict[str, dict[str, Any]], version: str = "1.0",
    experiment_id: str = "EXP-BRIDGE-001", opset: int = BRIDGE_ONNX_OPSET, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    total_bytes = sum(int(towers[t]["size_bytes"]) for t in ("audio", "vision", "text"))
    if total_bytes <= 0 or total_bytes >= MAX_BRIDGE_TOTAL_BYTES:
        raise ValueError(f"Bridge combined ONNX must be < {MAX_BRIDGE_TOTAL_BYTES:,} B, got {total_bytes:,}")
    meta = {
        "model": "shobdo-bridge-v1", "version": str(version), "experiment_id": str(experiment_id), "license": "Apache-2.0",
        "opset": int(opset), "embed_dim": int(config.embed_dim), "mrl_dims": list(config.mrl_dims),
        "total_bytes": int(total_bytes), "total_mb": round(total_bytes / 1e6, 4), "towers": towers,
        "estimated_params": estimate_bridge_param_counts(config), "config": config.to_dict(), **(extra or {}),
    }
    return _sanitize_finite_json(meta)


def export_bridge_onnx_bundle(
    models: dict[str, Any], out_dir: str | Path, *, opset: int = BRIDGE_ONNX_OPSET,
    max_parity_err: float = MAX_BRIDGE_PARITY_ERR, version: str = "1.0",
    experiment_id: str = "EXP-BRIDGE-001", extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export Audio/Vision/Text towers to Selective MatMul-INT8 ONNX with two-stage parity checks."""
    import numpy as np
    import onnx
    import torch

    cfg: BridgeConfig = models["audio"].config
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    b1, g1, m1 = encode_bridge_text("আমি বাংলায় কথা বলি। Amar sonar bangla.", cfg)
    b2, g2, m2 = encode_bridge_text("Dhaka weather forecast for Friday.", cfg)
    rng = np.random.default_rng(20261216)
    specs = {
        "audio": ("shobdo-bridge-audio-v1-int8.onnx", (torch.randn(2, 120, cfg.n_mels),), ["log_mel"],
                  {"log_mel": {0: "batch_size", 1: "frames"}, "embedding": {0: "batch_size"}},
                  (torch.from_numpy(rng.standard_normal((3, 130, cfg.n_mels)).astype(np.float32)),), lambda t: {"log_mel": t[0].numpy()}),
        "vision": ("shobdo-bridge-vision-v1-int8.onnx", (torch.randn(2, 1, cfg.vision_height, 192),), ["image"],
                   {"image": {0: "batch_size", 3: "width"}, "embedding": {0: "batch_size"}},
                   (torch.from_numpy(rng.standard_normal((3, 1, cfg.vision_height, 256)).astype(np.float32)),), lambda t: {"image": t[0].numpy()}),
        "text": ("shobdo-bridge-text-v1-int8.onnx", (torch.tensor([b1, b2], dtype=torch.long), torch.tensor([g1, g2], dtype=torch.long), torch.tensor([m1, m2], dtype=torch.long)),
                 ["input_ids", "ngram_ids", "attention_mask"],
                 {"input_ids": {0: "batch_size", 1: "seq_len"}, "ngram_ids": {0: "batch_size", 1: "seq_len"}, "attention_mask": {0: "batch_size", 1: "seq_len"}, "embedding": {0: "batch_size"}},
                 (torch.tensor([b1, b2], dtype=torch.long), torch.tensor([g1, g2], dtype=torch.long), torch.tensor([m1, m2], dtype=torch.long)),
                 lambda t: {"input_ids": t[0].numpy(), "ngram_ids": t[1].numpy(), "attention_mask": t[2].numpy()}),
    }
    towers_info: dict[str, dict[str, Any]] = {}
    for name, (fname, dummy, in_names, dyn, probe_pt, probe_ort) in specs.items():
        m_cpu, q_p = models[name].cpu().eval(), dest / fname
        fp32_p = q_p.with_suffix(".fp32.tmp.onnx")
        torch.onnx.export(m_cpu, dummy, str(fp32_p), input_names=in_names, output_names=["embedding"], dynamic_axes=dyn, opset_version=int(opset), do_constant_folding=True, dynamo=False)
        _core().quantize_selective_matmul_int8(fp32_p, q_p, exclude_keywords=PROTECTED_HEAD_KEYWORDS, matmul_only_excl=False)
        op_ok = validate_bridge_tower_ops(name, (n.op_type for n in onnx.load(str(q_p)).graph.node), size_bytes=q_p.stat().st_size)
        with torch.inference_mode():
            pt_out = m_cpu(*probe_pt).numpy()
        ort_in = probe_ort(probe_pt)
        fp32_err = float(np.max(np.abs(pt_out - _core().create_ort_session(fp32_p, 1).run(None, ort_in)[0])))
        if not math.isfinite(fp32_err) or fp32_err > float(max_parity_err):
            raise RuntimeError(f"Bridge {name} FP32 parity failed: {fp32_err} > {max_parity_err}")
        cos_min = float(np.min(np.sum(pt_out * _core().create_ort_session(q_p, 1).run(None, ort_in)[0], axis=-1)))
        if not math.isfinite(cos_min) or cos_min < 0.995:
            raise RuntimeError(f"Bridge {name} INT8 cos parity failed: {cos_min} < 0.995")
        fp32_p.unlink(missing_ok=True)
        towers_info[name] = {**op_ok, "onnx_file": q_p.name, "params": sum(int(p.numel()) for p in m_cpu.parameters()),
                             "parity_max_err": fp32_err, "min_cosine_similarity": round(cos_min, 6)}
    meta = build_bridge_meta_dict(cfg, towers=towers_info, version=version, experiment_id=experiment_id, opset=opset, extra=extra_meta)
    meta_p = _core().write_strict_json(dest / "shobdo-bridge-meta.json", meta)
    return {"total_bytes": meta["total_bytes"], "total_mb": meta["total_mb"], "towers": towers_info, "meta_path": str(meta_p)}
