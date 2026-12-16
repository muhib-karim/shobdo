"""Selective MatMul-only INT8 ONNX exporter for Shobdo Bridge v1.0 (<15 MB total, 0 ConvInteger)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from shobdo_bridge.config import (
    BRIDGE_ONNX_OPSET,
    MAX_BRIDGE_AUDIO_BYTES,
    MAX_BRIDGE_PARITY_ERR,
    MAX_BRIDGE_TEXT_BYTES,
    MAX_BRIDGE_TOTAL_BYTES,
    MAX_BRIDGE_VISION_BYTES,
    BridgeConfig,
    encode_bridge_text,
    estimate_bridge_param_counts,
)

PROTECTED_HEAD_KEYWORDS: tuple[str, ...] = ("emb_proj",)


def validate_bridge_tower_ops(
    tower_name: str,
    op_types: Iterable[str],
    *,
    size_bytes: int,
) -> dict[str, Any]:
    caps = {
        "audio": MAX_BRIDGE_AUDIO_BYTES,
        "vision": MAX_BRIDGE_VISION_BYTES,
        "text": MAX_BRIDGE_TEXT_BYTES,
    }
    if tower_name not in caps:
        raise ValueError(f"Unknown Bridge tower {tower_name!r}")
    ops = [str(op) for op in op_types]
    hist = Counter(ops)
    conv_int = int(hist.get("ConvInteger", 0))
    matmul_nbits = int(hist.get("MatMulNBits", 0))
    if conv_int > 0:
        raise ValueError(f"Bridge {tower_name} ONNX must NOT contain ConvInteger (found {conv_int})")
    if matmul_nbits > 0:
        raise ValueError(f"Bridge {tower_name} ONNX must NOT contain MatMulNBits (found {matmul_nbits})")
    sz = int(size_bytes)
    cap = caps[tower_name]
    if sz <= 0 or sz >= cap:
        raise ValueError(f"Bridge {tower_name} ONNX must be in (0, {cap:,}) B, got {sz:,} B")
    return {
        "ok": True,
        "tower": tower_name,
        "size_bytes": sz,
        "size_mb": round(sz / 1e6, 4),
        "conv_integer_nodes": conv_int,
        "matmul_nbits_nodes": matmul_nbits,
        "matmul_integer_nodes": int(hist.get("MatMulInteger", 0)),
        "dynamic_quantize_nodes": int(hist.get("DynamicQuantizeLinear", 0)),
        "total_nodes": len(ops),
    }


def _sanitize_finite_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in Bridge JSON: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite_json(v) for v in obj]
    return obj


def build_bridge_meta_dict(
    config: BridgeConfig,
    *,
    towers: dict[str, dict[str, Any]],
    version: str = "1.0",
    experiment_id: str = "EXP-BRIDGE-001",
    opset: int = BRIDGE_ONNX_OPSET,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    total_bytes = sum(int(towers[t]["size_bytes"]) for t in ("audio", "vision", "text"))
    if total_bytes <= 0 or total_bytes >= MAX_BRIDGE_TOTAL_BYTES:
        raise ValueError(f"Bridge combined ONNX must be < {MAX_BRIDGE_TOTAL_BYTES:,} B, got {total_bytes:,}")
    meta: dict[str, Any] = {
        "model": "shobdo-bridge-v1",
        "version": str(version),
        "experiment_id": str(experiment_id),
        "license": "Apache-2.0",
        "opset": int(opset),
        "embed_dim": int(config.embed_dim),
        "mrl_dims": list(config.mrl_dims),
        "total_bytes": int(total_bytes),
        "total_mb": round(total_bytes / 1e6, 4),
        "towers": towers,
        "estimated_params": estimate_bridge_param_counts(config),
        "config": config.to_dict(),
    }
    if extra:
        meta.update(extra)
    return _sanitize_finite_json(meta)


def _canonicalize_onnx(onnx_path: Path) -> None:
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path))
    id_map = {n.output[0]: n.input[0] for n in m.graph.node if n.op_type == "Identity"}

    def _resolve(name: str) -> str:
        seen: set[str] = set()
        while name in id_map and name not in seen:
            seen.add(name)
            name = id_map[name]
        return name

    for n in m.graph.node:
        for i, inp in enumerate(n.input):
            n.input[i] = _resolve(inp)
    g_outs = {o.name for o in m.graph.output}
    kept = [n for n in m.graph.node if not (n.op_type == "Identity" and n.output[0] not in g_outs)]
    used = {inp for n in kept for inp in n.input} | g_outs
    seen_hash: dict[tuple[str, tuple[int, ...], str], str] = {}
    dedup: dict[str, str] = {}
    final_inits = []
    for t in m.graph.initializer:
        if t.name not in used:
            continue
        arr = numpy_helper.to_array(t)
        key = (str(arr.dtype), arr.shape, hashlib.sha256(arr.tobytes()).hexdigest())
        if key in seen_hash:
            dedup[t.name] = seen_hash[key]
        else:
            seen_hash[key] = t.name
            final_inits.append(t)
    for n in kept:
        for i, inp in enumerate(n.input):
            if inp in dedup:
                n.input[i] = dedup[inp]
    del m.graph.node[:]
    m.graph.node.extend(kept)
    del m.graph.initializer[:]
    m.graph.initializer.extend(final_inits)
    onnx.save(m, str(onnx_path))


def export_bridge_onnx_bundle(
    models: dict[str, Any],
    out_dir: str | Path,
    *,
    opset: int = BRIDGE_ONNX_OPSET,
    max_parity_err: float = MAX_BRIDGE_PARITY_ERR,
    version: str = "1.0",
    experiment_id: str = "EXP-BRIDGE-001",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export Audio/Vision/Text towers to Selective MatMul-INT8 ONNX with two-stage parity checks."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch

    cfg: BridgeConfig = models["audio"].config
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1

    b_ids, ng_ids, m_ids = encode_bridge_text("আমি বাংলায় কথা বলি। Amar sonar bangla.", cfg)
    b_ids2, ng_ids2, m_ids2 = encode_bridge_text("Dhaka weather forecast for Friday.", cfg)
    rng = np.random.default_rng(20261216)

    specs = {
        "audio": {
            "file": "shobdo-bridge-audio-v1-int8.onnx",
            "dummy": (torch.randn(2, 120, cfg.n_mels, dtype=torch.float32),),
            "in_names": ["log_mel"],
            "dyn": {"log_mel": {0: "batch_size", 1: "frames"}, "embedding": {0: "batch_size"}},
            "probe_pt": (torch.from_numpy(rng.standard_normal((3, 130, cfg.n_mels)).astype(np.float32)),),
            "probe_ort": lambda t: {"log_mel": t[0].numpy()},
        },
        "vision": {
            "file": "shobdo-bridge-vision-v1-int8.onnx",
            "dummy": (torch.randn(2, 1, cfg.vision_height, 192, dtype=torch.float32),),
            "in_names": ["image"],
            "dyn": {"image": {0: "batch_size", 3: "width"}, "embedding": {0: "batch_size"}},
            "probe_pt": (torch.from_numpy(rng.standard_normal((3, 1, cfg.vision_height, 256)).astype(np.float32)),),
            "probe_ort": lambda t: {"image": t[0].numpy()},
        },
        "text": {
            "file": "shobdo-bridge-text-v1-int8.onnx",
            "dummy": (
                torch.tensor([b_ids, b_ids2], dtype=torch.long),
                torch.tensor([ng_ids, ng_ids2], dtype=torch.long),
                torch.tensor([m_ids, m_ids2], dtype=torch.long),
            ),
            "in_names": ["input_ids", "ngram_ids", "attention_mask"],
            "dyn": {
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "ngram_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "embedding": {0: "batch_size"},
            },
            "probe_pt": (
                torch.tensor([b_ids, b_ids2], dtype=torch.long),
                torch.tensor([ng_ids, ng_ids2], dtype=torch.long),
                torch.tensor([m_ids, m_ids2], dtype=torch.long),
            ),
            "probe_ort": lambda t: {
                "input_ids": t[0].numpy(),
                "ngram_ids": t[1].numpy(),
                "attention_mask": t[2].numpy(),
            },
        },
    }

    towers_info: dict[str, dict[str, Any]] = {}
    for name, sp in specs.items():
        m_cpu = models[name].cpu().eval()
        q_p = dest / sp["file"]
        fp32_p = q_p.with_suffix(".fp32.tmp.onnx")
        torch.onnx.export(
            m_cpu,
            sp["dummy"],
            str(fp32_p),
            input_names=sp["in_names"],
            output_names=["embedding"],
            dynamic_axes=sp["dyn"],
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
        )
        _canonicalize_onnx(fp32_p)
        fp32_m = onnx.load(str(fp32_p))
        excl = [n.name for n in fp32_m.graph.node if n.name and any(kw in n.name for kw in PROTECTED_HEAD_KEYWORDS)]
        quantize_dynamic(
            str(fp32_p),
            str(q_p),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QUInt8,
            nodes_to_exclude=excl,
        )
        _canonicalize_onnx(q_p)

        q_m = onnx.load(str(q_p))
        op_ok = validate_bridge_tower_ops(name, (n.op_type for n in q_m.graph.node), size_bytes=q_p.stat().st_size)

        with torch.inference_mode():
            pt_out = m_cpu(*sp["probe_pt"]).numpy()
        ort_in = sp["probe_ort"](sp["probe_pt"])
        fp32_out = ort.InferenceSession(str(fp32_p), opts, providers=["CPUExecutionProvider"]).run(None, ort_in)[0]
        fp32_err = float(np.max(np.abs(pt_out - fp32_out)))
        if not math.isfinite(fp32_err) or fp32_err > float(max_parity_err):
            raise RuntimeError(f"Bridge {name} FP32 parity failed: {fp32_err} > {max_parity_err}")

        int8_out = ort.InferenceSession(str(q_p), opts, providers=["CPUExecutionProvider"]).run(None, ort_in)[0]
        cos_min = float(np.min(np.sum(pt_out * int8_out, axis=-1)))
        if not math.isfinite(cos_min) or cos_min < 0.995:
            raise RuntimeError(f"Bridge {name} INT8 cos parity failed: {cos_min} < 0.995")
        fp32_p.unlink(missing_ok=True)

        towers_info[name] = {
            **op_ok,
            "onnx_file": q_p.name,
            "params": sum(int(p.numel()) for p in m_cpu.parameters()),
            "parity_max_err": fp32_err,
            "min_cosine_similarity": round(cos_min, 6),
        }

    meta = build_bridge_meta_dict(
        cfg,
        towers=towers_info,
        version=version,
        experiment_id=experiment_id,
        opset=opset,
        extra=extra_meta,
    )
    meta_p = dest / "shobdo-bridge-meta.json"
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {
        "total_bytes": meta["total_bytes"],
        "total_mb": meta["total_mb"],
        "towers": towers_info,
        "meta_path": str(meta_p),
    }
