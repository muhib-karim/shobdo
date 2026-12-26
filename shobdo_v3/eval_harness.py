"""Standalone, side-effect-free 5-split locked benchmark evaluator for Shobdo v3.5 ASR."""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Sequence

from bench.statistics import sanitize_finite
from shobdo_v3.error_anatomy import score_jsonl_predictions

DEFAULT_CORPUS_REPO = "muhib-karim/shobdo-v3-asr-corpus"
LOCKED_EVAL_SPLITS: tuple[str, ...] = (
    "fleurs_bn_test",
    "subakko_bd_test",
    "subakko_noisy_5db",
    "ben10_dialect_test",
    "commonvoice_bn_test",
)
VALID_BACKENDS = ("auto", "faster-whisper", "transformers", "onnx-ctc", "dry-run")


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _resolve_backend(model: str, backend: str) -> str:
    chosen = str(backend or "auto").strip().lower()
    if chosen not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {VALID_BACKENDS}")
    if chosen != "auto":
        return chosen
    p = Path(model)
    if p.suffix.lower() == ".onnx" or (p.is_dir() and any(p.glob("*.onnx"))):
        if _module_available("onnxruntime"):
            return "onnx-ctc"
    if p.is_dir() and (p / "model.bin").is_file() and _module_available("faster_whisper"):
        return "faster-whisper"
    if _module_available("faster_whisper") and ("ct2" in model.lower() or "ctranslate2" in model.lower()):
        return "faster-whisper"
    if _module_available("transformers") and _module_available("torch"):
        return "transformers"
    if _module_available("faster_whisper"):
        return "faster-whisper"
    if _module_available("onnxruntime"):
        return "onnx-ctc"
    raise RuntimeError(
        "No ASR inference backend available. Install one of: "
        "`pip install \"shobdo[v3-asr]\"`, `faster-whisper`, or `onnxruntime`, "
        "or pass backend='dry-run'."
    )


def _load_split_rows(
    split: str,
    *,
    corpus_repo: str = DEFAULT_CORPUS_REPO,
    local_eval_dir: Path | str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if local_eval_dir is not None:
        base = Path(local_eval_dir)
        pq_candidates = (base / f"{split}.parquet", base / "eval" / f"{split}.parquet")
        jl_candidates = (base / f"{split}.jsonl", base / "eval" / f"{split}.jsonl")
        pq_path = next((c for c in pq_candidates if c.is_file()), None)
        jl_path = next((c for c in jl_candidates if c.is_file()), None)
        if pq_path is None and jl_path is not None:
            for line in jl_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                rows.append({
                    "id": str(obj.get("id") or f"{split}_{len(rows)}"),
                    "text": str(obj.get("text") or obj.get("ref") or ""),
                    "dur": float(obj.get("dur") or 0.0),
                    "source": str(obj.get("source") or split),
                    "audio_bytes": None,
                    "audio_path": str(obj.get("audio_path") or ""),
                })
                if limit is not None and len(rows) >= limit:
                    break
            return rows
        if pq_path is None:
            raise FileNotFoundError(f"Split {split!r} not found under {base}")
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required to fetch eval parquet shards from HF Hub; "
                "install it or pass local_eval_dir."
            ) from exc
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
        pq_path = Path(
            hf_hub_download(
                repo_id=corpus_repo,
                filename=f"eval/{split}.parquet",
                repo_type="dataset",
                token=token,
            )
        )

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required to read eval/*.parquet shards; install pyarrow or use JSONL local_eval_dir."
        ) from exc

    table = pq.read_table(str(pq_path))
    cols = set(table.column_names)
    text_col = "text" if "text" in cols else ("norm" if "norm" in cols else "sentence")
    n_rows = table.num_rows
    take_n = min(n_rows, limit) if (limit is not None and limit >= 0) else n_rows
    data = table.slice(0, take_n).to_pydict()
    for i in range(take_n):
        raw_audio = data["audio_bytes"][i] if "audio_bytes" in data else None
        rows.append({
            "id": str(data["id"][i]) if "id" in data else f"{split}_{i:04d}",
            "text": str(data[text_col][i] or "") if text_col in data else "",
            "dur": float(data["dur"][i] or 0.0) if "dur" in data else 0.0,
            "source": str(data["source"][i] or split) if "source" in data else split,
            "audio_bytes": raw_audio,
            "audio_path": "",
        })
    return rows


def _decode_audio(row: dict[str, Any], target_sr: int = 16000) -> Any:
    import numpy as np
    import soundfile as sf

    audio_bytes = row.get("audio_bytes")
    audio_path = str(row.get("audio_path") or "").strip()
    if audio_bytes:
        wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    elif audio_path:
        wav, sr = sf.read(audio_path, dtype="float32", always_2d=False)
    else:
        raise ValueError(f"Row {row.get('id')!r} has neither audio_bytes nor audio_path")
    if getattr(wav, "ndim", 1) > 1:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32)
    if int(sr) != target_sr and wav.size > 0:
        n_out = max(1, int(round(wav.size * float(target_sr) / float(sr))))
        x_old = np.linspace(0.0, 1.0, wav.size, endpoint=True)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=True)
        wav = np.interp(x_new, x_old, wav).astype(np.float32)
    return wav


def _make_faster_whisper_fn(model: str, *, device: str, beam_size: int) -> Callable[[dict[str, Any]], str]:
    from faster_whisper import WhisperModel

    dev = "auto" if device == "auto" else device
    compute = "float16" if dev == "cuda" else "int8"
    wm = WhisperModel(model, device=dev, compute_type=compute)

    def _run(row: dict[str, Any]) -> str:
        wav = _decode_audio(row, target_sr=16000)
        segs, _info = wm.transcribe(wav, language="bn", beam_size=max(1, int(beam_size)), vad_filter=False)
        return " ".join(s.text.strip() for s in segs if s.text).strip()

    return _run


def _make_transformers_fn(model: str, *, device: str, beam_size: int) -> Callable[[dict[str, Any]], str]:
    import torch
    from transformers import AutoConfig, AutoModelForCTC, AutoProcessor, WhisperForConditionalGeneration, WhisperProcessor

    dev = "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    dtype = torch.float16 if str(dev).startswith("cuda") else torch.float32
    model_path = Path(model)
    adapter_cfg = model_path / "adapter_config.json" if model_path.is_dir() else None
    is_peft_dir = adapter_cfg is not None and adapter_cfg.is_file()

    if is_peft_dir:
        from peft import PeftModel

        meta = json.loads(adapter_cfg.read_text(encoding="utf-8"))
        base_id = str(meta.get("base_model_name_or_path") or "")
        processor = WhisperProcessor.from_pretrained(model, language="bn", task="transcribe")
        base = WhisperForConditionalGeneration.from_pretrained(base_id, torch_dtype=dtype).to(dev)
        net = PeftModel.from_pretrained(base, model).eval()
        kind = "whisper"
    else:
        cfg = AutoConfig.from_pretrained(model)
        arch = " ".join(getattr(cfg, "architectures", []) or []).lower()
        if "ctc" in arch or "wav2vec2bert" in str(getattr(cfg, "model_type", "")).lower():
            processor = AutoProcessor.from_pretrained(model)
            net = AutoModelForCTC.from_pretrained(model).to(dev).eval()
            kind = "ctc"
        else:
            processor = WhisperProcessor.from_pretrained(model, language="bn", task="transcribe")
            net = WhisperForConditionalGeneration.from_pretrained(model, torch_dtype=dtype).to(dev).eval()
            kind = "whisper"

    def _run(row: dict[str, Any]) -> str:
        wav = _decode_audio(row, target_sr=16000)
        with torch.inference_mode():
            if kind == "ctc":
                inputs = processor(wav, sampling_rate=16000, return_tensors="pt")
                feat_key = "input_features" if "input_features" in inputs else "input_values"
                logits = net(inputs[feat_key].to(dev)).logits
                pred_ids = torch.argmax(logits, dim=-1)
                return str(processor.batch_decode(pred_ids)[0]).strip()
            feats = processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features
            feats = feats.to(dev, dtype=dtype)
            gen_ids = net.generate(
                input_features=feats,
                language="bn",
                task="transcribe",
                num_beams=max(1, int(beam_size)),
                max_new_tokens=320,
            )
            return str(processor.batch_decode(gen_ids, skip_special_tokens=True)[0]).strip()

    return _run


def _load_ctc_id_to_token(model_path: Path) -> tuple[dict[int, str], int]:
    search_dir = model_path if model_path.is_dir() else model_path.parent
    vocab_path = search_dir / "vocab.json"
    if not vocab_path.is_file():
        raise FileNotFoundError(f"ONNX CTC evaluation requires vocab.json alongside {model_path}")
    raw_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    id_to_tok = {int(v): str(k) for k, v in raw_vocab.items()}
    blank_id = int(raw_vocab.get("<pad>", raw_vocab.get("[PAD]", 0)))
    return id_to_tok, blank_id


def _make_onnx_ctc_fn(model: str) -> Callable[[dict[str, Any]], str]:
    import numpy as np
    import onnxruntime as ort

    p = Path(model)
    onnx_file = p if p.is_file() else next(iter(sorted(p.glob("*.onnx"))), None)
    if onnx_file is None:
        raise FileNotFoundError(f"No .onnx file found at {model!r}")
    id_to_tok, blank_id = _load_ctc_id_to_token(p)
    sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    def _run(row: dict[str, Any]) -> str:
        wav = _decode_audio(row, target_sr=16000)
        x = np.expand_dims(wav, axis=0).astype(np.float32)
        logits = sess.run(None, {in_name: x})[0]
        ids = np.argmax(logits[0], axis=-1).tolist()
        chars: list[str] = []
        prev = -1
        for idx in ids:
            if idx != prev and idx != blank_id:
                tok = id_to_tok.get(int(idx), "")
                if tok not in ("<s>", "</s>", "<unk>", "[UNK]", "<pad>", "[PAD]"):
                    chars.append(" " if tok == "|" else tok)
            prev = idx
        return " ".join("".join(chars).split()).strip()

    return _run


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(sanitize_finite(rec), ensure_ascii=False, allow_nan=False) + "\n")


def evaluate_locked_5splits(
    model: str,
    *,
    backend: str = "auto",
    corpus_repo: str = DEFAULT_CORPUS_REPO,
    local_eval_dir: Path | str | None = None,
    splits: Sequence[str] = LOCKED_EVAL_SPLITS,
    limit: int | None = None,
    device: str = "auto",
    beam_size: int = 1,
    save_preds: Path | str | None = None,
    compare_to: Path | str | None = None,
    bootstrap: int = 2000,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Evaluate any Bangla ASR model on the 5 locked held-out splits and score with CIs."""
    resolved = _resolve_backend(model, backend)
    is_dry_run = resolved == "dry-run"
    t0 = time.monotonic()

    if is_dry_run:
        infer_fn: Callable[[dict[str, Any]], str] = lambda _row: ""
    elif resolved == "faster-whisper":
        infer_fn = _make_faster_whisper_fn(model, device=device, beam_size=beam_size)
    elif resolved == "transformers":
        infer_fn = _make_transformers_fn(model, device=device, beam_size=beam_size)
    elif resolved == "onnx-ctc":
        infer_fn = _make_onnx_ctc_fn(model)
    else:
        raise ValueError(f"Unsupported backend {resolved!r}")

    records: list[dict[str, Any]] = []
    split_counts: dict[str, int] = {}
    for split in splits:
        rows = _load_split_rows(
            split,
            corpus_repo=corpus_repo,
            local_eval_dir=local_eval_dir,
            limit=limit,
        )
        split_counts[split] = len(rows)
        for row in rows:
            hyp = infer_fn(row)
            rec: dict[str, Any] = {
                "id": row["id"],
                "split": split,
                "ref": row["text"],
                "hyp": hyp,
                "source": row["source"],
                "dur": round(float(row["dur"]), 4),
            }
            if is_dry_run:
                rec["dry_run"] = True
            records.append(rec)

    if save_preds is not None:
        preds_out = Path(save_preds)
        _write_jsonl(preds_out, records)
        score = score_jsonl_predictions(preds_out, baseline_path=compare_to, bootstrap=bootstrap, seed=seed)
        saved_path_str: str | None = str(preds_out)
    else:
        with tempfile.TemporaryDirectory(prefix="shobdo_eval_") as tmpdir:
            tmp_preds = Path(tmpdir) / "preds.jsonl"
            _write_jsonl(tmp_preds, records)
            score = score_jsonl_predictions(tmp_preds, baseline_path=compare_to, bootstrap=bootstrap, seed=seed)
        saved_path_str = None

    elapsed_s = round(max(0.0, time.monotonic() - t0), 3)
    return sanitize_finite({
        "model": str(model),
        "backend": resolved,
        "dry_run": is_dry_run,
        "corpus_repo": str(corpus_repo),
        "splits": list(splits),
        "split_counts": split_counts,
        "n_utterances": len(records),
        "elapsed_s": elapsed_s,
        "preds_path": saved_path_str,
        "score": score,
    })


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="HF repo ID or local model/ONNX/CT2 path")
    p.add_argument("--backend", default="auto", choices=VALID_BACKENDS, help="Inference backend")
    p.add_argument("--corpus-repo", default=DEFAULT_CORPUS_REPO, help="HF dataset repo containing eval/*.parquet")
    p.add_argument("--local-eval-dir", type=Path, default=None, help="Optional local dir with eval/*.parquet or *.jsonl")
    p.add_argument("--splits", default=",".join(LOCKED_EVAL_SPLITS), help="Comma-separated eval split names")
    p.add_argument("--limit", type=int, default=None, help="Optional per-split row limit")
    p.add_argument("--device", default="auto", help="Device ('auto', 'cuda', 'cpu')")
    p.add_argument("--beam-size", type=int, default=1, help="Beam size for Whisper decoders")
    p.add_argument("--save-preds", type=Path, default=None, help="Output JSONL path for per-utterance predictions")
    p.add_argument("--compare-to", type=Path, default=None, help="Optional baseline JSONL for paired tests")
    p.add_argument("--bootstrap", type=int, default=2000, help="Bootstrap resamples for 95% CIs")
    p.add_argument("--seed", type=int, default=20261219, help="Deterministic bootstrap RNG seed")
    p.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    splits = tuple(s.strip() for s in str(args.splits).split(",") if s.strip())
    report = evaluate_locked_5splits(
        args.model,
        backend=args.backend,
        corpus_repo=args.corpus_repo,
        local_eval_dir=args.local_eval_dir,
        splits=splits,
        limit=args.limit,
        device=args.device,
        beam_size=args.beam_size,
        save_preds=args.save_preds,
        compare_to=args.compare_to,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        sc = report["score"]
        print(
            f"[eval-harness] model={report['model']} backend={report['backend']} "
            f"n={report['n_utterances']} WER={sc['wer_pct']:.2f}% CER={sc['cer_pct']:.2f}% "
            f"elapsed={report['elapsed_s']:.2f}s"
        )
    return 0


__all__ = [
    "DEFAULT_CORPUS_REPO",
    "LOCKED_EVAL_SPLITS",
    "VALID_BACKENDS",
    "evaluate_locked_5splits",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
