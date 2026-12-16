"""Colab Wave C (CPU/T4 Full Release Audit): 4-Modality ONNX Verification, Zero-Shot Rambler-Bangla, and Real Cross-Modal (Ear->Sense, Read->Sense) Evaluation."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gc
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._train_core import (  # noqa: E402
    MAX_EDGE_FILE_BYTES,
    decode_audio_16k as _tc_decode_audio_16k,
    ensure_pkgs,
    fast_log_mel_16k,
    inspect_onnx_protobuf,
    stream_ear_log_probs,
    write_strict_json,
)

DEFAULT_WORK = Path("/content/shobdo/wave_c_eval")
DEFAULT_OUT = Path("/content/shobdo/out")
DEFAULT_BUNDLES = Path("/content/shobdo/bundles")
DEFAULT_UPLOADED_MODELS = Path("/content/shobdo/models")

READ_CONF_THRESHOLD, WAVE_C_GUARD_CONF_THRESHOLD, WAVE_C_GUARD_MAX_EDIT_RATIO = 0.92, 0.60, 0.08
WAVE_C_EAR_KN3_LM_FILENAME, WAVE_C_EAR_KN3_LM_WEIGHT, WAVE_C_EAR_KN3_WORD_BONUS, WAVE_C_EAR_KN3_CHAR_BACKOFF_WEIGHT = "shobdo-ear-kn3-lm.json.gz", 0.20, 0.15, 0.0
WAVE_C_EAR_LM_FILENAME, WAVE_C_EAR_LM_WEIGHT, WAVE_C_EAR_WORD_BONUS = "shobdo-ear-lm-v1.json", 0.10, 0.20
WAVE_C_READ_SPLIT_KEYS: tuple[str, ...] = ("printed_multifont", "wild_camera_printed", "bengali_ocr_synthetic_test")
BUNDLE_TARBALL_ORDER: tuple[str, ...] = ("voice_v2_bundle.tar.gz", "ear_v1_bundle.tar.gz", "read_v1_bundle.tar.gz", "sense_v2_bundle.tar.gz", "sense_v21_bundle.tar.gz")
VOICE_MODEL_SPECS: tuple[tuple[str, str], ...] = (("voice_v2_lite", "shobdo-voice-v2-lite-int8.onnx"), ("voice_v2_pro", "shobdo-voice-v2-pro-int8.onnx"), ("voice_v01_lite", "shobdo-voice-lite-v0.1.onnx"), ("voice_v01_full", "shobdo-voice-v0.1.onnx"))
VOICE_SMOKE_PROBES: tuple[str, ...] = ("আমি বাংলায় গান গাই, আমি বাংলার গান গাই।", "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ আমাদের জীবন অনেক সহজ হয়ে গেছে।", "বাড়ি থেকে বারি আনতে গিয়ে কাঁটা ফুটে গেল।", "আজ সকালে ঢাকা থেকে চট্টগ্রামগামী ট্রেন ঠিক সময়ে ছেড়েছে।")
SENSE_SMOKE_PROBES_V1: tuple[tuple[str, str], ...] = (("<bn>", "ami banglay gan gai"), ("<mix>", "kal amar office e meeting ache"), ("<dialect>", "তোর নাম কিতা?"), ("<fix>", "আমি আজ সকালে বারি যাব"))
SENSE_SMOKE_PROBES_V2: tuple[tuple[str, str], ...] = (("<roman>", "আমি বাংলায় গান গাই।"), ("<norm>", "আজকে খরচ হয়েছে ৳১,২৫০ টাকা।"), ("<g2p>", "বিজ্ঞান ও শিক্ষা"), ("<en>", "আমি বাংলায় গান গাই।"), ("<register>", "তাহারা বিদ্যালয়ে যাইতেছে।"), ("<punct>", "আমি কাল ঢাকা যাব তুমি কি যাবে"))


def _ensure_pkgs(need_hf: bool = True, need_raqm: bool = True) -> None:
    if need_raqm and os.name == "posix" and Path("/usr/bin/apt-get").is_file() and os.geteuid() == 0:
        try:
            from PIL import features
            raqm_ok = bool(features.check("raqm"))
        except Exception:
            raqm_ok = False
        if not raqm_ok:
            subprocess.run(["apt-get", "update", "-qq"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["apt-get", "install", "-y", "-qq", "libraqm-dev", "libharfbuzz-dev", "fonts-noto-core", "fonts-lohit-beng-bengali"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pkgs = [("onnxruntime", "onnxruntime"), ("numpy", "numpy"), ("sacrebleu", "sacrebleu"), ("PIL", "Pillow")]
    if need_hf: pkgs.extend([("huggingface_hub", "huggingface_hub"), ("pyarrow", "pyarrow"), ("soundfile", "soundfile"), ("scipy", "scipy")])
    if missing := [pkg for mod, pkg in pkgs if importlib.util.find_spec(mod) is None]:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    _ = ensure_pkgs


def _extract_bundle(tar_path: Path, dst: Path) -> list[Path]:
    """Safely extract flat ONNX/JSON artifacts from a release tarball (skipping path traversal)."""
    dst.mkdir(parents=True, exist_ok=True); extracted: list[Path] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            p = Path(m.name)
            if not m.isfile() or p.is_absolute() or ".." in p.parts or not p.name or p.name.startswith("."): continue
            if (fh := tf.extractfile(m)) is not None:
                (target := dst / p.name).write_bytes(fh.read()); extracted.append(target)
    return extracted


def _copy_model_files(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    if not src_dir.is_dir(): return copied
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(src_dir.iterdir()):
        if p.is_file() and (p.suffix in (".onnx", ".json") or p.name.endswith(".json.gz")) and p.name != "manifest.v2.json":
            shutil.copy2(p, dst_dir / p.name); copied.append(p.name)
    return copied


def resolve_models_dir(work_dir: Path, *, models_dir: Path | None = None, bundles_dir: Path | None = None, uploaded_models_dir: Path | None = None, repo_root: Path = REPO_ROOT, include_telemetry_bundles: bool = True) -> tuple[Path, dict[str, Any]]:
    """Stage all 4-modality ONNX artifacts with deterministic precedence (explicit > bundles > uploaded > repo)."""
    staged = work_dir / "models"; staged.mkdir(parents=True, exist_ok=True)
    sources: dict[str, Any] = {"web_models_copied": _copy_model_files(repo_root / "web" / "models", staged), "telemetry_bundles_extracted": [], "uploaded_models_copied": [], "bundles_extracted": [], "explicit_models_copied": []}
    if include_telemetry_bundles:
        tdir = repo_root / "results" / "telemetry"
        sources["telemetry_bundles_extracted"] = [{"bundle": bname, "files": [f.name for f in _extract_bundle(bp, staged)]} for bname in BUNDLE_TARBALL_ORDER if (bp := tdir / bname).is_file()]
    up_dir = uploaded_models_dir if uploaded_models_dir is not None else DEFAULT_UPLOADED_MODELS
    if up_dir.is_dir(): sources["uploaded_models_copied"] = _copy_model_files(up_dir, staged)
    bdir = bundles_dir if bundles_dir is not None else DEFAULT_BUNDLES
    if bdir.is_dir():
        seen_b: set[str] = set()
        for bp in [bdir / n for n in BUNDLE_TARBALL_ORDER] + sorted(bdir.glob("*_bundle.tar.gz")):
            if bp.name not in seen_b and bp.is_file():
                seen_b.add(bp.name); sources["bundles_extracted"].append({"bundle": bp.name, "files": [f.name for f in _extract_bundle(bp, staged)]})
    if models_dir is not None and models_dir.is_dir(): sources["explicit_models_copied"] = _copy_model_files(models_dir, staged)
    return staged, sources


def verify_rambler_blocklist_integrity(eval_rows: list[dict[str, Any]], blocklist_path: Path, *, train_rows: list[dict[str, Any]] | None = None, telemetry_dir: Path | None = None) -> dict[str, Any]:
    """Verify frozen_blocklist.json integrity, holdout protection coverage, and zero train overlap."""
    from scripts.antileak_global import LeakageError, assert_zero_leakage, canon_text, salted_sha256
    if not blocklist_path.is_file(): raise FileNotFoundError(f"Missing frozen blocklist: {blocklist_path}")
    raw = blocklist_path.read_text(encoding="utf-8")
    if any("\u0980" <= ch <= "\u09ff" for ch in raw): raise ValueError(f"Raw Bengali text leaked into frozen blocklist {blocklist_path}")
    bl = json.loads(raw); salt = bl.get("salt", "shobdo-eval-blocklist-v1")
    bl_hashes = set(((bl.get("sets") or {}).get("rambler_bangla_dictation") or {}).get("salted_sha256") or [])
    eval_texts = [t for r in eval_rows if (t := str(r.get("say") or r.get("ref") or r.get("tgt") or r.get("text") or "").strip())]
    protected = sum(1 for txt in eval_texts if salted_sha256(canon_text(txt), salt=salt) in bl_hashes)
    train_violations = int(assert_zero_leakage(train_rows, [{"src": t, "tgt": t, "source": "rambler_eval"} for t in eval_texts], blocklist_path=blocklist_path).get("violations", 0)) if train_rows is not None else 0
    tel_violations: int | None = None
    if telemetry_dir is not None and (s2_path := telemetry_dir / "sense_v2.json").is_file() and "leakage_violations" in (s2 := json.loads(s2_path.read_text(encoding="utf-8"))):
        tel_violations = int(s2["leakage_violations"])
        if tel_violations != 0: raise LeakageError(f"sense_v2.json reports non-zero leakage_violations={tel_violations}")
    return {"blocklist_path": str(blocklist_path), "blocklist_present": True, "blocklist_schema_version": int(bl.get("schema_version", 0)), "blocklist_hashes": len(bl_hashes), "eval_rows_checked": len(eval_texts), "eval_rows_protected_by_blocklist": protected, "train_overlap_violations": train_violations, "telemetry_leakage_violations": tel_violations or 0, "zero_overlap_verified": (train_violations == 0 and (tel_violations in (None, 0)) and len(bl_hashes) >= 158)}


def _find_rambler_jsonl(explicit: Path | None, bundles_dir: Path, uploaded_models_dir: Path, repo_root: Path) -> Path | None:
    return next((p for p in (explicit, bundles_dir / "bangla_eval.jsonl", uploaded_models_dir / "bangla_eval.jsonl", repo_root / "eval" / "bangla_eval.jsonl") if p is not None and p.is_file()), None)


def eval_rambler_zero_shot(models_root: Path, rambler_jsonl: Path, out_dir: Path, *, blocklist_path: Path, limit: int = 160, train_rows: list[dict[str, Any]] | None = None, telemetry_dir: Path | None = None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run strictly zero-shot Rambler-Bangla Greedy + Beam-4 ONNX eval with frozen-blocklist verification."""
    from scripts.eval_sense_rambler import corrupt_dictation_bn, run_onnx_eval, score_lists
    rows = [json.loads(l) for l in rambler_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    bn_rows = [r for r in rows if r.get("lang") == "bn"][: limit // 2]; mx_rows = [r for r in rows if r.get("lang") == "mixed"][: limit - len(bn_rows)]
    blocklist_audit = verify_rambler_blocklist_integrity(bn_rows + mx_rows, blocklist_path, train_rows=train_rows, telemetry_dir=telemetry_dir)
    rng, refs = random.Random(20261205), [r["say"].strip() for r in bn_rows + mx_rows]
    before_scores = score_lists(refs, [corrupt_dictation_bn(ref, rng) for ref in refs])
    out_dir.mkdir(parents=True, exist_ok=True); greedy_p, beam4_p = out_dir / "rambler_eval_v2_greedy.json", out_dir / "rambler_eval.json"
    rambler_greedy, rambler_beam4 = run_onnx_eval(models_root, rambler_jsonl, greedy_p, limit=limit, beam_size=1), run_onnx_eval(models_root, rambler_jsonl, beam4_p, limit=limit, beam_size=4)
    for payload, dst in ((rambler_greedy, greedy_p), (rambler_beam4, beam4_p)):
        payload.update(before_exact_pct=before_scores["exact_pct"], before_chrf2=before_scores.get("chrf2"), mean_latency_ms=round(1000.0 * float(payload["elapsed_s"]) / max(int(payload["n"]), 1), 2), blocklist_audit=blocklist_audit)
        write_strict_json(dst, payload)
    return rambler_greedy, rambler_beam4, blocklist_audit


def _fast_log_mel_16k(pcm16_np):
    return fast_log_mel_16k(pcm16_np)


def _decode_audio_16k(aud_bytes: bytes, max_sec: float = 16.0):
    import numpy as np
    if (wav := _tc_decode_audio_16k(aud_bytes, max_seconds=None)) is None: return None, 0.0
    dur, peak = len(wav) / 16000.0, float(np.abs(wav).max()) if wav.size else 0.0
    return ((0.95 * wav / peak).astype(np.float32), dur) if (0.7 <= dur <= max_sec and peak >= 1e-4) else (None, 0.0)


def _stream_ear_log_probs_fast(ear_engine: Any, pcm16_np) -> tuple[list[list[float]], float]:
    lp_rows, wall_ms, _ = stream_ear_log_probs(ear_engine, pcm16_np)
    return lp_rows, wall_ms


def _transcribe_ear_streaming_fast(ear_engine: Any, pcm16_np) -> tuple[str, float]:
    from shobdo_ear.frontend import ctc_prefix_beam_decode
    active_lp, wall_ms = _stream_ear_log_probs_fast(ear_engine, pcm16_np)
    return (ctc_prefix_beam_decode(active_lp, ear_engine.pieces, beam_size=8, blank_id=int(getattr(ear_engine, "blank_id", 0))), wall_ms) if active_lp else ("", 0.0)


def evaluate_guarded_repair_chain(refs: list[str], raw_hyps: list[str], repaired_hyps: list[str], confidences: list[float | None], *, guard: Any | None = None, modality: str = "asr") -> dict[str, Any]:
    """Evaluate CalibratedRepairGuard over (ref, raw, candidate_rewrite, confidence) tuples."""
    from scripts.eval_sense_rambler import score_lists
    from shobdo.pipeline import CalibratedRepairGuard
    if guard is None:
        guard = (CalibratedRepairGuard.for_ocr if modality == "ocr" else CalibratedRepairGuard.for_asr)(conf_threshold=WAVE_C_GUARD_CONF_THRESHOLD, max_edit_ratio=WAVE_C_GUARD_MAX_EDIT_RATIO)
    guarded_hyps: list[str] = []; routed_cnt = bypassed_cnt = accepted_cnt = abstained_cnt = 0; rejection_reasons: Counter[str] = Counter()
    for raw_txt, cand_txt, conf in zip(raw_hyps, repaired_hyps, confidences):
        dec = guard.repair(raw_txt, lambda _t, _c=cand_txt: _c, confidence=conf); guarded_hyps.append(dec.text)
        if dec.bypassed: bypassed_cnt += 1
        else:
            routed_cnt += 1
            if dec.accepted: accepted_cnt += 1
            else: abstained_cnt += 1; rejection_reasons[dec.reason] += 1
    raw_s, grd_s = score_lists(refs, raw_hyps), score_lists(refs, guarded_hyps)
    return {"guarded_cer_pct": grd_s["cer_pct"], "guarded_wer_pct": grd_s["wer_pct"], "guarded_exact_pct": grd_s["exact_pct"], "guarded_delta_cer_pct": round(grd_s["cer_pct"] - raw_s["cer_pct"], 2), "guarded_delta_wer_pct": round(grd_s["wer_pct"] - raw_s["wer_pct"], 2), "guarded_routed": routed_cnt, "guarded_bypassed": bypassed_cnt, "guarded_accepted": accepted_cnt, "guarded_abstained": abstained_cnt, "guarded_conf_threshold": float(guard.conf_threshold), "guarded_max_edit_ratio": float(guard.max_edit_ratio), "guarded_rejection_reasons": dict(sorted(rejection_reasons.items()))}


def _load_optional_ear_lm(models_root: Path) -> tuple[Any | None, str | None, int]:
    """Load optional Ear LM from staged models_root, preferring shobdo-ear-kn3-lm.json.gz with fallback to bigram v1."""
    from shobdo.ear import load_ear_lm
    for fname in (WAVE_C_EAR_KN3_LM_FILENAME, WAVE_C_EAR_LM_FILENAME):
        if (cand := Path(models_root) / fname).is_file():
            return load_ear_lm(cand), cand.name, int(cand.stat().st_size)
    return None, None, 0


def evaluate_ear_nbest_lm_rescoring(refs: list[str], nbest_lists: list[list[tuple[str, float]]], lm: Any | None, *, lm_source: str | None = None, lm_bytes: int = 0, lm_weight: float | None = None, word_bonus: float | None = None, char_backoff_weight: float | None = None) -> dict[str, Any]:
    """Compute Beam-8 N-best LM rescoring via KN3 (lw=0.20, wb=0.15, cw=0.0) or CompactBigramLM fallback."""
    if lm is None: return {}
    from scripts.eval_sense_rambler import score_lists
    from shobdo.kn_lm import ModifiedKneserNeyLM, rescore_ctc_nbest_with_kn_lm
    from shobdo_ear.lm_rescore import rescore_ctc_beam_hypotheses

    is_kn3 = isinstance(lm, ModifiedKneserNeyLM)
    eff_lw = float((WAVE_C_EAR_KN3_LM_WEIGHT if is_kn3 else WAVE_C_EAR_LM_WEIGHT) if lm_weight is None else lm_weight)
    eff_wb = float((WAVE_C_EAR_KN3_WORD_BONUS if is_kn3 else WAVE_C_EAR_WORD_BONUS) if word_bonus is None else word_bonus)
    eff_cw = float(WAVE_C_EAR_KN3_CHAR_BACKOFF_WEIGHT if char_backoff_weight is None else char_backoff_weight)
    beam_hyps, lm_hyps = [], []
    for nb_pairs in nbest_lists:
        base_hyp = nb_pairs[0][0] if nb_pairs else ""; beam_hyps.append(base_hyp)
        if not nb_pairs: lm_hyps.append(""); continue
        rescored = rescore_ctc_nbest_with_kn_lm(nb_pairs, lm, lm_weight=eff_lw, word_bonus=eff_wb, char_backoff_weight=eff_cw) if is_kn3 else rescore_ctc_beam_hypotheses(nb_pairs, lm, lm_weight=eff_lw, word_bonus=eff_wb)
        lm_hyps.append(rescored[0]["text"] if rescored else base_hyp)
    beam_s, lm_s = score_lists(refs, beam_hyps), score_lists(refs, lm_hyps)
    eff_bytes = int(lm_bytes) or (len(lm.to_gzip_bytes()) if hasattr(lm, "to_gzip_bytes") else (len(lm.to_json_bytes()) if hasattr(lm, "to_json_bytes") else 0))
    res: dict[str, Any] = {"beam8_lm_cer_pct": lm_s["cer_pct"], "beam8_lm_wer_pct": lm_s["wer_pct"], "beam8_lm_exact_pct": lm_s["exact_pct"], "beam8_lm_delta_cer_pct": round(lm_s["cer_pct"] - beam_s["cer_pct"], 2), "beam8_lm_delta_wer_pct": round(lm_s["wer_pct"] - beam_s["wer_pct"], 2), "lm_source": str(lm_source or (WAVE_C_EAR_KN3_LM_FILENAME if is_kn3 else WAVE_C_EAR_LM_FILENAME)), "lm_kind": "kn3" if is_kn3 else "bigram", "lm_bytes": eff_bytes, "lm_weight": eff_lw, "word_bonus": eff_wb}
    if is_kn3: res["char_backoff_weight"] = eff_cw
    return res


def _load_heldout_ear_splits(n_per_split: int = 150) -> dict[str, list[dict[str, Any]]]:
    """Load real held-out SUBAK.KO (bn-BD, excluding YouTube) + google/fleurs (bn_in) test audio."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa, pyarrow.parquet as pq
    from scripts.antileak_global import assert_registered_source
    from shobdo_ear.vocab import normalize_transcript_nfc
    from shobdo_voice.ingest import is_allowed_subak_row

    assert_registered_source("SUST-CSE-Speech/SUBAK.KO"); assert_registered_source("google/fleurs")
    splits: dict[str, list[dict[str, Any]]] = {"subakko_bd_test": [], "fleurs_bn_test": []}
    for rel in sorted(f for f in HfApi().list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and "/test-" in f and f.endswith(".parquet"))[:2]:
        if len(splits["subakko_bd_test"]) >= n_per_split: break
        tbl = pq.read_table(Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset")))
        for idx, row in enumerate(tbl.to_pylist()):
            if len(splits["subakko_bd_test"]) >= n_per_split: break
            if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(idx)}): continue
            txt, aud = normalize_transcript_nfc(str(row.get("transcription") or row.get("text") or "")), row.get("audio")
            if len(txt) >= 4 and isinstance(aud, dict) and aud.get("bytes"):
                pcm, dur = _decode_audio_16k(aud["bytes"], max_sec=14.0)
                if pcm is not None: splits["subakko_bd_test"].append({"pcm": pcm, "dur": dur, "ref": txt})
        del tbl; pa.default_memory_pool().release_unused(); gc.collect()
    tbl = pq.read_table(Path(hf_hub_download("google/fleurs", "bn_in/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")))
    txt_col = next((c for c in ("transcription", "raw_transcription", "text") if c in set(tbl.column_names)), "text")
    for row in tbl.to_pylist():
        if len(splits["fleurs_bn_test"]) >= n_per_split: break
        txt, aud = normalize_transcript_nfc(str(row.get(txt_col) or "")), row.get("audio")
        if txt and isinstance(aud, dict) and aud.get("bytes"):
            pcm, dur = _decode_audio_16k(aud["bytes"], max_sec=16.0)
            if pcm is not None: splits["fleurs_bn_test"].append({"pcm": pcm, "dur": dur, "ref": txt})
    del tbl; pa.default_memory_pool().release_unused(); gc.collect()
    return splits


def eval_cross_modal_ear_to_sense(models_root: Path, *, n_per_split: int = 150, threads: int = 2) -> dict[str, Any]:
    """Real end-to-end EarONNX -> route_to_sense_mode() -> SenseONNX (<fix>/<mix>) + CalibratedRepairGuard + optional LM."""
    from scripts.eval_sense_rambler import score_lists
    from shobdo import EarONNX, SenseONNX
    from shobdo.pipeline import CalibratedRepairGuard
    from shobdo_ear import route_to_sense_mode
    from shobdo_ear.decode import ctc_confidence_metrics
    from shobdo_ear.frontend import ctc_prefix_beam_decode
    from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm

    ear_onnx, sense_meta = models_root / "shobdo-ear-fc22-int8.onnx", models_root / "shobdo-sense-meta.json"
    if not ear_onnx.is_file() or not sense_meta.is_file(): return {}
    ear, sense = EarONNX(ear_onnx, threads=threads), SenseONNX(models_root, threads=threads)
    ear_guard = CalibratedRepairGuard.for_asr(conf_threshold=WAVE_C_GUARD_CONF_THRESHOLD, max_edit_ratio=WAVE_C_GUARD_MAX_EDIT_RATIO)
    ear_lm, ear_lm_source, ear_lm_bytes = _load_optional_ear_lm(models_root); blank_id = int(getattr(ear, "blank_id", 0))
    out: dict[str, Any] = {}
    for split_k, items in _load_heldout_ear_splits(n_per_split=n_per_split).items():
        if not items: continue
        refs, raw_h, fix_h, calib_confs, nbest_lists, examples = [], [], [], [], [], []
        route_counts: Counter[str] = Counter(); ear_ms_tot = sense_ms_tot = audio_s_tot = 0.0
        for it in items:
            active_lp, ear_ms = _stream_ear_log_probs_fast(ear, it["pcm"])
            calib_conf = float(ctc_confidence_metrics(active_lp, blank_id=blank_id)["calibrated_confidence"])
            if ear_lm is not None:
                nbest = ctc_prefix_beam_with_lm(active_lp, ear.pieces, blank_id=blank_id, beam_size=8, lm=None, lm_weight=0.0, word_bonus=0.0, return_nbest=True)
                hyp = nbest[0]["text"] if nbest else ""
                nbest_lists.append([(str(h["text"]), float(h["acoustic_score"])) for h in nbest])
            else:
                hyp = ctc_prefix_beam_decode(active_lp, ear.pieces, beam_size=8, blank_id=blank_id)
            mode = route_to_sense_mode(hyp); route_counts[mode] += 1; t_s0 = time.perf_counter()
            repaired = sense.run(hyp, mode=mode, max_new_tokens=96, beam_size=1) if hyp.strip() else hyp
            sense_ms = (time.perf_counter() - t_s0) * 1000.0
            refs.append(it["ref"]); raw_h.append(hyp); fix_h.append(repaired); calib_confs.append(calib_conf)
            ear_ms_tot += ear_ms; sense_ms_tot += sense_ms; audio_s_tot += float(it["dur"])
            if len(examples) < 8: examples.append({"ref": it["ref"], "ear_raw": hyp, "routed_mode": mode, "sense_fixed": repaired})
        before, after = score_lists(refs, raw_h), score_lists(refs, fix_h)
        guard_m = evaluate_guarded_repair_chain(refs, raw_h, fix_h, calib_confs, guard=ear_guard, modality="asr")
        lm_m = evaluate_ear_nbest_lm_rescoring(refs, nbest_lists, ear_lm, lm_source=ear_lm_source, lm_bytes=ear_lm_bytes)
        n = max(len(items), 1)
        out[split_k] = {"before": before, "after_sense_fix": after, "delta_cer_pct": round(after["cer_pct"] - before["cer_pct"], 2), "delta_wer_pct": round(after["wer_pct"] - before["wer_pct"], 2), "route_mode_counts": dict(route_counts), "ear_ms_per_utt": round(ear_ms_tot / n, 2), "sense_ms_per_utt": round(sense_ms_tot / n, 2), "combined_ms_per_utt": round((ear_ms_tot + sense_ms_tot) / n, 2), "ear_rtf": round((ear_ms_tot / 1000.0) / max(audio_s_tot, 1e-6), 4), "combined_rtf": round(((ear_ms_tot + sense_ms_tot) / 1000.0) / max(audio_s_tot, 1e-6), 4), "total_audio_s": round(audio_s_tot, 2), **guard_m, **lm_m, "examples": examples}
    return out


def _load_heldout_read_splits(work_dir: Path, n_per_split: int = 200) -> dict[str, list[tuple[Any, str]]]:
    """Load held-out bengali-ocr-synthetic test lines + rendered multi-font printed + wild_camera_printed splits."""
    import io
    from huggingface_hub import hf_hub_download, snapshot_download
    from PIL import Image
    import pyarrow.parquet as pq
    from scripts.antileak_global import assert_registered_source
    from scripts.autoresearch_read_v21 import DEFAULT_WILD_SPLIT_SEED, build_wild_camera_printed_split
    from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil
    from shobdo_read.vocab import normalize_ocr_nfc

    for src_id in ("rifathridoy/bengali-ocr-synthetic", "aplycaebous/BanglaTLit", "zmsali/bangla-dialect-normalization"):
        assert_registered_source(src_id)
    splits: dict[str, list[tuple[Any, str]]] = {"printed_multifont": [], "wild_camera_printed": [], "bengali_ocr_synthetic_test": []}
    tbl = pq.read_table(Path(hf_hub_download("rifathridoy/bengali-ocr-synthetic", "data/test-00000-of-00001.parquet", repo_type="dataset")), columns=["image", "text"])
    for img_c, txt in zip(tbl.column("image").to_pylist(), tbl.column("text").to_pylist()):
        if len(splits["bengali_ocr_synthetic_test"]) >= n_per_split: break
        t, raw_b = normalize_ocr_nfc(str(txt or "")), (img_c.get("bytes") if isinstance(img_c, dict) else (img_c if isinstance(img_c, (bytes, bytearray)) else None))
        if 2 <= len(t) <= 80 and raw_b:
            im = Image.open(io.BytesIO(raw_b)).convert("RGB")
            if im.width >= 16 and im.height >= 12: splits["bengali_ocr_synthetic_test"].append((im, t))
    del tbl
    try:
        assert_raqm_available()
        if fonts := fetch_ofl_bengali_fonts(work_dir / "ofl_fonts"):
            tlit_dir = Path(snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(work_dir / "tlit")))
            vash_dir = Path(snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(work_dir / "vash")))
            te_texts: list[str] = []
            with (tlit_dir / "BanglaTLiT_test.csv").open(encoding="utf-8", errors="replace") as fh:
                te_texts.extend(t for r in csv.DictReader(fh) if 6 <= len(t := normalize_ocr_nfc(r.get("text_bengali", ""))) <= 68)
            for l in (vash_dir / "test.jsonl").read_text(encoding="utf-8").splitlines():
                if l.strip() and 6 <= len(t := normalize_ocr_nfc(json.loads(l).get("standard_bangla", ""))) <= 68: te_texts.append(t)
            te_texts = list(dict.fromkeys(te_texts)); start_off = 400 if len(te_texts) >= 400 + n_per_split else 0; eval_rng = random.Random(20261206)
            for i in range(min(n_per_split, max(0, len(te_texts) - start_off))):
                splits["printed_multifont"].append(render_bangla_line_pil(te_texts[start_off + i], fonts[i % len(fonts)], eval_rng, target_h=48, max_w=640, augment=True))
            if splits["printed_multifont"]:
                splits["wild_camera_printed"] = build_wild_camera_printed_split(splits["printed_multifont"], n=min(n_per_split, len(splits["printed_multifont"])), seed=DEFAULT_WILD_SPLIT_SEED)
    except Exception as exc:
        print(f"[wave-c] Multi-font rendering skipped: {exc}", flush=True)
    return splits


def _recognize_read_line_fast(read_engine: Any, img: Any) -> tuple[str, float, float, float]:
    import numpy as np
    from shobdo_ear.decode import ctc_confidence_metrics
    from shobdo_read.vocab import ctc_decode_with_conf
    im = img.convert("RGB"); max_w = int((getattr(read_engine, "meta", None) or {}).get("max_w", 640))
    w = ((max(16, min(max_w, int(round(im.width * (48.0 / max(im.height, 1)))))) + 3) // 4) * 4
    arr = (np.asarray(im.resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5; t_r0 = time.perf_counter()
    lp = read_engine.rec.run(None, {"line_img": np.transpose(arr, (2, 0, 1))[None].astype(np.float32)})[0][0]
    read_ms = (time.perf_counter() - t_r0) * 1000.0
    hyp, conf = ctc_decode_with_conf(list(zip(lp.argmax(axis=-1).tolist(), np.exp(lp.max(axis=-1)).tolist())))
    return hyp, float(conf), float(ctc_confidence_metrics(lp, blank_id=0)["calibrated_confidence"]), read_ms


def eval_cross_modal_read_to_sense(models_root: Path, work_dir: Path, *, n_per_split: int = 200, conf_threshold: float = READ_CONF_THRESHOLD, threads: int = 2) -> dict[str, Any]:
    """Real end-to-end ReadONNX -> confidence-gated (<0.92) SenseONNX <fix> + CalibratedRepairGuard on held-out OCR lines."""
    from scripts.eval_sense_rambler import score_lists
    from shobdo import ReadONNX, SenseONNX
    from shobdo.pipeline import CalibratedRepairGuard
    from shobdo_read.postprocess import should_route_to_sense_fix
    from shobdo_read.vocab import normalize_ocr_nfc

    if not (models_root / "shobdo-read-rec-int8.onnx").is_file() or not (models_root / "shobdo-sense-meta.json").is_file(): return {}
    read_engine, sense = ReadONNX(models_root, threads=threads), SenseONNX(models_root, threads=threads)
    read_guard = CalibratedRepairGuard.for_ocr(conf_threshold=WAVE_C_GUARD_CONF_THRESHOLD, max_edit_ratio=WAVE_C_GUARD_MAX_EDIT_RATIO)
    out: dict[str, Any] = {}
    for split_k, items in _load_heldout_read_splits(work_dir, n_per_split=n_per_split).items():
        if not items: continue
        refs, raw_h, fix_h, guard_cands, confs, calib_confs, examples = [], [], [], [], [], [], []
        routed_cnt = bypassed_cnt = 0; read_ms_tot = sense_ms_tot = 0.0
        for img, ref in items:
            hyp, conf, calib_conf, read_ms = _recognize_read_line_fast(read_engine, img)
            if (routed := bool(hyp.strip()) and should_route_to_sense_fix(hyp, conf, threshold=conf_threshold)):
                t_s0 = time.perf_counter(); repaired = sense.run(hyp, mode="<fix>", max_new_tokens=96, beam_size=1); sense_ms = (time.perf_counter() - t_s0) * 1000.0; routed_cnt += 1
            else:
                repaired, sense_ms = hyp, 0.0; bypassed_cnt += 1
            guard_cand = (repaired if routed else sense.run(hyp, mode="<fix>", max_new_tokens=96, beam_size=1)) if read_guard.should_route(hyp, confidence=calib_conf) else hyp
            ref_n = normalize_ocr_nfc(ref); refs.append(ref_n); raw_h.append(hyp); fix_h.append(repaired); guard_cands.append(guard_cand); confs.append(float(conf)); calib_confs.append(float(calib_conf)); read_ms_tot += read_ms; sense_ms_tot += sense_ms
            if len(examples) < 8: examples.append({"ref": ref_n, "read_raw": hyp, "conf": round(float(conf), 4), "routed": routed, "sense_fixed": repaired})
        before, after = score_lists(refs, raw_h), score_lists(refs, fix_h)
        guard_m = evaluate_guarded_repair_chain(refs, raw_h, guard_cands, calib_confs, guard=read_guard, modality="ocr"); n = max(len(items), 1)
        out[split_k] = {"before": before, "after_sense_fix": after, "delta_cer_pct": round(after["cer_pct"] - before["cer_pct"], 2), "delta_wer_pct": round(after["wer_pct"] - before["wer_pct"], 2), "conf_threshold": float(conf_threshold), "mean_conf": round(statistics.mean(confs), 4) if confs else 0.0, "routed_count": routed_cnt, "bypassed_count": bypassed_cnt, "bypass_rate_pct": round(100.0 * bypassed_cnt / n, 2), "read_ms_per_line": round(read_ms_tot / n, 2), "sense_ms_per_routed_line": round(sense_ms_tot / max(routed_cnt, 1), 2) if routed_cnt else 0.0, "total_ms_per_line": round((read_ms_tot + sense_ms_tot) / n, 2), **guard_m, "examples": examples}
    return out


class _CountingDecoderProxy:
    def __init__(self, session: Any, eos_id: int) -> None: self._session, self._eos_id, self.generated_tokens = session, eos_id, 0
    def reset(self) -> None: self.generated_tokens = 0
    def get_inputs(self) -> Any: return self._session.get_inputs()
    def run(self, output_names: Any, input_feed: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        import numpy as np
        outs = self._session.run(output_names, input_feed, *args, **kwargs); self.generated_tokens += int(int(np.argmax(outs[0][0])) != self._eos_id)
        return outs


def audit_onnx_directory(models_root: Path) -> dict[str, Any]:
    """Inspect every *.onnx artifact in models_root for <30 MB size cap and 0 ConvInteger."""
    files_report = {p.name: {"size_bytes": (sz := p.stat().st_size), "size_mb": round(sz / 1e6, 2), "under_30mb": sz < MAX_EDGE_FILE_BYTES, "op_count": (info := inspect_onnx_protobuf(p))["op_count"], "conv_integer_count": info["conv_integer_count"], "matmul_nbits_count": info["matmul_nbits_count"], "sgm_node_count": info["sgm_node_count"]} for p in sorted(models_root.glob("*.onnx"))}
    max_b, tot_ci = max((v["size_bytes"] for v in files_report.values()), default=0), sum(v["conv_integer_count"] for v in files_report.values())
    return {"files": files_report, "file_count": len(files_report), "max_file_bytes": max_b, "max_file_mb": round(max_b / 1e6, 2), "all_files_under_30mb": bool(files_report) and all(v["under_30mb"] for v in files_report.values()), "total_conv_integer": tot_ci, "zero_conv_integer": tot_ci == 0}


def eval_four_modality_smoke_latency(models_root: Path, *, repeats: int = 2) -> dict[str, Any]:
    """Run 1-thread CPU ONNX Runtime smoke & latency matrix across Voice, Sense, Ear, and Read."""
    import numpy as np
    from PIL import Image
    from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX
    from shobdo_ear import EarConfig

    onnx_audit, voice_matrix = audit_onnx_directory(models_root), {}
    for label, fname in VOICE_MODEL_SPECS:
        if not (vp := models_root / fname).is_file() or not vp.with_suffix(".json").is_file(): continue
        engine = VoiceONNX(vp, threads=1); voices = list(engine.meta.get("voices") or ["female"]); pv = "in_female" if "in_female" in voices else voices[0]
        voices_ok = {spk: bool(len(p0 := engine.speak(VOICE_SMOKE_PROBES[0], voice=spk)[0]) > 0 and np.isfinite(p0).all()) for spk in voices}
        lats, audio_s, wall_s = [], 0.0, 0.0
        for _ in range(max(1, repeats)):
            for txt in VOICE_SMOKE_PROBES:
                t0 = time.perf_counter(); pcm, sr = engine.speak(txt, voice=pv); dt = time.perf_counter() - t0
                lats.append(dt * 1000.0); wall_s += dt; audio_s += len(pcm) / float(sr)
        voice_matrix[label] = {"file": fname, "size_mb": round(vp.stat().st_size / 1e6, 2), "symbol_schema": engine.symbol_schema, "voices_verified": voices_ok, "cpu_1t_rtf_x": round(audio_s / max(wall_s, 1e-9), 2), "cpu_1t_inv_rtf": round(wall_s / max(audio_s, 1e-9), 4), "mean_latency_ms": round(statistics.mean(lats), 2), "smoke_ok": all(voices_ok.values())}

    sense_report: dict[str, Any] = {"smoke_ok": False}
    if (models_root / "shobdo-sense-meta.json").is_file():
        s_eng = SenseONNX(models_root, threads=1); proxy = _CountingDecoderProxy(s_eng.dec, eos_id=int(s_eng.meta["config"]["eos_id"])); s_eng.dec = proxy
        probes = SENSE_SMOKE_PROBES_V1 + (SENSE_SMOKE_PROBES_V2 if s_eng.frontend_schema >= 2 else ()); s_eng.run(probes[0][1], mode=probes[0][0], max_new_tokens=64)
        per_mode: dict[str, list[float]] = {m: [] for m, _ in probes}; outputs: dict[str, str] = {}; wall_s, toks = 0.0, 0
        for _ in range(max(1, repeats)):
            for mode, txt in probes:
                proxy.reset(); t0 = time.perf_counter(); out_txt = s_eng.run(txt, mode=mode, max_new_tokens=64); dt = time.perf_counter() - t0
                outputs[mode] = out_txt; per_mode[mode].append(dt * 1000.0); wall_s += dt; toks += max(proxy.generated_tokens, 1)
        enc_p, dec_p = models_root / s_eng.meta["encoder_file"], models_root / s_eng.meta["decoder_file"]
        sense_report = {"encoder_file": enc_p.name, "decoder_file": dec_p.name, "encoder_mb": round(enc_p.stat().st_size / 1e6, 2), "decoder_mb": round(dec_p.stat().st_size / 1e6, 2), "total_mb": round((enc_p.stat().st_size + dec_p.stat().st_size) / 1e6, 2), "frontend_schema": s_eng.frontend_schema, "modes_smoke_tested": [m for m, _ in probes], "cpu_1t_tokens_per_sec": round(toks / max(wall_s, 1e-9), 1), "mean_latency_ms": round(1000.0 * wall_s / max(len(probes) * max(1, repeats), 1), 2), "per_mode_mean_ms": {m: round(statistics.mean(v), 2) for m, v in per_mode.items()}, "sample_outputs": outputs, "smoke_ok": all(isinstance(v, str) and len(v.strip()) > 0 for v in outputs.values())}

    ear_report: dict[str, Any] = {"smoke_ok": False}
    if (ear_p := models_root / "shobdo-ear-fc22-int8.onnx").is_file():
        e_eng = EarONNX(ear_p, threads=1); probe_pcm = (0.1 * np.sin(2.0 * np.pi * 220.0 * (np.arange(int(16000 * 0.64), dtype=np.float32) / 16000.0))).astype(np.float32)
        tx_smoke = e_eng.transcribe(probe_pcm.tolist(), sample_rate=16000)
        dummy_mel, caches = np.zeros((1, int(e_eng.meta.get("chunk_mel_frames", 32)), int(e_eng.meta.get("n_mels", 80))), dtype=np.float32), e_eng.reset_caches()
        for _ in range(2):
            outs = e_eng.session.run(None, {"mel": dummy_mel, **caches}); caches = {k: outs[i + 1] for i, k in enumerate(e_eng._cache_names)}
        chunk_lats = []
        for _ in range(max(1, repeats)):
            caches = e_eng.reset_caches()
            for _ in range(10):
                t0 = time.perf_counter(); outs = e_eng.session.run(None, {"mel": dummy_mel, **caches}); chunk_lats.append((time.perf_counter() - t0) * 1000.0); caches = {k: outs[i + 1] for i, k in enumerate(e_eng._cache_names)}
        mean_chunk_ms = statistics.mean(chunk_lats)
        ear_report = {"file": ear_p.name, "size_mb": round(ear_p.stat().st_size / 1e6, 2), "cache_ram_mb": round(EarConfig().cache_ram_bytes(dtype_bytes=2) / 1e6, 2), "cpu_1t_chunk_320ms_ms": round(mean_chunk_ms, 2), "cpu_1t_rtf": round((mean_chunk_ms / 1000.0) / 0.320, 4), "transcribe_smoke_ok": isinstance(tx_smoke, str), "smoke_ok": isinstance(tx_smoke, str) and mean_chunk_ms > 0.0}

    read_report: dict[str, Any] = {"smoke_ok": False}
    det_p, rec_p = models_root / "shobdo-read-det-int8.onnx", models_root / "shobdo-read-rec-int8.onnx"
    if det_p.is_file() and rec_p.is_file():
        r_eng = ReadONNX(models_root, threads=1); det_in = np.zeros((1, 3, 512, 512), dtype=np.float32)
        r_eng.det.run(None, {"image": det_in}); r_eng.rec.run(None, {"line_img": np.zeros((1, 3, 48, 320), dtype=np.float32)})
        det_lats, rec_lats = [], []
        for _ in range(max(3, repeats + 1)):
            t0 = time.perf_counter(); r_eng.det.run(None, {"image": det_in}); det_lats.append((time.perf_counter() - t0) * 1000.0)
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            for w in (224, 256, 288, 320, 352, 320, 288, 256, 320, 384): r_eng.rec.run(None, {"line_img": np.zeros((1, 3, 48, w), dtype=np.float32)})
            rec_lats.append((time.perf_counter() - t0) * 1000.0)
        det_ms, rec10_ms = statistics.mean(det_lats), statistics.mean(rec_lats); smoke_lines = r_eng.read_image(Image.new("RGB", (512, 128), (250, 250, 250)))
        read_report = {"det_file": det_p.name, "rec_file": rec_p.name, "det_mb": round(det_p.stat().st_size / 1e6, 2), "rec_mb": round(rec_p.stat().st_size / 1e6, 2), "total_mb": round((det_p.stat().st_size + rec_p.stat().st_size) / 1e6, 2), "cpu_1t_det_512_ms": round(det_ms, 2), "cpu_1t_rec_10lines_ms": round(rec10_ms, 2), "cpu_1t_page_10lines_total_ms": round(det_ms + rec10_ms, 2), "read_image_smoke_ok": isinstance(smoke_lines, list), "smoke_ok": isinstance(smoke_lines, list) and (det_ms + rec10_ms) > 0.0}

    all_smoke_ok = bool(voice_matrix and all(v.get("smoke_ok") for v in voice_matrix.values()) and sense_report.get("smoke_ok") and ear_report.get("smoke_ok") and read_report.get("smoke_ok"))
    return {"onnx_audit": onnx_audit, "voice": voice_matrix, "sense": sense_report, "ear": ear_report, "read": read_report, "gates": {"all_files_under_30mb": onnx_audit["all_files_under_30mb"], "zero_conv_integer": onnx_audit["zero_conv_integer"], "all_four_modalities_smoke_ok": all_smoke_ok}}


def build_wave_c_payload(*, elapsed_s: float, models_dir: str, model_sources: dict[str, Any], rambler_blocklist_audit: dict[str, Any], rambler_greedy: dict[str, Any], rambler_beam4: dict[str, Any], ear_to_sense: dict[str, Any], read_to_sense: dict[str, Any], four_modality_smoke_latency: dict[str, Any]) -> dict[str, Any]:
    """Assemble wave_c_release_eval.json matching axis_04, axis_06, axis_07, latex.py, and benchmarks.js."""
    sm_gates = four_modality_smoke_latency.get("gates") or {}
    return {"wave": "wave_c_zeroshot_crossmodal", "schema_version": 2, "elapsed_s": round(float(elapsed_s), 1), "models_dir": models_dir, "model_sources": model_sources, "rambler_blocklist_audit": rambler_blocklist_audit, "rambler_zero_shot_greedy": rambler_greedy, "rambler_zero_shot_beam4": rambler_beam4, "cross_modal_ear_to_sense": ear_to_sense, "cross_modal_read_to_sense": read_to_sense, "four_modality_smoke_latency": four_modality_smoke_latency, "gates": {"all_onnx_under_30mb": bool(sm_gates.get("all_files_under_30mb", False)), "zero_conv_integer": bool(sm_gates.get("zero_conv_integer", False)), "rambler_blocklist_zero_overlap": bool(rambler_blocklist_audit.get("zero_overlap_verified", False)), "all_four_modalities_smoke_ok": bool(sm_gates.get("all_four_modalities_smoke_ok", False))}}


def validate_wave_c_payload(payload: dict[str, Any], rambler_payload: dict[str, Any] | None = None) -> list[str]:
    """Validate emitted Wave C & Rambler payloads against all downstream schema consumers."""
    errors = [f"wave_c payload missing top-level key {k!r}" for k in ("wave", "elapsed_s", "rambler_blocklist_audit", "rambler_zero_shot_greedy", "rambler_zero_shot_beam4", "cross_modal_ear_to_sense", "cross_modal_read_to_sense", "four_modality_smoke_latency", "gates") if k not in payload]
    for rk in ("rambler_zero_shot_greedy", "rambler_zero_shot_beam4"):
        if r := (payload.get(rk) or {}): errors.extend(f"{rk} missing required field {fk!r}" for fk in ("n", "beam_size", "before_cer_pct", "before_wer_pct", "after_cer_pct", "after_wer_pct", "after_exact_pct") if fk not in r)
    if rambler_payload: errors.extend(f"rambler_eval.json missing required field {fk!r}" for fk in ("n", "beam_size", "before_cer_pct", "before_wer_pct", "after_cer_pct", "after_wer_pct", "after_exact_pct") if fk not in rambler_payload)
    for cm_key in ("cross_modal_ear_to_sense", "cross_modal_read_to_sense"):
        for split_k, obj in (payload.get(cm_key) or {}).items():
            for st_k in ("before", "after_sense_fix"):
                if not isinstance(sub := obj.get(st_k), dict): errors.append(f"{cm_key}.{split_k} missing dict {st_k!r}")
                else: errors.extend(f"{cm_key}.{split_k}.{st_k} missing metric {mk!r}" for mk in ("n", "cer_pct", "wer_pct", "exact_pct") if mk not in sub)
            req = ("bypass_rate_pct", "total_ms_per_line", "conf_threshold") if cm_key == "cross_modal_read_to_sense" else ("route_mode_counts", "combined_ms_per_utt")
            errors.extend(f"{cm_key}.{split_k} missing field {ek!r}" for ek in req if ek not in obj)
    sm = payload.get("four_modality_smoke_latency") or {}
    errors.extend(f"four_modality_smoke_latency missing key {sk!r}" for sk in ("onnx_audit", "voice", "sense", "ear", "read", "gates") if sk not in sm)
    return errors


def run_wave_c_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-GPU / zero-network contract self-check for Wave C v2 staging (.json.gz), KN3 LM rescoring, and Wild Camera split."""
    from scripts.autoresearch_read_v21 import DEFAULT_WILD_SPLIT_SEED, build_wild_camera_printed_split
    with tempfile.TemporaryDirectory(prefix="shobdo_wave_c_dry_") as td:
        tmp_root = Path(td)
        staged, sources = resolve_models_dir(tmp_root / "work", models_dir=args.models_dir, bundles_dir=tmp_root / "no_bundles", uploaded_models_dir=tmp_root / "no_uploaded", repo_root=REPO_ROOT, include_telemetry_bundles=False)
        copied = list(sources.get("web_models_copied") or [])
        kn3_copied = WAVE_C_EAR_KN3_LM_FILENAME in copied or (staged / WAVE_C_EAR_KN3_LM_FILENAME).is_file()
        ear_lm, lm_source, lm_bytes = _load_optional_ear_lm(staged)
        lm_check = evaluate_ear_nbest_lm_rescoring(["বিজ্ঞান ও প্রযুক্তির উন্নতি"], [[("বিগ্যান ও প্রযুক্তির উন্নতি", -1.10), ("বিজ্ঞান ও প্রযুক্তির উন্নতি", -1.20)]], ear_lm, lm_source=lm_source, lm_bytes=lm_bytes) if ear_lm is not None else {}
        fb_info: dict[str, Any] = {"tested": False}
        if (bi_src := staged / WAVE_C_EAR_LM_FILENAME).is_file():
            (fb_dir := tmp_root / "fallback_bigram").mkdir(parents=True, exist_ok=True); shutil.copy2(bi_src, fb_dir / WAVE_C_EAR_LM_FILENAME)
            fb_lm, fb_name, fb_bytes = _load_optional_ear_lm(fb_dir)
            fb_m = evaluate_ear_nbest_lm_rescoring(["আমি আজ অফিসে যাব"], [[("আমি আজ অফিসে যাব", -1.0), ("আমি আজ অপিসে যাব", -1.1)]], fb_lm, lm_source=fb_name, lm_bytes=fb_bytes)
            fb_info = {"tested": True, "lm_source": fb_name, "lm_kind": fb_m.get("lm_kind"), "lm_weight": fb_m.get("lm_weight"), "word_bonus": fb_m.get("word_bonus")}
        grid = [[(20, 20, 22) if (5 <= y <= 17 and (x % 8 < 3 or y == 6)) else (246, 244, 240) for x in range(64)] for y in range(24)]
        wild_sample = build_wild_camera_printed_split([(grid, "বাংলা পরীক্ষা")] * 3, n=3, seed=DEFAULT_WILD_SPLIT_SEED)
        blocklist_audit = verify_rambler_blocklist_integrity([], REPO_ROOT / "eval" / "frozen_blocklist.json", telemetry_dir=None)
        mock_payload = build_wave_c_payload(elapsed_s=1.0, models_dir=str(staged), model_sources=sources, rambler_blocklist_audit=blocklist_audit, rambler_greedy={}, rambler_beam4={}, ear_to_sense={"subakko_bd_test": {"before": {"n": 1, "cer_pct": 6.67, "wer_pct": 18.31, "exact_pct": 40.0}, "after_sense_fix": {"n": 1, "cer_pct": 6.40, "wer_pct": 16.95, "exact_pct": 42.0}, "route_mode_counts": {"<fix>": 1}, "combined_ms_per_utt": 120.0, **lm_check}}, read_to_sense={sp: {"before": {"n": 3, "cer_pct": 1.87, "wer_pct": 6.5, "exact_pct": 70.0}, "after_sense_fix": {"n": 3, "cer_pct": 1.75, "wer_pct": 6.0, "exact_pct": 73.0}, "bypass_rate_pct": 80.0, "total_ms_per_line": 18.5, "conf_threshold": READ_CONF_THRESHOLD} for sp in WAVE_C_READ_SPLIT_KEYS}, four_modality_smoke_latency={"onnx_audit": {"all_files_under_30mb": True, "zero_conv_integer": True}, "voice": {}, "sense": {}, "ear": {}, "read": {}, "gates": {"all_files_under_30mb": True, "zero_conv_integer": True, "all_four_modalities_smoke_ok": True}})
        if schema_errs := validate_wave_c_payload(mock_payload): raise RuntimeError(f"Wave C dry-run schema validation failed: {schema_errs}")
    return {"mode": "dry_run", "wave": "wave_c_v2_zeroshot_crossmodal", "staged_copy_self_check": {"copied_files_count": len(copied), "kn3_gzip_copied": kn3_copied, "json_gz_files": sorted(f for f in copied if f.endswith(".json.gz"))}, "ear_lm_self_check": {"preferred_lm_source": lm_source, "preferred_lm_bytes": lm_bytes, "preferred_lm_kind": lm_check.get("lm_kind"), "preferred_lm_weight": lm_check.get("lm_weight"), "preferred_word_bonus": lm_check.get("word_bonus"), "preferred_char_backoff_weight": lm_check.get("char_backoff_weight"), "bigram_fallback": fb_info}, "read_splits_self_check": {"declared_splits": list(WAVE_C_READ_SPLIT_KEYS), "wild_camera_printed_included": "wild_camera_printed" in WAVE_C_READ_SPLIT_KEYS, "wild_camera_sample_len": len(wild_sample)}, "rambler_blocklist_self_check": {"zero_overlap_verified": bool(blocklist_audit.get("zero_overlap_verified")), "blocklist_hashes": int(blocklist_audit.get("blocklist_hashes", 0))}, "schema_errors": schema_errs}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--bundles-dir", type=Path, default=DEFAULT_BUNDLES); p.add_argument("--uploaded-models-dir", type=Path, default=DEFAULT_UPLOADED_MODELS)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK); p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--rambler-jsonl", type=Path, default=None); p.add_argument("--sense-train-jsonl", type=Path, default=None)
    p.add_argument("--rambler-limit", type=int, default=160); p.add_argument("--ear-n", type=int, default=150)
    p.add_argument("--read-n", type=int, default=200); p.add_argument("--threads", type=int, default=2)
    p.add_argument("--smoke-repeats", type=int, default=2); p.add_argument("--skip-hf", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run: print(json.dumps(run_wave_c_dry_run(args), ensure_ascii=False, indent=2), flush=True); return 0
    t0 = time.time(); args.work_dir.mkdir(parents=True, exist_ok=True); args.out_dir.mkdir(parents=True, exist_ok=True)
    _ensure_pkgs(need_hf=not args.skip_hf, need_raqm=not args.skip_hf)
    models_root, model_sources = resolve_models_dir(args.work_dir, models_dir=args.models_dir, bundles_dir=args.bundles_dir, uploaded_models_dir=args.uploaded_models_dir, repo_root=REPO_ROOT)
    blocklist_path, telemetry_dir = REPO_ROOT / "eval" / "frozen_blocklist.json", REPO_ROOT / "results" / "telemetry"
    train_rows = [json.loads(l) for l in args.sense_train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()] if args.sense_train_jsonl and args.sense_train_jsonl.is_file() else None
    rambler_jsonl = _find_rambler_jsonl(args.rambler_jsonl, args.bundles_dir, args.uploaded_models_dir, REPO_ROOT)
    rambler_greedy, rambler_beam4 = {}, {}
    if rambler_jsonl is not None and (models_root / "shobdo-sense-meta.json").is_file():
        rambler_greedy, rambler_beam4, blocklist_audit = eval_rambler_zero_shot(models_root, rambler_jsonl, args.out_dir, blocklist_path=blocklist_path, limit=args.rambler_limit, train_rows=train_rows, telemetry_dir=telemetry_dir)
    else:
        blocklist_audit = verify_rambler_blocklist_integrity([], blocklist_path, train_rows=train_rows, telemetry_dir=telemetry_dir)
    ear_to_sense = eval_cross_modal_ear_to_sense(models_root, n_per_split=args.ear_n, threads=args.threads) if not args.skip_hf else {}
    read_to_sense = eval_cross_modal_read_to_sense(models_root, args.work_dir, n_per_split=args.read_n, conf_threshold=READ_CONF_THRESHOLD, threads=args.threads) if not args.skip_hf else {}
    four_modality = eval_four_modality_smoke_latency(models_root, repeats=args.smoke_repeats)
    payload = build_wave_c_payload(elapsed_s=time.time() - t0, models_dir=str(models_root), model_sources=model_sources, rambler_blocklist_audit=blocklist_audit, rambler_greedy=rambler_greedy, rambler_beam4=rambler_beam4, ear_to_sense=ear_to_sense, read_to_sense=read_to_sense, four_modality_smoke_latency=four_modality)
    if schema_errs := validate_wave_c_payload(payload, rambler_beam4 or None): raise RuntimeError(f"Wave C output schema validation failed: {schema_errs}")
    out_path = args.out_dir / "wave_c_release_eval.json"; write_strict_json(out_path, payload)
    print(f"[wave-c] DONE in {payload['elapsed_s']}s | gates={payload['gates']} | wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
