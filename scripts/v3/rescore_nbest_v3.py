#!/usr/bin/env python3
"""Parallel CPU-HM N-best + 5-gram KenLM rescoring, ROVER fusion, and Bangla error-anatomy runner for Shobdo v3."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EVAL_SPLITS: tuple[str, ...] = (
    "fleurs_bn_test",
    "subakko_bd_test",
    "subakko_noisy_5db",
    "ben10_dialect_test",
    "commonvoice_bn_test",
)
_COMPOSITE_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("fleurs_bn_test", 0.35),
    ("subakko_bd_test", 0.35),
    ("subakko_noisy_5db", 0.15),
    ("ben10_dialect_test", 0.15),
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _finite(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool):
        return float(default)
    try:
        f = float(val)
    except Exception:
        return float(default)
    return f if math.isfinite(f) else float(default)


def _hf_token() -> str | None:
    for env_k in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = os.environ.get(env_k, "").strip()
        if v:
            return v
    return None


def _weighted_composite_wer(splits: dict[str, dict[str, Any]]) -> float:
    total_w = 0.0
    weighted_sum = 0.0
    for sp, w in _COMPOSITE_WEIGHTS:
        entry = splits.get(sp)
        if not isinstance(entry, dict):
            continue
        if "n" in entry and int(entry.get("n") or 0) <= 0:
            continue
        wer = entry.get("wer_pct")
        if isinstance(wer, (int, float)) and not isinstance(wer, bool) and math.isfinite(float(wer)):
            weighted_sum += w * float(wer)
            total_w += w
    if total_w <= 0.0:
        return 100.0
    return round(weighted_sum / total_w, 4)


def _levenshtein(a: Sequence[Any], b: Sequence[Any]) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cost = 0 if x == y else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def _compute_wer_cer(refs: list[str], hyps: list[str]) -> tuple[float, float]:
    if not refs:
        return 100.0, 100.0
    safe_hyps = [h if str(h or "").strip() else "<empty>" for h in hyps]
    try:
        import jiwer

        wer = float(jiwer.wer(refs, safe_hyps)) * 100.0
        cer = float(jiwer.cer(refs, safe_hyps)) * 100.0
        return round(_finite(wer, 100.0), 2), round(_finite(cer, 100.0), 2)
    except Exception:
        w_err, w_tot = 0, 0
        c_err, c_tot = 0, 0
        for r, h in zip(refs, safe_hyps):
            rw = r.split()
            hw = h.split()
            w_err += _levenshtein(rw, hw)
            w_tot += max(1, len(rw))
            rc = list(r)
            hc = list(h)
            c_err += _levenshtein(rc, hc)
            c_tot += max(1, len(rc))
        wer = (100.0 * w_err) / max(1, w_tot)
        cer = (100.0 * c_err) / max(1, c_tot)
        return round(_finite(wer, 100.0), 2), round(_finite(cer, 100.0), 2)


def _load_helpers() -> tuple[
    Callable[..., str],
    Callable[..., str],
    Callable[[str], str],
    Callable[[list[str], list[str]], dict[str, Any]] | None,
]:
    def _fallback_rover(hyps: Sequence[str], weights: Sequence[float] | None = None) -> str:
        items = [str(h or "").strip() for h in hyps if str(h or "").strip()]
        if not items:
            return ""
        if weights is None or len(weights) != len(hyps):
            return items[0]
        scored: dict[str, float] = {}
        for h, w in zip(hyps, weights):
            hs = str(h or "").strip()
            if hs:
                scored[hs] = scored.get(hs, 0.0) + _finite(w, 1.0)
        return max(scored.items(), key=lambda kv: kv[1])[0] if scored else ""

    def _fallback_rerank(
        candidates: Sequence[tuple[str, float]],
        lm_scorer: Callable[[str], float] | Any | None = None,
        *,
        lm_weight: float = 0.35,
        word_bonus: float = 0.0,
    ) -> str:
        items = [(str(t or "").strip(), _finite(s, -1e9)) for t, s in candidates if str(t or "").strip()]
        if not items:
            return ""
        if lm_scorer is None:
            return max(items, key=lambda it: it[1] + word_bonus * len(it[0].split()))[0]
        best_t = items[0][0]
        best_v = -float("inf")
        for t, ac in items:
            ls = float(lm_scorer.score(t)) if hasattr(lm_scorer, "score") else float(lm_scorer(t))
            tot = ac + float(lm_weight) * _finite(ls, 0.0) + float(word_bonus) * len(t.split())
            if math.isfinite(tot) and tot > best_v:
                best_v = tot
                best_t = t
        return best_t

    def _fallback_postprocess(text: str, **_kwargs: Any) -> str:
        return " ".join(str(text or "").split())

    rover_fn: Callable[..., str] = _fallback_rover
    rerank_fn: Callable[..., str] = _fallback_rerank
    postproc_fn: Callable[[str], str] = _fallback_postprocess
    anatomy_fn: Callable[[list[str], list[str]], dict[str, Any]] | None = None

    try:
        from shobdo_v3.ensemble import rerank_nbest_with_lm, rover_vote

        rover_fn = rover_vote
        rerank_fn = rerank_nbest_with_lm
    except Exception:
        pass

    try:
        from shobdo_v3.postprocess import postprocess_dictation_text

        postproc_fn = postprocess_dictation_text
    except Exception:
        pass

    try:
        from shobdo_v3.error_anatomy import analyze_asr_errors

        anatomy_fn = analyze_asr_errors
    except Exception:
        anatomy_fn = None

    return rover_fn, rerank_fn, postproc_fn, anatomy_fn


def _run_error_anatomy(
    anatomy_fn: Callable[..., dict[str, Any]] | None,
    refs: list[str],
    hyps: list[str],
    *,
    split_name: str = "custom",
) -> dict[str, Any]:
    if anatomy_fn is None:
        exact = sum(1 for r, h in zip(refs, hyps) if r.strip() == h.strip())
        return {
            "available": False,
            "n_utterances": len(refs),
            "exact_match_count": exact,
            "exact_match_pct": round((100.0 * exact) / max(1, len(refs)), 2),
        }
    try:
        res = anatomy_fn(list(zip(refs, hyps)), split_name=split_name)
        if isinstance(res, dict):
            return {"available": True, **res}
        return {"available": True, "summary": str(res)}
    except Exception as exc:
        return {"available": False, "error": str(exc)[:240], "n_utterances": len(refs)}


def _write_json_strict(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text, encoding="utf-8")


def _install_runtime_deps() -> None:
    kenlm_env = {**os.environ, "CMAKE_POLICY_VERSION_MINIMUM": "3.5"}
    base_pkgs = ["faster-whisper", "huggingface_hub", "jiwer", "soundfile", "pyarrow"]
    missing = [p for p in base_pkgs if importlib.util.find_spec(p.replace("-", "_")) is None]
    if missing:
        print(f"[rescore-v3] Installing runtime packages: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)

    if importlib.util.find_spec("kenlm") is None:
        print("[rescore-v3] Installing kenlm with CMAKE_POLICY_VERSION_MINIMUM=3.5", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kenlm"], env=kenlm_env, check=False)
        if importlib.util.find_spec("kenlm") is None and shutil.which("apt-get") is not None:
            subprocess.run(["apt-get", "update", "-qq"], check=False)
            subprocess.run(
                [
                    "apt-get", "install", "-y", "-qq",
                    "build-essential", "cmake", "libboost-all-dev", "libeigen3-dev",
                    "libbz2-dev", "liblzma-dev", "zlib1g-dev",
                ],
                check=False,
            )
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "setuptools", "wheel", "cython"], check=False)
            subprocess.run(
                [
                    sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation",
                    "https://github.com/kpu/kenlm/archive/master.zip",
                ],
                env=kenlm_env,
                check=False,
            )


def _parse_kenlm_query_scores(stdout: str, expected_count: int) -> list[float]:
    """Parse per-line 'Total: <log10_prob>' scores from KenLM C++ `query`, ignoring summary footers."""
    scores: list[float] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("Perplexity ", "OOVs:", "Tokens:", "Name:")):
            continue
        m = re.search(r"\bTotal:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", line)
        if m:
            scores.append(_finite(float(m.group(1)), -100.0))
    if len(scores) < expected_count:
        raise ValueError(f"Expected {expected_count} KenLM query scores, got {len(scores)}")
    return scores[:expected_count]


def _ensure_kenlm_query_binary(build_root: Path) -> Path | None:
    """Locate or build KenLM's C++ `query` binary (works cleanly on Python 3.13 Colab CPU-HM)."""
    found = shutil.which("query")
    if found:
        return Path(found)
    bin_path = build_root / "build" / "bin" / "query"
    if bin_path.is_file():
        return bin_path

    if shutil.which("cmake") is None and shutil.which("apt-get") is not None:
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(
            [
                "apt-get", "install", "-y", "-qq",
                "build-essential", "cmake", "libboost-all-dev", "libeigen3-dev",
                "libbz2-dev", "liblzma-dev", "zlib1g-dev", "git",
            ],
            check=False,
        )

    try:
        if not (build_root / "CMakeLists.txt").is_file():
            shutil.rmtree(build_root, ignore_errors=True)
            build_root.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/kpu/kenlm.git", str(build_root)],
                check=True,
            )
        kenlm_env = {**os.environ, "CMAKE_POLICY_VERSION_MINIMUM": "3.5"}
        subprocess.run(
            ["cmake", "-B", "build", "-DCOMPILE_TESTS=OFF", "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"],
            cwd=str(build_root),
            env=kenlm_env,
            check=True,
        )
        jobs = str(max(1, min(8, os.cpu_count() or 4)))
        subprocess.run(
            ["cmake", "--build", "build", "--target", "query", f"-j{jobs}"],
            cwd=str(build_root),
            env=kenlm_env,
            check=True,
        )
        return bin_path if bin_path.is_file() else None
    except Exception as exc:
        print(f"[rescore-v3] KenLM C++ query build skipped: {exc}", flush=True)
        return None


class _KenLMQueryScorer:
    """Cached batch wrapper around KenLM's native C++ `query` binary."""

    def __init__(self, query_bin: Path, klm_path: Path) -> None:
        self.query_bin = Path(query_bin)
        self.klm_path = Path(klm_path)
        self._cache: dict[str, float] = {}

    @staticmethod
    def _sanitize(text: str) -> str:
        return " ".join(str(text or "").split())

    def score_batch(self, texts: Sequence[str]) -> dict[str, float]:
        pending: list[str] = []
        seen: set[str] = set()
        for raw in texts:
            clean = self._sanitize(raw)
            if clean in self._cache or clean in seen:
                continue
            seen.add(clean)
            pending.append(clean)
        if pending:
            payload = "\n".join(pending) + "\n"
            proc = subprocess.run(
                [str(self.query_bin), str(self.klm_path)],
                input=payload,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
            parsed = _parse_kenlm_query_scores(proc.stdout, len(pending))
            for clean, sc in zip(pending, parsed):
                self._cache[clean] = _finite(sc, -100.0)
        return {self._sanitize(t): self._cache.get(self._sanitize(t), -100.0) for t in texts}

    def score(self, text: str, bos: bool = True, eos: bool = True) -> float:
        del bos, eos
        clean = self._sanitize(text)
        if clean not in self._cache:
            self.score_batch([clean])
        return self._cache.get(clean, -100.0)


def _load_audio_f32_16k(audio_path: Path) -> tuple[Any, int]:
    """Load cached `.npy` PCM16/float32 or standard audio files as contiguous mono float32 at 16 kHz."""
    import numpy as np

    p = Path(audio_path)
    if p.suffix.lower() == ".npy":
        arr = np.load(p, allow_pickle=False)
        if np.issubdtype(arr.dtype, np.integer):
            wav = arr.astype(np.float32) / 32767.0
        else:
            wav = arr.astype(np.float32)
        sr = 16000
    else:
        import soundfile as sf

        wav, sr_raw = sf.read(str(p), dtype="float32", always_2d=False)
        wav = np.asarray(wav, dtype=np.float32)
        sr = int(sr_raw)

    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1, dtype=np.float32)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if sr != 16000 and sr > 0 and wav.size > 0:
        new_len = max(1, int(round(wav.size * 16000.0 / float(sr))))
        old_idx = np.linspace(0.0, float(wav.size - 1), num=new_len, dtype=np.float64)
        wav = np.interp(old_idx, np.arange(wav.size, dtype=np.float64), wav).astype(np.float32)
        sr = 16000
    wav = np.clip(wav, -1.0, 1.0)
    return np.ascontiguousarray(wav, dtype=np.float32), sr


def _download_ct2_dir(repo_id: str, dst_root: Path, hf_tok: str | None) -> Path | None:
    from huggingface_hub import HfApi, snapshot_download

    try:
        files = HfApi(token=hf_tok).list_repo_files(repo_id, repo_type="model")
    except Exception as exc:
        print(f"[rescore-v3] Cannot list {repo_id}: {exc}", flush=True)
        return None

    ct2_prefix = ""
    for cand in ("ct2-int8", "exports/ctranslate2_int8", "exports/ct2-int8"):
        if f"{cand}/model.bin" in files:
            ct2_prefix = cand
            break
    if not ct2_prefix:
        for f in files:
            if f.endswith("/model.bin") and ("ct2" in f.lower() or "ctranslate" in f.lower()):
                ct2_prefix = str(Path(f).parent).replace("\\", "/")
                break
    if not ct2_prefix:
        print(f"[rescore-v3] No CTranslate2 export found in {repo_id}", flush=True)
        return None

    dst_root.mkdir(parents=True, exist_ok=True)
    snap_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            allow_patterns=[f"{ct2_prefix}/*"],
            local_dir=str(dst_root),
            token=hf_tok,
        )
    )
    model_dir = snap_dir / ct2_prefix
    if (model_dir / "model.bin").is_file():
        return model_dir
    return None


def _download_kenlm(repo_id: str, dst_root: Path, hf_tok: str | None) -> Any | None:
    from huggingface_hub import hf_hub_download

    dst_root.mkdir(parents=True, exist_ok=True)
    try:
        klm_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename="kenlm/bangla_5gram.klm",
                repo_type="model",
                local_dir=str(dst_root),
                token=hf_tok,
            )
        )
    except Exception as exc:
        print(f"[rescore-v3] KenLM download skipped from {repo_id}: {exc}", flush=True)
        return None

    try:
        import kenlm

        if klm_path.is_file():
            print(f"[rescore-v3] Loaded KenLM {klm_path} ({klm_path.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
            return kenlm.Model(str(klm_path))
    except Exception as exc:
        print(f"[rescore-v3] Python kenlm unavailable ({exc}); trying native C++ query binary...", flush=True)

    if klm_path.is_file():
        query_bin = _ensure_kenlm_query_binary(dst_root / "kenlm_src")
        if query_bin is not None:
            print(
                f"[rescore-v3] Loaded KenLM via C++ query binary {query_bin} "
                f"({klm_path.stat().st_size / (1024 * 1024):.1f} MB)",
                flush=True,
            )
            return _KenLMQueryScorer(query_bin, klm_path)
    return None


_LOGGED_CT2_NBEST_ERR = False


def _decode_ct2_nbest_utterance(
    model: Any,
    audio_path: Path,
    *,
    beam_size: int,
    postproc_fn: Callable[[str], str],
    window_sec: float = 29.0,
) -> list[tuple[str, float]]:
    global _LOGGED_CT2_NBEST_ERR
    import numpy as np

    wav, sr = _load_audio_f32_16k(audio_path)
    max_samples = int(window_sec * max(1, int(sr)))

    # True N-best beam hypotheses on single <=29s windows when ctranslate2 exposes generate().
    if len(wav) <= max_samples and beam_size > 1:
        try:
            feats = np.asarray(model.feature_extractor(wav), dtype=np.float32)
            nb_max = int(getattr(model.feature_extractor, "nb_max_frames", 3000))
            if feats.ndim == 2:
                if feats.shape[1] < nb_max:
                    feats = np.pad(feats, ((0, 0), (0, nb_max - feats.shape[1])), mode="constant")
                elif feats.shape[1] > nb_max:
                    feats = feats[:, :nb_max]
                feats = np.expand_dims(feats, axis=0)
            elif feats.ndim == 3:
                if feats.shape[2] < nb_max:
                    feats = np.pad(feats, ((0, 0), (0, 0), (0, nb_max - feats.shape[2])), mode="constant")
                elif feats.shape[2] > nb_max:
                    feats = feats[:, :, :nb_max]
            import ctranslate2

            storage = ctranslate2.StorageView.from_array(np.ascontiguousarray(feats, dtype=np.float32))
            enc_out = model.model.encode(storage, to_cpu=True)
            tok = model.hf_tokenizer
            sot = tok.token_to_id("<|startoftranscript|>")
            lang_id = tok.token_to_id("<|bn|>")
            task_id = tok.token_to_id("<|transcribe|>")
            notimestamp = tok.token_to_id("<|notimestamps|>")
            prompt = [x for x in (sot, lang_id, task_id, notimestamp) if x is not None]
            results = model.model.generate(
                enc_out,
                [prompt],
                beam_size=beam_size,
                num_hypotheses=beam_size,
                return_scores=True,
                max_length=440,
            )
            cands: dict[str, float] = {}
            if results and results[0].sequences_ids:
                for seq_ids, score in zip(results[0].sequences_ids, results[0].scores):
                    txt = postproc_fn(tok.decode(seq_ids, skip_special_tokens=True)).strip()
                    if not txt:
                        continue
                    sc = _finite(score, -10.0)
                    if txt not in cands or sc > cands[txt]:
                        cands[txt] = sc
            if cands:
                return sorted(cands.items(), key=lambda kv: -kv[1])
        except Exception as exc:
            if not _LOGGED_CT2_NBEST_ERR:
                print(f"[rescore-v3] ctranslate2 N-best fallback to transcribe(): {exc}", flush=True)
                _LOGGED_CT2_NBEST_ERR = True

    segments, _info = model.transcribe(
        wav,
        language="bn",
        task="transcribe",
        beam_size=beam_size,
        best_of=max(1, beam_size),
        vad_filter=False,
        condition_on_previous_text=False,
    )
    texts: list[str] = []
    scores: list[float] = []
    for seg in segments:
        t = str(getattr(seg, "text", "") or "").strip()
        if t:
            texts.append(t)
        scores.append(_finite(getattr(seg, "avg_logprob", -1.0), -1.0))
    full_txt = postproc_fn(" ".join(texts)).strip()
    avg_lp = (sum(scores) / len(scores)) if scores else -5.0
    return [(full_txt, _finite(avg_lp, -5.0))]


def _maybe_decode_w2vbert_onnx(
    ctc_repo: str,
    work_dir: Path,
    eval_sets: dict[str, list[dict[str, Any]]],
    hf_tok: str | None,
    postproc_fn: Callable[[str], str],
) -> dict[str, list[list[tuple[str, float]]]] | None:
    try:
        from huggingface_hub import HfApi, hf_hub_download
        import numpy as np
        import onnxruntime as ort
    except Exception:
        return None

    try:
        files = HfApi(token=hf_tok).list_repo_files(ctc_repo, repo_type="model")
    except Exception:
        return None
    if "onnx-int8/model_int8.onnx" not in files:
        return None
    vocab_remote = "vocab.json" if "vocab.json" in files else ("onnx-int8/vocab.json" if "onnx-int8/vocab.json" in files else "")
    if not vocab_remote:
        return None

    try:
        onnx_dir = work_dir / "w2vbert_onnx"
        onnx_dir.mkdir(parents=True, exist_ok=True)
        model_p = Path(hf_hub_download(ctc_repo, "onnx-int8/model_int8.onnx", repo_type="model", local_dir=str(onnx_dir), token=hf_tok))
        vocab_p = Path(hf_hub_download(ctc_repo, vocab_remote, repo_type="model", local_dir=str(onnx_dir), token=hf_tok))
        vocab = json.loads(vocab_p.read_text(encoding="utf-8"))
        id2tok = {int(v): str(k) for k, v in vocab.items()}
        from transformers import SeamlessM4TFeatureExtractor

        fe = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, os.cpu_count() or 4)
        sess = ort.InferenceSession(str(model_p), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_by_split: dict[str, list[list[tuple[str, float]]]] = {}
        for sp, items in eval_sets.items():
            sp_cands: list[list[tuple[str, float]]] = []
            for it in items:
                wav, _sr = _load_audio_f32_16k(Path(it["path"]))
                inp = fe([wav], sampling_rate=16000, return_tensors="np")
                logits = sess.run(None, {in_name: inp["input_features"].astype(np.float32)})[0][0]
                ids = np.argmax(logits, axis=-1).tolist()
                prev = -1
                chars: list[str] = []
                for idx in ids:
                    if idx != prev and idx != 0:
                        tok_s = id2tok.get(int(idx), "")
                        if tok_s == "|":
                            chars.append(" ")
                        elif tok_s not in ("[PAD]", "[UNK]", "<s>", "</s>"):
                            chars.append(tok_s)
                    prev = idx
                txt = postproc_fn("".join(chars)).strip()
                sp_cands.append([(txt, -0.5)])
            out_by_split[sp] = sp_cands
        print("[rescore-v3] Decoded optional W2V-BERT INT8 ONNX system", flush=True)
        return out_by_split
    except Exception as exc:
        print(f"[rescore-v3] Optional W2V-BERT ONNX skipped: {exc}", flush=True)
        return None


def _run_dry_run(args: argparse.Namespace) -> int:
    rover_fn, rerank_fn, postproc_fn, anatomy_fn = _load_helpers()

    def _toy_lm_score(text: str) -> float:
        preferred = ("বাংলাদেশ", "ঢাকায়", "বৃষ্টি", "হাসপাতাল", "পরিষ্কার", "কথা")
        return sum(1.2 for tok in preferred if tok in text) - 0.1 * len(text.split())

    synthetic_refs: dict[str, list[str]] = {
        "fleurs_bn_test": ["বাংলাদেশ একটি সুন্দর দেশ", "আজ ঢাকায় বৃষ্টি হচ্ছে"],
        "subakko_bd_test": ["আমি বাংলায় কথা বলছি", "হাসপাতাল থেকে ওষুধ নিন"],
        "subakko_noisy_5db": ["ফোন লাইনে পরিষ্কার শোনা যাচ্ছে", "আজকের তাপমাত্রা ত্রিশ ডিগ্রি"],
        "ben10_dialect_test": ["এখানে সবাই ভালো আছে", "তুমি কখন বাড়ি যাবে"],
        "commonvoice_bn_test": ["বই পড়া খুব ভালো অভ্যাস", "সকালে নদীর পাড়ে হাঁটি"],
    }
    synthetic_sys_nbest: dict[str, dict[str, list[list[tuple[str, float]]]]] = {
        "flagship_ct2": {
            "fleurs_bn_test": [
                [("বাংলাদেশ একটি সুন্দর দেশ", -0.18), ("বাংলা দেশ একটি সুন্দর দেশ", -0.12)],
                [("আজ ঢাকায় বৃষ্টি হচ্ছে", -0.14), ("আজ ঢাকাই বৃষ্টি হচ্ছে", -0.11)],
            ],
            "subakko_bd_test": [
                [("আমি বাংলায় কথা বলছি", -0.15)],
                [("হাসপাতাল থেকে ওষুধ নিন", -0.22)],
            ],
            "subakko_noisy_5db": [
                [("ফোন লাইনে পরিষ্কার শোনা যাচ্ছে", -0.35)],
                [("আজকের তাপমাত্রা ত্রিশ ডিগ্রি", -0.29)],
            ],
            "ben10_dialect_test": [
                [("এখানে সবাই ভালো আছে", -0.24)],
                [("তুমি কখন বাড়ি যাবে", -0.28)],
            ],
            "commonvoice_bn_test": [
                [("বই পড়া খুব ভালো অভ্যাস", -0.19)],
                [("সকালে নদীর পাড়ে হাঁটি", -0.21)],
            ],
        },
        "mobile_ct2": {
            "fleurs_bn_test": [
                [("বাংলাদেশ একটি সুন্দর দেশ", -0.31)],
                [("আজ ঢাকায় বৃষ্টি হচ্ছে", -0.27)],
            ],
            "subakko_bd_test": [
                [("আমি বাংলায় কথা বলছি", -0.28)],
                [("হাসপাতাল থেকে ওষুধ দিন", -0.34)],
            ],
            "subakko_noisy_5db": [
                [("ফোন লাইন পরিষ্কার শোনা যাচ্ছে", -0.45)],
                [("আজকের তাপমাত্রা তিরিশ ডিগ্রি", -0.42)],
            ],
            "ben10_dialect_test": [
                [("এখানে সবাই ভাল আছে", -0.38)],
                [("তুমি কখন বাড়ী যাবে", -0.40)],
            ],
            "commonvoice_bn_test": [
                [("বই পড়া খুব ভাল অভ্যাস", -0.30)],
                [("সকালে নদীর পাড়ে হাঁটি", -0.33)],
            ],
        },
    }
    sys_weights = {"flagship_ct2": 1.45, "mobile_ct2": 0.95}
    systems = sorted(synthetic_sys_nbest.keys())

    splits_out: dict[str, dict[str, Any]] = {}
    all_refs: list[str] = []
    all_hyps: list[str] = []
    for sp in EVAL_SPLITS:
        refs = [postproc_fn(r) for r in synthetic_refs[sp]]
        fused_hyps: list[str] = []
        for idx in range(len(refs)):
            sys_best: list[str] = []
            sys_w: list[float] = []
            cand_pool: dict[str, float] = {}
            for sn in systems:
                nbest = [(postproc_fn(t), _finite(sc, -5.0)) for t, sc in synthetic_sys_nbest[sn][sp][idx]]
                rescored = rerank_fn(nbest, _toy_lm_score, lm_weight=0.35)
                if rescored:
                    sys_best.append(rescored)
                    sys_w.append(sys_weights[sn])
                for t, sc in nbest:
                    if t:
                        cand_pool[t] = cand_pool.get(t, 0.0) + sys_weights[sn] * math.exp(max(-6.0, min(0.0, sc)))
            voted = postproc_fn(rover_fn(sys_best, sys_w))
            if voted:
                cand_pool[voted] = cand_pool.get(voted, 0.0) + sum(sys_w) * 0.65
            final_hyp = postproc_fn(rerank_fn(list(cand_pool.items()), _toy_lm_score, lm_weight=0.35)) or voted
            fused_hyps.append(final_hyp)
        wer, cer = _compute_wer_cer(refs, fused_hyps)
        sp_anatomy = _run_error_anatomy(anatomy_fn, refs, fused_hyps, split_name=sp)
        splits_out[sp] = {
            "wer_pct": wer,
            "cer_pct": cer,
            "n": len(refs),
            "kenlm_active": True,
            "error_anatomy": sp_anatomy,
        }
        all_refs.extend(refs)
        all_hyps.extend(fused_hyps)

    comp_wer = _weighted_composite_wer(splits_out)
    payload: dict[str, Any] = {
        "track": "asr_rescore",
        "dry_run": True,
        "systems": systems,
        "kenlm_active": True,
        "beam_size": int(args.beam_size),
        "composite_wer_pct": comp_wer,
        "best_composite_wer_pct": comp_wer,
        "best_fleurs_wer_pct": splits_out["fleurs_bn_test"]["wer_pct"],
        "splits": splits_out,
        "error_anatomy": _run_error_anatomy(anatomy_fn, all_refs, all_hyps, split_name="all_splits"),
        "step": 1,
        "latest": {"step": 1, "metrics": splits_out},
        "history": [{"step": 1, "metrics": splits_out}],
        "generated_at_utc": _now_utc(),
    }
    _write_json_strict(args.out_dir / "nbest_rescore_metrics.json", payload)
    _write_json_strict(args.out_dir / "eval_metrics.json", payload)
    print(f"[rescore-v3] Dry-run OK -> {args.out_dir / 'nbest_rescore_metrics.json'} (composite_wer={comp_wer:.2f}%)", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flagship-repo", default="muhib-karim/shobdo-v3-asr")
    p.add_argument("--mobile-repo", default="muhib-karim/shobdo-v3-asr-mobile")
    p.add_argument("--ctc-repo", default="muhib-karim/shobdo-v3-asr-ctc")
    p.add_argument("--kenlm-repo", default="muhib-karim/shobdo-v3-rescorer")
    p.add_argument("--corpus-repo", default="muhib-karim/shobdo-v3-asr-corpus")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--eval-n", type=int, default=100)
    p.add_argument("--out-dir", type=Path, default=Path("/content/v3_out"))
    p.add_argument("--no-hf-upload", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.beam_size < 1:
        raise ValueError("--beam-size must be >= 1")
    if args.dry_run:
        return _run_dry_run(args)

    _install_runtime_deps()

    from faster_whisper import WhisperModel
    from huggingface_hub import HfApi

    from scripts.v3.train_asr_v3 import build_datasets

    rover_fn, rerank_fn, postproc_fn, anatomy_fn = _load_helpers()
    hf_tok = _hf_token()
    work_dir = args.out_dir / "_rescore_work"
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    cpu_threads = os.cpu_count() or 8
    klm_model = _download_kenlm(args.kenlm_repo, work_dir / "kenlm", hf_tok)
    kenlm_scorer = (lambda s: float(klm_model.score(s, bos=True, eos=True))) if klm_model is not None else None

    cache_dir = Path("/content/v3_asr_cache")
    manifest = build_datasets(
        cache_dir,
        corpus_repo=args.corpus_repo,
        max_subak_shards=0,
        max_indictts=0,
        max_ben10=0,
        max_cv=0,
        max_telecom=0,
        max_banglish=0,
        eval_n=args.eval_n,
        eval_only=True,
    )
    eval_sets: dict[str, list[dict[str, Any]]] = manifest["eval"]

    per_system_nbest: dict[str, dict[str, list[list[tuple[str, float]]]]] = {}
    system_weights: dict[str, float] = {}

    for sys_name, repo_id, weight in (
        ("flagship_ct2", args.flagship_repo, 1.45),
        ("mobile_ct2", args.mobile_repo, 0.95),
    ):
        ct2_dir = _download_ct2_dir(repo_id, work_dir / sys_name, hf_tok)
        if ct2_dir is None:
            continue
        print(f"[rescore-v3] Loading {sys_name} from {ct2_dir} (int8, cpu_threads={cpu_threads})", flush=True)
        model = WhisperModel(str(ct2_dir), device="cpu", compute_type="int8", cpu_threads=cpu_threads)
        per_system_nbest[sys_name] = {}
        system_weights[sys_name] = weight
        for sp, items in eval_sets.items():
            t0 = time.monotonic()
            sp_cands: list[list[tuple[str, float]]] = []
            for it in items:
                cands = _decode_ct2_nbest_utterance(
                    model,
                    Path(it["path"]),
                    beam_size=args.beam_size,
                    postproc_fn=postproc_fn,
                )
                sp_cands.append(cands)
            per_system_nbest[sys_name][sp] = sp_cands
            print(f"[rescore-v3]   {sys_name} decoded {sp}: {len(sp_cands)} utts ({time.monotonic() - t0:.1f}s)", flush=True)
        del model

    w2v_cands = _maybe_decode_w2vbert_onnx(args.ctc_repo, work_dir, eval_sets, hf_tok, postproc_fn)
    if w2v_cands is not None:
        per_system_nbest["w2vbert_onnx"] = w2v_cands
        system_weights["w2vbert_onnx"] = 1.25

    systems = sorted(per_system_nbest.keys())
    if not systems:
        raise RuntimeError("No ct2-int8 or ONNX ASR models could be downloaded for rescoring.")

    if klm_model is not None and hasattr(klm_model, "score_batch"):
        all_cand_texts: set[str] = set()
        for sn in systems:
            for sp_lists in per_system_nbest[sn].values():
                for nbest in sp_lists:
                    for t, _sc in nbest:
                        if t:
                            all_cand_texts.add(t)
        if all_cand_texts:
            t_klm = time.monotonic()
            klm_model.score_batch(sorted(all_cand_texts))
            print(
                f"[rescore-v3] Batch-scored {len(all_cand_texts)} unique candidates via KenLM ({time.monotonic() - t_klm:.1f}s)",
                flush=True,
            )

    splits_out: dict[str, dict[str, Any]] = {}
    all_refs: list[str] = []
    all_hyps: list[str] = []
    for sp, items in eval_sets.items():
        refs = [postproc_fn(str(it.get("norm") or it.get("text") or "")) for it in items]
        sys_hyps: dict[str, list[str]] = {sn: [] for sn in systems}
        fused_hyps: list[str] = []
        pending_items: list[tuple[dict[str, float], str]] = []
        novel_rover_texts: list[str] = []
        for idx in range(len(items)):
            best_list: list[str] = []
            w_list: list[float] = []
            cand_pool: dict[str, float] = {}
            for sn in systems:
                nbest = per_system_nbest[sn][sp][idx]
                top_txt = nbest[0][0] if nbest else ""
                if kenlm_scorer is not None and len(nbest) > 1:
                    top_txt = postproc_fn(rerank_fn(nbest, kenlm_scorer, lm_weight=0.25))
                sys_hyps[sn].append(top_txt or "<empty>")
                if top_txt:
                    best_list.append(top_txt)
                    w_list.append(system_weights[sn])
                for t, sc in nbest:
                    if t:
                        cand_pool[t] = cand_pool.get(t, 0.0) + system_weights[sn] * math.exp(max(-6.0, min(0.0, _finite(sc, -1.0))))
            voted = postproc_fn(rover_fn(best_list, w_list))
            if voted:
                cand_pool[voted] = cand_pool.get(voted, 0.0) + sum(w_list) * 0.65
                novel_rover_texts.append(voted)
            pending_items.append((cand_pool, voted))

        if klm_model is not None and hasattr(klm_model, "score_batch") and novel_rover_texts:
            klm_model.score_batch(novel_rover_texts)

        for cand_pool, voted in pending_items:
            if kenlm_scorer is not None and cand_pool:
                reranked = postproc_fn(rerank_fn(list(cand_pool.items()), kenlm_scorer, lm_weight=0.25))
                voted = reranked or voted
            fused_hyps.append(voted or "<empty>")

        wer, cer = _compute_wer_cer(refs, fused_hyps)
        per_sys_wer: dict[str, float] = {}
        for sn in systems:
            sw, _sc = _compute_wer_cer(refs, sys_hyps[sn])
            per_sys_wer[sn] = sw
        sp_anatomy = _run_error_anatomy(anatomy_fn, refs, fused_hyps, split_name=sp)
        splits_out[sp] = {
            "wer_pct": wer,
            "cer_pct": cer,
            "n": len(refs),
            "kenlm_active": bool(kenlm_scorer is not None),
            "system_wer_pct": per_sys_wer,
            "error_anatomy": sp_anatomy,
        }
        all_refs.extend(refs)
        all_hyps.extend(fused_hyps)
        print(f"[rescore-v3] {sp}: wer={wer:.2f}% cer={cer:.2f}% sys={per_sys_wer}", flush=True)

    comp_wer = _weighted_composite_wer(splits_out)
    fleurs_wer = float((splits_out.get("fleurs_bn_test") or {}).get("wer_pct", 100.0))
    payload: dict[str, Any] = {
        "track": "asr_rescore",
        "dry_run": False,
        "systems": systems,
        "kenlm_active": bool(kenlm_scorer is not None),
        "beam_size": int(args.beam_size),
        "composite_wer_pct": comp_wer,
        "best_composite_wer_pct": comp_wer,
        "best_fleurs_wer_pct": fleurs_wer,
        "splits": splits_out,
        "error_anatomy": _run_error_anatomy(anatomy_fn, all_refs, all_hyps, split_name="all_splits"),
        "step": 1,
        "latest": {"step": 1, "metrics": splits_out},
        "history": [{"step": 1, "metrics": splits_out}],
        "generated_at_utc": _now_utc(),
    }
    out_file = args.out_dir / "nbest_rescore_metrics.json"
    _write_json_strict(out_file, payload)
    _write_json_strict(args.out_dir / "eval_metrics.json", payload)

    if not args.no_hf_upload:
        try:
            HfApi(token=hf_tok).upload_file(
                path_or_fileobj=str(out_file),
                path_in_repo="nbest_rescore_metrics.json",
                repo_id=args.flagship_repo,
                commit_message=f"Update CPU-HM N-best KenLM ROVER rescore metrics ({comp_wer:.2f}% WER)",
            )
            print(f"[rescore-v3] Uploaded nbest_rescore_metrics.json -> {args.flagship_repo}", flush=True)
        except Exception as exc:
            print(f"[rescore-v3] HF upload warning: {exc}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
