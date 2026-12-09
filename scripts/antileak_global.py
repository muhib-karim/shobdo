"""Global cross-family anti-leakage engine & runtime clean-room provenance gate."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import unicodedata

from shobdo_sense.frontend import normalize_input

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = REPO_ROOT / "data" / "provenance_registry.json"
DEFAULT_BLOCKLIST = REPO_ROOT / "eval" / "frozen_blocklist.json"

SALT = "shobdo-eval-blocklist-v1"
NUM_PERM = 64
_A = [(((i + 1) * 2654435761) & 0xFFFFFFFF) | 1 for i in range(NUM_PERM)]
_B = [((i + 17) * 2246822519) & 0xFFFFFFFF for i in range(NUM_PERM)]
try:
    import numpy as _np
    _NP_A = _np.array(_A, dtype=_np.uint64)[:, None]
    _NP_B = _np.array(_B, dtype=_np.uint64)[:, None]
except Exception:
    _np = _NP_A = _NP_B = None


class LeakageError(ValueError):
    """Raised whenever train/heldout or frozen benchmark contamination is detected."""


def assert_registered_source(
    source_id: str,
    *,
    require_distillation: bool = False,
    registry_path: Path = DEFAULT_REGISTRY,
) -> dict:
    """Fail closed unless source_id is explicitly registered with an allowed SPDX license."""
    reg = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    allowed = set(reg["allowed_spdx"])
    blocked = [b.lower() for b in reg["blocked_sources"]]
    sid_low = source_id.strip().lower()
    for blk in blocked:
        if blk in sid_low:
            raise ValueError(f"Blocked non-clean-room source {source_id!r} (matched rule {blk!r})")
    for entry in reg["entries"]:
        if entry["id"] == source_id or entry.get("canonical_url") == source_id:
            if entry["spdx"] not in allowed:
                raise ValueError(f"Source {source_id!r} has disallowed SPDX {entry['spdx']!r}")
            if require_distillation and not entry.get("distillation_ok", False):
                raise ValueError(f"Source {source_id!r} is NOT approved for distillation")
            return entry
    raise ValueError(f"Unregistered source {source_id!r}; add audited SPDX entry to data/provenance_registry.json first")


def canon_text(text: str) -> str:
    return normalize_input(unicodedata.normalize("NFC", str(text or ""))).lower()


def salted_sha256(text: str, salt: str = SALT) -> str:
    return hashlib.sha256((salt + "\0" + canon_text(text)).encode("utf-8")).hexdigest()


def minhash_13g(text: str, salt: str = SALT) -> list[int]:
    c = canon_text(text)
    grams = {c[i : i + 13] for i in range(max(1, len(c) - 12))} if len(c) >= 13 else {c}
    hashes = [int.from_bytes(hashlib.blake2b((salt + g).encode("utf-8"), digest_size=4).digest(), "little") for g in grams]
    if _np is not None:
        hv = _np.fromiter(hashes, dtype=_np.uint64, count=len(hashes))[None, :]
        return (((_NP_A * hv + _NP_B) & _np.uint64(0xFFFFFFFF)).min(axis=1)).tolist()
    return [min(((a * h + b) & 0xFFFFFFFF) for h in hashes) for a, b in zip(_A, _B)]


def minhash_jaccard(sig_a: list[int], sig_b: list[int]) -> float:
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    return sum(1 for a, b in zip(sig_a, sig_b) if a == b) / float(len(sig_a))


def hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def _cosine(u: list[float], v: list[float]) -> float:
    dot = sum(a * b for a, b in zip(u, v))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    return dot / max(nu * nv, 1e-12)


def _row_texts(row: dict) -> list[str]:
    out = []
    for k in ("src", "tgt", "text", "transcript"):
        val = row.get(k)
        if isinstance(val, str) and val.strip():
            out.append(val)
    return out


def filter_leaked_train_rows(
    train_rows: Sequence[dict],
    heldout_rows: Sequence[dict],
    blocklist_path: Path | None = DEFAULT_BLOCKLIST,
    *,
    jaccard_threshold: float = 0.80,
) -> tuple[list[dict], dict[str, int]]:
    """Scrub exact, frozen-blocklist, and MinHash-64 near-duplicate rows from train before training."""
    bl_sha: set[str] = set()
    bl_mh: list[list[int]] = []
    bl_salt = SALT
    if blocklist_path is not None and Path(blocklist_path).is_file():
        bl = json.loads(Path(blocklist_path).read_text(encoding="utf-8"))
        bl_salt = bl.get("salt", SALT)
        for payload in (bl.get("sets") or {}).values():
            bl_sha.update(payload.get("salted_sha256", []))
            bl_mh.extend(payload.get("minhash_13g", []))
    held_exact: set[str] = set()
    held_mh: list[list[int]] = []
    for r in heldout_rows:
        for txt in _row_texts(r):
            c = canon_text(txt)
            if c and c not in held_exact:
                held_exact.add(c)
                if len(c) >= 13:
                    held_mh.append(minhash_13g(c, salt=bl_salt))
    all_mh = held_mh + bl_mh
    all_mh_np = (
        _np.asarray([s for s in all_mh if len(s) == NUM_PERM], dtype=_np.uint32)
        if (_np is not None and all_mh and len(all_mh) <= 2000)
        else None
    )
    band_idx: dict[tuple[int, tuple[int, ...]], list[list[int]]] = {}
    for sig in all_mh:
        if len(sig) == NUM_PERM:
            for b in range(8):
                band_idx.setdefault((b, tuple(sig[b * 8 : (b + 1) * 8])), []).append(sig)

    clean: list[dict] = []
    stats = {"exact_dropped": 0, "blocklist_dropped": 0, "near_dup_dropped": 0}
    verdict_cache: dict[str, str] = {}
    for r in train_rows:
        bad = False
        for txt in _row_texts(r):
            c = canon_text(txt)
            if not c:
                continue
            cached = verdict_cache.get(c)
            if cached is not None:
                if cached != "ok":
                    stats[cached] += 1
                    bad = True
                    break
                continue
            if c in held_exact:
                verdict_cache[c] = "exact_dropped"
                stats["exact_dropped"] += 1
                bad = True
                break
            if salted_sha256(c, salt=bl_salt) in bl_sha:
                verdict_cache[c] = "blocklist_dropped"
                stats["blocklist_dropped"] += 1
                bad = True
                break
            if len(c) >= 13 and all_mh:
                sig = minhash_13g(c, salt=bl_salt)
                is_near_dup = False
                if all_mh_np is not None and len(all_mh_np) > 0:
                    sig_np = _np.asarray(sig, dtype=_np.uint32)
                    max_jac = float((all_mh_np == sig_np).sum(axis=1).max()) / float(NUM_PERM)
                    is_near_dup = max_jac >= jaccard_threshold
                else:
                    cands = []
                    for b in range(8):
                        cands.extend(band_idx.get((b, tuple(sig[b * 8 : (b + 1) * 8])), ()))
                    if len(all_mh) <= 2000:
                        cands = all_mh
                    is_near_dup = any(minhash_jaccard(sig, cs) >= jaccard_threshold for cs in cands)
                if is_near_dup:
                    verdict_cache[c] = "near_dup_dropped"
                    stats["near_dup_dropped"] += 1
                    bad = True
                    break
            verdict_cache[c] = "ok"
        if not bad:
            clean.append(r)
    return clean, stats


def assert_zero_leakage(
    train_rows: list[dict],
    heldout_rows: list[dict],
    *,
    blocklist_path: Path | None = DEFAULT_BLOCKLIST,
    speaker_embeddings: dict[str, list[float]] | None = None,
    jaccard_threshold: float = 0.80,
    speaker_cos_threshold: float = 0.72,
    phash_threshold: int = 6,
    audit_path: Path | None = None,
) -> dict:
    """Enforce zero exact, MinHash near-duplicate, speaker/ECAPA, or pHash leakage into train."""
    held_exact: dict[str, str] = {}
    held_mh: list[tuple[list[int], str]] = []
    held_speakers: set[str] = set()
    held_phashes: list[tuple[str, str]] = []

    for r in heldout_rows:
        src_lbl = str(r.get("source") or r.get("split") or "heldout")
        for txt in _row_texts(r):
            c = canon_text(txt)
            if c and c not in held_exact:
                held_exact[c] = src_lbl
                if len(c) >= 13:
                    held_mh.append((minhash_13g(c), src_lbl))
        if spk := (r.get("speaker_id") or r.get("speaker")):
            held_speakers.add(str(spk))
        if ph := r.get("phash"):
            held_phashes.append((str(ph), src_lbl))

    bl_sha: dict[str, str] = {}
    bl_mh: list[tuple[list[int], str]] = []
    bl_salt = SALT
    if blocklist_path is not None and Path(blocklist_path).is_file():
        bl = json.loads(Path(blocklist_path).read_text(encoding="utf-8"))
        bl_salt = bl.get("salt", SALT)
        for set_name, payload in (bl.get("sets") or {}).items():
            for sh in payload.get("salted_sha256", []):
                bl_sha[sh] = set_name
            for sig in payload.get("minhash_13g", []):
                bl_mh.append((sig, set_name))

    # Build LSH band index (8 bands x 8 ints) for fast O(1) MinHash lookup at scale
    band_index: dict[tuple[int, tuple[int, ...]], list[tuple[list[int], str]]] = {}
    all_mh = held_mh + bl_mh
    all_mh_valid = [(sig, lbl) for sig, lbl in all_mh if len(sig) == NUM_PERM]
    all_mh_np = (
        _np.asarray([sig for sig, _ in all_mh_valid], dtype=_np.uint32)
        if (_np is not None and all_mh_valid and len(all_mh) <= 2000)
        else None
    )
    for sig, lbl in all_mh_valid:
        for b in range(8):
            key = (b, tuple(sig[b * 8 : (b + 1) * 8]))
            band_index.setdefault(key, []).append((sig, lbl))

    train_speakers: set[str] = set()
    clean_text_cache: set[str] = set()
    for idx, r in enumerate(train_rows):
        if spk := (r.get("speaker_id") or r.get("speaker")):
            s_str = str(spk)
            train_speakers.add(s_str)
            if s_str in held_speakers:
                raise LeakageError(f"Speaker-ID overlap detected on train row {idx}: speaker={s_str!r}")
        if ph := r.get("phash"):
            ph_str = str(ph)
            for hph, hlbl in held_phashes:
                dist = hamming_distance_hex(ph_str, hph)
                if dist <= phash_threshold:
                    raise LeakageError(f"OCR pHash leakage (hamming={dist} <= {phash_threshold}) against {hlbl!r}")

        for txt in _row_texts(r):
            c = canon_text(txt)
            if not c or c in clean_text_cache:
                continue
            if c in held_exact:
                raise LeakageError(f"Exact text leakage on train row {idx} matching heldout source {held_exact[c]!r}")
            sh = salted_sha256(c, salt=bl_salt)
            if sh in bl_sha:
                raise LeakageError(f"Exact frozen-blocklist leakage on train row {idx} matching {bl_sha[sh]!r}")
            if len(c) >= 13 and all_mh:
                sig = minhash_13g(c, salt=bl_salt)
                if all_mh_np is not None and len(all_mh_np) > 0:
                    sig_np = _np.asarray(sig, dtype=_np.uint32)
                    matches = (all_mh_np == sig_np).sum(axis=1)
                    best_i = int(matches.argmax())
                    jac = float(matches[best_i]) / float(NUM_PERM)
                    if jac >= jaccard_threshold:
                        _, cand_lbl = all_mh_valid[best_i]
                        raise LeakageError(
                            f"Near-duplicate MinHash leakage (Jaccard={jac:.3f} >= {jaccard_threshold}) "
                            f"on train row {idx} matching {cand_lbl!r}"
                        )
                else:
                    checked: set[int] = set()
                    for b in range(8):
                        for cand_sig, cand_lbl in band_index.get((b, tuple(sig[b * 8 : (b + 1) * 8])), ()):
                            cid = id(cand_sig)
                            if cid in checked:
                                continue
                            checked.add(cid)
                            jac = minhash_jaccard(sig, cand_sig)
                            if jac >= jaccard_threshold:
                                raise LeakageError(
                                    f"Near-duplicate MinHash leakage (Jaccard={jac:.3f} >= {jaccard_threshold}) "
                                    f"on train row {idx} matching {cand_lbl!r}"
                                )
                    # Direct fallback for small heldout/blocklist sets when 8-row band misses at 0.80 boundary
                    if len(all_mh) <= 2000:
                        for cand_sig, cand_lbl in all_mh:
                            if id(cand_sig) in checked:
                                continue
                            jac = minhash_jaccard(sig, cand_sig)
                            if jac >= jaccard_threshold:
                                raise LeakageError(
                                    f"Near-duplicate MinHash leakage (Jaccard={jac:.3f} >= {jaccard_threshold}) "
                                    f"on train row {idx} matching {cand_lbl!r}"
                                )
            clean_text_cache.add(c)

    if speaker_embeddings:
        for tr_s in train_speakers:
            if tr_s not in speaker_embeddings:
                continue
            for ev_s in held_speakers:
                if ev_s not in speaker_embeddings:
                    continue
                cos = _cosine(speaker_embeddings[tr_s], speaker_embeddings[ev_s])
                if cos > speaker_cos_threshold:
                    raise LeakageError(
                        f"Speaker ECAPA cosine leakage ({cos:.3f} > {speaker_cos_threshold}): train={tr_s!r}, heldout={ev_s!r}"
                    )

    report = {
        "train_rows": len(train_rows),
        "heldout_rows": len(heldout_rows),
        "blocklist_hashes": len(bl_sha),
        "violations": 0,
        "status": "CLEAN",
    }
    if audit_path is not None:
        Path(audit_path).parent.mkdir(parents=True, exist_ok=True)
        Path(audit_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
