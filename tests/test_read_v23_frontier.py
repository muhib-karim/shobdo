"""Focused unit tests for Shobdo Read v2.3 (EXP-READ-006 H100/A100 Frontier) and Wave C v2 fixes.

Covers (zero GPU / zero network / pure Python):
  1. `shobdo_read/rec_model.py` optional `dropout`, `SGMHead.label_smoothing`, alias, and LOC budget.
  2. `EXP-READ-006` (`exp_read_006_h100`) preset (`num_global_blocks=3`, `max_total_mb=8.5`, `max_w=640`,
     34k 3-stage curriculum, `bs=64`, EMA 0.997, Tail SWA k=8) + `DEFAULT_MAX_TOTAL_MB=6.8` preservation.
  3. Full CC-BY-4.0 Mendeley BN-HTRd (`743k6dm543` v4) XLSX/YOLO/ZIP line loader + 3-axis zero-leakage
     scrub (`source_id`, `image_sha256`, normalized NFC text) + graceful fallback.
  4. `apply_handwriting_aug`, `>=8px` right-margin padding in `apply_wild_document_aug`,
     `ParallelReadBatchPrefetcher`, and `compute_view_consistency_kl_loss`.
  5. Wave C v2 fixes in `scripts/colab_wave_c_eval_release.py` (`.json.gz` staging, KN3 LM preference
     with `lw=0.20, wb=0.15, cw=0.0` + bigram fallback, `wild_camera_printed` Read->Sense split) + dry-runs.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import io
import json
import math
from pathlib import Path
import py_compile
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.autoresearch_read_v2 import (
    DEFAULT_MAX_TOTAL_MB,
    MENDELEY_BN_HTRD_DATASET_ID,
    MENDELEY_BN_HTRD_LICENSE,
    _compute_sgm_ce_loss,
    download_and_load_full_bn_htrd,
    extract_bn_htrd_lines_from_zip,
    parse_bn_htrd_xlsx_lines,
    parse_yolo_line_boxes,
    scrub_bn_htrd_records,
    verify_htrd_zero_leakage,
)
from scripts.autoresearch_read_v21 import (
    DEFAULT_MIN_WILD_RIGHT_PAD_PX,
    READ_PRESETS,
    ParallelReadBatchPrefetcher,
    apply_handwriting_aug,
    apply_wild_document_aug,
    build_read_v21_plan,
    compute_view_consistency_kl_loss,
    decide_read_v21_experiment,
    evaluate_read_v21_gates,
    get_curriculum_v21_step_config,
    parse_args as parse_read_args,
    select_read_v21_swa_candidates,
)
from scripts.colab_wave_c_eval_release import (
    WAVE_C_EAR_KN3_CHAR_BACKOFF_WEIGHT,
    WAVE_C_EAR_KN3_LM_FILENAME,
    WAVE_C_EAR_KN3_LM_WEIGHT,
    WAVE_C_EAR_KN3_WORD_BONUS,
    WAVE_C_EAR_LM_FILENAME,
    WAVE_C_READ_SPLIT_KEYS,
    _copy_model_files,
    _load_heldout_read_splits,
    _load_optional_ear_lm,
    evaluate_ear_nbest_lm_rescoring,
    resolve_models_dir,
)
from scripts.verify_provenance import verify_registry_and_ast


def _make_grid(w: int = 72, h: int = 24) -> list[list[tuple[int, int, int]]]:
    return [
        [(18, 20, 22) if (5 <= y <= 17 and (x % 8 < 3 or y == 6)) else (246, 244, 240) for x in range(w)]
        for y in range(h)
    ]


def _build_minimal_xlsx(rows: list[tuple[str, str]]) -> bytes:
    """Create a valid minimal OOXML `.xlsx` matching Mendeley BN-HTRd `{doc}.xlsx` (`Id`, `Word`)."""
    strings: list[str] = []
    str_idx: dict[str, int] = {}

    def _si(s: str) -> int:
        if s not in str_idx:
            str_idx[s] = len(strings)
            strings.append(s)
        return str_idx[s]

    def _xml_esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    row_xml: list[str] = []
    for r_i, (cid, word) in enumerate([("Id", "Word"), *rows], start=1):
        i_a = _si(cid)
        i_b = _si(word)
        row_xml.append(
            f'<row r="{r_i}">'
            f'<c r="A{r_i}" t="s"><v>{i_a}</v></c>'
            f'<c r="B{r_i}" t="s"><v>{i_b}</v></c>'
            f"</row>"
        )

    ss_items = "".join(f"<si><t>{_xml_esc(s)}</t></si>" for s in strings)
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="{len(strings)}" uniqueCount="{len(strings)}">'
        f"{ss_items}</sst>"
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{''.join(row_xml)}</sheetData></worksheet>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/sharedStrings.xml", ss_xml.encode("utf-8"))
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml.encode("utf-8"))
    return buf.getvalue()


class _MiniTensor:
    """Pure-Python minimal 3D tensor shim to test `compute_view_consistency_kl_loss` without PyTorch."""

    def __init__(self, data: list[list[list[float]]], detached: bool = False) -> None:
        self.data = data
        self.detached = detached
        self.shape = (len(data), len(data[0]) if data else 0, len(data[0][0]) if (data and data[0]) else 0)

    def detach(self) -> "_MiniTensor":
        return _MiniTensor(self.data, detached=True)

    def float(self) -> "_MiniTensor":
        return self

    def __getitem__(self, key):
        _, t_sl, _ = key
        return _MiniTensor([[row[:] for row in b[t_sl]] for b in self.data], detached=self.detached)

    def exp(self) -> "_MiniTensor":
        return _MiniTensor([[[math.exp(v) for v in row] for row in b] for b in self.data], detached=self.detached)

    def __sub__(self, other: "_MiniTensor") -> "_MiniTensor":
        return _MiniTensor(
            [
                [[a - b for a, b in zip(r1, r2)] for r1, r2 in zip(b1, b2)]
                for b1, b2 in zip(self.data, other.data)
            ],
            detached=self.detached and other.detached,
        )

    def __mul__(self, other):
        if isinstance(other, _MiniTensor):
            return _MiniTensor(
                [
                    [[a * b for a, b in zip(r1, r2)] for r1, r2 in zip(b1, b2)]
                    for b1, b2 in zip(self.data, other.data)
                ],
                detached=self.detached and other.detached,
            )
        return _MiniTensor([[[a * float(other) for a in r] for r in b] for b in self.data], detached=self.detached)

    def sum(self, dim: int | None = None):
        if dim is None:
            return _MiniScalar(sum(v for b in self.data for r in b for v in r), detached=self.detached)
        return _MiniMatrix([[sum(r) for r in b] for b in self.data], detached=self.detached)


class _MiniMatrix:
    def __init__(self, data: list[list[float]], detached: bool = False) -> None:
        self.data = data
        self.detached = detached

    def mean(self) -> "_MiniScalar":
        vals = [v for r in self.data for v in r]
        return _MiniScalar(sum(vals) / max(len(vals), 1), detached=self.detached)


class _MiniScalar:
    def __init__(self, value: float, detached: bool = False) -> None:
        self.value = float(value)
        self.detached = detached

    def clamp_min(self, lo: float) -> "_MiniScalar":
        return _MiniScalar(max(self.value, float(lo)), detached=self.detached)


class TestRecModelV23Contract(unittest.TestCase):
    def test_dropout_label_smoothing_alias_and_sgm_strip_contract(self) -> None:
        rec_p = REPO_ROOT / "shobdo_read" / "rec_model.py"
        src = rec_p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(rec_p))

        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        self.assertIn("_GlobalBlock", classes)
        self.assertIn("SGMHead", classes)
        self.assertIn("SVTRLCNetRec", classes)
        # Alias for caller ergonomics
        self.assertIn("SVTRLCNetRecognizer = SVTRLCNetRec", src)

        def _init_arg_defaults(cls_node: ast.ClassDef) -> dict[str, ast.AST]:
            init_fn = next(f for f in cls_node.body if isinstance(f, ast.FunctionDef) and f.name == "__init__")
            args = init_fn.args.args
            defs = init_fn.args.defaults
            return {a.arg: d for a, d in zip(args[len(args) - len(defs) :], defs)}

        gb_defs = _init_arg_defaults(classes["_GlobalBlock"])
        self.assertIn("dropout", gb_defs)
        self.assertIsInstance(gb_defs["dropout"], ast.Constant)
        self.assertEqual(gb_defs["dropout"].value, 0.0)

        sgm_defs = _init_arg_defaults(classes["SGMHead"])
        self.assertIn("label_smoothing", sgm_defs)
        self.assertEqual(sgm_defs["label_smoothing"].value, 0.0)
        sgm_methods = {f.name for f in classes["SGMHead"].body if isinstance(f, ast.FunctionDef)}
        self.assertIn("compute_loss", sgm_methods)

        rec_defs = _init_arg_defaults(classes["SVTRLCNetRec"])
        self.assertIn("dropout", rec_defs)
        self.assertEqual(rec_defs["dropout"].value, 0.0)
        self.assertIn("sgm_label_smoothing", rec_defs)
        self.assertEqual(rec_defs["sgm_label_smoothing"].value, 0.0)

        # Dropout must be skipped when dropout == 0.0 or not self.training (0 ONNX Dropout nodes in eval)
        self.assertIn("if self.dropout > 0.0 and self.training:", src)
        # SGM strip remains intact
        self.assertIn("self.sgm_head = None", src)

        # _compute_sgm_ce_loss supports optional label_smoothing=0.0
        sig = inspect.signature(_compute_sgm_ce_loss)
        self.assertIn("label_smoothing", sig.parameters)
        self.assertEqual(sig.parameters["label_smoothing"].default, 0.0)

        # Keep shobdo_read/ strictly under 1,500 Py LOC budget
        py_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in (REPO_ROOT / "shobdo_read").glob("*.py"))
        self.assertLessEqual(py_loc, 1500)


class TestExpRead006H100PresetAndGates(unittest.TestCase):
    def test_exp_read_006_h100_preset_specs_overrides_and_legacy_compat(self) -> None:
        # Legacy constant must stay 6.8 MB untouched
        self.assertAlmostEqual(DEFAULT_MAX_TOTAL_MB, 6.8)
        self.assertIn("exp_read_006_h100", READ_PRESETS)

        args = parse_read_args(["--preset", "exp_read_006_h100"])
        self.assertEqual(args.exp_id, "EXP-READ-006")
        self.assertEqual(args.num_global_blocks, 3)
        self.assertAlmostEqual(args.max_total_mb, 8.5)
        self.assertEqual(args.max_w, 640)
        self.assertAlmostEqual(args.dropout, 0.10)
        self.assertAlmostEqual(args.sgm_label_smoothing, 0.05)
        self.assertEqual(args.stage1_steps, 14000)
        self.assertEqual(args.stage2_steps, 12000)
        self.assertEqual(args.stage3_steps, 8000)
        self.assertEqual(args.stage1_steps + args.stage2_steps + args.stage3_steps, 34000)
        self.assertEqual(args.batch_size, 64)
        self.assertAlmostEqual(args.ema_decay, 0.997)
        self.assertEqual(args.swa_top_k, 8)
        self.assertEqual(args.syn_train_cap, 27007)
        self.assertGreaterEqual(args.htrd_line_cap, 14000)
        self.assertGreater(args.extra_prose_cap, 0)
        self.assertTrue(args.use_full_bn_htrd)
        self.assertTrue(args.wild_enhanced)
        self.assertTrue(args.handwriting_aug)
        self.assertAlmostEqual(args.view_consistency_weight, 0.05)
        self.assertAlmostEqual(args.max_minutes, 145.0)

        # CLI overrides beat preset
        ov = parse_read_args([
            "--preset", "exp_read_006_h100",
            "--max-w", "512",
            "--dropout", "0.05",
            "--no-full-bn-htrd",
            "--max-total-mb", "7.5",
        ])
        self.assertEqual(ov.max_w, 512)
        self.assertAlmostEqual(ov.dropout, 0.05)
        self.assertFalse(ov.use_full_bn_htrd)
        self.assertAlmostEqual(ov.max_total_mb, 7.5)

        # Legacy exp_read_005_a100 stays 100% backward-compatible
        p5 = parse_read_args(["--preset", "exp_read_005_a100"])
        self.assertEqual(p5.num_global_blocks, 2)
        self.assertAlmostEqual(p5.max_total_mb, 6.8)
        self.assertEqual(p5.max_w, 480)
        self.assertAlmostEqual(p5.dropout, 0.0)
        self.assertFalse(p5.use_full_bn_htrd)
        self.assertFalse(p5.handwriting_aug)

        # Plan contract for EXP-READ-006
        plan = build_read_v21_plan(gpu_name="NVIDIA H100 80GB HBM3", preset="exp_read_006_h100")
        self.assertEqual(plan["experiment_id"], "EXP-READ-006")
        self.assertEqual(plan["revision"], "v2.3")
        self.assertEqual(plan["architecture"]["num_global_blocks"], 3)
        self.assertEqual(plan["architecture"]["max_w"], 640)
        self.assertEqual(plan["architecture"]["ctc_frames_max"], 160)
        self.assertAlmostEqual(plan["architecture"]["dropout"], 0.10)
        self.assertAlmostEqual(plan["architecture"]["sgm_label_smoothing"], 0.05)
        self.assertEqual(plan["data_scale"]["syn_train_cap"], 27007)
        self.assertEqual(plan["data_scale"]["mendeley_bn_htrd_dataset_id"], MENDELEY_BN_HTRD_DATASET_ID)
        self.assertEqual(plan["data_scale"]["mendeley_bn_htrd_license"], MENDELEY_BN_HTRD_LICENSE)
        self.assertTrue(plan["handwriting_aug"]["enabled"])
        self.assertTrue(plan["view_consistency_kl"]["enabled"])
        self.assertAlmostEqual(plan["view_consistency_kl"]["weight"], 0.05)
        self.assertEqual(plan["curriculum"]["total_steps"], 34000)
        self.assertEqual(plan["curriculum"]["batch_size"], 64)
        self.assertAlmostEqual(plan["curriculum"]["stage2"]["ema_decay"], 0.997)
        self.assertEqual(plan["curriculum"]["stage3"]["swa_top_k"], 8)
        self.assertAlmostEqual(plan["gates"]["max_total_mb"], 8.5)

        # Domain weights sum to 1.0 across all 3 stages
        for st in (0, 14000 + 500, 26000 + 500):
            cfg_s = get_curriculum_v21_step_config(
                st,
                stage1_steps=14000,
                stage2_steps=12000,
                stage3_steps=8000,
                stage2_htrd_prob=0.40,
                stage2_wild_prob=0.25,
                stage3_htrd_prob=0.32,
                stage3_wild_prob=0.22,
            )
            self.assertAlmostEqual(sum(cfg_s["domain_weights"].values()), 1.0, places=6)

    def test_per_preset_max_total_mb_8_5_gate_and_tail_swa_k8(self) -> None:
        # Tail SWA k=8 over 34k schedule (Stage 3 = 26,000..34,000)
        hist = [
            {"step": 27800 + i * 650, "composite_cer": 4.80 - i * 0.05, "val_printed_cer": 1.80 - i * 0.01, "val_htrd_cer": 11.0 - i * 0.2}
            for i in range(9)
        ]
        hist.insert(2, {"step": 29000, "composite_cer": 3.50, "val_printed_cer": 2.40, "val_htrd_cer": 9.5})  # printed regressed
        chosen = select_read_v21_swa_candidates(
            hist,
            stage1_steps=14000,
            stage2_steps=12000,
            stage3_steps=8000,
            best_stage1_printed_cer=1.82,
            top_k=8,
        )
        self.assertEqual(len(chosen), 8)
        self.assertNotIn(29000, [c["step"] for c in chosen])

        rep_701 = {
            "family": "read_v1",
            "gpu": "NVIDIA H100 80GB HBM3",
            "elapsed_s": 5400.0,
            "onnx_export": {
                "det_bytes": 1_505_779,
                "rec_bytes": 5_504_000,
                "total_mb": 7.01,
                "conv_integer_nodes": 0,
                "sgm_nodes": 0,
            },
            "delta_cer_int8_vs_fp32_printed": 0.01,
            "cpu_1t_page_10lines_total_ms": 145.0,
            "benchmarks_int8": {
                "printed_multifont": {"n": 300, "cer_pct": 1.55},
                "bn_htrd_handwritten": {"n": 221, "cer_pct": 8.90},
                "wild_camera_printed": {"n": 200, "cer_pct": 2.95},
            },
            "tesseract_ben_baseline": {
                "printed_multifont": {"n": 150, "cer_pct": 13.45},
                "bn_htrd_handwritten": {"n": 150, "cer_pct": 60.48},
                "wild_camera_printed": {"n": 200, "cer_pct": 21.02},
            },
        }
        # Legacy default 6.8 MB gate rejects 7.01 MB
        g_legacy = evaluate_read_v21_gates(rep_701, frontier_printed_cer_pct=1.87)
        self.assertFalse(g_legacy["passed"])
        self.assertIn("total_mb_le_6_8", g_legacy["failures"])

        # Per-preset 8.5 MB gate passes 7.01 MB -> KEEP
        dec_ok = decide_read_v21_experiment(
            rep_701,
            tsv_path=REPO_ROOT / "autoresearch" / "results.tsv",
            exp_id="EXP-READ-006",
            max_total_mb=8.5,
            target_htrd_cer_pct=10.0,
            target_wild_cer_pct=3.5,
        )
        self.assertEqual(dec_ok["status"], "KEEP")
        self.assertTrue(dec_ok["gates"]["passed"])
        self.assertTrue(dec_ok["gates"]["targets"]["total_mb_le_max_budget"])

        # Exceeding 8.5 MB fails even with preset gate -> DISCARD
        rep_over = json.loads(json.dumps(rep_701))
        rep_over["onnx_export"]["total_mb"] = 8.51
        dec_over = decide_read_v21_experiment(
            rep_over,
            tsv_path=REPO_ROOT / "autoresearch" / "results.tsv",
            exp_id="EXP-READ-006",
            max_total_mb=8.5,
        )
        self.assertEqual(dec_over["status"], "DISCARD")
        self.assertIn("total_mb_le_8_5", dec_over["gates"]["failures"])


class TestFullBnHtrdMendeleyLoaderAndZeroLeakage(unittest.TestCase):
    def test_xlsx_yolo_zip_extraction_3axis_scrub_and_fallback(self) -> None:
        # 1. XLSX line parsing (exact word ordering + NFC normalization)
        xlsx_doc1 = _build_minimal_xlsx([
            ("1_1_1_2", "প্রকাশ "),
            ("1_1_1_1", "কথা "),
            ("1_1_2_1", "বিজ্ঞান"),
            ("1_1_2_2", "ও"),
            ("1_1_2_3", "প্রযুক্তি"),
            ("1_1_3_1", "মঙ্গলের"),
            ("1_1_3_2", "পথে"),
            ("1_1_3_3", "। "),
        ])
        parsed = parse_bn_htrd_xlsx_lines(xlsx_doc1)
        self.assertEqual(parsed["1_1_1"], "কথা প্রকাশ")
        self.assertEqual(parsed["1_1_2"], "বিজ্ঞান ও প্রযুক্তি")
        self.assertEqual(parsed["1_1_3"], "মঙ্গলের পথে ।")

        # 2. YOLO line box parsing sorts top-to-bottom and pads >=8px right margin
        boxes = parse_yolo_line_boxes(
            "1 0.50 0.70 0.60 0.10\n1 0.50 0.20 0.60 0.10\n",
            img_w=1000,
            img_h=1000,
            pad_x=8,
            pad_y=4,
        )
        self.assertEqual(len(boxes), 2)
        self.assertLess(boxes[0][1], boxes[1][1])
        self.assertEqual(boxes[0][0], 200 - 8)
        self.assertEqual(boxes[0][2], 800 + 8)

        # 3. Build realistic Mendeley BN-HTR_Dataset.zip and verify 3-axis scrub (source_id, sha256, NFC text)
        xlsx_doc76 = _build_minimal_xlsx([
            ("76_1_1_1", "মহাকাশযানটি"),
            ("76_1_1_2", "জাপান"),
            ("76_1_1_3", "থেকে"),
        ])
        b_clean = b"FAKE_JPEG_CLEAN_1_1_1"
        b_dup_sha = b"FAKE_JPEG_DUP_SHA_1_1_2"
        b_dup_txt = b"FAKE_JPEG_DUP_TXT_1_1_3"
        b_forb_sid = b"FAKE_JPEG_REZA_76_1_1"

        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "BN-HTR_Dataset.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("BN-HTR_Dataset/Recognition_Ground_Truth_Texts/1/1.xlsx", xlsx_doc1)
                zf.writestr("BN-HTR_Dataset/Recognition_Ground_Truth_Texts/76/76.xlsx", xlsx_doc76)
                zf.writestr("BN-HTR_Dataset/Segmentation_Images/Lines/1/1_1/1_1_1.jpg", b_clean)
                zf.writestr("BN-HTR_Dataset/Segmentation_Images/Lines/1/1_1/1_1_2.jpg", b_dup_sha)
                zf.writestr("BN-HTR_Dataset/Segmentation_Images/Lines/1/1_1/1_1_3.jpg", b_dup_txt)
                zf.writestr("BN-HTR_Dataset/Segmentation_Images/Lines/76/76_1/76_1_1.jpg", b_forb_sid)

            forb_sids = {"076_01.jpg"}  # tests canonicalization '076_01.jpg' -> '76_1'
            forb_shas = {hashlib.sha256(b_dup_sha).hexdigest()}
            forb_txts = {"মঙ্গলের পথে।"}  # matches 'মঙ্গলের পথে ।' via canonical NFC scrub

            pairs, meta_rows, summ = extract_bn_htrd_lines_from_zip(
                zpath,
                forbidden_source_ids=forb_sids,
                forbidden_sha256=forb_shas,
                forbidden_texts=forb_txts,
                decode_images=False,
            )
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0][1], "কথা প্রকাশ")
            self.assertEqual(summ["dropped_by_source_id"], 1)
            self.assertEqual(summ["dropped_by_sha256"], 1)
            self.assertEqual(summ["dropped_by_text"], 1)
            self.assertEqual(summ["leakage_violations"], 0)
            self.assertTrue(summ["zero_leakage_verified"])

            audit = verify_htrd_zero_leakage(
                meta_rows,
                forbidden_source_ids=forb_sids,
                forbidden_sha256=forb_shas,
                forbidden_texts=forb_txts,
            )
            self.assertTrue(audit["ok"])
            self.assertEqual(audit["leakage_violations"], 0)

            # Direct scrubber check also catches leaked records
            bad_audit = verify_htrd_zero_leakage(
                [{"source_id": "76_1", "text": "মঙ্গলের পথে ।", "image_sha256": next(iter(forb_shas))}],
                forbidden_source_ids=forb_sids,
                forbidden_sha256=forb_shas,
                forbidden_texts=forb_txts,
            )
            self.assertFalse(bad_audit["ok"])
            self.assertEqual(bad_audit["leakage_violations"], 3)

            # Clean network-unreachable fallback (no crash, returns empty + fallback_triggered=True)
            with patch(
                "scripts.autoresearch_read_v2.resolve_mendeley_bn_htrd_download_url",
                side_effect=OSError("simulated offline"),
            ):
                fb_pairs, fb_summ = download_and_load_full_bn_htrd(
                    Path(td),
                    forbidden_source_ids=forb_sids,
                    forbidden_sha256=forb_shas,
                    forbidden_texts=forb_txts,
                )
            self.assertEqual(fb_pairs, [])
            self.assertTrue(fb_summ["fallback_triggered"])
            self.assertEqual(fb_summ["leakage_violations"], 0)


class TestHandwritingAugRightPadPrefetchAndViewKL(unittest.TestCase):
    def test_handwriting_aug_and_wild_right_margin_pad(self) -> None:
        grid = _make_grid(w=72, h=24)

        # 1. Handwriting aug emits all upgraded ops deterministically
        hw1, m1 = apply_handwriting_aug(grid, random.Random(101), severity="eval_stress", return_meta=True)
        hw2, m2 = apply_handwriting_aug(grid, random.Random(101), severity="eval_stress", return_meta=True)
        self.assertEqual(hw1, hw2)
        self.assertEqual(m1, m2)
        for op in (
            "right_margin_pad",
            "horizontal_stretch",
            "elastic_pen_slant_wave",
            "faint_notebook_lines",
            "blue_black_ink_tint",
            "vertical_stroke_cutout",
        ):
            self.assertIn(op, m1["ops"])
        self.assertGreaterEqual(m1["horiz_stretch"], 0.82)
        self.assertLessEqual(m1["horiz_stretch"], 1.18)
        self.assertTrue(all(2 <= cw <= 6 for cw in m1["cutout_widths"]))
        for row in hw1:
            for r, g, b in row:
                self.assertTrue(0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255)

        # 2. Wild aug >=8px right-margin padding prevents trailing-period clipping
        self.assertGreaterEqual(DEFAULT_MIN_WILD_RIGHT_PAD_PX, 8)
        aug_pad, mp = apply_wild_document_aug(
            grid,
            random.Random(42),
            severity="eval_stress",
            return_meta=True,
            enhanced=True,
            right_pad_px=8,
        )
        self.assertEqual(len(aug_pad), len(grid))
        self.assertEqual(len(aug_pad[0]), len(grid[0]) + 8)
        self.assertEqual(mp["right_margin_pad_px"], 8)
        self.assertIn("right_margin_pad", mp["ops"])

    def test_parallel_prefetcher_determinism_and_view_consistency_kl(self) -> None:
        def _collect(workers: int) -> list[tuple[int, list[tuple[int, int, int]]]]:
            pf = ParallelReadBatchPrefetcher(
                total_steps=5,
                batch_size=6,
                draw_sample_fn=lambda st, idx, lrng: (st, idx, lrng.randint(0, 100000)),
                collate_batch_fn=lambda st, items: items,
                seed=20261215,
                num_workers=workers,
                prefetch_batches=2,
            )
            out = []
            try:
                while True:
                    b = pf.next_batch()
                    if b is None:
                        break
                    out.append(b)
            finally:
                pf.close()
            return out

        run_1w = _collect(1)
        run_4w = _collect(4)
        self.assertEqual([s for s, _ in run_4w], [0, 1, 2, 3, 4])
        # Multi-threaded rendering must be bit-identical to single-threaded rendering for the same seed!
        self.assertEqual(run_1w, run_4w)

        # Clean early-close shutdown
        pf_early = ParallelReadBatchPrefetcher(
            total_steps=100,
            batch_size=4,
            draw_sample_fn=lambda st, idx, lrng: idx,
            collate_batch_fn=lambda st, items: items,
            seed=7,
            num_workers=2,
            prefetch_batches=2,
        )
        first = pf_early.next_batch()
        self.assertIsNotNone(first)
        pf_early.close()

        # View-consistency CTC KL loss: 0.0 on identical log-probs, >0.0 on diverged views, detaches clean teacher
        lp_clean = _MiniTensor([[[math.log(0.7), math.log(0.2), math.log(0.1)], [math.log(0.1), math.log(0.8), math.log(0.1)]]])
        lp_same = _MiniTensor([[[math.log(0.7), math.log(0.2), math.log(0.1)], [math.log(0.1), math.log(0.8), math.log(0.1)]]])
        lp_wild = _MiniTensor([[[math.log(0.4), math.log(0.4), math.log(0.2)], [math.log(0.3), math.log(0.5), math.log(0.2)]]])
        kl_zero = compute_view_consistency_kl_loss(lp_clean, lp_same)
        kl_pos = compute_view_consistency_kl_loss(lp_clean, lp_wild)
        self.assertAlmostEqual(kl_zero.value, 0.0, places=6)
        self.assertGreater(kl_pos.value, 0.05)
        self.assertFalse(kl_pos.detached)  # gradient still flows into wild student


class TestWaveCV2ThreeBugFixesAndDryRun(unittest.TestCase):
    def test_copy_model_files_kn3_lm_preference_fallback_and_wild_split(self) -> None:
        # Bug 1: _copy_model_files copies .json.gz alongside .onnx and .json (skipping manifest.v2.json)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            dst = root / "dst"
            src.mkdir()
            (src / "a.onnx").write_bytes(b"onnx")
            (src / "b.json").write_text("{}", encoding="utf-8")
            (src / WAVE_C_EAR_KN3_LM_FILENAME).write_bytes(b"\x1f\x8bFAKE")
            (src / "manifest.v2.json").write_text("{}", encoding="utf-8")
            (src / "ignore.txt").write_text("nope", encoding="utf-8")

            copied = _copy_model_files(src, dst)
            self.assertIn("a.onnx", copied)
            self.assertIn("b.json", copied)
            self.assertIn(WAVE_C_EAR_KN3_LM_FILENAME, copied)
            self.assertNotIn("manifest.v2.json", copied)
            self.assertNotIn("ignore.txt", copied)
            self.assertTrue((dst / WAVE_C_EAR_KN3_LM_FILENAME).is_file())

            # Bug 2: resolve_models_dir stages shipped web/models/shobdo-ear-kn3-lm.json.gz
            # and _load_optional_ear_lm prefers KN3 (lw=0.20, wb=0.15, cw=0.0) over bigram v1
            staged, sources = resolve_models_dir(
                root / "work",
                bundles_dir=root / "none_b",
                uploaded_models_dir=root / "none_u",
                repo_root=REPO_ROOT,
                include_telemetry_bundles=False,
            )
            self.assertIn(WAVE_C_EAR_KN3_LM_FILENAME, sources["web_models_copied"])
            lm_kn3, name_kn3, sz_kn3 = _load_optional_ear_lm(staged)
            self.assertEqual(name_kn3, WAVE_C_EAR_KN3_LM_FILENAME)
            self.assertGreater(sz_kn3, 100_000)
            from shobdo.kn_lm import ModifiedKneserNeyLM

            self.assertIsInstance(lm_kn3, ModifiedKneserNeyLM)
            res_kn3 = evaluate_ear_nbest_lm_rescoring(
                ["বিজ্ঞান ও প্রযুক্তির উন্নতি"],
                [[("বিগ্যান ও প্রযুক্তির উন্নতি", -1.10), ("বিজ্ঞান ও প্রযুক্তির উন্নতি", -1.20)]],
                lm_kn3,
                lm_source=name_kn3,
                lm_bytes=sz_kn3,
            )
            self.assertEqual(res_kn3["lm_kind"], "kn3")
            self.assertAlmostEqual(res_kn3["lm_weight"], WAVE_C_EAR_KN3_LM_WEIGHT)
            self.assertAlmostEqual(res_kn3["word_bonus"], WAVE_C_EAR_KN3_WORD_BONUS)
            self.assertAlmostEqual(res_kn3["char_backoff_weight"], WAVE_C_EAR_KN3_CHAR_BACKOFF_WEIGHT)
            self.assertEqual(res_kn3["lm_source"], WAVE_C_EAR_KN3_LM_FILENAME)

            # Fallback to shobdo-ear-lm-v1.json when KN3 gzip is absent
            (staged / WAVE_C_EAR_KN3_LM_FILENAME).unlink()
            lm_bi, name_bi, sz_bi = _load_optional_ear_lm(staged)
            self.assertEqual(name_bi, WAVE_C_EAR_LM_FILENAME)
            self.assertGreater(sz_bi, 10_000)
            from shobdo_ear.lm_rescore import CompactBigramLM

            self.assertIsInstance(lm_bi, CompactBigramLM)
            res_bi = evaluate_ear_nbest_lm_rescoring(
                ["আমি আজ অফিসে যাব"],
                [[("আমি আজ অফিসে যাব", -1.0), ("আমি আজ অপিসে যাব", -1.1)]],
                lm_bi,
                lm_source=name_bi,
                lm_bytes=sz_bi,
            )
            self.assertEqual(res_bi["lm_kind"], "bigram")
            self.assertAlmostEqual(res_bi["lm_weight"], 0.10)
            self.assertAlmostEqual(res_bi["word_bonus"], 0.20)

        # Bug 3: wild_camera_printed included in Read->Sense held-out splits
        self.assertIn("wild_camera_printed", WAVE_C_READ_SPLIT_KEYS)
        src_splits = inspect.getsource(_load_heldout_read_splits)
        self.assertIn("wild_camera_printed", src_splits)
        self.assertIn("build_wild_camera_printed_split", src_splits)

    def test_cli_dry_runs_hygiene_and_provenance(self) -> None:
        # 1. Read v2.3 EXP-READ-006 --dry-run
        p_read = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_read_v21.py"), "--preset", "exp_read_006_h100", "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_read.returncode, 0, f"Read v2.3 dry-run failed:\n{p_read.stdout}\n{p_read.stderr}")
        js_r = json.loads(p_read.stdout)
        self.assertEqual(js_r["experiment_id"], "EXP-READ-006")
        self.assertEqual(js_r["revision"], "v2.3")
        self.assertEqual(js_r["plan"]["architecture"]["num_global_blocks"], 3)
        self.assertEqual(js_r["plan"]["architecture"]["max_w"], 640)
        self.assertEqual(js_r["curriculum_self_check"]["total_steps"], 34000)
        self.assertEqual(len(js_r["curriculum_self_check"]["swa_selected_steps"]), 8)
        self.assertEqual(js_r["full_bn_htrd_scrub_self_check"]["summary"]["leakage_violations"], 0)
        self.assertEqual(js_r["gates_self_check"]["pass_case_status"], "KEEP")
        self.assertEqual(js_r["gates_self_check"]["regress_case_status"], "DISCARD")

        # 2. Wave C v2 --dry-run
        p_wc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "colab_wave_c_eval_release.py"), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_wc.returncode, 0, f"Wave C dry-run failed:\n{p_wc.stdout}\n{p_wc.stderr}")
        js_w = json.loads(p_wc.stdout)
        self.assertEqual(js_w["mode"], "dry_run")
        self.assertTrue(js_w["staged_copy_self_check"]["kn3_gzip_copied"])
        self.assertEqual(js_w["ear_lm_self_check"]["preferred_lm_source"], WAVE_C_EAR_KN3_LM_FILENAME)
        self.assertEqual(js_w["ear_lm_self_check"]["preferred_lm_kind"], "kn3")
        self.assertAlmostEqual(js_w["ear_lm_self_check"]["preferred_lm_weight"], 0.20)
        self.assertAlmostEqual(js_w["ear_lm_self_check"]["preferred_word_bonus"], 0.15)
        self.assertAlmostEqual(js_w["ear_lm_self_check"]["preferred_char_backoff_weight"], 0.0)
        self.assertTrue(js_w["read_splits_self_check"]["wild_camera_printed_included"])
        self.assertEqual(js_w["schema_errors"], [])

        # 3. Syntax compile + zero Unicode em-dashes across owned files + clean provenance
        owned = [
            REPO_ROOT / "shobdo_read" / "rec_model.py",
            REPO_ROOT / "scripts" / "autoresearch_read_v2.py",
            REPO_ROOT / "scripts" / "autoresearch_read_v21.py",
            REPO_ROOT / "scripts" / "colab_wave_c_eval_release.py",
            REPO_ROOT / "tests" / "test_read_v23_frontier.py",
        ]
        with tempfile.TemporaryDirectory() as td:
            for p in owned:
                src = p.read_text(encoding="utf-8")
                self.assertNotIn("\u2014", src, f"Raw em-dash found in {p}")
                ast.parse(src, filename=str(p))
                py_compile.compile(str(p), cfile=str(Path(td) / (p.stem + ".pyc")), doraise=True)

        prov = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(prov["violations"], [])


if __name__ == "__main__":
    unittest.main()
