"""Unit tests for Shobdo Read v2.3 (EXP-READ-006 H100/A100 Frontier) and Wave C v2 fixes."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.autoresearch_read_v2 import DEFAULT_MAX_TOTAL_MB, MENDELEY_BN_HTRD_DATASET_ID, MENDELEY_BN_HTRD_LICENSE, _compute_sgm_ce_loss, download_and_load_full_bn_htrd, extract_bn_htrd_lines_from_zip, parse_bn_htrd_xlsx_lines, parse_yolo_line_boxes, verify_htrd_zero_leakage
from scripts.autoresearch_read_v21 import DEFAULT_MIN_WILD_RIGHT_PAD_PX, READ_PRESETS, ParallelReadBatchPrefetcher, apply_handwriting_aug, apply_wild_document_aug, build_read_v21_plan, compute_view_consistency_kl_loss, decide_read_v21_experiment, evaluate_read_v21_gates, get_curriculum_v21_step_config, parse_args as parse_read_args, select_read_v21_swa_candidates
from scripts.colab_wave_c_eval_release import WAVE_C_EAR_KN3_CHAR_BACKOFF_WEIGHT, WAVE_C_EAR_KN3_LM_FILENAME, WAVE_C_EAR_KN3_LM_WEIGHT, WAVE_C_EAR_KN3_WORD_BONUS, WAVE_C_EAR_LM_FILENAME, WAVE_C_READ_SPLIT_KEYS, _copy_model_files, _load_heldout_read_splits, _load_optional_ear_lm, evaluate_ear_nbest_lm_rescoring, resolve_models_dir
from scripts.verify_provenance import verify_registry_and_ast
from tests._helpers import EM_DASH, REPO_ROOT


def _make_grid(w: int = 72, h: int = 24) -> list[list[tuple[int, int, int]]]:
    return [[(18, 20, 22) if (5 <= y <= 17 and (x % 8 < 3 or y == 6)) else (246, 244, 240) for x in range(w)] for y in range(h)]


def _build_minimal_xlsx(rows: list[tuple[str, str]]) -> bytes:
    strings, str_idx = [], {}
    _si = lambda s: str_idx[s] if s in str_idx else (str_idx.__setitem__(s, len(strings)), strings.append(s), len(strings) - 1)[2]
    _esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    row_xml = "".join(f'<row r="{ri}"><c r="A{ri}" t="s"><v>{_si(cid)}</v></c><c r="B{ri}" t="s"><v>{_si(w)}</v></c></row>' for ri, (cid, w) in enumerate([("Id", "Word"), *rows], start=1))
    ss_xml = f'<?xml version="1.0" encoding="UTF-8"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="{len(strings)}" uniqueCount="{len(strings)}">{"".join(f"<si><t>{_esc(s)}</t></si>" for s in strings)}</sst>'
    sheet_xml = f'<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{row_xml}</sheetData></worksheet>'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/sharedStrings.xml", ss_xml.encode("utf-8"))
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml.encode("utf-8"))
    return buf.getvalue()


class TestRecModelV23Contract(unittest.TestCase):
    def test_dropout_label_smoothing_alias_and_sgm_strip_contract(self) -> None:
        rec_p = REPO_ROOT / "shobdo_read" / "rec_model.py"
        src = rec_p.read_text(encoding="utf-8")
        classes = {n.name: n for n in ast.parse(src, filename=str(rec_p)).body if isinstance(n, ast.ClassDef)}
        self.assertTrue({"_GlobalBlock", "SGMHead", "SVTRLCNetRec"} <= set(classes) and "SVTRLCNetRecognizer = SVTRLCNetRec" in src)
        def _defs(c: ast.ClassDef) -> dict[str, ast.AST]:
            fn = next(f for f in c.body if isinstance(f, ast.FunctionDef) and f.name == "__init__")
            return {a.arg: d for a, d in zip(fn.args.args[len(fn.args.args) - len(fn.args.defaults) :], fn.args.defaults)}
        self.assertEqual((_defs(classes["_GlobalBlock"])["dropout"].value, _defs(classes["SGMHead"])["label_smoothing"].value, _defs(classes["SVTRLCNetRec"])["dropout"].value, _defs(classes["SVTRLCNetRec"])["sgm_label_smoothing"].value), (0.0, 0.0, 0.0, 0.0))
        self.assertIn("compute_loss", {f.name for f in classes["SGMHead"].body if isinstance(f, ast.FunctionDef)})
        self.assertTrue("if self.dropout > 0.0 and self.training:" in src and "self.sgm_head = None" in src)
        self.assertEqual(inspect.signature(_compute_sgm_ce_loss).parameters["label_smoothing"].default, 0.0)
        self.assertLessEqual(sum(len(p.read_text(encoding="utf-8").splitlines()) for p in (REPO_ROOT / "shobdo_read").glob("*.py")), 1500)


class TestExpRead006H100PresetAndGates(unittest.TestCase):
    def test_exp_read_006_h100_preset_specs_overrides_and_legacy_compat(self) -> None:
        self.assertAlmostEqual(DEFAULT_MAX_TOTAL_MB, 6.8)
        self.assertIn("exp_read_006_h100", READ_PRESETS)

        args = parse_read_args(["--preset", "exp_read_006_h100"])
        self.assertEqual((args.exp_id, args.num_global_blocks, args.max_w, args.stage1_steps, args.stage2_steps, args.stage3_steps, args.batch_size, args.swa_top_k, args.syn_train_cap, args.use_full_bn_htrd, args.wild_enhanced, args.handwriting_aug), ("EXP-READ-006", 3, 640, 14000, 12000, 8000, 64, 8, 27007, True, True, True))
        self.assertTrue(args.htrd_line_cap >= 14000 and args.extra_prose_cap > 0)
        for attr, val in (("max_total_mb", 8.5), ("dropout", 0.10), ("sgm_label_smoothing", 0.05), ("ema_decay", 0.997), ("view_consistency_weight", 0.05), ("max_minutes", 145.0)):
            self.assertAlmostEqual(getattr(args, attr), val)

        ov = parse_read_args(["--preset", "exp_read_006_h100", "--max-w", "512", "--dropout", "0.05", "--no-full-bn-htrd", "--max-total-mb", "7.5"])
        self.assertEqual((ov.max_w, ov.use_full_bn_htrd), (512, False))
        self.assertAlmostEqual(ov.dropout, 0.05); self.assertAlmostEqual(ov.max_total_mb, 7.5)

        p5 = parse_read_args(["--preset", "exp_read_005_a100"])
        self.assertEqual((p5.num_global_blocks, p5.max_w, p5.use_full_bn_htrd, p5.handwriting_aug), (2, 480, False, False))
        self.assertAlmostEqual(p5.max_total_mb, 6.8); self.assertAlmostEqual(p5.dropout, 0.0)

        plan = build_read_v21_plan(gpu_name="NVIDIA H100 80GB HBM3", preset="exp_read_006_h100")
        self.assertEqual((plan["experiment_id"], plan["revision"], plan["architecture"]["num_global_blocks"], plan["architecture"]["max_w"], plan["architecture"]["ctc_frames_max"], plan["data_scale"]["syn_train_cap"], plan["data_scale"]["mendeley_bn_htrd_dataset_id"], plan["data_scale"]["mendeley_bn_htrd_license"], plan["handwriting_aug"]["enabled"], plan["view_consistency_kl"]["enabled"], plan["curriculum"]["total_steps"], plan["curriculum"]["batch_size"], plan["curriculum"]["stage3"]["swa_top_k"]), ("EXP-READ-006", "v2.3", 3, 640, 160, 27007, MENDELEY_BN_HTRD_DATASET_ID, MENDELEY_BN_HTRD_LICENSE, True, True, 34000, 64, 8))
        for actual, exp in ((plan["architecture"]["dropout"], 0.10), (plan["architecture"]["sgm_label_smoothing"], 0.05), (plan["view_consistency_kl"]["weight"], 0.05), (plan["curriculum"]["stage2"]["ema_decay"], 0.997), (plan["gates"]["max_total_mb"], 8.5)):
            self.assertAlmostEqual(actual, exp)
        for st in (0, 14500, 26500):
            cfg_s = get_curriculum_v21_step_config(st, stage1_steps=14000, stage2_steps=12000, stage3_steps=8000, stage2_htrd_prob=0.40, stage2_wild_prob=0.25, stage3_htrd_prob=0.32, stage3_wild_prob=0.22)
            self.assertAlmostEqual(sum(cfg_s["domain_weights"].values()), 1.0, places=6)

    def test_per_preset_max_total_mb_8_5_gate_and_tail_swa_k8(self) -> None:
        hist = [{"step": 27800 + i * 650, "composite_cer": 4.80 - i * 0.05, "val_printed_cer": 1.80 - i * 0.01, "val_htrd_cer": 11.0 - i * 0.2} for i in range(9)]
        hist.insert(2, {"step": 29000, "composite_cer": 3.50, "val_printed_cer": 2.40, "val_htrd_cer": 9.5})
        chosen = select_read_v21_swa_candidates(hist, stage1_steps=14000, stage2_steps=12000, stage3_steps=8000, best_stage1_printed_cer=1.82, top_k=8)
        self.assertTrue(len(chosen) == 8 and 29000 not in [c["step"] for c in chosen])

        rep_701 = {"family": "read_v1", "gpu": "NVIDIA H100 80GB HBM3", "elapsed_s": 5400.0, "onnx_export": {"det_bytes": 1_505_779, "rec_bytes": 5_504_000, "total_mb": 7.01, "conv_integer_nodes": 0, "sgm_nodes": 0}, "delta_cer_int8_vs_fp32_printed": 0.01, "cpu_1t_page_10lines_total_ms": 145.0, "benchmarks_int8": {"printed_multifont": {"n": 300, "cer_pct": 1.55}, "bn_htrd_handwritten": {"n": 221, "cer_pct": 8.90}, "wild_camera_printed": {"n": 200, "cer_pct": 2.95}}, "tesseract_ben_baseline": {"printed_multifont": {"n": 150, "cer_pct": 13.45}, "bn_htrd_handwritten": {"n": 150, "cer_pct": 60.48}, "wild_camera_printed": {"n": 200, "cer_pct": 21.02}}}
        g_legacy = evaluate_read_v21_gates(rep_701, frontier_printed_cer_pct=1.87)
        self.assertTrue(not g_legacy["passed"] and "total_mb_le_6_8" in g_legacy["failures"])
        dec_ok = decide_read_v21_experiment(rep_701, tsv_path=REPO_ROOT / "autoresearch" / "results.tsv", exp_id="EXP-READ-006", max_total_mb=8.5, target_htrd_cer_pct=10.0, target_wild_cer_pct=3.5)
        self.assertTrue(dec_ok["status"] == "KEEP" and dec_ok["gates"]["passed"] and dec_ok["gates"]["targets"]["total_mb_le_max_budget"])

        rep_over = json.loads(json.dumps(rep_701)); rep_over["onnx_export"]["total_mb"] = 8.51
        dec_over = decide_read_v21_experiment(rep_over, tsv_path=REPO_ROOT / "autoresearch" / "results.tsv", exp_id="EXP-READ-006", max_total_mb=8.5)
        self.assertTrue(dec_over["status"] == "DISCARD" and "total_mb_le_8_5" in dec_over["gates"]["failures"])


class TestFullBnHtrdMendeleyLoaderAndZeroLeakage(unittest.TestCase):
    def test_xlsx_yolo_zip_extraction_3axis_scrub_and_fallback(self) -> None:
        xlsx_doc1 = _build_minimal_xlsx([("1_1_1_2", "প্রকাশ "), ("1_1_1_1", "কথা "), ("1_1_2_1", "বিজ্ঞান"), ("1_1_2_2", "ও"), ("1_1_2_3", "প্রযুক্তি"), ("1_1_3_1", "মঙ্গলের"), ("1_1_3_2", "পথে"), ("1_1_3_3", "। ")])
        parsed = parse_bn_htrd_xlsx_lines(xlsx_doc1)
        self.assertEqual((parsed["1_1_1"], parsed["1_1_2"], parsed["1_1_3"]), ("কথা প্রকাশ", "বিজ্ঞান ও প্রযুক্তি", "মঙ্গলের পথে ।"))
        boxes = parse_yolo_line_boxes("1 0.50 0.70 0.60 0.10\n1 0.50 0.20 0.60 0.10\n", img_w=1000, img_h=1000, pad_x=8, pad_y=4)
        self.assertTrue((len(boxes), boxes[0][0], boxes[0][2]) == (2, 192, 808) and boxes[0][1] < boxes[1][1])

        xlsx_doc76, b_dup_sha = _build_minimal_xlsx([("76_1_1_1", "মহাকাশযানটি"), ("76_1_1_2", "জাপান"), ("76_1_1_3", "থেকে")]), b"FAKE_JPEG_DUP_SHA_1_1_2"
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "BN-HTR_Dataset.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                for rel, data in (("Recognition_Ground_Truth_Texts/1/1.xlsx", xlsx_doc1), ("Recognition_Ground_Truth_Texts/76/76.xlsx", xlsx_doc76), ("Segmentation_Images/Lines/1/1_1/1_1_1.jpg", b"FAKE_JPEG_CLEAN_1_1_1"), ("Segmentation_Images/Lines/1/1_1/1_1_2.jpg", b_dup_sha), ("Segmentation_Images/Lines/1/1_1/1_1_3.jpg", b"FAKE_JPEG_DUP_TXT_1_1_3"), ("Segmentation_Images/Lines/76/76_1/76_1_1.jpg", b"FAKE_JPEG_REZA_76_1_1")):
                    zf.writestr(f"BN-HTR_Dataset/{rel}", data)
            forb_sids, forb_shas, forb_txts = {"076_01.jpg"}, {hashlib.sha256(b_dup_sha).hexdigest()}, {"মঙ্গলের পথে।"}
            pairs, meta_rows, summ = extract_bn_htrd_lines_from_zip(zpath, forbidden_source_ids=forb_sids, forbidden_sha256=forb_shas, forbidden_texts=forb_txts, decode_images=False)
            self.assertEqual((len(pairs), pairs[0][1], summ["dropped_by_source_id"], summ["dropped_by_sha256"], summ["dropped_by_text"], summ["leakage_violations"], summ["zero_leakage_verified"]), (1, "কথা প্রকাশ", 1, 1, 1, 0, True))
            self.assertEqual(verify_htrd_zero_leakage(meta_rows, forbidden_source_ids=forb_sids, forbidden_sha256=forb_shas, forbidden_texts=forb_txts)["leakage_violations"], 0)
            bad_audit = verify_htrd_zero_leakage([{"source_id": "76_1", "text": "মঙ্গলের পথে ।", "image_sha256": next(iter(forb_shas))}], forbidden_source_ids=forb_sids, forbidden_sha256=forb_shas, forbidden_texts=forb_txts)
            self.assertEqual((bad_audit["ok"], bad_audit["leakage_violations"]), (False, 3))
            with patch("scripts.autoresearch_read_v2.resolve_mendeley_bn_htrd_download_url", side_effect=OSError("simulated offline")):
                fb_pairs, fb_summ = download_and_load_full_bn_htrd(Path(td), forbidden_source_ids=forb_sids, forbidden_sha256=forb_shas, forbidden_texts=forb_txts)
            self.assertEqual((fb_pairs, fb_summ["fallback_triggered"], fb_summ["leakage_violations"]), ([], True, 0))


class TestHandwritingAugRightPadPrefetchAndViewKL(unittest.TestCase):
    def test_handwriting_aug_and_wild_right_margin_pad(self) -> None:
        grid = _make_grid(w=72, h=24)
        hw1, m1 = apply_handwriting_aug(grid, random.Random(101), severity="eval_stress", return_meta=True)
        hw2, m2 = apply_handwriting_aug(grid, random.Random(101), severity="eval_stress", return_meta=True)
        self.assertEqual((hw1, m1), (hw2, m2))
        for op in ("right_margin_pad", "horizontal_stretch", "elastic_pen_slant_wave", "faint_notebook_lines", "blue_black_ink_tint", "vertical_stroke_cutout"):
            self.assertIn(op, m1["ops"])
        self.assertTrue(0.82 <= m1["horiz_stretch"] <= 1.18 and all(2 <= cw <= 6 for cw in m1["cutout_widths"]) and all(0 <= c <= 255 for row in hw1 for rgb in row for c in rgb))
        self.assertGreaterEqual(DEFAULT_MIN_WILD_RIGHT_PAD_PX, 8)
        aug_pad, mp = apply_wild_document_aug(grid, random.Random(42), severity="eval_stress", return_meta=True, enhanced=True, right_pad_px=8)
        self.assertTrue((len(aug_pad), len(aug_pad[0]), mp["right_margin_pad_px"]) == (len(grid), len(grid[0]) + 8, 8) and "right_margin_pad" in mp["ops"])

    def test_parallel_prefetcher_determinism_and_view_consistency_kl(self) -> None:
        def _collect(workers: int) -> list:
            pf = ParallelReadBatchPrefetcher(total_steps=5, batch_size=6, draw_sample_fn=lambda st, idx, lrng: (st, idx, lrng.randint(0, 100000)), collate_batch_fn=lambda st, items: items, seed=20261215, num_workers=workers, prefetch_batches=2)
            out = []
            try:
                while (b := pf.next_batch()) is not None: out.append(b)
            finally:
                pf.close()
            return out

        run_1w, run_4w = _collect(1), _collect(4)
        self.assertEqual(([s for s, _ in run_4w], run_1w), ([0, 1, 2, 3, 4], run_4w))
        pf_early = ParallelReadBatchPrefetcher(total_steps=100, batch_size=4, draw_sample_fn=lambda st, idx, lrng: idx, collate_batch_fn=lambda st, items: items, seed=7, num_workers=2, prefetch_batches=2)
        self.assertIsNotNone(pf_early.next_batch()); pf_early.close()

        class _S:
            def __init__(self, v, det=False): self.value, self.detached = float(v), det
            def clamp_min(self, lo): return _S(max(self.value, float(lo)), self.detached)
        class _M:
            def __init__(self, d, det=False): self.data, self.detached = d, det
            def mean(self): vals = [v for r in self.data for v in r]; return _S(sum(vals) / max(len(vals), 1), self.detached)
        class _T:
            def __init__(self, d, det=False): self.data, self.detached, self.shape = d, det, (len(d), len(d[0]) if d else 0, len(d[0][0]) if (d and d[0]) else 0)
            def detach(self): return _T(self.data, True)
            def float(self): return self
            def __getitem__(self, k): return _T([[r[:] for r in b[k[1]]] for b in self.data], self.detached)
            def exp(self): return _T([[[math.exp(v) for v in r] for r in b] for b in self.data], self.detached)
            def __sub__(self, o): return _T([[[a - b for a, b in zip(r1, r2)] for r1, r2 in zip(b1, b2)] for b1, b2 in zip(self.data, o.data)], self.detached and o.detached)
            def __mul__(self, o): return _T([[[a * b for a, b in zip(r1, r2)] for r1, r2 in zip(b1, b2)] for b1, b2 in zip(self.data, o.data)], self.detached and o.detached) if isinstance(o, _T) else _T([[[a * float(o) for a in r] for r in b] for b in self.data], self.detached)
            def sum(self, dim=None): return _S(sum(v for b in self.data for r in b for v in r), self.detached) if dim is None else _M([[sum(r) for r in b] for b in self.data], self.detached)

        lp_clean = _T([[[math.log(0.7), math.log(0.2), math.log(0.1)], [math.log(0.1), math.log(0.8), math.log(0.1)]]])
        lp_same = _T([[[math.log(0.7), math.log(0.2), math.log(0.1)], [math.log(0.1), math.log(0.8), math.log(0.1)]]])
        lp_wild = _T([[[math.log(0.4), math.log(0.4), math.log(0.2)], [math.log(0.3), math.log(0.5), math.log(0.2)]]])
        kl_zero, kl_pos = compute_view_consistency_kl_loss(lp_clean, lp_same), compute_view_consistency_kl_loss(lp_clean, lp_wild)
        self.assertAlmostEqual(kl_zero.value, 0.0, places=6); self.assertTrue(kl_pos.value > 0.05 and not kl_pos.detached)


class TestWaveCV2ThreeBugFixesAndDryRun(unittest.TestCase):
    def test_copy_model_files_kn3_lm_preference_fallback_and_wild_split(self) -> None:
        from shobdo.kn_lm import ModifiedKneserNeyLM
        from shobdo_ear.lm_rescore import CompactBigramLM

        with tempfile.TemporaryDirectory() as td:
            root = Path(td); src, dst = root / "src", root / "dst"; src.mkdir()
            for name, data in (("a.onnx", b"onnx"), ("b.json", b"{}"), (WAVE_C_EAR_KN3_LM_FILENAME, b"\x1f\x8bFAKE"), ("manifest.v2.json", b"{}"), ("ignore.txt", b"nope")):
                (src / name).write_bytes(data)
            copied = _copy_model_files(src, dst)
            self.assertTrue({"a.onnx", "b.json", WAVE_C_EAR_KN3_LM_FILENAME} <= set(copied) and "manifest.v2.json" not in copied and "ignore.txt" not in copied and (dst / WAVE_C_EAR_KN3_LM_FILENAME).is_file())

            staged, sources = resolve_models_dir(root / "work", bundles_dir=root / "none_b", uploaded_models_dir=root / "none_u", repo_root=REPO_ROOT, include_telemetry_bundles=False)
            self.assertIn(WAVE_C_EAR_KN3_LM_FILENAME, sources["web_models_copied"])
            lm_kn3, name_kn3, sz_kn3 = _load_optional_ear_lm(staged)
            self.assertTrue(isinstance(lm_kn3, ModifiedKneserNeyLM) and name_kn3 == WAVE_C_EAR_KN3_LM_FILENAME and sz_kn3 > 100_000)
            res_kn3 = evaluate_ear_nbest_lm_rescoring(["বিজ্ঞান ও প্রযুক্তির উন্নতি"], [[("বিগ্যান ও প্রযুক্তির উন্নতি", -1.10), ("বিজ্ঞান ও প্রযুক্তির উন্নতি", -1.20)]], lm_kn3, lm_source=name_kn3, lm_bytes=sz_kn3)
            self.assertEqual((res_kn3["lm_kind"], res_kn3["lm_source"]), ("kn3", WAVE_C_EAR_KN3_LM_FILENAME))
            for k, exp in (("lm_weight", WAVE_C_EAR_KN3_LM_WEIGHT), ("word_bonus", WAVE_C_EAR_KN3_WORD_BONUS), ("char_backoff_weight", WAVE_C_EAR_KN3_CHAR_BACKOFF_WEIGHT)):
                self.assertAlmostEqual(res_kn3[k], exp)

            (staged / WAVE_C_EAR_KN3_LM_FILENAME).unlink()
            lm_bi, name_bi, sz_bi = _load_optional_ear_lm(staged)
            self.assertTrue(isinstance(lm_bi, CompactBigramLM) and name_bi == WAVE_C_EAR_LM_FILENAME and sz_bi > 10_000)
            res_bi = evaluate_ear_nbest_lm_rescoring(["আমি আজ অফিসে যাব"], [[("আমি আজ অফিসে যাব", -1.0), ("আমি আজ অপিসে যাব", -1.1)]], lm_bi, lm_source=name_bi, lm_bytes=sz_bi)
            self.assertEqual(res_bi["lm_kind"], "bigram"); self.assertAlmostEqual(res_bi["lm_weight"], 0.10); self.assertAlmostEqual(res_bi["word_bonus"], 0.20)

        self.assertIn("wild_camera_printed", WAVE_C_READ_SPLIT_KEYS)
        src_splits = inspect.getsource(_load_heldout_read_splits)
        self.assertTrue("wild_camera_printed" in src_splits and "build_wild_camera_printed_split" in src_splits)

    def test_cli_dry_runs_hygiene_and_provenance(self) -> None:
        p_read = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_read_v21.py"), "--preset", "exp_read_006_h100", "--dry-run"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(p_read.returncode, 0, p_read.stderr)
        js_r = json.loads(p_read.stdout)
        self.assertEqual((js_r["experiment_id"], js_r["revision"], js_r["plan"]["architecture"]["num_global_blocks"], js_r["plan"]["architecture"]["max_w"], js_r["curriculum_self_check"]["total_steps"], len(js_r["curriculum_self_check"]["swa_selected_steps"]), js_r["full_bn_htrd_scrub_self_check"]["summary"]["leakage_violations"], js_r["gates_self_check"]["pass_case_status"], js_r["gates_self_check"]["regress_case_status"]), ("EXP-READ-006", "v2.3", 3, 640, 34000, 8, 0, "KEEP", "DISCARD"))

        p_wc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "colab_wave_c_eval_release.py"), "--dry-run"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(p_wc.returncode, 0, p_wc.stderr)
        js_w = json.loads(p_wc.stdout)
        self.assertEqual((js_w["mode"], js_w["staged_copy_self_check"]["kn3_gzip_copied"], js_w["ear_lm_self_check"]["preferred_lm_source"], js_w["ear_lm_self_check"]["preferred_lm_kind"], js_w["read_splits_self_check"]["wild_camera_printed_included"], js_w["schema_errors"]), ("dry_run", True, WAVE_C_EAR_KN3_LM_FILENAME, "kn3", True, []))
        for k, v in (("preferred_lm_weight", 0.20), ("preferred_word_bonus", 0.15), ("preferred_char_backoff_weight", 0.0)):
            self.assertAlmostEqual(js_w["ear_lm_self_check"][k], v)

        with tempfile.TemporaryDirectory() as td:
            for p in (REPO_ROOT / "shobdo_read" / "rec_model.py", REPO_ROOT / "scripts" / "autoresearch_read_v2.py", REPO_ROOT / "scripts" / "autoresearch_read_v21.py", REPO_ROOT / "scripts" / "colab_wave_c_eval_release.py", REPO_ROOT / "tests" / "test_read_v23_frontier.py"):
                src = p.read_text(encoding="utf-8")
                self.assertNotIn(EM_DASH, src, f"Raw em-dash in {p}")
                ast.parse(src, filename=str(p)); py_compile.compile(str(p), cfile=str(Path(td) / (p.stem + ".pyc")), doraise=True)
        self.assertEqual(verify_registry_and_ast(REPO_ROOT)["violations"], [])


if __name__ == "__main__":
    unittest.main()
