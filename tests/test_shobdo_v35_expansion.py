"""Pure-Python contract and QA tests for Shobdo v3.5 expansion modules, scripts, paper tables, CLI, and server."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from tests._helpers import (
    EM_DASH,
    REPO_ROOT,
    assert_all_numbers_finite,
    http_request,
    load_script_module,
    server_ctx,
    strict_json_loads,
    write_wav,
)


def _run_cli(*cli_args: str) -> str:
    from shobdo.cli import main

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main(list(cli_args))
    return buf.getvalue()


class TestErrorAnatomyV35(unittest.TestCase):
    def test_align_words_counts_exact_edits(self) -> None:
        from shobdo_v3.error_anatomy import align_words

        ref = ["আমি", "বাংলা", "বলি"]
        hyp = ["আমি", "বাঙলা", "বলি", "আজ"]
        subs, dels, inss, hits, ops = align_words(ref, hyp)
        self.assertEqual((subs, dels, inss, hits), (1, 0, 1, 2))
        self.assertEqual(len(ops), 4)

        subs_e, dels_e, inss_e, hits_e, ops_e = align_words([], [])
        self.assertEqual((subs_e, dels_e, inss_e, hits_e, ops_e), (0, 0, 0, 0, []))

    def test_analyze_asr_errors_linguistic_phenomena(self) -> None:
        from shobdo_v3.error_anatomy import analyze_asr_errors

        # Decomposed nukta (U+09A1 + U+09BC) vs precomposed U+09DC yields canonical WER delta > 0.
        # Nukta confusion tests precomposed U+09DC vs base U+09A1 (folded by _NUKTA_FOLD_MAP).
        # Also test chandrabindu drop, conjunct accuracy, Banglish Latin token F1, and repetition burst.
        decomposed_boro = "\u09ac\u09a1\u09bc"
        precomposed_boro = "\u09ac\u09dc"
        pairs = [
            (f"আমি {decomposed_boro} চাঁদ বিজ্ঞান দেখি", f"আমি {precomposed_boro} চাদ বিজ্ঞান দেখি"),
            ("আজ আমার phone নম্বর ঠিক আছে", "আজ আমার phone নম্বর ঠিক আছে"),
            ("ভালো ভালো ভালো ভালো কাজ", "ভালো ভালো ভালো ভালো কাজ"),
            ("প\u09dcা লেখা দরকার", "প\u09a1া লেখা দরকার"),
            ("আজকের বিজ্ঞান পরীক্ষা", "আজকের বিগান পরীক্ষা"),
            ("খালি বাক্য", ""),
        ]
        rep = analyze_asr_errors(pairs, split_name="unit_bn")
        assert_all_numbers_finite(rep)
        self.assertEqual(rep["split_name"], "unit_bn")
        self.assertEqual(rep["n_clips"], len(pairs))
        self.assertGreaterEqual(rep["nukta_confusion_count"], 1)
        self.assertGreaterEqual(rep["chandrabindu_drop_count"], 1)
        self.assertIsNotNone(rep["juktakkhor_accuracy_pct"])
        self.assertGreater(rep["juktakkhor_accuracy_pct"], 0.0)
        self.assertLess(rep["juktakkhor_accuracy_pct"], 100.0)
        self.assertAlmostEqual(rep["banglish_token_f1"], 1.0, places=4)
        self.assertGreaterEqual(rep["repetition_burst_clips"], 1)
        self.assertEqual(rep["empty_hyp_clips"], 1)
        self.assertGreater(rep["unicode_noise_delta_pp"], 0.0)
        self.assertGreater(rep["raw_wer_pct"], rep["canonical_wer_pct"])

    def test_recommend_source_weights_positive_and_normalized(self) -> None:
        from shobdo_v3.error_anatomy import recommend_source_weights

        weights = recommend_source_weights({
            "ben10_dialect_test": {"canonical_wer_pct": 73.3, "nukta_confusion_count": 12},
            "subakko_bd_test": {"canonical_wer_pct": 21.8, "nukta_confusion_count": 3},
            "subakko_noisy_5db": {"canonical_wer_pct": 37.2, "nukta_confusion_count": 5},
            "commonvoice_bn_test": {"canonical_wer_pct": 31.8, "nukta_confusion_count": 4},
        })
        self.assertTrue(len(weights) >= 2)
        for src, w in weights.items():
            self.assertGreater(w, 0.0, f"Weight for {src} must be positive")
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=2)


class TestCascadeRouterV35(unittest.TestCase):
    def test_score_hypothesis_confidence_bounds_and_penalties(self) -> None:
        from shobdo_v3.cascade import score_hypothesis_confidence

        clean = score_hypothesis_confidence("ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে।", duration_s=3.0)
        empty = score_hypothesis_confidence("", duration_s=2.0)
        burst = score_hypothesis_confidence("আমি আমি আমি আমি আমি আমি", duration_s=2.0)

        for res in (clean, empty, burst):
            assert_all_numbers_finite(res)
            self.assertGreaterEqual(res["confidence"], 0.0)
            self.assertLessEqual(res["confidence"], 1.0)

        self.assertGreater(clean["confidence"], empty["confidence"])
        self.assertGreater(clean["confidence"], burst["confidence"])
        self.assertGreater(empty["empty_penalty"], 0.0)
        self.assertGreater(burst["repetition_penalty"], 0.0)

    def test_cascade_router_mobile_only_and_escalation(self) -> None:
        from shobdo_v3.cascade import CascadeRouter

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = write_wav(Path(tmp) / "utt.wav", sample_rate=16000, n_frames=32000, amplitude=800)
            router = CascadeRouter(threshold=0.72)

            fast = router.transcribe(
                wav_path,
                dry_run=True,
                draft_override="ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে।",
                flagship_override="কখনোই ব্যবহার হওয়া উচিত নয়",
            )
            assert_all_numbers_finite(fast)
            self.assertFalse(fast["escalated"])
            self.assertEqual(fast["tier_used"], "mobile")
            self.assertIn("ঢাকার আকাশে", fast["final_text"])

            esc = router.transcribe(
                wav_path,
                dry_run=True,
                draft_override="আমি আমি আমি আমি আমি",
                flagship_override="আজকের আবহাওয়া অনেক সুন্দর এবং পরিষ্কার।",
            )
            assert_all_numbers_finite(esc)
            self.assertTrue(esc["escalated"])
            self.assertEqual(esc["tier_used"], "flagship")
            self.assertTrue(len(esc["final_text"]) > 0)

            esc_empty = router.transcribe(
                wav_path,
                dry_run=True,
                draft_override="",
                flagship_override="নমস্কার বাংলাদেশ।",
            )
            self.assertTrue(esc_empty["escalated"])
            self.assertEqual(esc_empty["tier_used"], "flagship")
            self.assertIn("নমস্কার", esc_empty["final_text"])


class TestStreamingDictationV35(unittest.TestCase):
    def test_local_agreement_stabilizer_confirm_window_and_flush(self) -> None:
        from shobdo_v3.streaming import LocalAgreementStabilizer

        stab = LocalAgreementStabilizer(confirm_window=2)
        u1 = stab.update("আমি বাংলা কথা")
        self.assertEqual(u1["committed_text"], "")
        self.assertEqual(u1["tentative_text"], "আমি বাংলা কথা")

        u2 = stab.update("আমি বাংলা লিখছি")
        self.assertEqual(u2["committed_text"], "আমি বাংলা")
        self.assertEqual(u2["newly_committed"], "আমি বাংলা")
        self.assertEqual(u2["tentative_text"], "লিখছি")

        u3 = stab.update("আমি বাংলা লিখছি এখন")
        self.assertEqual(u3["committed_text"], "আমি বাংলা লিখছি")
        self.assertEqual(u3["tentative_text"], "এখন")

        fl = stab.flush()
        self.assertEqual(fl["committed_text"], "আমি বাংলা লিখছি এখন")
        self.assertEqual(fl["tentative_text"], "")

    def test_streaming_bangla_dictator_silence_vs_speech_and_flush(self) -> None:
        import math
        import struct
        from shobdo_v3.streaming import StreamingBanglaDictator

        n_samples = 1600
        silence = b"\x00\x00" * n_samples
        speech = struct.pack(
            f"<{n_samples}h",
            *[int(0.25 * 32767.0 * math.sin(2.0 * math.pi * 220.0 * i / 16000.0)) for i in range(n_samples)],
        )

        dictator = StreamingBanglaDictator(confirm_window=2, dry_run=True)
        ev_sil = dictator.feed_pcm16(silence, sr=16000)
        assert_all_numbers_finite(ev_sil)
        self.assertFalse(ev_sil["speech_active"])
        self.assertEqual(ev_sil["rms"], 0.0)

        ev1 = dictator.feed_pcm16(speech, sr=16000)
        ev2 = dictator.feed_pcm16(speech, sr=16000)
        assert_all_numbers_finite(ev1)
        assert_all_numbers_finite(ev2)
        self.assertTrue(ev1["speech_active"] and ev2["speech_active"])
        self.assertGreater(ev1["rms"], 0.05)

        final = dictator.flush()
        assert_all_numbers_finite(final)
        self.assertFalse(final["speech_active"])
        self.assertEqual(final["tentative_text"], "")
        self.assertTrue(len(final["display_text"]) > 0)


class TestRescoreNbestV35(unittest.TestCase):
    def test_rescore_nbest_dry_run_outputs_strict_finite_json(self) -> None:
        script = REPO_ROOT / "scripts" / "v3" / "rescore_nbest_v3.py"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rescore_out"
            proc = subprocess.run(
                [sys.executable, str(script), "--dry-run", "--out-dir", str(out_dir)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            for fname in ("nbest_rescore_metrics.json", "eval_metrics.json"):
                fp = out_dir / fname
                self.assertTrue(fp.is_file(), f"Missing {fp}")
                data = strict_json_loads(fp.read_text(encoding="utf-8"))
                assert_all_numbers_finite(data)
                json.dumps(data, allow_nan=False)
                self.assertTrue(data["dry_run"])
                self.assertIn("splits", data)
                self.assertIn("composite_wer_pct", data)

    def test_rescore_audio_loader_handles_npy_pcm16_and_wav(self) -> None:
        import importlib.util

        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy not installed in pure-Python test env")
        import numpy as np

        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "rescore_nbest_v3.py", "shobdo_test_rescore_audio")
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            pcm_i16 = np.array([0, 16384, -16384, 32767], dtype=np.int16)
            p_i16 = tdir / "u_0001.npy"
            np.save(p_i16, pcm_i16, allow_pickle=False)
            wav_i16, sr_i16 = mod._load_audio_f32_16k(p_i16)
            self.assertEqual((sr_i16, wav_i16.dtype, wav_i16.shape), (16000, np.float32, (4,)))
            self.assertAlmostEqual(float(wav_i16[1]), 0.5, places=3)
            self.assertAlmostEqual(float(wav_i16[2]), -0.5, places=3)

            pcm_f32 = np.array([[0.25, -0.25], [0.5, 0.5]], dtype=np.float32)
            p_f32 = tdir / "u_0002.npy"
            np.save(p_f32, pcm_f32, allow_pickle=False)
            wav_f32, sr_f32 = mod._load_audio_f32_16k(p_f32)
            self.assertEqual((sr_f32, wav_f32.dtype, wav_f32.shape), (16000, np.float32, (2,)))
            self.assertAlmostEqual(float(wav_f32[0]), 0.0, places=5)
            self.assertAlmostEqual(float(wav_f32[1]), 0.5, places=5)

            wav_path = write_wav(tdir / "sample.wav", sample_rate=16000, n_frames=160, amplitude=8000)
            wav_out, sr_out = mod._load_audio_f32_16k(wav_path)
            self.assertEqual((sr_out, wav_out.dtype, wav_out.shape), (16000, np.float32, (160,)))
            self.assertLessEqual(float(np.max(np.abs(wav_out))), 1.0)

    def test_rescore_parse_kenlm_query_scores_ignores_summary(self) -> None:
        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "rescore_nbest_v3.py", "shobdo_test_rescore_klm")
        sample_stdout = (
            "আমি=42 2 -1.500\tবাংলা=77 3 -0.900\t</s>=2 1 -0.200\tTotal: -12.345 OOV: 1\n"
            "আজ=11 2 -1.100\tবৃষ্টি=88 4 -2.200\t</s>=2 1 -0.100\tTotal: -4.5e+00 OOV: 0\n"
            "Perplexity including OOVs:\t123.45\n"
            "Perplexity excluding OOVs:\t67.89\n"
            "OOVs:\t1\n"
            "Tokens:\t6\n"
        )
        scores = mod._parse_kenlm_query_scores(sample_stdout, 2)
        self.assertEqual(len(scores), 2)
        self.assertAlmostEqual(scores[0], -12.345, places=5)
        self.assertAlmostEqual(scores[1], -4.5, places=5)
        with self.assertRaises(ValueError):
            mod._parse_kenlm_query_scores(sample_stdout, 3)


class TestResearchGraphWave3Proposals(unittest.TestCase):
    def test_wave3_proposals_present_and_cpu_rescore_constraints(self) -> None:
        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_v35")
        catalog = {item["exp_id"]: item for item in mod._seed_v6_catalog()}
        for req_id in ("V3-ASR-TURBO-R128-EMB", "V3-NBEST-KENLM-ROVER-01", "V3-ASR-DIALECT-CURRICULUM-01"):
            self.assertIn(req_id, catalog, f"Missing Wave-3 proposal {req_id}")

        rescore_spec = catalog["V3-NBEST-KENLM-ROVER-01"]
        self.assertEqual(rescore_spec["tiers"], "CPU-HM,CPU")
        self.assertIs(rescore_spec["keep_warm"], False)

        # Also ensure propose_next_experiments surfaces V3-NBEST-KENLM-ROVER-01 once corpus + kenlm are ready
        graph = {"schema_version": 1, "nodes": {}, "edges": [], "pareto_frontier": [], "families": {}}
        props = {
            p["exp_id"]: p
            for p in mod.propose_next_experiments(
                graph,
                active_ids=set(),
                pending_ids=set(),
                corpus_ready=True,
                kenlm_ready=True,
            )
        }
        self.assertIn("V3-NBEST-KENLM-ROVER-01", props)
        self.assertEqual(props["V3-NBEST-KENLM-ROVER-01"]["tiers"], "CPU-HM,CPU")
        self.assertIs(props["V3-NBEST-KENLM-ROVER-01"]["keep_warm"], False)

    def test_research_graph_proposes_nbest_rescore_02_after_01_crash(self) -> None:
        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_rsc2")
        graph = {
            "schema_version": 1,
            "nodes": {"V3-NBEST-KENLM-ROVER-01": {"exp_id": "V3-NBEST-KENLM-ROVER-01", "status": "CRASH"}},
            "edges": [],
            "pareto_frontier": [],
            "families": {"asr_rescore::root": {"consecutive_discards": 0, "keeps": 0, "pruned": False}},
        }
        props = {
            p["exp_id"]: p
            for p in mod.propose_next_experiments(
                graph,
                active_ids=set(),
                pending_ids=set(),
                corpus_ready=True,
                kenlm_ready=True,
            )
        }
        self.assertNotIn("V3-NBEST-KENLM-ROVER-01", props)
        self.assertIn("V3-NBEST-KENLM-ROVER-02", props)
        rsc2 = props["V3-NBEST-KENLM-ROVER-02"]
        self.assertEqual(rsc2["parent_id"], "V3-NBEST-KENLM-ROVER-01")
        self.assertEqual(rsc2["tiers"], "CPU-HM,CPU")
        self.assertIs(rsc2["keep_warm"], False)

    def test_select_next_experiment_dispatches_cpu_rescore_alongside_flagship_and_backoffs(self) -> None:
        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_rescore")
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_rescore")
        rescore_spec = {item["exp_id"]: item for item in rg._seed_v6_catalog()}["V3-NBEST-KENLM-ROVER-01"]

        active_jobs = {
            "V3-ASR-ROOT-V6-M1-M2-M1-M1": {
                "account": "muhib",
                "session": "shobdo-v3-asr-flagship-tpu",
                "gpu": "V5E1",
                "lane": "tpu",
                "spec": {
                    "exp_id": "V3-ASR-ROOT-V6-M1-M2-M1-M1",
                    "track": "asr_flagship",
                    "hf_repo": "muhib-karim/shobdo-v3-asr",
                    "hf_subdir": "",
                },
            }
        }
        self.assertNotEqual(
            ar._repo_target_key(active_jobs["V3-ASR-ROOT-V6-M1-M2-M1-M1"]["spec"]),
            ar._repo_target_key(rescore_spec),
        )
        now = 1000.0
        choice = ar._select_next_experiment(
            [rescore_spec],
            active_jobs,
            account_counts={"muhib": 1, "karim": 0},
            backoff_until={"muhib": now + 600.0, "karim": now + 600.0},
            cpu_backoff_until={"muhib": 0.0, "karim": 0.0},
            tpu_backoff_until={"muhib": now + 600.0, "karim": now + 600.0},
            now_mono=now,
        )
        self.assertEqual(choice, (0, "muhib"))


class TestCommandCenterAndPaperTablesV35(unittest.TestCase):
    def test_build_command_center_html_has_four_svgs_and_no_em_dash(self) -> None:
        script = REPO_ROOT / "scripts" / "v3" / "build_command_center.py"
        mod = load_script_module(script, "shobdo_test_cmd_center_v35")
        html = mod.build_command_center_html()
        self.assertNotIn(EM_DASH, html)
        svg_count = len(re.findall(r"<svg\b", html, flags=re.IGNORECASE))
        self.assertGreaterEqual(svg_count, 4, f"Expected >= 4 inline SVGs, got {svg_count}")

        with tempfile.TemporaryDirectory() as tmp:
            out_html = Path(tmp) / "command_center.html"
            proc = subprocess.run(
                [sys.executable, str(script), "--out", str(out_html)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertTrue(out_html.is_file())
            written = out_html.read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, written)
            self.assertGreaterEqual(len(re.findall(r"<svg\b", written, flags=re.IGNORECASE)), 4)

    def test_build_paper_v35_tables_check_and_missing_json_fallback(self) -> None:
        script = REPO_ROOT / "scripts" / "v3" / "build_paper_v35_tables.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--check"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

        for rel in (
            "paper/generated/tables/tab_v35_sota.tex",
            "paper/generated/tables/tab_v35_tracks.tex",
            "paper/sections/08_shobdo_v35_flagship.tex",
            "scripts/v3/build_paper_v35_tables.py",
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, txt, f"Em-dash found in {rel}")
            if rel.endswith(".tex"):
                txt.encode("ascii")

        with tempfile.TemporaryDirectory() as tmp:
            empty_res = Path(tmp) / "empty_results"
            empty_out = Path(tmp) / "empty_tables"
            empty_res.mkdir()
            proc_empty = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--results-dir", str(empty_res),
                    "--out-dir", str(empty_out),
                    "--tsv-path", str(Path(tmp) / "missing.tsv"),
                    "--graph-path", str(Path(tmp) / "missing.json"),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc_empty.returncode, 0, proc_empty.stderr)
            self.assertTrue((empty_out / "tab_v35_sota.tex").is_file())
            self.assertTrue((empty_out / "tab_v35_tracks.tex").is_file())

    def test_v35_snapshot_deterministic_and_command_center_fallback(self) -> None:
        snap_path = REPO_ROOT / "results" / "telemetry" / "v35_snapshot.json"
        self.assertTrue(snap_path.is_file(), f"Missing committed snapshot {snap_path}")
        raw = snap_path.read_text(encoding="utf-8")
        self.assertNotIn(EM_DASH, raw)
        snap_obj = strict_json_loads(raw)
        assert_all_numbers_finite(snap_obj)
        self.assertLess(snap_path.stat().st_size, 40000)

        tbl_script = REPO_ROOT / "scripts" / "v3" / "build_paper_v35_tables.py"
        tbl_mod = load_script_module(tbl_script, "shobdo_test_tbl_snap_v35")
        rendered_tables = tbl_mod.render_all(
            None,
            REPO_ROOT / "autoresearch" / "v3_results.tsv",
            REPO_ROOT / "autoresearch" / "v3_graph.json",
            snapshot=snap_obj,
        )
        for fname, expected in rendered_tables.items():
            disk = (REPO_ROOT / "paper" / "generated" / "tables" / fname).read_text(encoding="utf-8")
            self.assertEqual(disk, expected, f"Snapshot render drift for {fname}")

        cc_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "build_command_center.py", "shobdo_test_cc_snap_v35")
        with tempfile.TemporaryDirectory() as tmp:
            html_snap = cc_mod.build_command_center_html(results_dir=Path(tmp))
            self.assertNotIn(EM_DASH, html_snap)
            self.assertIn("Shobdo Flagship 809M", html_snap)
            self.assertIn("tugstugi Whisper-Med", html_snap)
            self.assertIn("24.54%", html_snap)


class TestStaticSpaceBundleV35(unittest.TestCase):
    def test_validate_static_bundle_passes_strict_csp_dom(self) -> None:
        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "deploy_static_space.py", "shobdo_test_deploy_space_v35")
        bundle = mod.validate_static_bundle(REPO_ROOT / "hf_space_static")
        self.assertEqual(bundle["frontmatter"]["sdk"], "static")
        self.assertEqual(bundle["frontmatter"]["license"], "apache-2.0")
        self.assertGreater(bundle["total_bytes"], 0)


class TestShobdoV35CliAndServer(unittest.TestCase):
    def test_v35_cli_subcommands(self) -> None:
        lb = strict_json_loads(_run_cli("v3", "leaderboard", "--json"))
        assert_all_numbers_finite(lb)
        self.assertEqual(lb["status"], "ok")
        self.assertIn("track_bests", lb)
        self.assertIn("sota_comparison", lb)

        ea = strict_json_loads(_run_cli("v3", "error-anatomy", "--ref", "আমি বড় চাঁদ দেখি", "--hyp", "আমি বড় চাদ দেখি", "--json"))
        assert_all_numbers_finite(ea)
        self.assertEqual(ea["n_clips"], 1)
        self.assertGreaterEqual(ea["chandrabindu_drop_count"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = write_wav(Path(tmp) / "tiny.wav", sample_rate=16000, n_frames=3200, amplitude=900)
            casc = strict_json_loads(_run_cli("v3", "cascade", str(wav_path), "--dry-run", "--json"))
            assert_all_numbers_finite(casc)
            self.assertIn("tier_used", casc)
            self.assertIn("final_text", casc)

            stream = strict_json_loads(_run_cli("v3", "stream-sim", str(wav_path), "--dry-run", "--json"))
            assert_all_numbers_finite(stream)
            self.assertIsInstance(stream, dict)

    def test_v35_server_leaderboard_and_error_anatomy_routes(self) -> None:
        from shobdo.server import ShobdoBackend

        with server_ctx(ShobdoBackend()) as (_srv, base):
            lb_code, _, lb_raw = http_request(f"{base}/v3/leaderboard")
            lb_obj = strict_json_loads(lb_raw.decode("utf-8"))
            assert_all_numbers_finite(lb_obj)
            self.assertEqual(lb_code, 200)
            self.assertEqual(lb_obj["status"], "ok")
            self.assertIn("track_bests", lb_obj)

            ea_code, _, ea_raw = http_request(
                f"{base}/v3/asr/error-anatomy",
                method="POST",
                data=json.dumps({
                    "split_name": "smoke",
                    "pairs": [{"ref": "আমি বাংলা বলি", "hyp": "আমি বাংলা বলি"}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            ea_obj = strict_json_loads(ea_raw.decode("utf-8"))
            assert_all_numbers_finite(ea_obj)
            self.assertEqual((ea_code, ea_obj["split_name"], ea_obj["n_clips"], ea_obj["canonical_wer_pct"]), (200, "smoke", 1, 0.0))

            for bad_body in (
                b"{}",
                b'{"pairs": []}',
                b'{"pairs": [{"ref": 123, "hyp": "x"}]}',
                b'{"ref": "only_ref"}',
                b'{"split_name": "   ", "ref": "a", "hyp": "b"}',
            ):
                b_code, _, b_raw = http_request(
                    f"{base}/v3/asr/error-anatomy",
                    method="POST",
                    data=bad_body,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(b_code, 400, f"Expected 400 for {bad_body!r}, got {b_code}")
                self.assertIn("error", strict_json_loads(b_raw.decode("utf-8")))


class TestWatchdogV35Regressions(unittest.TestCase):
    def test_publish_v3_cards_resolve_hf_token(self) -> None:
        import os
        from unittest import mock

        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "publish_v3_cards.py", "shobdo_test_pub_tok_v35")
        with tempfile.TemporaryDirectory() as tmp:
            tok_file = Path(tmp) / "hf_token"
            tok_file.write_text("hf_from_file_123\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"SHOBDO_HF_TOKEN_FILE": str(tok_file)}, clear=True):
                self.assertEqual(mod._resolve_hf_token(), "hf_from_file_123")
            with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_env_456", "SHOBDO_HF_TOKEN_FILE": str(tok_file)}, clear=True):
                self.assertEqual(mod._resolve_hf_token(), "hf_env_456")

    def test_export_asr_mobile_full_mode_ignore_and_gen_config_sanitize(self) -> None:
        import types

        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "export_asr_mobile.py", "shobdo_test_exp_cfg_v35")
        self.assertIn("adapter_config.json", mod.FULL_MODE_EXTRA_IGNORE_PATTERNS)
        self.assertIn("adapter_model.safetensors", mod.FULL_MODE_EXTRA_IGNORE_PATTERNS)

        gen_cfg = types.SimpleNamespace(
            do_sample=False,
            temperature=1e-6,
            top_p=0.9,
            top_k=50,
            language="en",
            task="translate",
            forced_decoder_ids=[[1, 2]],
        )
        mod._sanitize_generation_config_for_save(gen_cfg)
        self.assertEqual(gen_cfg.language, "bn")
        self.assertEqual(gen_cfg.task, "transcribe")
        self.assertIsNone(gen_cfg.forced_decoder_ids)
        self.assertIsNone(gen_cfg.temperature)
        self.assertIsNone(gen_cfg.top_p)
        self.assertIsNone(gen_cfg.top_k)

    def test_autoresearch_v35_artifact_refresh_and_git_sync_targets(self) -> None:
        import os
        from unittest import mock

        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_v35_sync")
        calls: list[list[str]] = []
        with mock.patch.object(
            ar.subprocess,
            "run",
            side_effect=lambda cmd, **_kw: calls.append(list(cmd)) or subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
        ):
            ar._refresh_v35_artifacts_best_effort()
        self.assertEqual(len(calls), 2)
        self.assertTrue(any("build_paper_v35_tables.py" in part for part in calls[0]))
        self.assertIn("--refresh-snapshot", calls[0])
        self.assertTrue(any("build_command_center.py" in part for part in calls[1]))

        git_calls: list[list[str]] = []

        def _fake_git(cmd, **_kw):
            git_calls.append(list(cmd))
            if "status" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=" M autoresearch/v3_results.tsv\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with (
            mock.patch.dict(os.environ, {"GITHUB_TOKEN": "tok_test"}, clear=True),
            mock.patch.object(ar.subprocess, "run", side_effect=_fake_git),
        ):
            ar._sync_git_best_effort("V3-TEST-V35")
        add_cmd = git_calls[2]
        for req_path in (
            "results/telemetry/v35_snapshot.json",
            "paper/generated/tables/tab_v35_sota.tex",
            "paper/generated/tables/tab_v35_tracks.tex",
            "docs/shobdo_v35_command_center.html",
        ):
            self.assertIn(req_path, add_cmd, f"Missing {req_path} in git add command")

    def test_keep_refreshes_v35_snapshot_before_build_report(self) -> None:
        src = (REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py").read_text(encoding="utf-8")
        marker = 'if outcome["status"] == "KEEP":'
        start = src.index(marker)
        end = src.index("_sync_git_best_effort(eid)", start)
        block = src[start:end]
        idx_v35 = block.index("_refresh_v35_artifacts_best_effort()")
        idx_report = block.index("_refresh_report_best_effort()")
        self.assertLess(idx_v35, idx_report)


class TestWave4AggressiveExpansion(unittest.TestCase):
    def test_publish_v3_cards_resolve_hf_token_ignores_oserror(self) -> None:
        import os
        from unittest import mock

        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "publish_v3_cards.py", "shobdo_test_pub_oserr_v4")
        with (
            mock.patch.dict(os.environ, {"SHOBDO_HF_TOKEN_FILE": "/unreadable/token"}, clear=True),
            mock.patch.object(Path, "is_file", side_effect=PermissionError("denied")),
        ):
            self.assertIsNone(mod._resolve_hf_token())

    def test_train_ger_rescorer_v4_dry_run_corruption_and_guard(self) -> None:
        import random

        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_ger_rescorer_v4.py", "shobdo_test_ger_v4")
        rng = random.Random(42)
        clean = "আমি আজ বাড়ি যাচ্ছি চাঁদের আলোয়"
        noisy = mod.synthesize_bangla_asr_corruptions(clean, rng)
        self.assertTrue(noisy)
        self.assertNotEqual(noisy, clean)

        accepted_txt, ok = mod.apply_ger_guard("আমি আজ বারি যাচ্ছি", "আমি আজ বাড়ি যাচ্ছি")
        self.assertTrue(ok)
        self.assertEqual(accepted_txt, "আমি আজ বাড়ি যাচ্ছি")

        rej_hall, ok_hall = mod.apply_ger_guard("আমি বাংলা বলি", "hello world completely different english output")
        self.assertFalse(ok_hall)
        self.assertEqual(rej_hall, "আমি বাংলা বলি")

        rej_trunc, ok_trunc = mod.apply_ger_guard("আমি আজ বাংলাদেশের গ্রামে যাচ্ছি", "আমি")
        self.assertFalse(ok_trunc)
        self.assertEqual(rej_trunc, "আমি আজ বাংলাদেশের গ্রামে যাচ্ছি")

        with tempfile.TemporaryDirectory() as tmp:
            out_d = Path(tmp) / "ger_dry"
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "v3" / "train_ger_rescorer_v4.py"), "--dry-run", "--out-dir", str(out_d)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = strict_json_loads((out_d / "eval_metrics.json").read_text(encoding="utf-8"))
            assert_all_numbers_finite(payload)
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["track"], "asr_ger")

    def test_train_asr_and_pack_corpus_v4_flags(self) -> None:
        asr_src = (REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py").read_text(encoding="utf-8")
        for flag in ("--model-dropout", "--length-penalty", "--repetition-penalty", '"fleurs_r": 0.04'):
            self.assertIn(flag, asr_src)

        pack_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "pack_asr_corpus_v3.py", "shobdo_test_pack_v4")
        p_args = pack_mod.build_parser().parse_args(["--reuse-existing-eval", "--include-fleurs-r"])
        self.assertTrue(p_args.reuse_existing_eval)
        self.assertTrue(p_args.include_fleurs_r)
        pack_src = (REPO_ROOT / "scripts" / "v3" / "pack_asr_corpus_v3.py").read_text(encoding="utf-8")
        self.assertEqual(pack_src.count("ThreadPoolExecutor(max_workers=12)"), 2)

    def test_research_graph_wave4_frontier_and_clean_weights(self) -> None:
        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_v4")
        _ws, sw_ben10 = rg._wave4_clean_weights({"ben10_dialect_test": 72.0, "fleurs_bn_test": 21.0})
        self.assertIn("fleurs_train=0.06", sw_ben10)
        self.assertIn("ben10=0.22", sw_ben10)

        g = {
            "schema_version": 1,
            "nodes": {
                "V3-KENLM-5G-V2": {"exp_id": "V3-KENLM-5G-V2", "track": "asr_kenlm", "status": "KEEP"},
                "V3-MOB-V6-02": {"exp_id": "V3-MOB-V6-02", "track": "asr_mobile", "status": "KEEP"},
            },
            "edges": [],
            "pareto_frontier": [],
            "families": {},
        }
        props = {p["exp_id"]: p for p in rg.propose_next_experiments(g, active_ids=set(), pending_ids=set(), corpus_ready=True, kenlm_ready=True)}
        for req_id in (
            "V4-CORPUS-PACK-1000H",
            "V4-KENLM-5G-15M",
            "V4-MOB-SUB10-01",
            "V4-ASR-MED-FULL-01",
            "V4-ASR-LV3-R128-01",
            "V4-GER-QWEN06B-01",
        ):
            self.assertIn(req_id, props, f"Missing Wave-4 proposal {req_id}")

    def test_autoresearch_v4_ger_scoring_and_flags(self) -> None:
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_v4")
        self.assertIn("asr_ger", ar._DEDICATED_ARTIFACT_TRACKS)
        spec_ger = {"exp_id": "V4-GER-QWEN06B-01", "track": "asr_ger", "hf_repo": "muhib-karim/shobdo-v3-rescorer", "hf_subdir": "ger_qwen3_06b"}
        out = ar.evaluate_experiment_outcome(
            spec_ger,
            {"ger_composite_wer_pct": 18.5, "ger_wer_reduction_pp": 2.4, "raw_wer_pct": 20.9, "guard_accept_rate": 0.96, "step": 1500},
            None,
            None,
            rc=0,
        )
        self.assertEqual(out["status"], "KEEP")
        self.assertEqual(out["primary_metric"], "ger_composite_wer_pct")
        self.assertEqual(out["primary_val"], "18.50")

        ar_src = (REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py").read_text(encoding="utf-8")
        self.assertIn("--min-cu-reserve", ar_src)
        self.assertIn("--low-cu-alert", ar_src)
        self.assertIn("stale_after_crash", ar_src)

    def test_wave45_pack_corpus_gated_flags_and_guards(self) -> None:
        pack_src = (REPO_ROOT / "scripts" / "v3" / "pack_asr_corpus_v3.py").read_text(encoding="utf-8")
        self.assertIn("\nimport shutil\n", pack_src)
        self.assertIn('f.startswith("data/preview/")', pack_src)
        self.assertIn('"audio_filepath"', pack_src)
        self.assertIn("isTranscriptionAvailable", pack_src)
        self.assertEqual(pack_src.count("ThreadPoolExecutor(max_workers=12)"), 2)

        pack_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "pack_asr_corpus_v3.py", "shobdo_test_pack_w45")
        p_args = pack_mod.build_parser().parse_args([
            "--append-existing",
            "--max-kathbath", "100",
            "--max-indicvoices-r", "100",
            "--max-rasa", "100",
            "--max-vaani", "100",
            "--max-vaani-shards", "20",
            "--vaani-max-minutes", "15",
            "--max-bangla10k", "100",
        ])
        self.assertTrue(p_args.append_existing)
        self.assertEqual(p_args.max_kathbath, 100)
        self.assertEqual(p_args.max_vaani_shards, 20)
        self.assertEqual(p_args.vaani_max_minutes, 15.0)
        self.assertEqual(p_args.max_bangla10k, 100)

        with tempfile.TemporaryDirectory() as tmp:
            out_d = Path(tmp) / "pack_w45"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "v3" / "pack_asr_corpus_v3.py"),
                    "--dry-run",
                    "--append-existing",
                    "--max-kathbath", "100",
                    "--max-rasa", "100",
                    "--max-indicvoices-r", "100",
                    "--max-vaani", "100",
                    "--max-bangla10k", "100",
                    "--out-dir", str(out_d),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = strict_json_loads((out_d / "eval_metrics.json").read_text(encoding="utf-8"))
            assert_all_numbers_finite(payload)
            self.assertTrue(payload["dry_run"])

    def test_wave45_interleave_parquets_and_corpus_version_cache(self) -> None:
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_w45")
        inp = [
            "train/shard_0000.parquet",
            "train/shard_0001.parquet",
            "train/shard_0002.parquet",
            "train/shard_0003.parquet",
            "train/ext_kathbath_0000.parquet",
            "train/ext_kathbath_0001.parquet",
            "train/ext_rasa_0000.parquet",
            "train/ext_vaani_0000.parquet",
            "train/ext_indicvoices_r_0000.parquet",
        ]
        out = asr_mod._interleave_train_parquets(inp)
        self.assertEqual(sorted(out), sorted(inp))
        # First 5 entries must hit every source bucket (no source starved at end)
        first5_prefixes = set()
        for rel in out[:5]:
            stem = Path(rel).stem
            if stem.startswith("ext_"):
                parts = stem.split("_")
                first5_prefixes.add("_".join(parts[:-1]))
            else:
                first5_prefixes.add("shard")
        self.assertEqual(first5_prefixes, {"shard", "ext_indicvoices_r", "ext_kathbath", "ext_rasa", "ext_vaani"})

        asr_src = (REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py").read_text(encoding="utf-8")
        self.assertIn("corpus_version", asr_src)
        self.assertIn("_fetch_remote_corpus_version", asr_src)
        for src_k in ('"kathbath": 0.14', '"indicvoices_r": 0.14', '"rasa": 0.08', '"vaani": 0.14', '"bangla10k": 0.20'):
            self.assertIn(src_k, asr_src)

    def test_wave45_indic_conformer_bench_and_research_graph(self) -> None:
        from unittest import mock

        bench_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "bench_v3_baselines.py", "shobdo_test_bench_w45")
        b_args = bench_mod.parse_args(["--all-5-splits", "--skip-doc", "--no-upload"])
        self.assertTrue(b_args.all_5_splits)

        with tempfile.TemporaryDirectory() as tmp:
            wav_p = Path(tmp) / "u0.npy"
            wav_p.write_bytes(b"")
            eval_sets = {"fleurs_bn_test": [{"path": str(wav_p), "norm": "আমি বাড়ি যাচ্ছি", "dur": 1.0}]}

            def _fake_model(wav_t, lang, mode):
                self.assertEqual(lang, "bn")
                if mode == "rnnt":
                    raise RuntimeError("rnnt fallback test")
                return "আমি বাড়ি যাচ্ছি"

            fake_transformers = mock.MagicMock()
            fake_transformers.AutoModel.from_pretrained.return_value = _fake_model
            fake_jiwer = mock.MagicMock()
            fake_jiwer.wer.return_value = 0.0
            fake_jiwer.cer.return_value = 0.0
            fake_torch = mock.MagicMock()
            fake_torch.from_numpy.return_value.unsqueeze.return_value.float.return_value = "WAV"

            with (
                mock.patch.dict(
                    sys.modules,
                    {"transformers": fake_transformers, "jiwer": fake_jiwer, "torch": fake_torch, "huggingface_hub": mock.MagicMock()},
                ),
                mock.patch.object(bench_mod, "_load_pcm16", return_value=[0.0] * 16000),
            ):
                res = bench_mod.evaluate_asr_baseline(
                    "ai4bharat/indic-conformer-600m-multilingual",
                    eval_sets,
                    device="cpu",
                    dtype="float32",
                    batch_size=1,
                )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["dtype"], "onnx-fp32")
            self.assertEqual(res["metrics"]["fleurs_bn_test"]["wer_pct"], 0.0)
            self.assertEqual(res["metrics"]["fleurs_bn_test"]["n"], 1)

        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_w45")
        g_running = {
            "schema_version": 1,
            "nodes": {"V4-CORPUS-PACK-1000H": {"exp_id": "V4-CORPUS-PACK-1000H", "track": "asr_corpus", "status": "running"}},
            "edges": [],
            "pareto_frontier": [],
            "families": {},
        }
        p_running = {p["exp_id"]: p for p in rg.propose_next_experiments(g_running, active_ids={"V4-CORPUS-PACK-1000H"}, pending_ids=set(), corpus_ready=True, kenlm_ready=True)}
        self.assertNotIn("V4-CORPUS-GATED-1500H", p_running)
        self.assertIn("V4-SOTA-INDIC-CONFORMER-01", p_running)

        g_done = {
            "schema_version": 1,
            "nodes": {"V4-CORPUS-PACK-1000H": {"exp_id": "V4-CORPUS-PACK-1000H", "track": "asr_corpus", "status": "KEEP"}},
            "edges": [],
            "pareto_frontier": [],
            "families": {},
        }
        p_done = {p["exp_id"]: p for p in rg.propose_next_experiments(g_done, active_ids=set(), pending_ids=set(), corpus_ready=True, kenlm_ready=True)}
        self.assertIn("V4-CORPUS-GATED-1500H", p_done)
        self.assertIn("--append-existing", p_done["V4-CORPUS-GATED-1500H"]["args"])
        self.assertIn("--max-bangla10k", p_done["V4-CORPUS-GATED-1500H"]["args"])
        self.assertIn("V4-SOTA-INDIC-CONFORMER-01", p_done)


class TestV35ProductionResearchStudioWow(unittest.TestCase):
    def test_dictation_repo_resolution_and_onnx_fail_closed(self) -> None:
        from unittest import mock

        from shobdo_v3.dictation import DICTATION_TIERS, OfflineDictationPipeline

        self.assertIn("flagship-ct2-int8", DICTATION_TIERS)
        self.assertEqual(OfflineDictationPipeline(tier="flagship-q5_0").repo_id, "muhib-karim/shobdo-v3-asr")
        self.assertEqual(OfflineDictationPipeline(tier="flagship-ct2-int8").repo_id, "muhib-karim/shobdo-v3-asr")
        self.assertEqual(OfflineDictationPipeline(tier="w2vbert-onnx").repo_id, "muhib-karim/shobdo-v3-asr-ctc")

        pipe = OfflineDictationPipeline(tier="w2vbert-onnx")
        fake_ort = mock.MagicMock()
        with (
            mock.patch.dict(sys.modules, {"transformers": None, "onnxruntime": fake_ort, "numpy": mock.MagicMock()}),
            mock.patch.object(pipe, "_resolve_onnx_ctc_dir", return_value=(Path("/tmp"), Path("/tmp/fake.onnx"))),
            mock.patch("shobdo_v3._audio.load_audio_float32", return_value=([0.0] * 16000, 16000)),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                pipe._run_onnx_ctc(Path("fake.wav"), model_path=Path("fake.onnx"), expected_sha256=None)
            self.assertIn("transformers", str(ctx.exception).lower())

    def test_streaming_dictator_advances_past_2500ms_without_freezing(self) -> None:
        import math
        import struct

        from shobdo_v3.streaming import StreamingBanglaDictator

        calls = {"n": 0}
        phrases = [
            "আমি বাংলায়",
            "বাংলায় গান গাই",
            "গান গাই প্রতিদিন",
            "প্রতিদিন সকালে অফিসে",
            "সকালে অফিসে যাই",
            "অফিসে যাই এখন",
        ]

        def _fake_decoder(_pcm: bytes, _sr: int) -> str:
            idx = min(calls["n"] // 2, len(phrases) - 1)
            calls["n"] += 1
            return phrases[idx]

        sd = StreamingBanglaDictator(window_ms=2500, decoder_fn=_fake_decoder)
        n_samp = 8000  # 500 ms at 16 kHz
        speech = struct.pack(
            f"<{n_samp}h",
            *[int(0.25 * 32767.0 * math.sin(2.0 * math.pi * 220.0 * i / 16000.0)) for i in range(n_samp)],
        )
        ev = {}
        for _ in range(10):  # 5.0 s > 2.5 s window
            ev = sd.feed_pcm16(speech, sr=16000)
        fin = sd.flush()
        self.assertTrue(len(fin["display_text"].split()) >= 2, f"unexpectedly froze: {fin}")
        self.assertTrue(ev["rms"] > 0.0)

    def test_statistics_9class_anatomy_and_cli_eval_score(self) -> None:
        from bench.statistics import corpus_paired_bootstrap_ci, mapsswe_test, mcnemar_exact_test
        from shobdo_v3.error_anatomy import analyze_bangla_asr_errors

        ci = corpus_paired_bootstrap_ci([2, 1, 0, 3], [5, 5, 5, 5], [3, 2, 1, 3], [5, 5, 5, 5], n_resamples=300, seed=7)
        assert_all_numbers_finite(ci)
        self.assertLess(ci["diff_pct"], 0.0)
        self.assertGreaterEqual(ci["p_value"], 0.0)
        self.assertLessEqual(ci["p_value"], 1.0)

        mc = mcnemar_exact_test([True, True, False, True], [False, True, False, False])
        assert_all_numbers_finite(mc)
        self.assertEqual((mc["b"], mc["c"]), (2, 0))

        mp = mapsswe_test([1, 2, 1, 2], [3, 3, 2, 3])
        assert_all_numbers_finite(mp)
        self.assertLess(mp["z_score"], 0.0)

        rep = analyze_bangla_asr_errors([("অফিস শান্তি ডাক্তার", "অফিস সান্তি ডক্তার")])
        assert_all_numbers_finite(rep)
        for key in (
            "sibilant_confusion_rate",
            "matra_error_rate",
            "aspiration_voicing_rate",
            "retroflex_dental_rate",
            "bangla_loanword_wer_pct",
        ):
            self.assertIn(key, rep)
        self.assertGreater(rep["sibilant_confusion_rate"], 0.0)
        self.assertGreater(rep["matra_error_rate"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            ev_dir = Path(tmp) / "eval"
            ev_dir.mkdir()
            for sp in ("fleurs_bn_test", "subakko_bd_test", "subakko_noisy_5db", "ben10_dialect_test", "commonvoice_bn_test"):
                (ev_dir / f"{sp}.jsonl").write_text(
                    json.dumps({"id": f"{sp}_0", "text": "আমি বাংলায় গান গাই", "dur": 1.5}, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            preds_p = Path(tmp) / "preds.jsonl"
            ev_out = strict_json_loads(
                _run_cli(
                    "v3", "eval",
                    "--model", "dry-model",
                    "--backend", "dry-run",
                    "--local-eval-dir", str(ev_dir),
                    "--save-preds", str(preds_p),
                    "--bootstrap", "100",
                    "--json",
                )
            )
            assert_all_numbers_finite(ev_out)
            self.assertTrue(ev_out["dry_run"] and ev_out["n_utterances"] == 5 and preds_p.is_file())

            # Replace hyp with good predictions and score with --baseline + --latex
            base_p = Path(tmp) / "base.jsonl"
            preds_p.write_text(
                json.dumps({"id": "0", "split": "fleurs_bn_test", "ref": "আমি বাড়ি যাচ্ছি", "hyp": "আমি বাড়ি যাচ্ছি"}, ensure_ascii=False) + "\n"
                + json.dumps({"id": "1", "split": "fleurs_bn_test", "ref": "ডাক্তার শান্তি অফিস", "hyp": "ডাক্তার সান্তি অফিস"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            base_p.write_text(
                json.dumps({"id": "0", "split": "fleurs_bn_test", "ref": "আমি বাড়ি যাচ্ছি", "hyp": "আমি বারি জাই"}, ensure_ascii=False) + "\n"
                + json.dumps({"id": "1", "split": "fleurs_bn_test", "ref": "ডাক্তার শান্তি অফিস", "hyp": "ডক্তার সান্তি অফিষ"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            sc_j = strict_json_loads(_run_cli("v3", "score", "--preds", str(preds_p), "--baseline", str(base_p), "--bootstrap", "100", "--json"))
            assert_all_numbers_finite(sc_j)
            self.assertIsInstance(sc_j["paired"], dict)
            sc_tex = _run_cli("v3", "score", "--preds", str(preds_p), "--baseline", str(base_p), "--bootstrap", "100", "--latex")
            self.assertIn(r"\begin{tabular}", sc_tex)

    def test_hero_svg_filters_export_artifacts_and_space_dgda_334_parity(self) -> None:
        from scripts.reporting.charts.artistic import _load_v3_banner_stats, render_v3_bangla_hero_svg
        from shobdo_v3.pharma_bd import BD_MEDICINES

        st = _load_v3_banner_stats(REPO_ROOT)
        svg_txt = render_v3_bangla_hero_svg({})
        self.assertNotIn("5.00%", svg_txt)
        self.assertNotIn("\u2014", svg_txt)
        mob_subak = float(st["mob_subak_wer"])
        self.assertGreater(mob_subak, 0.0)
        self.assertLessEqual(mob_subak, 16.66)
        self.assertIn(f"{mob_subak:.2f}%", svg_txt)

        app_js = (REPO_ROOT / "hf_space_static" / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("\u2014", app_js)
        m = re.search(r"const BD_MEDICINES = \[(.*?)\];", app_js, flags=re.S)
        self.assertIsNotNone(m, "BD_MEDICINES array not found in hf_space_static/app.js")
        n_entries = len(re.findall(r"brand:\s*[\"']", m.group(1)))
        self.assertEqual(n_entries, len(BD_MEDICINES))

    def test_v3_banner_stats_selects_best_history_over_degraded_latest(self) -> None:
        from scripts.reporting.charts.artistic import _load_v3_banner_stats

        with tempfile.TemporaryDirectory() as td:
            tmp_root = Path(td)
            (tmp_root / "autoresearch").mkdir(parents=True)
            (tmp_root / "results" / "telemetry").mkdir(parents=True)
            (tmp_root / "data").mkdir(parents=True)
            (tmp_root / "autoresearch" / "v3_results.tsv").write_text(
                "exp_id\ttrack\thf_repo\thf_subdir\tcommit\tgpu\tstep_or_epoch\tprimary_metric\tprimary_val\tsecondary_summary\tstatus\thypothesis\n"
                "V4-ENS-EVAL-03\tasr_ensemble\tmuhib-karim/shobdo-v3-asr\troot\t7f1244e\tL4\tstep_1\tasr_composite_wer_pct\t29.85\tfleurs=20.66;subak=19.98;noisy=33.23;ben10=70.93;cv=25.99\tKEEP\tensemble\n"
                "V5-MOB-1300H-PUSH\tasr_mobile\tmuhib-karim/shobdo-v3-asr-mobile\troot\t9120a51\tL4\tstep_9600\tmobile_composite_wer_pct\t17.16\tfleurs=19.86;subak=14.47;noisy=31.77;ben10=72.11\tKEEP\tmobile\n",
                encoding="utf-8",
            )
            (tmp_root / "data" / "provenance_registry.json").write_text(json.dumps({"entries": [{"id": "x"}]}), encoding="utf-8")
            mob_best = {
                "fleurs_bn_test": {"wer_pct": 19.86, "cer_pct": 6.2},
                "subakko_bd_test": {"wer_pct": 14.47, "cer_pct": 4.51},
                "subakko_noisy_5db": {"wer_pct": 31.77, "cer_pct": 12.1},
                "ben10_dialect_test": {"wer_pct": 72.11, "cer_pct": 44.0},
                "commonvoice_bn_test": {"wer_pct": 24.32, "cer_pct": 6.8},
            }
            mob_deg = {
                "fleurs_bn_test": {"wer_pct": 22.46, "cer_pct": 6.8},
                "subakko_bd_test": {"wer_pct": 18.12, "cer_pct": 5.76},
                "subakko_noisy_5db": {"wer_pct": 36.91, "cer_pct": 14.33},
                "ben10_dialect_test": {"wer_pct": 76.53, "cer_pct": 46.45},
                "commonvoice_bn_test": {"wer_pct": 28.81, "cer_pct": 8.31},
            }
            flag_best = {
                "fleurs_bn_test": {"wer_pct": 24.54, "cer_pct": 7.63},
                "subakko_bd_test": {"wer_pct": 21.76, "cer_pct": 6.18},
                "subakko_noisy_5db": {"wer_pct": 37.23, "cer_pct": 15.0},
                "ben10_dialect_test": {"wer_pct": 73.31, "cer_pct": 43.78},
                "commonvoice_bn_test": {"wer_pct": 31.84, "cer_pct": 9.1},
            }
            flag_lat = {
                "fleurs_bn_test": {"wer_pct": 24.64, "cer_pct": 7.7},
                "subakko_bd_test": {"wer_pct": 21.71, "cer_pct": 6.17},
                "subakko_noisy_5db": {"wer_pct": 37.19, "cer_pct": 14.9},
                "ben10_dialect_test": {"wer_pct": 73.56, "cer_pct": 43.9},
                "commonvoice_bn_test": {"wer_pct": 32.05, "cer_pct": 9.2},
            }
            snap = {
                "files": {
                    "asr_mobile/eval_metrics.json": {
                        "history": [{"step": 9600, "metrics": mob_best}, {"step": 10493, "metrics": mob_deg}],
                        "latest": {"step": 10493, "metrics": mob_deg},
                    },
                    "v3-asr-root-v6-m1-m2-m1/eval_metrics.json": {
                        "history": [{"step": 2400, "metrics": flag_best}, {"step": 2544, "metrics": flag_lat}],
                        "latest": {"step": 2544, "metrics": flag_lat},
                    },
                }
            }
            (tmp_root / "results" / "telemetry" / "v35_snapshot.json").write_text(json.dumps(snap), encoding="utf-8")
            st = _load_v3_banner_stats(tmp_root)
            self.assertEqual(st["mob_step"], 9600)
            self.assertEqual(st["mob_subak_wer"], 14.47)
            self.assertEqual(st["asr_step"], 2400)

    def test_server_v3_openai_routing_and_mcp_v3_tools(self) -> None:
        import wave

        from shobdo.mcp_server import ShobdoMCPServer
        from shobdo.serve import ShobdoBackend

        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 1600)
        tiny_wav = wav_buf.getvalue()

        with server_ctx(ShobdoBackend()) as (_srv, base):
            # OpenAI /v1/audio/transcriptions routes shobdo-v3* even when v2 ear is unloaded
            code, _h, raw = http_request(
                f"{base}/v1/audio/transcriptions?model=shobdo-v3-asr-mobile&dry_run=true",
                method="POST",
                data=tiny_wav,
                headers={"Content-Type": "audio/wav"},
            )
            self.assertEqual(code, 200)
            self.assertIn("text", strict_json_loads(raw.decode("utf-8")))

            code_d, _h, raw_d = http_request(
                f"{base}/v3/audio/dictate?dry_run=true",
                method="POST",
                data=tiny_wav,
                headers={"Content-Type": "audio/wav"},
            )
            self.assertEqual(code_d, 200)
            self.assertIn("text", strict_json_loads(raw_d.decode("utf-8")))

        mcp = ShobdoMCPServer()
        resp = mcp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        names = {t["name"] for t in resp["result"]["tools"]}
        self.assertTrue({"shobdo_v3_dictate", "shobdo_v3_ground_medicine", "shobdo_v3_explain_prescription", "shobdo_v3_error_anatomy"} <= names)


class TestWatchdogReliabilityV35(unittest.TestCase):
    def test_sync_git_best_effort_stages_all_v35_paper_tables(self) -> None:
        ar_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_git_tables_v35")
        seen_cmds: list[list[str]] = []

        def _fake_git(cmd, **_kw):
            seen_cmds.append(list(cmd))
            if "status" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=" M paper/generated/tables/v35_macros.tex\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with (
            mock.patch.dict(os.environ, {"GITHUB_TOKEN": "tok_test"}, clear=True),
            mock.patch.object(ar_mod.subprocess, "run", side_effect=_fake_git),
        ):
            ar_mod._sync_git_best_effort("V3-TEST-ALL-TABLES")

        self.assertEqual(len(seen_cmds), 5)
        add_cmd = seen_cmds[2]
        for expected in (
            "paper/generated/tables/tab_v35_sota.tex",
            "paper/generated/tables/tab_v35_tracks.tex",
            "paper/generated/tables/tab_v35_ablations.tex",
            "paper/generated/tables/v35_macros.tex",
            "results/telemetry/v35_snapshot.json",
            "docs/shobdo_v35_command_center.html",
        ):
            self.assertIn(expected, add_cmd)

    def test_is_export_stale_against_graph_handles_pending_crash_and_newer_keep(self) -> None:
        ar_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_exp_stale_v35")
        old_hub = {"generated_at_utc": "2026-12-18T03:38:49Z", "artifacts": [{"format": "ggml"}]}
        fresh_hub = {"generated_at_utc": "2026-12-19T12:00:00Z", "artifacts": [{"format": "ggml"}]}

        g_pending = {
            "nodes": {
                "V3-EXP-MOB": {"exp_id": "V3-EXP-MOB", "status": "pending", "is_export": True, "updated_at_utc": "2026-12-19T09:29:22Z"},
            }
        }
        self.assertTrue(ar_mod._is_export_stale_against_graph(g_pending, exp_id="V3-EXP-MOB", tracks=("asr_mobile",), hub_exp=old_hub))
        self.assertFalse(ar_mod._is_export_stale_against_graph(g_pending, exp_id="V3-EXP-MOB", tracks=("asr_mobile",), hub_exp=fresh_hub))

        g_crash = {
            "nodes": {
                "V3-EXP-MOB": {"exp_id": "V3-EXP-MOB", "status": "CRASH", "is_export": True, "updated_at_utc": "2026-12-19T08:15:00Z"},
            }
        }
        self.assertTrue(ar_mod._is_export_stale_against_graph(g_crash, exp_id="V3-EXP-MOB", tracks=("asr_mobile",), hub_exp=old_hub))

        g_newer_keep = {
            "nodes": {
                "V3-EXP-MOB": {"exp_id": "V3-EXP-MOB", "status": "KEEP", "is_export": True, "updated_at_utc": "2026-12-18T03:38:50Z"},
                "V3-MOB-V6-02": {"exp_id": "V3-MOB-V6-02", "track": "asr_mobile", "status": "KEEP", "updated_at_utc": "2026-12-19T08:08:06Z"},
            }
        }
        self.assertTrue(ar_mod._is_export_stale_against_graph(g_newer_keep, exp_id="V3-EXP-MOB", tracks=("asr_mobile",), hub_exp=old_hub))
        self.assertFalse(ar_mod._is_export_stale_against_graph(g_newer_keep, exp_id="V3-EXP-MOB", tracks=("asr_mobile",), hub_exp=fresh_hub))

    def test_packer_upload_batch_shards_and_graph_retry_unlocks_gated_corpus(self) -> None:
        pack_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "pack_asr_corpus_v3.py", "shobdo_test_pack_batch_v35")
        self.assertEqual(pack_mod.build_parser().parse_args([]).upload_batch_shards, 16)
        with tempfile.TemporaryDirectory() as tmp:
            rc = pack_mod.main(["--dry-run", "--out-dir", str(Path(tmp) / "pack_dry")])
            self.assertEqual(rc, 0)
            self.assertTrue((Path(tmp) / "pack_dry" / "eval_metrics.json").is_file())

        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_pack_retry_v35")
        g_crash = {
            "nodes": {"V4-CORPUS-PACK-1000H": {"exp_id": "V4-CORPUS-PACK-1000H", "track": "asr_corpus", "status": "CRASH"}},
            "families": {},
            "edges": [],
            "pareto_frontier": [],
        }
        props_crash = rg.propose_next_experiments(g_crash, active_ids=set(), pending_ids=set(), corpus_ready=True, kenlm_ready=True)
        by_id_crash = {p["exp_id"]: p for p in props_crash}
        self.assertIn("V4-CORPUS-PACK-1000H-02", by_id_crash)
        self.assertIn("--upload-batch-shards", by_id_crash["V4-CORPUS-PACK-1000H-02"]["args"])
        self.assertEqual(by_id_crash["V4-CORPUS-PACK-1000H-02"]["parent_id"], "V4-CORPUS-PACK-1000H")
        self.assertNotIn("V4-CORPUS-GATED-1500H", by_id_crash)

        g_retry_keep = {
            "nodes": {
                "V4-CORPUS-PACK-1000H": {"exp_id": "V4-CORPUS-PACK-1000H", "track": "asr_corpus", "status": "CRASH"},
                "V4-CORPUS-PACK-1000H-02": {"exp_id": "V4-CORPUS-PACK-1000H-02", "track": "asr_corpus", "status": "KEEP"},
            },
            "families": {},
            "edges": [],
            "pareto_frontier": [],
        }
        props_keep = rg.propose_next_experiments(g_retry_keep, active_ids=set(), pending_ids=set(), corpus_ready=True, kenlm_ready=True)
        by_id_keep = {p["exp_id"]: p for p in props_keep}
        self.assertIn("V4-CORPUS-GATED-1500H", by_id_keep)
        self.assertEqual(by_id_keep["V4-CORPUS-GATED-1500H"]["parent_id"], "V4-CORPUS-PACK-1000H-02")

    def test_should_repropose_dag_when_cpu_lane_empty_or_job_finished(self) -> None:
        ar_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_repropose_v35")
        gpu_queue = [{"exp_id": f"GPU-{i}", "track": "asr_flagship", "tiers": "H100,L4,T4"} for i in range(10)]
        self.assertTrue(
            ar_mod._should_repropose_dag(
                queue=gpu_queue,
                finished_any=False,
                corpus_ready=True,
                kenlm_ready=True,
                active_ids=set(),
                infra_crash_retries={},
            )
        )
        cpu_item = {"exp_id": "V4-NBEST-KENLM-ROVER-03", "track": "asr_rescore", "tiers": "CPU-HM,CPU"}
        mixed_queue = [*gpu_queue, cpu_item]
        self.assertTrue(
            ar_mod._should_repropose_dag(
                queue=mixed_queue,
                finished_any=True,
                corpus_ready=True,
                kenlm_ready=True,
                active_ids=set(),
                infra_crash_retries={},
            )
        )
        self.assertFalse(
            ar_mod._should_repropose_dag(
                queue=mixed_queue,
                finished_any=False,
                corpus_ready=True,
                kenlm_ready=True,
                active_ids=set(),
                infra_crash_retries={},
            )
        )

    def test_launch_v3_job_unlinks_stale_rc_and_metrics_on_retry(self) -> None:
        src = (REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py").read_text(encoding="utf-8")
        marker = "if not _already:\\n"
        idx = src.index(marker)
        snippet = src[idx : idx + 320]
        self.assertIn("/content/v3_run.rc", snippet)
        self.assertIn("/content/v3_out/eval_metrics.json", snippet)
        self.assertIn("unlink(missing_ok=True)", snippet)

    def test_unique_session_allocation_and_carry_forward_highest_pid(self) -> None:
        ar_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_sess_v5")
        active = {
            "V3-W2VBERT-01-M3-M11": {"account": "muhib", "session": "shobdo-v3-asr-qwen3"},
            "V3-EXTRA": {"account": "muhib", "session": "shobdo-v3-asr-qwen3-2"},
        }
        self.assertEqual(
            ar_mod._allocate_unique_session_name("shobdo-v3-asr-qwen3", "muhib", active, {}, {}),
            "shobdo-v3-asr-qwen3-3",
        )
        self.assertEqual(
            ar_mod._allocate_unique_session_name("shobdo-v3-asr-qwen3", "karim", active, {}, {}),
            "shobdo-v3-asr-qwen3",
        )
        with tempfile.TemporaryDirectory() as tmp:
            st_p = Path(tmp) / "state.json"
            tsv_p = Path(tmp) / "results.tsv"
            st_p.write_text(
                json.dumps({
                    "experiments_completed": 65,
                    "active": {
                        "V3-W2VBERT-01-M3-M11": {"account": "muhib", "session": "shobdo-v3-asr-qwen3", "pid": 2449827},
                        "V3-QWEN3-ASR-17B-01-M5-M1": {"account": "muhib", "session": "shobdo-v3-asr-qwen3", "pid": 2476557},
                    },
                }),
                encoding="utf-8",
            )
            _c, _tb, _ex, prev_by_sess = ar_mod._carry_forward_state(adopt_active=True, state_path=st_p, tsv_path=tsv_p)
            self.assertEqual(prev_by_sess["shobdo-v3-asr-qwen3"], "V3-QWEN3-ASR-17B-01-M5-M1")

        self.assertLess(ar_mod._queue_priority_key({"exp_id": "V3-EXP-MOB"}), ar_mod._queue_priority_key({"exp_id": "V5-MOB-1300H-PUSH"}))
        self.assertLess(ar_mod._queue_priority_key({"exp_id": "V5-MOB-1300H-PUSH"}), ar_mod._queue_priority_key({"exp_id": "V4-GER-QWEN06B-01"}))
        self.assertEqual(ar_mod._queue_priority_key({"exp_id": "V4-MOB-SUB10-01"}), ar_mod._queue_priority_key({"exp_id": "V5-MOB-1300H-PUSH"}))
        self.assertLess(ar_mod._queue_priority_key({"exp_id": "V4-GER-QWEN06B-01"}), ar_mod._queue_priority_key({"exp_id": "V3-ASR-MED-02"}))

    def test_tpu_intermediate_eval_beams_and_ensemble_cpp_kenlm_fallback(self) -> None:
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_beams_v5")
        self.assertEqual(asr_mod._effective_eval_beams(4, backend="tpu", is_final_eval=False), 2)
        self.assertEqual(asr_mod._effective_eval_beams(4, backend="tpu", is_final_eval=True), 4)
        self.assertEqual(asr_mod._effective_eval_beams(4, backend="cuda", is_final_eval=False), 4)

        soup_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py", "shobdo_test_soup_klm_v5")
        rescore_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "rescore_nbest_v3.py", "shobdo_test_rescore_klm_v5")
        with tempfile.TemporaryDirectory() as tmp:
            klm_p = Path(tmp) / "bangla_5gram.klm"
            klm_p.write_bytes(b"fake")
            fake_q = mock.MagicMock()
            fake_q.score = mock.MagicMock(return_value=-4.2)
            orig_import = __import__

            def _block_kenlm(name, *a, **kw):
                if name == "kenlm":
                    raise ImportError("no kenlm wheel on py313")
                return orig_import(name, *a, **kw)

            with (
                mock.patch("builtins.__import__", side_effect=_block_kenlm),
                mock.patch.dict(sys.modules, {"scripts.v3.rescore_nbest_v3": rescore_mod}),
                mock.patch.object(rescore_mod, "_ensure_kenlm_query_binary", return_value=Path("/usr/bin/query")),
                mock.patch.object(rescore_mod, "_KenLMQueryScorer", return_value=fake_q),
            ):
                fn, q_obj, mode = soup_mod._build_ensemble_kenlm_scorer(klm_p, Path(tmp))
            self.assertEqual(mode, "cpp_query")
            self.assertIs(q_obj, fake_q)
            self.assertEqual(fn("বাংলা"), -4.2)

    def test_wave5_1300h_frontier_and_soup03_ens03_proposals(self) -> None:
        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_v5")
        g = {
            "schema_version": 1,
            "nodes": {
                "V4-CORPUS-PACK-1000H": {"exp_id": "V4-CORPUS-PACK-1000H", "track": "asr_corpus", "status": "KEEP"},
                "V4-CORPUS-GATED-1500H": {"exp_id": "V4-CORPUS-GATED-1500H", "track": "asr_corpus", "status": "KEEP"},
                "V4-ASR-MED-FULL-01": {"exp_id": "V4-ASR-MED-FULL-01", "track": "asr_medium", "status": "KEEP"},
                "V4-KENLM-5G-15M": {"exp_id": "V4-KENLM-5G-15M", "track": "asr_kenlm", "status": "KEEP"},
                "V3-ASR-ROOT-V6": {"exp_id": "V3-ASR-ROOT-V6", "track": "asr_flagship", "status": "KEEP"},
                "V3-ASR-FULL-02": {"exp_id": "V3-ASR-FULL-02", "track": "asr_full", "status": "KEEP"},
                "V3-MOB-V6-02": {"exp_id": "V3-MOB-V6-02", "track": "asr_mobile", "status": "KEEP"},
                "V3-SOUP-02": {"exp_id": "V3-SOUP-02", "track": "asr_soup", "status": "DISCARD"},
                "V3-ENS-EVAL-02": {"exp_id": "V3-ENS-EVAL-02", "track": "asr_ensemble", "status": "DISCARD"},
            },
            "edges": [],
            "pareto_frontier": [],
            "families": {},
        }
        props = {p["exp_id"]: p for p in rg.propose_next_experiments(g, active_ids=set(), pending_ids=set(), corpus_ready=True, kenlm_ready=True)}
        for req_id in (
            "V5-MOB-1300H-PUSH",
            "V5-QWEN3-17B-1300H-R64",
            "V5-MED-FULL-1300H-CONT",
            "V5-TURBO-FULL-1300H",
            "V5-W2VBERT-1300H-KENLM15M",
            "V3-SOUP-03",
            "V4-ENS-EVAL-03",
        ):
            self.assertIn(req_id, props, f"Missing Wave-5/recovery proposal {req_id}")

    def test_w2vbert_rogue_adapter_strip_and_step0_overwrite_guard(self) -> None:
        w2v_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_w2vbert_ctc_v3.py", "shobdo_test_w2v_guard")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            keep_files = ("config.json", "model.safetensors", "vocab.json")
            rogue_files = (
                "adapter_config.json",
                "adapter_model.safetensors",
                "merges.txt",
                "normalizer.json",
                "tokenizer.json",
            )
            for fn in keep_files + rogue_files:
                (ckpt / fn).write_text("{}", encoding="utf-8")
            removed = w2v_mod._strip_rogue_adapter_files(ckpt)
            self.assertEqual(sorted(removed), sorted(rogue_files))
            for fn in keep_files:
                self.assertTrue((ckpt / fn).is_file())
            for fn in rogue_files:
                self.assertFalse((ckpt / fn).exists())

        self.assertFalse(w2v_mod._should_upload_step0_metrics(resumed_step=0, fresh=False, remote_had_metrics=True))
        self.assertTrue(w2v_mod._should_upload_step0_metrics(resumed_step=0, fresh=False, remote_had_metrics=False))
        self.assertTrue(w2v_mod._should_upload_step0_metrics(resumed_step=0, fresh=True, remote_had_metrics=True))
        self.assertFalse(w2v_mod._should_upload_step0_metrics(resumed_step=500, fresh=False, remote_had_metrics=False))
        self.assertFalse(w2v_mod._should_upload_step0_metrics(resumed_step=500, fresh=True, remote_had_metrics=False))

    def test_ensemble_greedy_accuracy_weighted_rover_never_regresses(self) -> None:
        soup_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py", "shobdo_test_soup_rover_sel")
        splits = (
            "fleurs_bn_test",
            "subakko_bd_test",
            "subakko_noisy_5db",
            "ben10_dialect_test",
            "commonvoice_bn_test",
        )
        refs = [
            "আজ ঢাকায় বৃষ্টি হচ্ছে",
            "বাংলাদেশ আমার প্রিয় দেশ",
            "সকালে সূর্য পূর্ব দিকে উঠে",
        ]
        eval_sets = {sp: [{"norm": r} for r in refs] for sp in splits}

        def _fake_wer(r_list: list[str], h_list: list[str]) -> float:
            errs = 0
            tot = 0
            for r, h in zip(r_list, h_list):
                rw, hw = r.split(), h.split()
                tot += max(1, len(rw))
                errs += abs(len(rw) - len(hw)) + sum(1 for a, b in zip(rw, hw) if a != b)
            return float(errs) / float(max(1, tot))

        fake_jiwer = types.ModuleType("jiwer")
        fake_jiwer.wer = _fake_wer
        fake_jiwer.cer = _fake_wer

        hyps_all = {
            "strong_a": {sp: ["আজ ঢাকায় ভুল হচ্ছে", refs[1], refs[2]] for sp in splits},
            "strong_b": {sp: [refs[0], "বাংলাদেশ আমার ভুল দেশ", refs[2]] for sp in splits},
            "strong_c": {sp: [refs[0], refs[1], "সকালে সূর্য ভুল উঠে"] for sp in splits},
            "weak_noisy": {sp: ["ক খ গ ঘ", "চ ছ জ ঝ", "ট ঠ ড ঢ"] for sp in splits},
        }
        with mock.patch.dict(sys.modules, {"jiwer": fake_jiwer}):
            res = soup_mod._select_best_rover_ensemble(
                hyps_all,
                eval_sets,
                {"strong_a": 1.0, "strong_b": 1.0, "strong_c": 1.0, "weak_noisy": 9.9},
            )
        self.assertLess(res["effective_weights"]["weak_noisy"], res["effective_weights"]["strong_a"])
        best_single = min(v["composite_wer_pct"] for v in res["per_system"].values())
        self.assertLessEqual(res["composite_wer_pct"], best_single)
        self.assertEqual(res["composite_wer_pct"], 0.0)

        hyps_harm = {
            "strong_only": {sp: list(refs) for sp in splits},
            "weak_noisy": {sp: ["ক খ গ ঘ", "চ ছ জ ঝ", "ট ঠ ড ঢ"] for sp in splits},
        }
        with mock.patch.dict(sys.modules, {"jiwer": fake_jiwer}):
            res2 = soup_mod._select_best_rover_ensemble(
                hyps_harm,
                eval_sets,
                {"strong_only": 0.1, "weak_noisy": 10.0},
            )
        self.assertLessEqual(res2["composite_wer_pct"], res2["per_system"]["strong_only"]["composite_wer_pct"])
        self.assertEqual(res2["composite_wer_pct"], 0.0)

    def test_train_asr_l4_small_full_ft_batch_and_oom_fail_fast(self) -> None:
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_l4_oom")
        cfg = asr_mod._compute_asr_batch_config("openai/whisper-small", 23.7, True)
        self.assertEqual((cfg["train_bs"], cfg["grad_accum"], cfg["use_grad_ckpt"]), (8, 4, True))
        asr_src = (REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py").read_text(encoding="utf-8")
        self.assertIn("consecutive_oom_steps >= 5", asr_src)
        self.assertIn("valid_mask = flat_labels != -100", asr_src)
        self.assertIn("Auto-enabled gradient checkpointing after OOM step", asr_src)

    def test_w2vbert_tpu_pure_bf16_without_mixed_autocast(self) -> None:
        src = (REPO_ROOT / "scripts" / "v3" / "train_w2vbert_ctc_v3.py").read_text(encoding="utf-8")
        self.assertIn("model.to(device=device, dtype=dtype)", src)
        self.assertNotIn('autocast("tpu"', src)
        self.assertNotIn('autocast_fn("tpu"', src)

    def test_research_graph_caps_repeated_crash_spin_loop(self) -> None:
        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_crash_cap")
        g: dict[str, object] = {
            "schema_version": 1,
            "nodes": {
                "V4-CORPUS-GATED-1500H": {"exp_id": "V4-CORPUS-GATED-1500H", "track": "asr_corpus", "status": "KEEP"},
                "V4-KENLM-5G-15M": {"exp_id": "V4-KENLM-5G-15M", "track": "asr_kenlm", "status": "KEEP"},
            },
            "edges": [],
            "pareto_frontier": [],
            "families": {},
        }
        crash_out = {"status": "CRASH", "primary_metric": "asr_composite_wer_pct", "primary_val": "n/a", "step_or_epoch": "rc=1"}
        rg.record_outcome(g, "V5-W2VBERT-1300H-KENLM15M", crash_out)
        self.assertEqual(g["nodes"]["V5-W2VBERT-1300H-KENLM15M"]["crash_count"], 1)
        props1 = {p["exp_id"] for p in rg.propose_next_experiments(g, active_ids=set(), pending_ids=set(), corpus_ready=True, kenlm_ready=True)}
        self.assertIn("V5-W2VBERT-1300H-KENLM15M", props1)

        rg.record_outcome(g, "V5-W2VBERT-1300H-KENLM15M", crash_out)
        self.assertEqual(g["nodes"]["V5-W2VBERT-1300H-KENLM15M"]["crash_count"], 2)
        props2 = {p["exp_id"] for p in rg.propose_next_experiments(g, active_ids=set(), pending_ids=set(), corpus_ready=True, kenlm_ready=True)}
        self.assertNotIn("V5-W2VBERT-1300H-KENLM15M", props2)

        rg.record_outcome(g, "V5-W2VBERT-1300H-KENLM15M", {"status": "KEEP", "primary_metric": "asr_composite_wer_pct", "primary_val": "35.00", "score": 35.0, "step_or_epoch": "step_1500"})
        self.assertEqual(g["nodes"]["V5-W2VBERT-1300H-KENLM15M"]["crash_count"], 0)

    def test_save_model_safely_wipes_stale_warm_vm_files(self) -> None:
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_wipe_save")
        w2v_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_w2vbert_ctc_v3.py", "shobdo_test_w2v_rogue_gen")
        self.assertIn("generation_config.json", w2v_mod._ROGUE_CTC_ADAPTER_FILES)

        qwen_src = (REPO_ROOT / "scripts" / "v3" / "train_qwen3_asr_v3.py").read_text(encoding="utf-8")
        self.assertIn('save_dir = ckpt_dir / "latest"\n        shutil.rmtree(save_dir, ignore_errors=True)\n        save_dir.mkdir(parents=True, exist_ok=True)', qwen_src)

        class _FakeSaver:
            def __init__(self, fname: str) -> None:
                self._fname = fname

            def save_pretrained(self, d: Path, **_kw: object) -> None:
                (Path(d) / self._fname).write_text("ok", encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            save_dir = Path(tmp) / "latest"
            save_dir.mkdir(parents=True, exist_ok=True)
            (save_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            (save_dir / "generation_config.json").write_text("{}", encoding="utf-8")
            asr_mod._save_model_safely(_FakeSaver("model.safetensors"), _FakeSaver("tokenizer_config.json"), save_dir, "cuda", None)
            self.assertFalse((save_dir / "adapter_config.json").exists())
            self.assertFalse((save_dir / "generation_config.json").exists())
            self.assertTrue((save_dir / "model.safetensors").is_file())
            self.assertTrue((save_dir / "tokenizer_config.json").is_file())

    def test_launcher_tpu_headroom_and_active_eval_grace(self) -> None:
        launch_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py", "shobdo_test_launch_tpu_grace")

        self.assertTrue(launch_mod._is_tpu_tier_spec("V5E1,V6E1"))
        self.assertTrue(launch_mod._is_tpu_tier_spec("tpu"))
        self.assertFalse(launch_mod._is_tpu_tier_spec("H100,A100,L4,T4"))
        self.assertEqual(launch_mod._effective_max_hours(4.0, ["--max-minutes", "210"], eval_headroom_minutes=75.0), 4.75)

        self.assertTrue(launch_mod._should_grant_eval_grace(1000.0, 900.0, 3600.0, 800.0))
        self.assertFalse(launch_mod._should_grant_eval_grace(850.0, 900.0, 3600.0, 800.0))
        self.assertFalse(launch_mod._should_grant_eval_grace(3600.0, 900.0, 3600.0, 3550.0))
        self.assertFalse(launch_mod._should_grant_eval_grace(1000.0, 900.0, 3600.0, 300.0))

    def test_w2vbert_training_loop_releases_host_ram_and_runs_gc(self) -> None:
        src = (REPO_ROOT / "scripts" / "v3" / "train_w2vbert_ctc_v3.py").read_text(encoding="utf-8")
        self.assertIn("\nimport gc\n", src)
        self.assertIn("feats = mask = lbls = out = loss = None", src)
        self.assertIn("del micros", src)
        self.assertGreaterEqual(src.count("gc.collect()"), 3)

    def test_alloc_cap_retries_unbounded_with_active_vms_and_cross_lane_backoff(self) -> None:
        ar_path = REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py"
        ar_mod = load_script_module(ar_path, "shobdo_test_ar_alloc_cap")
        ar_src = ar_path.read_text(encoding="utf-8")

        bo_first = {"muhib": 0.0, "karim": 0.0}
        dead_first = {"muhib": 0.0, "karim": 0.0}
        spec_first = {"exp_id": "V5-MOB-TEST", "_alloc_retries": 0, "preferred_account": "muhib"}
        self.assertTrue(
            ar_mod._handle_alloc_failure(
                spec_first,
                "muhib",
                [],
                bo_first,
                dead_first,
                "Allocation refused (precondition failed)",
                100.0,
                max_retries=None,
                has_active_gpu=True,
            )
        )
        self.assertAlmostEqual(bo_first["muhib"], 280.0)

        q: list[dict[str, Any]] = []
        bo_high = {"muhib": 0.0, "karim": 0.0}
        dead_high = {"muhib": 0.0, "karim": 0.0}
        spec_high = {"exp_id": "V5-MOB-TEST", "_alloc_retries": 60, "preferred_account": "muhib"}
        self.assertTrue(
            ar_mod._handle_alloc_failure(
                spec_high,
                "muhib",
                q,
                bo_high,
                dead_high,
                "Allocation refused (precondition failed)",
                100.0,
                max_retries=None,
                has_active_gpu=True,
            )
        )
        self.assertEqual(q[-1]["_alloc_retries"], 61)
        self.assertAlmostEqual(bo_high["muhib"], 100.0 + ar_mod.ALLOC_BACKOFF_S * 10)
        self.assertIn('tiers_override=("V6E1,V5E1" if adopted_lane == "tpu" else None)', ar_src)
        self.assertIn("if is_412_cap and not is_cpu_job and acct_active_live >= 2:", ar_src)
        self.assertIn('state["experiments_launched"] = max(0, int(state["experiments_launched"]) - 1)', ar_src)

    def test_launcher_detects_adopted_tpu_session_name(self) -> None:
        launch_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py", "shobdo_test_launch_tpu_sess")
        self.assertTrue(launch_mod._is_tpu_tier_spec("H100,A100,L4", "shobdo-v4-med-full-tpu"))
        self.assertFalse(launch_mod._is_tpu_tier_spec("H100,A100,L4", "shobdo-v3-asr-qwen3"))

    def test_qwen3_ema_step_decay_warmup(self) -> None:
        qwen_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_qwen3_asr_v3.py", "shobdo_test_qwen3_ema_decay")
        self.assertLess(qwen_mod._ema_step_decay(0.999, 1, resumed_step=0), 0.25)
        d300 = qwen_mod._ema_step_decay(0.999, 300, resumed_step=0)
        self.assertGreater(d300, 0.96)
        self.assertLess(d300, 0.98)
        self.assertEqual(qwen_mod._ema_step_decay(0.999, 1005, resumed_step=1000), 0.999)

    def test_w2vbert_static_ctc_loss_avoids_masked_select_on_tpu(self) -> None:
        w2v_path = REPO_ROOT / "scripts" / "v3" / "train_w2vbert_ctc_v3.py"
        w2v_mod = load_script_module(w2v_path, "shobdo_test_w2v_static_ctc")
        w2v_src = w2v_path.read_text(encoding="utf-8")

        captured: dict[str, Any] = {}

        class _FakeTensor:
            def __init__(self, shape: tuple[int, ...], vals: list[int] | None = None) -> None:
                self.shape = shape
                self.vals = vals or []
                self.device = "tpu:0"

            def transpose(self, d0: int, d1: int) -> "_FakeTensor":
                sh = list(self.shape)
                sh[d0], sh[d1] = sh[d1], sh[d0]
                return _FakeTensor(tuple(sh), self.vals)

            def sum(self, _dim: int) -> "_FakeTensor":
                return _FakeTensor((self.shape[0],), self.vals)

            def to(self, dtype: Any = None, **_kw: Any) -> "_FakeTensor":
                return _FakeTensor(self.shape, self.vals)

            def clamp(self, min: int = 0, max: int | None = None) -> "_FakeTensor":
                vals = [v if v >= min else min for v in self.vals]
                if max is not None:
                    vals = [v if v <= max else max for v in vals]
                return _FakeTensor(self.shape, vals)

            def __ge__(self, thr: int) -> "_FakeTensor":
                return _FakeTensor(self.shape, [1 if v >= thr else 0 for v in self.vals])

        class _FakeF:
            @staticmethod
            def log_softmax(x: _FakeTensor, dim: int = -1, dtype: Any = None) -> _FakeTensor:
                return _FakeTensor(x.shape)

            @staticmethod
            def ctc_loss(log_probs: Any, targets: Any, input_lengths: Any, target_lengths: Any, **kw: Any) -> float:
                captured["log_probs_shape"] = log_probs.shape
                captured["targets_shape"] = targets.shape
                captured["input_lengths"] = list(input_lengths.vals)
                captured["target_lengths"] = list(target_lengths.vals)
                captured["kw"] = kw
                return 1.25

        fake_torch = types.SimpleNamespace(
            float32="fp32",
            long="int64",
            full=lambda shape, fill, dtype=None, device=None: _FakeTensor(tuple(shape), [fill] * shape[0]),
            nn=types.SimpleNamespace(functional=_FakeF),
        )

        class _FakeModel:
            config = types.SimpleNamespace(pad_token_id=7, ctc_loss_reduction="mean", ctc_zero_infinity=True)

            @staticmethod
            def _get_feat_extract_output_lengths(lens: _FakeTensor) -> _FakeTensor:
                return _FakeTensor(lens.shape, [400, 120])

        logits = _FakeTensor((2, 256, 64))
        mask = _FakeTensor((2, 512), [512, 240])
        labels = _FakeTensor((2, 8), [1, 2, -100, -100, 3, 4, 5, -100])
        loss_val = w2v_mod._compute_static_ctc_loss(_FakeModel(), logits, mask, labels, fake_torch)
        self.assertEqual(loss_val, 1.25)
        self.assertEqual(captured["log_probs_shape"], (256, 2, 64))
        self.assertEqual(captured["targets_shape"], (2, 8))
        self.assertEqual(captured["input_lengths"], [256, 120])
        self.assertEqual(captured["kw"], {"blank": 7, "reduction": "mean", "zero_infinity": True})
        self.assertLess(w2v_mod._ema_step_decay(0.999, 1, resumed_step=0), 0.25)
        self.assertEqual(w2v_mod._ema_step_decay(0.999, 1255, resumed_step=1250), 0.999)
        self.assertIn("out = model(input_features=feats, attention_mask=mask)", w2v_src)
        self.assertIn("_compute_static_ctc_loss(model, out.logits, mask, lbls, torch)", w2v_src)

    def test_train_asr_v3_ema_warmup_and_over_budget_skip(self) -> None:
        asr_path = REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py"
        asr_mod = load_script_module(asr_path, "shobdo_test_asr_ema_warmup")
        asr_src = asr_path.read_text(encoding="utf-8")
        qwen_src = (REPO_ROOT / "scripts" / "v3" / "train_qwen3_asr_v3.py").read_text(encoding="utf-8")

        self.assertLess(asr_mod._ema_step_decay(0.999, 1, resumed_step=0), 0.25)
        d400 = asr_mod._ema_step_decay(0.999, 400, resumed_step=0)
        self.assertGreater(d400, 0.97)
        self.assertLess(d400, 0.985)
        self.assertEqual(asr_mod._ema_step_decay(0.999, 400, resumed_step=200), 0.999)
        self.assertFalse(asr_mod._should_eval_ema(True, 400, is_final_eval=False, raw_eval_s=1800.0, over_budget=True))
        self.assertTrue(asr_mod._should_eval_ema(True, 400, is_final_eval=False, raw_eval_s=1800.0, over_budget=False))
        self.assertIn("over_budget=over_budget", asr_src)
        self.assertIn("over_budget=over_budget", qwen_src)

    def test_adapter_matches_base_model_rejects_cross_arch_qwen_on_whisper(self) -> None:
        soup_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py", "shobdo_test_soup_adapter_match")
        self.assertFalse(soup_mod._adapter_matches_base_model({"base_model_name_or_path": "Qwen/Qwen3-ASR-0.6B"}, "openai/whisper-small"))
        self.assertTrue(soup_mod._adapter_matches_base_model({"base_model_name_or_path": "openai/whisper-large-v3-turbo"}, "openai/whisper-large-v3-turbo"))
        self.assertTrue(soup_mod._adapter_matches_base_model({}, "openai/whisper-small"))

    def test_asr_overwrite_guard_blocks_fresh_regression_over_better_remote(self) -> None:
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_overwrite_guard")
        self.assertFalse(asr_mod._should_upload_asr_checkpoint(cur_comp_wer=89.9, remote_best_comp_wer=25.65, resumed_from_hf=False, fresh=False))
        self.assertTrue(asr_mod._should_upload_asr_checkpoint(cur_comp_wer=24.0, remote_best_comp_wer=25.65, resumed_from_hf=False, fresh=False))
        self.assertTrue(asr_mod._should_upload_asr_checkpoint(cur_comp_wer=89.9, remote_best_comp_wer=25.65, resumed_from_hf=True, fresh=False))
        self.assertTrue(asr_mod._should_upload_asr_checkpoint(cur_comp_wer=89.9, remote_best_comp_wer=25.65, resumed_from_hf=False, fresh=True))
        self.assertTrue(asr_mod._should_upload_asr_checkpoint(cur_comp_wer=89.9, remote_best_comp_wer=None, resumed_from_hf=False, fresh=False))

    def test_whisper_tpu_preserves_tied_weights_on_move_ema_and_save(self) -> None:
        asr_path = REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py"
        asr_mod = load_script_module(asr_path, "shobdo_test_asr_tpu_tie")
        asr_src = asr_path.read_text(encoding="utf-8")

        calls: list[str] = []

        class _FakeTensor:
            def __init__(self, name: str, ptr: int) -> None:
                self.name = name
                self._ptr = ptr
                self.shape = (4, 2)
                self.dtype = "bf16"

            def data_ptr(self) -> int:
                return self._ptr

            def detach(self) -> "_FakeTensor":
                return self

            def cpu(self) -> "_FakeTensor":
                return _FakeTensor(f"{self.name}_cpu", self._ptr)

            def contiguous(self) -> "_FakeTensor":
                return self

        saved: dict[str, Any] = {}

        class _FakeBase:
            def tie_weights(self) -> None:
                calls.append("base")

        class _FakeWhisper:
            config = types.SimpleNamespace(tie_word_embeddings=True)
            base_model = _FakeBase()

            def tie_weights(self) -> None:
                calls.append("model")

            def state_dict(self) -> dict[str, _FakeTensor]:
                return {
                    "model.decoder.embed_tokens.weight": _FakeTensor("embed", 101),
                    "proj_out.weight": _FakeTensor("proj", 202),
                    "other.weight": _FakeTensor("other", 303),
                }

            def save_pretrained(self, d: Path, state_dict: dict[str, Any] | None = None) -> None:
                saved["sd"] = state_dict
                (Path(d) / "model.safetensors").write_text("ok", encoding="utf-8")

        class _FakeProc:
            def save_pretrained(self, d: Path) -> None:
                (Path(d) / "tokenizer_config.json").write_text("ok", encoding="utf-8")

        with mock.patch.object(asr_mod, "_sync_device", return_value=None):
            with tempfile.TemporaryDirectory() as tmp:
                asr_mod._save_model_safely(_FakeWhisper(), _FakeProc(), Path(tmp) / "latest", "tpu", None)

        self.assertEqual(calls, ["model", "base"])
        self.assertIs(saved["sd"]["proj_out.weight"], saved["sd"]["model.decoder.embed_tokens.weight"])
        self.assertGreaterEqual(asr_src.count("_ensure_tied_weights(model)"), 4)

    def test_whisper_disables_fp16_amp_for_full_ft_on_non_bf16_gpu(self) -> None:
        asr_path = REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py"
        asr_mod = load_script_module(asr_path, "shobdo_test_asr_t4_fp32")
        asr_src = asr_path.read_text(encoding="utf-8")

        self.assertFalse(asr_mod._should_use_cuda_amp(backend="cuda", use_bf16=False, full_finetune=True))
        self.assertTrue(asr_mod._should_use_cuda_amp(backend="cuda", use_bf16=True, full_finetune=True))
        self.assertTrue(asr_mod._should_use_cuda_amp(backend="cuda", use_bf16=False, full_finetune=False))
        self.assertFalse(asr_mod._should_use_cuda_amp(backend="tpu", use_bf16=True, full_finetune=True))
        self.assertIn("_should_use_cuda_amp(", asr_src)
        self.assertIn("if scaler.get_scale() >= prev_scale:", asr_src)

    def test_tpu_deep_decoder_eval_beams_and_length_sorted_order(self) -> None:
        asr_path = REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py"
        asr_mod = load_script_module(asr_path, "shobdo_test_asr_tpu_deep_eval")
        asr_src = asr_path.read_text(encoding="utf-8")

        self.assertEqual(asr_mod._effective_eval_beams(4, backend="tpu", is_final_eval=False, decoder_layers=24), 1)
        self.assertEqual(asr_mod._effective_eval_beams(4, backend="tpu", is_final_eval=True, decoder_layers=24), 2)
        self.assertEqual(asr_mod._effective_eval_beams(4, backend="tpu", is_final_eval=False, decoder_layers=4), 2)
        self.assertEqual(asr_mod._effective_eval_beams(4, backend="tpu", is_final_eval=True, decoder_layers=4), 4)
        self.assertEqual(asr_mod._effective_eval_beams(4, backend="tpu", is_final_eval=False, decoder_layers=12), 2)
        self.assertEqual(asr_mod._effective_eval_beams(4, backend="tpu", is_final_eval=True, decoder_layers=12), 4)
        self.assertEqual(asr_mod._effective_eval_beams(4, backend="tpu", is_final_eval=False), 2)
        self.assertEqual(asr_mod._effective_eval_beams(4, backend="tpu", is_final_eval=True), 4)
        self.assertEqual(asr_mod._effective_eval_beams(4, backend="cuda", is_final_eval=False, decoder_layers=24), 4)
        self.assertEqual(asr_mod._effective_eval_beams(4, backend="cuda", is_final_eval=True, decoder_layers=24), 4)

        plain_m = types.SimpleNamespace(config=types.SimpleNamespace(decoder_layers=24))
        peft_m = types.SimpleNamespace(base_model=types.SimpleNamespace(model=plain_m))
        peft_cfg_m = types.SimpleNamespace(base_model=types.SimpleNamespace(config=types.SimpleNamespace(decoder_layers=12)))
        self.assertEqual(asr_mod._model_decoder_layers(plain_m), 24)
        self.assertEqual(asr_mod._model_decoder_layers(peft_m), 24)
        self.assertEqual(asr_mod._model_decoder_layers(peft_cfg_m), 12)
        self.assertEqual(asr_mod._model_decoder_layers(types.SimpleNamespace()), 0)

        wavs = [[0] * 30, [0] * 5, [0] * 18, [0] * 10]
        order, sorted_wavs = asr_mod._length_sorted_order(wavs)
        self.assertEqual(order, [1, 3, 2, 0])
        self.assertEqual([len(w) for w in sorted_wavs], [5, 10, 18, 30])
        decoded_sorted = [f"len={len(w)}" for w in sorted_wavs]
        restored = [""] * len(decoded_sorted)
        for orig_i, txt in zip(order, decoded_sorted):
            restored[orig_i] = txt
        self.assertEqual(restored, ["len=30", "len=5", "len=18", "len=10"])

        self.assertIn("_length_sorted_order(wav_list)", asr_src)
        self.assertIn("_model_decoder_layers(cpu_eval)", asr_src)
        self.assertIn("decoder_layers=_model_decoder_layers(model)", asr_src)

    def test_launcher_tpu_eval_grace_minutes(self) -> None:
        launch_path = REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py"
        launch_mod = load_script_module(launch_path, "shobdo_test_launch_tpu_grace_min")
        launch_src = launch_path.read_text(encoding="utf-8")

        self.assertEqual(launch_mod._eval_grace_minutes(True), 120.0)
        self.assertEqual(launch_mod._eval_grace_minutes(False), 45.0)
        self.assertIn("_eval_grace_minutes(is_tpu)", launch_src)

    def test_ensure_tied_weights_handles_peft_modules_to_save_wrapper(self) -> None:
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_peft_mts_tie")

        class _FakeEmb:
            def __init__(self, w: Any) -> None:
                self.weight = w

        class _FakeMtsWrapper:
            def __init__(self, orig_w: Any, adapter_w: Any) -> None:
                self.original_module = _FakeEmb(orig_w)
                self.modules_to_save = {"default": _FakeEmb(adapter_w)}

            @property
            def weight(self) -> Any:
                return self.modules_to_save["default"].weight

            @weight.setter
            def weight(self, _value: Any) -> None:
                raise KeyError("attribute 'weight' already exists")

        in_emb = _FakeMtsWrapper(["in_orig"], ["in_def"])
        out_emb = _FakeMtsWrapper(["out_orig"], ["out_def"])
        tie_calls: list[str] = []

        class _FakeInner:
            config = types.SimpleNamespace(tie_word_embeddings=True)

            def get_input_embeddings(self) -> Any:
                return in_emb

            def get_output_embeddings(self) -> Any:
                return out_emb

        class _FakeBase:
            model = _FakeInner()

            def tie_weights(self) -> None:
                tie_calls.append("base")

        class _FakePeft:
            base_model = _FakeBase()

            def tie_weights(self) -> None:
                tie_calls.append("model")

        asr_mod._ensure_tied_weights(_FakePeft())
        self.assertEqual(tie_calls, [])
        self.assertIs(out_emb.original_module.weight, in_emb.original_module.weight)
        self.assertIs(out_emb.modules_to_save["default"].weight, in_emb.modules_to_save["default"].weight)

    def test_whisper_model_dropout_resets_resumed_full_ft_and_live_modules(self) -> None:
        asr_path = REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py"
        asr_mod = load_script_module(asr_path, "shobdo_test_asr_dropout_reset")
        asr_src = asr_path.read_text(encoding="utf-8")

        self.assertEqual(
            asr_mod._effective_model_dropout(0.08, resumed_step=9600, full_finetune=True),
            {"dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0},
        )
        self.assertEqual(
            asr_mod._effective_model_dropout(0.10, resumed_step=0, full_finetune=True),
            {"dropout": 0.05, "attention_dropout": 0.0, "activation_dropout": 0.0},
        )
        self.assertEqual(
            asr_mod._effective_model_dropout(0.0, resumed_step=0, full_finetune=False),
            {"dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0},
        )

        class WhisperEncoderLayer:
            def __init__(self) -> None:
                self.dropout = 0.08
                self.activation_dropout = 0.08

        class WhisperSdpaAttention:
            def __init__(self) -> None:
                self.dropout = 0.08

        class LoraDropout:
            def __init__(self) -> None:
                self.p = 0.05

        enc_layer = WhisperEncoderLayer()
        attn_layer = WhisperSdpaAttention()
        lora_drop = LoraDropout()

        class _FakeWhisper:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(dropout=0.08, attention_dropout=0.08, activation_dropout=0.08)

            def modules(self) -> list[Any]:
                return [self, enc_layer, attn_layer, lora_drop]

        m = _FakeWhisper()
        updated = asr_mod._apply_model_dropout(m, dropout=0.0, attention_dropout=0.0, activation_dropout=0.0)
        self.assertEqual(updated, 3)
        self.assertEqual((m.config.dropout, m.config.attention_dropout, m.config.activation_dropout), (0.0, 0.0, 0.0))
        self.assertEqual((enc_layer.dropout, enc_layer.activation_dropout, attn_layer.dropout), (0.0, 0.0, 0.0))
        self.assertEqual(lora_drop.p, 0.05)

        updated2 = asr_mod._apply_model_dropout(m, dropout=0.05, attention_dropout=0.0, activation_dropout=0.0)
        self.assertEqual(updated2, 3)
        self.assertEqual(enc_layer.dropout, 0.05)
        self.assertEqual(attn_layer.dropout, 0.0)
        self.assertEqual(enc_layer.activation_dropout, 0.0)
        self.assertEqual(lora_drop.p, 0.05)
        self.assertIn("_effective_model_dropout(", asr_src)
        self.assertIn("_apply_model_dropout(", asr_src)

    def test_ensure_tied_weights_ignores_not_implemented_on_ctc_models(self) -> None:
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_ctc_tie")

        class _FakeCtcModel:
            config = types.SimpleNamespace(tie_word_embeddings=False)

            def get_input_embeddings(self) -> Any:
                raise NotImplementedError("get_input_embeddings not auto-handled for Wav2Vec2BertModel")

            def get_output_embeddings(self) -> Any:
                return None

            def tie_weights(self) -> None:
                raise NotImplementedError("get_input_embeddings not auto-handled for Wav2Vec2BertModel")

            def state_dict(self) -> dict[str, Any]:
                return {}

            def save_pretrained(self, d: Path, state_dict: dict[str, Any] | None = None) -> None:
                (Path(d) / "model.safetensors").write_text("ok", encoding="utf-8")

        class _FakeProc:
            def save_pretrained(self, d: Path) -> None:
                (Path(d) / "tokenizer_config.json").write_text("ok", encoding="utf-8")

        ctc_model = _FakeCtcModel()
        asr_mod._ensure_tied_weights(ctc_model)
        with mock.patch.object(asr_mod, "_sync_device", return_value=None):
            with tempfile.TemporaryDirectory() as tmp:
                save_dir = Path(tmp) / "latest"
                asr_mod._save_model_safely(ctc_model, _FakeProc(), save_dir, "tpu", None)
                self.assertTrue((save_dir / "model.safetensors").is_file())
                self.assertTrue((save_dir / "tokenizer_config.json").is_file())

    def test_evaluate_outcome_marks_nonzero_rc_non_improving_as_crash(self) -> None:
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_rc_crash")
        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_rc_crash")

        asr_stale = {
            "history": [{
                "step": 2401,
                "metrics": {
                    "fleurs_bn_test": {"wer_pct": 28.25},
                    "subakko_bd_test": {"wer_pct": 31.32},
                    "subakko_noisy_5db": {"wer_pct": 41.51},
                    "ben10_dialect_test": {"wer_pct": 79.67},
                    "commonvoice_bn_test": {"wer_pct": 31.94},
                },
            }]
        }
        asr_better = {
            "history": [{
                "step": 3000,
                "metrics": {
                    "fleurs_bn_test": {"wer_pct": 26.00},
                    "subakko_bd_test": {"wer_pct": 29.00},
                    "subakko_noisy_5db": {"wer_pct": 39.00},
                    "ben10_dialect_test": {"wer_pct": 77.00},
                    "commonvoice_bn_test": {"wer_pct": 30.00},
                },
            }]
        }
        w2v_spec = {"exp_id": "V3-W2V-C1", "track": "asr_w2vbert", "hf_repo": "muhib-karim/shobdo-v3-asr-ctc", "hf_subdir": ""}
        out_crash = ar.evaluate_experiment_outcome(w2v_spec, asr_stale, None, 39.026, rc=1)
        self.assertEqual(out_crash["status"], "CRASH")
        self.assertEqual(out_crash["step_or_epoch"], "rc=1")
        self.assertEqual(ar.evaluate_experiment_outcome(w2v_spec, asr_stale, None, 39.026, rc=0)["status"], "DISCARD")
        self.assertEqual(ar.evaluate_experiment_outcome(w2v_spec, asr_better, None, 39.026, rc=1)["status"], "KEEP")

        # Repeated CRASH outcomes must not prune a branch
        g = {
            "schema_version": 1,
            "nodes": {
                "V3-W2V-1": {"exp_id": "V3-W2V-1", "track": "asr_w2vbert", "hf_subdir": "", "status": "running"},
                "V3-W2V-2": {"exp_id": "V3-W2V-2", "track": "asr_w2vbert", "hf_subdir": "", "status": "running"},
            },
            "edges": [],
            "pareto_frontier": [],
            "families": {},
        }
        rg.record_outcome(g, "V3-W2V-1", out_crash)
        rg.record_outcome(g, "V3-W2V-2", out_crash)
        self.assertEqual(rg.prune_stalled_branches(g, max_consecutive_discards=2), [])
        self.assertFalse(g["families"]["asr_w2vbert::root"]["pruned"])

        mob_spec = {"exp_id": "V3-MOB-T1", "track": "asr_mobile", "hf_repo": "muhib-karim/shobdo-v3-asr-mobile", "hf_subdir": ""}
        mob_stale = {"history": [{"step": 9600, "metrics": {"fleurs_bn_test": {"wer_pct": 19.86}, "subakko_bd_test": {"wer_pct": 14.47}}}]}
        self.assertEqual(ar.evaluate_experiment_outcome(mob_spec, mob_stale, None, 17.16, rc=1)["status"], "CRASH")
        self.assertEqual(ar.evaluate_experiment_outcome(mob_spec, mob_stale, None, 17.16, rc=0)["status"], "DISCARD")

        doc_spec = {"exp_id": "V3-DOC-T1", "track": "doc_v3", "hf_repo": "muhib-karim/shobdo-v3-doc", "hf_subdir": "challengers/doc_t"}
        doc_worse = {"history": [{"step": 200, "metrics": {"bn_htrd_real_test": {"cer_pct": 55.0}, "porcha_table_test": {"cer_pct": 8.0, "cell_f1": 0.8}, "bd_prescription_test": {"json_valid_pct": 100.0, "brand_f1": 0.8, "dosage_f1": 0.8}}}]}
        doc_root = {"history": [{"step": 600, "metrics": {"bn_htrd_real_test": {"cer_pct": 40.0}, "porcha_table_test": {"cer_pct": 0.7, "cell_f1": 0.9}, "bd_prescription_test": {"json_valid_pct": 100.0, "brand_f1": 1.0, "dosage_f1": 0.98}}}]}
        self.assertEqual(ar.evaluate_experiment_outcome(doc_spec, doc_worse, doc_root, 0.8989, rc=1)["status"], "CRASH")
        self.assertEqual(ar.evaluate_experiment_outcome(doc_spec, doc_worse, doc_root, 0.8989, rc=0)["status"], "DISCARD")

        tts_spec = {"exp_id": "V3-TTS-T1", "track": "tts", "hf_repo": "muhib-karim/shobdo-v3-tts", "hf_subdir": "challengers/tts_t"}
        tts_worse = {"history": [{"epoch": 1, "metrics": {"roundtrip_cer_pct": 45.0, "shobdo_asr_cer_pct": 35.0}}]}
        tts_root = {"history": [{"epoch": 1, "metrics": {"roundtrip_cer_pct": 30.0, "shobdo_asr_cer_pct": 20.0}}]}
        self.assertEqual(ar.evaluate_experiment_outcome(tts_spec, tts_worse, tts_root, 25.0, rc=1)["status"], "CRASH")
        self.assertEqual(ar.evaluate_experiment_outcome(tts_spec, tts_worse, tts_root, 25.0, rc=0)["status"], "DISCARD")

    def test_detect_hw_from_log_reads_header_beyond_4kb_tail(self) -> None:
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_hw_log")
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ar_test.log"
            header = "[v3-launch] Pre-flight OK\n[v3-launch] GPU: Tesla T4, 15360 MiB | RAM_GB: 54.8\n"
            body = "".join(f"[asr-v3] step={i} loss=0.6000 lr=1.00e-05 elapsed={i * 10}s\n" for i in range(250))
            self.assertGreater(len(header + body), 10240)
            lp.write_text(header + body, encoding="utf-8")
            self.assertEqual(ar._detect_hw_from_log(lp), "Tesla T4")

    def test_continuous_asr_round_uses_packed_corpus_when_ready(self) -> None:
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_cont_corpus")
        jobs = ar._build_continuous_asr_round(1, corpus_ready=True)
        self.assertEqual(len(jobs), 5)
        expected_steps = {
            "V3-ASR-C1": "10000",
            "V3-MOB-C1": "11000",
            "V3-ASR-FULL-C1": "6500",
            "V3-ASR-MED-C1": "7500",
            "V3-ASR-LV3-C1": "5000",
        }
        for spec in jobs:
            args = spec["args"]
            self.assertEqual(args[args.index("--max-steps") + 1], expected_steps[spec["exp_id"]])
            self.assertEqual(args[args.index("--corpus-repo") + 1], "muhib-karim/shobdo-v3-asr-corpus")
            self.assertEqual(args[args.index("--ema-decay") + 1], "0.999")
            self.assertEqual(args[args.index("--chunk-eval-sec") + 1], "29.0")

    def test_launcher_expands_high_tier_gpu_high_mem_shapes(self) -> None:
        launch_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py", "shobdo_test_launch_hm_expand")
        self.assertEqual(launch_mod._tier_flags("H100-HM"), (["--gpu", "H100", "--high-mem"], 150))
        self.assertEqual(launch_mod._tier_flags("A100-HM"), (["--gpu", "A100", "--high-mem"], 150))
        self.assertEqual(launch_mod._tier_flags("G4-HM"), (["--gpu", "G4", "--high-mem"], 150))
        self.assertEqual(launch_mod._tier_flags("H100"), (["--gpu", "H100"], 150))
        self.assertEqual(launch_mod._tier_flags("A100"), (["--gpu", "A100"], 150))
        self.assertEqual(launch_mod._tier_flags("G4"), (["--gpu", "G4"], 150))
        self.assertEqual(launch_mod._tier_flags("L4"), (["--gpu", "L4"], 150))
        self.assertEqual(
            launch_mod._expand_tier_list("H100,G4,A100,L4,T4-HM,T4"),
            ["H100", "G4", "A100", "A100-HM", "L4", "T4-HM", "T4"],
        )
        self.assertEqual(launch_mod._expand_tier_list("V6E1,V5E1"), ["V6E1", "V5E1"])

    def test_detect_hw_from_log_distinguishes_v6e1_and_v5e1_tpu(self) -> None:
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_tpu_hw")
        with tempfile.TemporaryDirectory() as tmp:
            p6 = Path(tmp) / "v6.log"
            p6.write_text("[v3-launch] TPU: v6e-1 | torch_tpu=True | PJRT_DEVICE=TPU\n", encoding="utf-8")
            self.assertEqual(ar._detect_hw_from_log(p6), "V6E1")
            p5 = Path(tmp) / "v5.log"
            p5.write_text("[v3-launch] TPU: v5e-1 | torch_tpu=True | PJRT_DEVICE=TPU\n", encoding="utf-8")
            self.assertEqual(ar._detect_hw_from_log(p5), "V5E1")
        spec = {"tiers": "H100-HM,H100,A100-HM,A100,G4-HM,G4,L4,T4-HM,T4"}
        self.assertEqual(
            ar._effective_tiers(spec, "muhib", {"muhib": 500.0}, 100.0),
            "L4,T4-HM,T4",
        )

    def test_rescore_ctc_beams_with_kenlm_and_batch_prime(self) -> None:
        soup_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py", "shobdo_test_soup_ctc_beams")

        class _FakeBatchScorer:
            def __init__(self) -> None:
                self.calls: list[list[str]] = []
                self._scores = {
                    "আমি বাংলায় কথা বলি": -1.2,
                    "আমিবাংলায় কথা বলি": -8.5,
                }

            def score_batch(self, texts: list[str]) -> dict[str, float]:
                self.calls.append(list(texts))
                return {t: self._scores.get(t, -10.0) for t in texts}

            def score(self, text: str) -> float:
                return self._scores.get(text, -10.0)

        scorer = _FakeBatchScorer()
        out = soup_mod._rescore_ctc_beams_with_kenlm(
            [
                [("আমিবাংলায় কথা বলি", -0.5), ("আমি বাংলায় কথা বলি", -0.5), ("", -0.1)],
                [],
            ],
            ["আমি", "বৃষ্টি হচ্ছে"],
            scorer.score,
            kenlm_batch_scorer=scorer,
            alpha=0.55,
            beta=1.5,
        )
        self.assertEqual(len(scorer.calls), 1)
        self.assertEqual(out, ["আমি বাংলায় কথা বলি", "বৃষ্টি হচ্ছে"])

    def test_select_ger_postprocess_result_ab_gate_and_parser_flags(self) -> None:
        soup_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py", "shobdo_test_soup_ger_gate")
        parser = soup_mod.build_parser()
        parsed = parser.parse_args(["--mode", "ensemble-eval"])
        self.assertEqual(parsed.eval_beams, 4)
        self.assertEqual(parsed.ger_repo, "muhib-karim/shobdo-v3-rescorer")
        self.assertEqual(parsed.ger_subdir, "ger_qwen3_06b")

        eval_sets = {
            "fleurs_bn_test": [{"norm": "আমি আজ বাড়ি যাচ্ছি"}],
            "subakko_bd_test": [{"norm": "আজ ঢাকায় বৃষ্টি হচ্ছে"}],
            "subakko_noisy_5db": [{"norm": "রোগীকে ট্যাবলেট দিন"}],
            "ben10_dialect_test": [{"norm": "বাড়ি যাচ্ছি"}],
            "commonvoice_bn_test": [{"norm": "নদীর জল সুন্দর"}],
        }
        pre_hyps = {
            "fleurs_bn_test": ["আমি আজ বারি যাচ্ছি"],
            "subakko_bd_test": ["আজ ঢাকায় বৃষ্টি হচ্ছে"],
            "subakko_noisy_5db": ["রোগীকে ট্যাবলেট দিন"],
            "ben10_dialect_test": ["বারি যাচ্ছি"],
            "commonvoice_bn_test": ["নদীর জল সুন্দর"],
        }
        better_hyps = {sp: [it["norm"] for it in items] for sp, items in eval_sets.items()}
        worse_hyps = {sp: ["ভুল শব্দ এক দুই"] for sp in eval_sets}

        def _fake_wer(r_list: list[str], h_list: list[str]) -> float:
            errs = 0
            tot = 0
            for r, h in zip(r_list, h_list):
                rw, hw = r.split(), h.split()
                tot += max(1, len(rw))
                errs += abs(len(rw) - len(hw)) + sum(1 for a, b in zip(rw, hw) if a != b)
            return float(errs) / float(max(1, tot))

        fake_jiwer = types.ModuleType("jiwer")
        fake_jiwer.wer = _fake_wer
        fake_jiwer.cer = _fake_wer

        with mock.patch.dict(sys.modules, {"jiwer": fake_jiwer}):
            res_ok = soup_mod._select_ger_postprocess_result(
                pre_hyps, better_hyps, eval_sets, kenlm_used=True, accepted_count=5, total_count=5
            )
            self.assertTrue(res_ok["ger_active"])
            self.assertGreater(res_ok["ger_delta_pp"], 0.0)
            self.assertEqual(res_ok["final_composite_wer_pct"], res_ok["post_ger_composite_wer_pct"])
            self.assertGreater(res_ok["ger_delta_pp_by_split"]["fleurs_bn_test"], 0.0)

            res_rej = soup_mod._select_ger_postprocess_result(
                pre_hyps, worse_hyps, eval_sets, kenlm_used=True, accepted_count=2, total_count=5
            )
            self.assertFalse(res_rej["ger_active"])
            self.assertLess(res_rej["ger_delta_pp"], 0.0)
            self.assertEqual(res_rej["final_composite_wer_pct"], res_rej["pre_ger_composite_wer_pct"])
            self.assertEqual(res_rej["ger_accept_rate"], 0.4)

            rover_res = soup_mod._select_best_rover_ensemble(
                {"sys_a": pre_hyps, "sys_b": better_hyps},
                eval_sets,
                {"sys_a": 1.0, "sys_b": 1.0},
            )
            self.assertIn("selected_hyps", rover_res)
            self.assertEqual(set(rover_res["selected_hyps"].keys()), set(eval_sets.keys()))

    def test_research_graph_proposes_v5_ens_eval_04_at_priority_zero(self) -> None:
        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_ens04")
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_ens04")
        graph = {
            "nodes": {
                "V4-ENS-EVAL-03": {"exp_id": "V4-ENS-EVAL-03", "track": "asr_ensemble", "status": "KEEP"},
                "V4-GER-QWEN06B-01": {"exp_id": "V4-GER-QWEN06B-01", "track": "asr_ger", "status": "KEEP"},
            },
            "edges": [],
            "families": {},
        }
        props = rg.propose_next_experiments(graph, active_ids=set(), pending_ids=set())
        match = [p for p in props if p["exp_id"] == "V5-ENS-EVAL-04"]
        self.assertEqual(len(match), 1)
        args = match[0]["args"]
        self.assertIn("--eval-beams", args)
        self.assertEqual(args[args.index("--eval-beams") + 1], "4")
        self.assertEqual(args[args.index("--ger-repo") + 1], "muhib-karim/shobdo-v3-rescorer")
        self.assertEqual(args[args.index("--ger-subdir") + 1], "ger_qwen3_06b")
        self.assertEqual(ar._queue_priority_key({"exp_id": "V5-ENS-EVAL-04"}), 0)

    def test_full_finetune_bf16_guard_strips_t4_tiers(self) -> None:
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_bf16_guard")
        full_spec = {
            "exp_id": "V5-MOB-TEST",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "args": ["--base-model", "openai/whisper-medium", "--full-finetune"],
            "script": "scripts/v3/train_asr_v3.py",
        }
        small_full_spec = {
            "exp_id": "V7-MOB-TEST",
            "tiers": "L4,T4-HM,T4",
            "args": ["--base-model", "openai/whisper-small", "--full-finetune"],
            "script": "scripts/v3/train_asr_v3.py",
        }
        lora_spec = {
            "exp_id": "V3-LORA-TEST",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "args": ["--base-model", "openai/whisper-large-v3-turbo", "--lora-r", "32"],
        }
        self.assertTrue(ar._is_full_finetune_spec(full_spec))
        self.assertFalse(ar._is_full_finetune_spec(lora_spec))
        self.assertEqual(ar._effective_tiers(full_spec, "muhib", {"muhib": 0.0}, 100.0), "H100,A100,G4,L4")
        self.assertEqual(ar._effective_tiers(full_spec, "muhib", {"muhib": 500.0}, 100.0), "L4")
        self.assertEqual(ar._effective_tiers(small_full_spec, "muhib", {"muhib": 0.0}, 100.0), "L4,T4-HM,T4")
        self.assertFalse(ar._is_tpu_capable_spec(full_spec))
        self.assertFalse(ar._is_tpu_capable_spec(small_full_spec))
        self.assertEqual(ar._effective_tiers(lora_spec, "muhib", {"muhib": 500.0}, 100.0), "L4,T4-HM,T4")

    def test_extract_yodas31_bn_segments_filters_assamese_and_overlaps(self) -> None:
        pack_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "pack_asr_corpus_v3.py", "shobdo_test_pack_yodas31")
        tr_json = json.dumps([
            {"start": 0, "duration": 2500, "text": "আমি বাংলায় কথা বলি"},
            {"start": 1000, "duration": 2000, "text": "ওভারল্যাপ করা বাক্য বাদ যাবে"},
            {"start": 2600, "duration": 1000, "text": "ছোট"},
            {"start": 3000, "duration": 3000, "text": "Hello world english sentence only"},
            {"start": 3000, "duration": 3500, "text": "আজ ঢাকায় হালকা বৃষ্টি হচ্ছে"},
        ], ensure_ascii=False)
        # Must reject Assamese locale_lang='as' even if transcript_lang='bn'
        self.assertEqual(
            pack_mod.extract_yodas31_bn_segments(tr_json, locale_lang="as", transcript_lang="bn", estimated_bandwidth_hz=44100.0),
            [],
        )
        # Must reject low-bandwidth audio
        self.assertEqual(
            pack_mod.extract_yodas31_bn_segments(tr_json, locale_lang="bn", transcript_lang="bn", estimated_bandwidth_hz=8000.0),
            [],
        )
        segs = pack_mod.extract_yodas31_bn_segments(tr_json, locale_lang="bn", transcript_lang="bn", estimated_bandwidth_hz=32000.0)
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0][2], "আমি বাংলায় কথা বলি")
        self.assertEqual(segs[1][2], "আজ ঢাকায় হালকা বৃষ্টি হচ্ছে")
        self.assertGreaterEqual(segs[1][0], segs[0][1] - 0.05)

    def test_qwen_optimizer_helper_and_full_ft_batch_config(self) -> None:
        qwen_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_qwen3_asr_v3.py", "shobdo_test_qwen_opt")
        cfg_l4 = qwen_mod._compute_qwen_batch_config("Qwen/Qwen3-ASR-0.6B", 23.6, full_finetune=True)
        self.assertEqual(cfg_l4, {"train_bs": 2, "grad_accum": 8, "eval_bs": 6, "use_grad_ckpt": True})
        cfg_l4_17b = qwen_mod._compute_qwen_batch_config("Qwen/Qwen3-ASR-1.7B", 23.6, full_finetune=False)
        self.assertEqual(cfg_l4_17b, {"train_bs": 2, "grad_accum": 8, "eval_bs": 4, "use_grad_ckpt": True})

        called: list[str] = []

        class _FakeAdamW:
            def __init__(self, params: Any, lr: float, weight_decay: float, fused: bool = False) -> None:
                called.append(f"adamw:fused={fused}")

        fake_torch = types.SimpleNamespace(optim=types.SimpleNamespace(AdamW=_FakeAdamW))
        fake_bnb = types.ModuleType("bitsandbytes")

        class _FakeAdamW8bit:
            def __init__(self, params: Any, lr: float, weight_decay: float) -> None:
                called.append("bnb8bit")

        fake_bnb.optim = types.SimpleNamespace(AdamW8bit=_FakeAdamW8bit)
        with mock.patch.dict(sys.modules, {"bitsandbytes": fake_bnb}):
            qwen_mod._build_qwen_optimizer([], lr=5e-5, device="cuda", full_finetune=True, torch_mod=fake_torch)
        self.assertEqual(called, ["bnb8bit"])

        called.clear()
        qwen_mod._build_qwen_optimizer([], lr=5e-5, device="cpu", full_finetune=True, torch_mod=fake_torch)
        self.assertEqual(called, ["adamw:fused=False"])

    def test_model_soup_whisper_eval_batch_size_caps_large_v3_and_harvest_dry_run(self) -> None:
        soup_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py", "shobdo_test_soup_wave6")
        self.assertEqual(soup_mod._whisper_eval_batch_size("openai/whisper-large-v3", 16, 4, 23.6), 4)
        self.assertEqual(soup_mod._whisper_eval_batch_size("openai/whisper-large-v3-turbo", 16, 4, 23.6), 16)
        self.assertEqual(soup_mod._whisper_eval_batch_size("openai/whisper-large-v3", 32, 4, 80.0), 32)
        self.assertEqual(soup_mod._whisper_eval_batch_size("openai/whisper-small", 16, 4, 23.6), 16)

        with tempfile.TemporaryDirectory() as tmp:
            rc = soup_mod.main(["--mode", "harvest-ger", "--dry-run", "--out-dir", tmp])
            self.assertEqual(rc, 0)
            data = json.loads((Path(tmp) / "eval_metrics.json").read_text(encoding="utf-8"))
            self.assertTrue(data["dry_run"])
            self.assertEqual(data["mode"], "harvest-ger")

    def test_research_graph_proposes_wave6_apex_experiments_at_priority_zero(self) -> None:
        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_wave6")
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_wave6")
        graph = {
            "nodes": {
                "V4-CORPUS-GATED-1500H": {"exp_id": "V4-CORPUS-GATED-1500H", "track": "asr_corpus", "status": "KEEP"},
                "V5-ENS-EVAL-04": {"exp_id": "V5-ENS-EVAL-04", "track": "asr_ensemble", "status": "KEEP"},
                "V6-GER-HARVEST-REAL-01": {"exp_id": "V6-GER-HARVEST-REAL-01", "track": "asr_pseudo", "status": "KEEP"},
            },
            "edges": [],
            "families": {},
        }
        props = rg.propose_next_experiments(graph, active_ids=set(), pending_ids=set(), corpus_ready=True)
        by_id = {p["exp_id"]: p for p in props}
        for eid in (
            "V6-CORPUS-YODAS-2500H",
            "V6-TURBO-FULL-01",
            "V6-QWEN3-06B-FULL-01",
            "V6-ENS-SUPER-05",
            "V6-GER-REAL-01",
        ):
            self.assertIn(eid, by_id)
            self.assertEqual(ar._queue_priority_key({"exp_id": eid}), 0)
        self.assertEqual(by_id["V6-TURBO-FULL-01"]["tiers"], "V6E1,V5E1")
        self.assertIn("--full-finetune", by_id["V6-TURBO-FULL-01"]["args"])
        self.assertIn("--full-finetune", by_id["V6-QWEN3-06B-FULL-01"]["args"])
        self.assertEqual(by_id["V6-CORPUS-YODAS-2500H"]["tiers"], "CPU-HM,CPU")

        graph_no_h = {
            "nodes": {"V4-CORPUS-GATED-1500H": {"exp_id": "V4-CORPUS-GATED-1500H", "track": "asr_corpus", "status": "KEEP"}},
            "edges": [],
            "families": {},
        }
        props_nh = rg.propose_next_experiments(graph_no_h, active_ids=set(), pending_ids=set(), corpus_ready=True)
        ids_nh = {p["exp_id"] for p in props_nh}
        self.assertIn("V6-GER-HARVEST-REAL-01", ids_nh)
        self.assertNotIn("V6-GER-REAL-01", ids_nh)
        self.assertEqual(ar._queue_priority_key({"exp_id": "V6-GER-HARVEST-REAL-01"}), 0)

    def test_deploy_live_gradio_space_validates_bundle_and_shobdo_transcribe_cli_dry_run(self) -> None:
        dep_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "deploy_live_gradio_space.py", "shobdo_test_deploy_live")
        info = dep_mod.validate_gradio_bundle(REPO_ROOT / "hf_space_live")
        self.assertEqual(info["frontmatter"]["sdk"], "gradio")
        self.assertEqual(info["frontmatter"]["license"], "apache-2.0")

        from shobdo_v3.transcribe import format_srt
        srt = format_srt([{"start": 0.0, "end": 2.4, "text": "নমস্কার বাংলাদেশ"}])
        self.assertIn("00:00:00,000 --> 00:00:02,400", srt)
        self.assertIn("নমস্কার বাংলাদেশ", srt)

        proc = subprocess.run(
            [sys.executable, "-m", "shobdo.cli", "transcribe", "--dry-run", "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["repo_id"], "muhib-karim/shobdo-v3-asr-mobile")


class TestWave7WerToZeroPush(unittest.TestCase):
    def test_wave7_proposals_gate_corpus_continuation_and_new_pushes(self) -> None:
        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_wave7")
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_wave7")
        graph = {
            "nodes": {
                "V4-CORPUS-GATED-1500H": {"exp_id": "V4-CORPUS-GATED-1500H", "track": "asr_corpus", "status": "KEEP"},
                "V6-CORPUS-YODAS-2500H": {"exp_id": "V6-CORPUS-YODAS-2500H", "track": "asr_corpus", "status": "KEEP"},
                "V5-MOB-1300H-PUSH-M7": {"exp_id": "V5-MOB-1300H-PUSH-M7", "track": "asr_mobile", "status": "KEEP"},
                "V5-ENS-EVAL-04": {"exp_id": "V5-ENS-EVAL-04", "track": "asr_ensemble", "status": "KEEP"},
                "V6-ENS-SUPER-05": {"exp_id": "V6-ENS-SUPER-05", "track": "asr_ensemble", "status": "CRASH"},
            },
            "edges": [],
            "families": {},
        }
        props = {
            p["exp_id"]: p
            for p in rg.propose_next_experiments(graph, active_ids=set(), pending_ids=set(), corpus_ready=True)
        }
        for eid in (
            "V7-CORPUS-YODAS-1850H",
            "V7-MOB-1426H-APEX-01",
            "V7-MOB-BEN10-01",
            "V7-FLAG-CUDA-FULL-01",
            "V7-ENS-SUPER-06",
        ):
            self.assertIn(eid, props)
            if eid.startswith("V8-RAMBLER-ZIPFORMER-"):
                self.assertEqual(ar._queue_priority_key({"exp_id": eid}), -1)
            else:
                self.assertEqual(ar._queue_priority_key({"exp_id": eid}), 0)
        self.assertNotIn("V7-CORPUS-YODAS-2200H", props)
        y_args = props["V7-CORPUS-YODAS-1850H"]["args"]
        self.assertEqual(y_args[y_args.index("--yodas31-start-shard") + 1], "8")
        self.assertEqual(y_args[y_args.index("--vaani-ext-start-shard") + 1], "420")
        self.assertEqual(props["V7-CORPUS-YODAS-1850H"]["tiers"], "CPU-HM,CPU")
        self.assertIn("--full-finetune", props["V7-FLAG-CUDA-FULL-01"]["args"])
        self.assertEqual(props["V7-FLAG-CUDA-FULL-01"]["tiers"], "A100,G4,L4")
        self.assertIn("--warm-start-root", props["V7-MOB-BEN10-01"]["args"])

        graph["nodes"]["V7-CORPUS-YODAS-1850H"] = {
            "exp_id": "V7-CORPUS-YODAS-1850H",
            "track": "asr_corpus",
            "status": "KEEP",
        }
        props2 = {
            p["exp_id"]: p
            for p in rg.propose_next_experiments(graph, active_ids=set(), pending_ids=set(), corpus_ready=True)
        }
        self.assertIn("V7-CORPUS-YODAS-2200H", props2)
        self.assertNotIn("V7-CORPUS-YODAS-2500H", props2)
        y2 = props2["V7-CORPUS-YODAS-2200H"]["args"]
        self.assertEqual(y2[y2.index("--yodas31-start-shard") + 1], "20")

    def test_wave7_mobile_challenger_promotes_on_new_best(self) -> None:
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_wave7_promote")
        spec = {
            "exp_id": "V7-MOB-BEN10-01",
            "track": "asr_mobile",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "challengers/v7_mobile_ben10",
        }
        better = {"history": [{"step": 400, "metrics": {"fleurs_bn_test": {"wer_pct": 18.0}, "subakko_bd_test": {"wer_pct": 13.5}}}]}
        out = ar.evaluate_experiment_outcome(spec, better, None, 16.98, rc=0)
        self.assertEqual(out["status"], "KEEP")
        self.assertTrue(out["promote"])
        worse = {"history": [{"step": 400, "metrics": {"fleurs_bn_test": {"wer_pct": 19.0}, "subakko_bd_test": {"wer_pct": 15.0}}}]}
        out_w = ar.evaluate_experiment_outcome(spec, worse, None, 16.98, rc=0)
        self.assertEqual(out_w["status"], "DISCARD")
        self.assertFalse(out_w["promote"])

    def test_wave7_env_float_override_keeps_safe_floor_defaults(self) -> None:
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_wave7_env")
        launch = load_script_module(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py", "shobdo_test_launch_wave7_env")
        self.assertEqual(ar.MIN_CU_RESERVE, 1000.0)
        self.assertEqual(launch.MIN_RESERVE_FLOOR_CU, 1000.0)
        old = os.environ.pop("SHOBDO_MIN_CU_RESERVE", None)
        old_vms = os.environ.pop("SHOBDO_MAX_CONCURRENT_VMS", None)
        try:
            self.assertEqual(ar._env_float("SHOBDO_MIN_CU_RESERVE", 1000.0), 1000.0)
            os.environ["SHOBDO_MIN_CU_RESERVE"] = "90"
            self.assertEqual(ar._env_float("SHOBDO_MIN_CU_RESERVE", 1000.0), 90.0)
            self.assertEqual(launch._effective_max_vms(8), 8)
            self.assertEqual(launch._effective_max_vms(16), 8)
            os.environ["SHOBDO_MAX_CONCURRENT_VMS"] = "10"
            self.assertEqual(launch._effective_max_vms(10), 10)
            self.assertEqual(launch._effective_max_vms(20), 10)
        finally:
            if old is None:
                os.environ.pop("SHOBDO_MIN_CU_RESERVE", None)
            else:
                os.environ["SHOBDO_MIN_CU_RESERVE"] = old
            if old_vms is None:
                os.environ.pop("SHOBDO_MAX_CONCURRENT_VMS", None)
            else:
                os.environ["SHOBDO_MAX_CONCURRENT_VMS"] = old_vms


class TestWave8Project1000x(unittest.TestCase):
    def _graph(self) -> dict:
        return {
            "nodes": {
                "V4-CORPUS-GATED-1500H": {"exp_id": "V4-CORPUS-GATED-1500H", "track": "asr_corpus", "status": "KEEP"},
                "V6-CORPUS-YODAS-2500H": {"exp_id": "V6-CORPUS-YODAS-2500H", "track": "asr_corpus", "status": "KEEP"},
                "V5-MOB-1300H-PUSH-M7": {"exp_id": "V5-MOB-1300H-PUSH-M7", "track": "asr_mobile", "status": "KEEP"},
                "V5-ENS-EVAL-04": {"exp_id": "V5-ENS-EVAL-04", "track": "asr_ensemble", "status": "KEEP"},
                "V6-ENS-SUPER-05": {"exp_id": "V6-ENS-SUPER-05", "track": "asr_ensemble", "status": "CRASH"},
                "V7-CORPUS-YODAS-2500H": {"exp_id": "V7-CORPUS-YODAS-2500H", "track": "asr_corpus", "status": "KEEP"},
                "V7-MOB-1426H-APEX-01": {"exp_id": "V7-MOB-1426H-APEX-01", "track": "asr_mobile", "status": "KEEP"},
                "V7-FLAG-CUDA-FULL-01": {"exp_id": "V7-FLAG-CUDA-FULL-01", "track": "asr_flagship", "status": "KEEP"},
                "V7-ENS-SUPER-06": {"exp_id": "V7-ENS-SUPER-06", "track": "asr_ensemble", "status": "KEEP"},
            },
            "edges": [],
            "families": {},
        }

    def test_wave8_proposals_are_queued_gated_and_prioritized(self) -> None:
        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_wave8")
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_wave8")
        graph = self._graph()
        props = {
            p["exp_id"]: p
            for p in rg.propose_next_experiments(graph, active_ids=set(), pending_ids=set(), corpus_ready=True)
        }
        for eid in (
            "V8-PSEUDO-100K-01",
            "V8-RAMBLER-ZIPFORMER-01",
            "V8-RAMBLER-ZIPFORMER-02",
            "V8-MOB-APEX-02",
            "V8-MOB-CLEAN-DICTATION-06",
            "V8-FLAG-CUDA-FULL-02",
            "V8-QWEN3-17B-LORA-03",
            "V8-ENS-SUPER-07",
            "V9-FLAG-LARGEV3-FULL-01",
            "V9-QWEN3-17B-FULL-01",
        ):
            self.assertIn(eid, props)
            if eid.startswith("V8-RAMBLER-ZIPFORMER-"):
                self.assertEqual(ar._queue_priority_key({"exp_id": eid}), -1)
            else:
                self.assertEqual(ar._queue_priority_key({"exp_id": eid}), 0)
            for field in ("tiers", "max_hours", "local_dir", "hypothesis", "script"):
                self.assertTrue(props[eid].get(field), f"{eid} missing {field}")
        # Gated children stay out until their parent records KEEP.
        self.assertNotIn("V8-MOB-PSEUDO-04", props)
        self.assertNotIn("V8-FLAG-PSEUDO-05", props)
        self.assertNotIn("V8-MOB-ULTIMATE-07", props)
        self.assertNotIn("V8-FLAG-CUDA-FULL-03", props)

        pseudo = props["V8-PSEUDO-100K-01"]
        self.assertEqual(pseudo["script"], "scripts/v3/model_soup_v3.py")
        self.assertIn("--out-rel", pseudo["args"])
        self.assertEqual(pseudo["args"][pseudo["args"].index("--out-rel") + 1], "pseudo/consensus_100k_v1.parquet")
        self.assertEqual(pseudo["args"][pseudo["args"].index("--max-clips") + 1], "100000")
        ext = props["V8-RAMBLER-ZIPFORMER-01"]
        self.assertEqual(ext["script"], "scripts/v3/eval_external_baseline_v3.py")
        self.assertEqual(ext["tiers"], "CPU-HM,CPU")
        self.assertEqual(ext["args"][ext["args"].index("--precision") + 1], "int8")
        self.assertEqual(ext["args"][ext["args"].index("--model-repo") + 1], "SayedShaun/bangla-zipformer-onnx")
        self.assertEqual(props["V8-RAMBLER-ZIPFORMER-02"]["args"][props["V8-RAMBLER-ZIPFORMER-02"]["args"].index("--precision") + 1], "fp32")
        apex = props["V8-MOB-APEX-02"]
        self.assertEqual(apex["args"][apex["args"].index("--max-steps") + 1], "42000")
        self.assertIn("--full-finetune", apex["args"])
        cuda = props["V8-FLAG-CUDA-FULL-02"]
        self.assertEqual(cuda["args"][cuda["args"].index("--max-steps") + 1], "32000")
        ens = props["V8-ENS-SUPER-07"]
        self.assertIn("--extra-candidates", ens["args"])
        extra_s = ens["args"][ens["args"].index("--extra-candidates") + 1]
        self.assertIn("challengers/asr_v7_ben10_lora", extra_s)
        self.assertEqual(props["V9-FLAG-LARGEV3-FULL-01"]["tiers"], "A100")
        self.assertIn("--full-finetune", props["V9-FLAG-LARGEV3-FULL-01"]["args"])
        self.assertEqual(props["V9-FLAG-LARGEV3-FULL-01"]["args"][props["V9-FLAG-LARGEV3-FULL-01"]["args"].index("--base-model") + 1], "openai/whisper-large-v3")
        self.assertIn("--full-finetune", props["V9-QWEN3-17B-FULL-01"]["args"])
        self.assertNotIn("V9-MOB-PSEUDO-ITER2-01", props)

        graph["nodes"]["V8-PSEUDO-100K-01"] = {"exp_id": "V8-PSEUDO-100K-01", "track": "asr_pseudo", "status": "KEEP"}
        props2 = {
            p["exp_id"]: p
            for p in rg.propose_next_experiments(graph, active_ids=set(), pending_ids=set(), corpus_ready=True)
        }
        for eid in ("V8-MOB-PSEUDO-04", "V8-FLAG-PSEUDO-05"):
            self.assertIn(eid, props2)
            args = props2[eid]["args"]
            self.assertIn("--pseudo-manifest", args)
            self.assertEqual(
                args[args.index("--pseudo-manifest") + 1],
                "muhib-karim/shobdo-v3-asr-corpus::pseudo/consensus_100k_v1.parquet",
            )
            self.assertIn("--warm-start-root", args)
        self.assertNotIn("V8-MOB-ULTIMATE-07", props2)

        graph["nodes"]["V8-MOB-APEX-02"] = {"exp_id": "V8-MOB-APEX-02", "track": "asr_mobile", "status": "KEEP"}
        graph["nodes"]["V8-FLAG-CUDA-FULL-02"] = {"exp_id": "V8-FLAG-CUDA-FULL-02", "track": "asr_flagship", "status": "KEEP"}
        graph["nodes"]["V8-MOB-PSEUDO-04"] = {"exp_id": "V8-MOB-PSEUDO-04", "track": "asr_mobile", "status": "KEEP"}
        props3 = {
            p["exp_id"]: p
            for p in rg.propose_next_experiments(graph, active_ids=set(), pending_ids=set(), corpus_ready=True)
        }
        self.assertIn("V8-MOB-ULTIMATE-07", props3)
        self.assertIn("V8-FLAG-CUDA-FULL-03", props3)
        self.assertIn("V9-MOB-PSEUDO-ITER2-01", props3)
        self.assertEqual(props3["V8-MOB-ULTIMATE-07"]["args"][props3["V8-MOB-ULTIMATE-07"]["args"].index("--max-steps") + 1], "50000")

    def test_wer_trend_board_collects_frontier_and_checks_freshness(self) -> None:
        wt = load_script_module(REPO_ROOT / "scripts" / "v3" / "build_wer_trend.py", "shobdo_test_wer_trend")
        tsv = "\n".join(
            [
                "exp_id\ttrack\thf_repo\thf_subdir\tcommit\tgpu\tstep_or_epoch\tprimary_metric\tprimary_val\tsecondary_summary\tstatus\thypothesis",
                "V3-MOB-000\tasr_mobile\tr\troot\tc\tT4\tstep_0\tmobile_composite_wer_pct\t122.0\tfleurs=115.83;subak=128.17;noisy=131.09;ben10=141.53;cv=155.64\tBASELINE\tbase",
                "V5-MOB-X\tasr_mobile\tr\troot\tc\tT4\tstep_1000\tmobile_composite_wer_pct\t18.0\tfleurs=19.0;subak=17.0;noisy=31.0;ben10=72.0\tKEEP\tgood",
                "V5-MOB-Y\tasr_mobile\tr\troot\tc\tT4\tstep_1200\tmobile_composite_wer_pct\t17.5\tfleurs=18.0;subak=17.0;noisy=30.0;ben10=70.0\tDISCARD\tnot keep",
                "V3-ASR-000\tasr_flagship\tr\troot\tc\tT4\tstep_0\tasr_composite_wer_pct\t94.28\tfleurs=90.23;subak=95.45;noisy=101.37;ben10=91.34;cv=91.34\tBASELINE\tbase",
                "V3-ASR-BEST\tasr_flagship\tr\troot\tc\tL4\tstep_2400\tasr_composite_wer_pct\t32.79\tfleurs=24.54;subak=21.76;noisy=37.23;ben10=73.31;cv=31.84\tKEEP\tbest",
                "V4-GER-QWEN06B-01\tasr_ger\tr\troot\tc\tL4\tstep_3500\tger_composite_wer_pct\t6.77\traw=10.55;red_pp=3.78\tKEEP\tger",
            ]
        ) + "\n"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tsv_path = tmp / "ledger.tsv"
            tsv_path.write_text(tsv, encoding="utf-8")
            data = wt.collect(wt.load_rows(tsv_path))
            mob = data["tracks"]["asr_mobile"]
            self.assertEqual(mob["baseline"], 122.0)
            self.assertEqual(mob["best"], 18.0)
            self.assertEqual(mob["best_exp"], "V5-MOB-X")
            self.assertEqual(mob["relative_reduction_pct"], 85.2)
            self.assertEqual(mob["gap_to_5pp"], 13.0)
            self.assertEqual(data["north_star_target_wer_pct"], 5.0)
            self.assertEqual(mob["keeps"], 1)
            self.assertEqual(data["tracks"]["asr_flagship"]["best"], 32.79)
            self.assertEqual(data["tracks"]["asr_ger"]["best"], 6.77)
            self.assertAlmostEqual(data["splits"]["fleurs"]["wer_pct"], 19.0)
            self.assertEqual(data["splits"]["fleurs"]["exp_id"], "V5-MOB-X")
            self.assertAlmostEqual(data["splits"]["cv"]["wer_pct"], 31.84)
            self.assertEqual(data["best_4split"][0]["exp_id"], "V5-MOB-X")
            imp_ids = [e["exp_id"] for e in data["improvements"]]
            self.assertIn("V5-MOB-X", imp_ids)
            self.assertIn("V3-ASR-BEST", imp_ids)

            md_path = tmp / "WER_TREND.md"
            json_path = tmp / "wer_trend.json"
            self.assertEqual(
                wt.main(["--tsv", str(tsv_path), "--out-md", str(md_path), "--out-json", str(json_path)]),
                0,
            )
            self.assertIn("V5-MOB-X", md_path.read_text(encoding="utf-8"))
            self.assertEqual(
                wt.main(["--tsv", str(tsv_path), "--out-md", str(md_path), "--out-json", str(json_path), "--check"]),
                0,
            )
            md_path.write_text(md_path.read_text(encoding="utf-8") + "\nstale\n", encoding="utf-8")
            self.assertEqual(
                wt.main(["--tsv", str(tsv_path), "--out-md", str(md_path), "--out-json", str(json_path), "--check"]),
                1,
            )

    def test_model_soup_exposes_pseudo_out_rel_and_extra_candidates(self) -> None:
        soup = load_script_module(REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py", "shobdo_test_soup_wave8")
        args = soup.build_parser().parse_args(
            ["--mode", "pseudo", "--out-rel", "pseudo/custom.parquet", "--extra-candidates", "repo::sub"]
        )
        self.assertEqual(args.out_rel, "pseudo/custom.parquet")
        self.assertEqual(args.extra_candidates, "repo::sub")

    def test_external_rambler_baseline_outcome_reports_comparable_wer(self) -> None:
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_wave8_ext")
        ext = load_script_module(
            REPO_ROOT / "scripts" / "v3" / "eval_external_baseline_v3.py", "shobdo_test_ext_baseline"
        )
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(
                ext.main(["--dry-run", "--out-dir", td, "--precision", "int8"]),
                0,
            )
        payload = {
            "asr": {
                "rambler_zipformer_int8_beam": {
                    "status": "ok",
                    "mobile_composite_wer_pct": 14.44,
                    "flagship_composite_wer_pct": 18.1,
                    "mean4_wer_pct": 20.2,
                }
            }
        }
        out = ar.evaluate_experiment_outcome(
            {"exp_id": "V8-RAMBLER-ZIPFORMER-01", "track": "asr_sota_bench", "hf_repo": "x", "hf_subdir": ""},
            payload,
            None,
            None,
            rc=0,
        )
        self.assertEqual(out["status"], "KEEP")
        self.assertEqual(out["primary_metric"], "sota_models_ok")
        self.assertIn("rambler_zipformer_int8_beam:mobile=14.44", out["secondary_summary"])


if __name__ == "__main__":
    unittest.main()
