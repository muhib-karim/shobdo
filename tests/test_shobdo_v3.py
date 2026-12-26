"""Unit & integration tests for Shobdo v3 runtime, pharma grounding, doc synth, CLI, server, and launcher."""

from __future__ import annotations

import ast
import contextlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import types
import unicodedata
import unittest
from unittest import mock
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests._helpers import (
    assert_all_numbers_finite,
    http_request,
    load_script_module,
    make_png_bytes,
    run_node_check,
    run_node_json,
    server_ctx,
    strict_json_loads,
    write_png,
    write_wav,
)


@contextlib.contextmanager
def _doc_synth_context():
    """Import shobdo_v3.doc_synth using a minimal stdlib PIL stub when Pillow is absent."""
    if importlib.util.find_spec("PIL") is not None:
        yield importlib.import_module("shobdo_v3.doc_synth")
        return

    class _FakeFont:
        def __init__(self, path: str = "", size: int = 16) -> None:
            self.path = path
            self.size = size

    class _FakeDraw:
        def text(self, *args, **kwargs) -> None:
            return None

        def line(self, *args, **kwargs) -> None:
            return None

        def ellipse(self, *args, **kwargs) -> None:
            return None

        def rectangle(self, *args, **kwargs) -> None:
            return None

        def textbbox(self, xy, text, font=None):
            return (0, 0, max(10, len(str(text)) * 10), 22)

    class _FakeImage:
        def __init__(self, mode: str = "RGB", size: tuple[int, int] = (64, 64)) -> None:
            self.mode = mode
            self.size = size

        def convert(self, mode: str) -> "_FakeImage":
            return _FakeImage(mode, self.size)

        def rotate(self, angle: float, **kwargs) -> "_FakeImage":
            return _FakeImage(self.mode, self.size)

        def filter(self, flt) -> "_FakeImage":
            return _FakeImage(self.mode, self.size)

        def paste(self, im, box=None, mask=None) -> None:
            return None

        def save(self, fp, format: str = "PNG", **kwargs) -> None:
            data = make_png_bytes(4, 4)
            if hasattr(fp, "write"):
                fp.write(data)
            else:
                Path(fp).write_bytes(data)

    pil_pkg = types.ModuleType("PIL")
    img_mod = types.ModuleType("PIL.Image")
    img_mod.Image = _FakeImage
    img_mod.Resampling = types.SimpleNamespace(BICUBIC=3)
    img_mod.new = lambda mode, size, color=None: _FakeImage(mode, size)
    img_mod.open = lambda fp: _FakeImage("RGB", (64, 64))

    draw_mod = types.ModuleType("PIL.ImageDraw")
    draw_mod.ImageDraw = _FakeDraw
    draw_mod.Draw = lambda im: _FakeDraw()

    filter_mod = types.ModuleType("PIL.ImageFilter")
    filter_mod.GaussianBlur = lambda radius=1.0: ("blur", radius)

    font_mod = types.ModuleType("PIL.ImageFont")
    font_mod.FreeTypeFont = _FakeFont
    font_mod.Layout = types.SimpleNamespace(RAQM=1, BASIC=0)
    font_mod.truetype = lambda path, size=16, layout_engine=0: _FakeFont(str(path), int(size))

    feat_mod = types.ModuleType("PIL.features")
    feat_mod.check = lambda name: False

    pil_pkg.Image = img_mod
    pil_pkg.ImageDraw = draw_mod
    pil_pkg.ImageFilter = filter_mod
    pil_pkg.ImageFont = font_mod
    pil_pkg.features = feat_mod

    patches = {
        "PIL": pil_pkg,
        "PIL.Image": img_mod,
        "PIL.ImageDraw": draw_mod,
        "PIL.ImageFilter": filter_mod,
        "PIL.ImageFont": font_mod,
        "PIL.features": feat_mod,
    }
    had_doc_synth = "shobdo_v3.doc_synth" in sys.modules
    with mock.patch.dict(sys.modules, patches):
        mod = importlib.import_module("shobdo_v3.doc_synth")
        try:
            yield mod
        finally:
            if not had_doc_synth:
                sys.modules.pop("shobdo_v3.doc_synth", None)


class TestShobdoV3HygieneAndImports(unittest.TestCase):
    def test_zero_top_level_heavy_imports_in_shobdo_v3_and_server_cli(self) -> None:
        probe = (
            "import sys, shobdo_v3, shobdo_v3.runtime, shobdo_v3.pharma_bd, shobdo.cli, shobdo.server\n"
            "eng = shobdo_v3.ShobdoV3Engine()\n"
            "st = eng.status(dry_run=True)\n"
            "assert st['dgda_catalog_count'] == len(shobdo_v3.pharma_bd.BD_MEDICINES) >= 87\n"
            "heavy = sorted({'torch', 'transformers', 'peft', 'qwen_tts', 'PIL', 'numpy', 'scipy', 'soundfile', 'onnxruntime'} & set(sys.modules))\n"
            "assert not heavy, f'Unexpected heavy imports: {heavy}'\n"
            "print('V3_CLEAN_IMPORTS')\n"
        )
        proc = subprocess.run([sys.executable, "-c", probe], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual((proc.returncode, proc.stdout.strip()), (0, "V3_CLEAN_IMPORTS"), proc.stderr)

    def test_zero_em_dashes_across_v3_owned_files(self) -> None:
        em_dash = chr(0x2014)
        owned = (
            "shobdo_v3/__init__.py",
            "shobdo_v3/runtime.py",
            "shobdo/cli.py",
            "shobdo/server.py",
            "shobdo/openapi_spec.py",
            "docs/openapi.v1.json",
            "pyproject.toml",
            "tests/test_shobdo_v3.py",
            "scripts/v3/train_asr_v3.py",
            "scripts/v3/train_doc_v3.py",
            "scripts/v3/train_tts_v3.py",
            "scripts/v3/launch_v3_job.py",
            "scripts/v3/publish_v3_cards.py",
            "scripts/v3/autoresearch_v3.py",
            "scripts/v3/bench_v3_blind_ab.py",
            "shobdo_v3/dictation.py",
            "shobdo_v3/postprocess.py",
            "autoresearch/v3_program.md",
            "autoresearch/v3_results.tsv",
            "docs/FUTO_AND_MOBILE_SETUP.md",
            "hf_space/app.py",
            "hf_space/README.md",
            "web/apps/v3-bangla-studio.html",
            "web/src/apps/v3_bangla_studio.js",
        )
        for rel in owned:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertFalse(em_dash in txt, f"Em-dash found in {rel}")


class TestPharmaBdAndDocSynth(unittest.TestCase):
    def test_dgda_catalog_grounding_and_spoken_bangla(self) -> None:
        from shobdo_v3.pharma_bd import BD_MEDICINES, schedule_to_spoken_bangla, verify_and_ground_medicine

        self.assertGreaterEqual(len(BD_MEDICINES), 87)
        for item in BD_MEDICINES:
            self.assertEqual(set(item.keys()), {"brand", "generic", "strength", "form"})
            self.assertTrue(all(isinstance(v, str) and v for v in item.values()))

        exact = verify_and_ground_medicine("Napa")
        self.assertTrue(exact["matched"])
        self.assertGreaterEqual(exact["confidence"], 0.99)
        self.assertEqual(exact["entry"]["generic"], "Paracetamol")

        fuzzy = verify_and_ground_medicine("Sergel 20 mg")
        self.assertTrue(fuzzy["matched"])
        self.assertEqual(fuzzy["entry"]["brand"], "Sergel")
        self.assertEqual(fuzzy["entry"]["generic"], "Esomeprazole")

        typo = verify_and_ground_medicine("Maxproo")
        self.assertTrue(typo["matched"])
        self.assertEqual(typo["entry"]["brand"], "Maxpro")

        empty_res = verify_and_ground_medicine("   ")
        self.assertEqual(empty_res, {"matched": False, "confidence": 0.0, "query": "", "entry": None})

        unmatched = verify_and_ground_medicine("zxqnonexistentdrug999")
        self.assertFalse(unmatched["matched"])

        empty_spoken = schedule_to_spoken_bangla([])
        self.assertIn("পাওয়া যায়নি", empty_spoken)

        spoken = schedule_to_spoken_bangla([
            {"brand": "Napa", "strength": "500mg", "dosage": "1+0+1", "timing": "খাওয়ার পর", "duration": "৫ দিন"},
            {"brand": "Sergel", "strength": "20mg", "dosage": "১+০+০", "timing": "খাওয়ার আগে", "duration": "১৪ দিন"},
        ])
        self.assertIn("1 নম্বর ওষুধ Napa 500mg", spoken)
        self.assertIn("সকালে ১টি ও রাতে ১টি", spoken)
        self.assertIn("2 নম্বর ওষুধ Sergel 20mg", spoken)
        self.assertIn("সকালে ১টি", spoken)
        self.assertIn("ডাক্তারের পরামর্শ অনুযায়ী ওষুধ খাবেন", spoken)

    def test_doc_synth_metadata_json_html_and_spoken_bangla(self) -> None:
        with _doc_synth_context() as doc_synth:
            self.assertEqual(doc_synth.to_bn_digits(2026), "২০২৬")
            self.assertEqual(doc_synth.to_bn_digits("105"), "১০৫")

            if getattr(sys.modules.get("PIL"), "__file__", None):
                try:
                    fonts = doc_synth.discover_bangla_fonts()
                except RuntimeError:
                    from PIL import ImageFont

                    fonts = {"bn": ["fake-bn.ttf"], "latin": ["fake-lat.ttf"]}
                    doc_synth._load_font = lambda _p, _s: ImageFont.load_default()  # type: ignore[assignment]
            else:
                fonts = {"bn": ["fake-bn.ttf"], "latin": ["fake-lat.ttf"]}
            rng = random.Random(20261217)

            rx = doc_synth.render_prescription_page(rng, fonts)
            self.assertEqual(rx["task"], "prescription")
            rx_obj = json.loads(rx["target"])
            self.assertEqual(rx_obj["doc_type"], "prescription")
            self.assertTrue(3 <= len(rx_obj["medicines"]) <= 6)
            self.assertEqual(rx_obj["spoken_bangla"], unicodedata.normalize("NFC", rx["meta"]["spoken_bangla"]))
            self.assertIn("ওষুধ", rx_obj["spoken_bangla"])

            porcha = doc_synth.render_porcha_table_page(rng, fonts)
            self.assertEqual(porcha["task"], "porcha_table")
            self.assertIn("<table>", porcha["target"])
            self.assertIn("</table>", porcha["target"])
            self.assertIn("<th>দাগ নং</th>", porcha["target"])
            self.assertTrue(3 <= len(porcha["meta"]["rows"]) <= 5)
            for row in porcha["meta"]["rows"]:
                for cell in row:
                    self.assertIn(unicodedata.normalize("NFC", f"<td>{cell}</td>"), porcha["target"])

            bdoc = doc_synth.render_bangla_doc_page(rng, fonts)
            self.assertEqual(bdoc["task"], "bangla_doc")
            self.assertIn(unicodedata.normalize("NFC", bdoc["meta"]["title"]), bdoc["target"])


class TestShobdoV3EngineRuntime(unittest.TestCase):
    def test_engine_status_ground_and_explain_prescription(self) -> None:
        from shobdo_v3 import HF_REPOS, V3_VERSION, ShobdoV3Engine
        from shobdo_v3.pharma_bd import BD_MEDICINES

        eng = ShobdoV3Engine(asr_repo="custom/asr-v3")
        st = eng.status(dry_run=True)
        self.assertEqual(st["status"], "ok")
        self.assertEqual(st["version"], V3_VERSION)
        self.assertEqual(st["dgda_catalog_count"], len(BD_MEDICINES))
        self.assertGreaterEqual(st["dgda_catalog_count"], 87)
        self.assertEqual(st["hf_repos"]["asr"], "custom/asr-v3")
        self.assertEqual(st["hf_repos"]["doc"], HF_REPOS["doc"])
        self.assertEqual(st["hf_repos"]["tts"], HF_REPOS["tts"])
        self.assertEqual(set(st["backends"].keys()), {"torch", "transformers", "peft", "qwen_tts", "PIL"})
        self.assertEqual(st["loaded_models"], {"asr": False, "doc": False, "tts": False})

        gr = eng.ground_medicine("Napa Extra")
        self.assertTrue(gr["matched"])
        self.assertEqual(gr["entry"]["brand"], "Napa Extra")
        self.assertEqual(gr["catalog_count"], len(BD_MEDICINES))
        with self.assertRaises(ValueError):
            eng.ground_medicine("   ")

        rx_res = eng.explain_prescription({
            "doc_type": "prescription",
            "medicines": [
                {"brand": "Nappa", "dosage": "1+0+1", "timing": "খাওয়ার পর", "duration": "৫ দিন"},
                {"brand": "Monas", "dosage": "0+0+1", "timing": "রাতে ঘুমানোর আগে", "duration": "১ মাস"},
            ],
        })
        self.assertEqual(rx_res["status"], "ok")
        self.assertEqual(rx_res["medicine_count"], 2)
        self.assertEqual(rx_res["matched_count"], 2)
        self.assertEqual(rx_res["medicines"][0]["brand"], "Napa")
        self.assertEqual(rx_res["medicines"][0]["strength"], "500mg")
        self.assertIn("Montelukast", rx_res["medicines"][1]["generic"])
        self.assertIn("সকালে ১টি ও রাতে ১টি", rx_res["spoken_bangla"])
        self.assertIn("রাতে ১টি", rx_res["spoken_bangla"])

        with self.assertRaises(ValueError):
            eng.explain_prescription({"foo": "bar"})

    def test_engine_dry_run_workflows_and_fail_closed_live_paths(self) -> None:
        from shobdo_v3 import ShobdoV3Engine

        eng = ShobdoV3Engine()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wav_in = write_wav(tmp_dir / "sample.wav", sample_rate=16000, n_frames=1600, amplitude=800)
            img_in = write_png(tmp_dir / "rx.png", width=8, height=8)
            wav_out = tmp_dir / "cloned.wav"
            rx_wav_out = tmp_dir / "rx_aloud.wav"

            asr_res = eng.transcribe(wav_in, dry_run=True)
            self.assertTrue(asr_res["dry_run"] and asr_res["file_exists"])
            self.assertEqual(asr_res["sample_rate"], 16000)
            self.assertAlmostEqual(asr_res["duration_s"], 0.1, places=3)
            self.assertTrue(len(asr_res["text"]) > 0)

            for mode in ("auto", "handwriting", "porcha", "prescription"):
                doc_res = eng.read_document(img_in, mode=mode, dry_run=True)
                self.assertEqual((doc_res["status"], doc_res["mode"], doc_res["dry_run"]), ("ok", mode, True))
                if mode == "porcha":
                    self.assertIn("<table>", doc_res["text"])
                if mode == "prescription":
                    self.assertTrue(doc_res["json_valid"])
                    self.assertGreaterEqual(len(doc_res["medicines"]), 2)
                    self.assertIn("Napa", doc_res["spoken_bangla"])

            with self.assertRaises(ValueError):
                eng.read_document(img_in, mode="invalid_mode", dry_run=True)

            tts_res = eng.speak_clone("নমস্কার বাংলাদেশ", ref_audio=wav_in, out_wav=wav_out, dry_run=True)
            self.assertTrue(tts_res["dry_run"] and wav_out.is_file())
            self.assertEqual(tts_res["sample_rate"], 24000)
            self.assertGreater(tts_res["wav_bytes"], 44)
            with wave.open(str(wav_out), "rb") as wf:
                self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()), (1, 2, 24000))
                self.assertEqual(wf.getnframes(), tts_res["num_samples"])

            aloud_res = eng.read_prescription_aloud(img_in, ref_audio=wav_in, out_wav=rx_wav_out, dry_run=True)
            self.assertEqual(aloud_res["workflow"], "prescription_to_cloned_bangla_speech")
            self.assertTrue(rx_wav_out.is_file())
            self.assertEqual(aloud_res["sample_rate"], 24000)
            self.assertIn("Napa", aloud_res["spoken_bangla"])
            self.assertGreater(aloud_res["wav_bytes"], 44)

            with self.assertRaises(FileNotFoundError):
                eng.transcribe(tmp_dir / "missing.wav", dry_run=False)
            with self.assertRaises(FileNotFoundError):
                eng.read_document(tmp_dir / "missing.png", mode="prescription", dry_run=False)
            with self.assertRaises(ValueError):
                eng.speak_clone("টেক্সট", ref_audio=None, dry_run=False)
            with self.assertRaises(FileNotFoundError):
                eng.speak_clone("টেক্সট", ref_audio=tmp_dir / "missing_ref.wav", dry_run=False)


class TestShobdoV3CliAndServer(unittest.TestCase):
    def test_v3_cli_help_and_all_seven_subcommands(self) -> None:
        from shobdo.cli import main

        for args in (
            ["v3", "--help"],
            ["v3", "status", "--help"],
            ["v3", "ground-med", "--help"],
            ["v3", "explain-rx", "--help"],
            ["v3", "transcribe", "--help"],
            ["v3", "read-doc", "--help"],
            ["v3", "read-prescription", "--help"],
            ["v3", "speak-clone", "--help"],
            ["v3", "dictate", "--help"],
            ["v3", "listen", "--help"],
            ["v3", "autoresearch-status", "--help"],
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as ctx:
                main(args)
            self.assertEqual(ctx.exception.code, 0, f"Help failed for {args}")

        def _run_cli(*cli_args: str) -> str:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                main(list(cli_args))
            return buf.getvalue()

        from shobdo_v3.pharma_bd import BD_MEDICINES

        st_json = strict_json_loads(_run_cli("v3", "status", "--json"))
        self.assertEqual(st_json["dgda_catalog_count"], len(BD_MEDICINES))
        self.assertGreaterEqual(st_json["dgda_catalog_count"], 87)
        self.assertIn("DGDA", _run_cli("v3", "status").upper())

        gm_json = strict_json_loads(_run_cli("v3", "ground-med", "Napa", "--json"))
        self.assertTrue(gm_json["matched"])
        self.assertIn("Paracetamol", _run_cli("v3", "ground-med", "Napa"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rx_path = tmp_dir / "rx.json"
            rx_payload = {"doc_type": "prescription", "medicines": [{"brand": "Napa", "dosage": "1+0+1", "timing": "খাওয়ার পর", "duration": "৫ দিন"}]}
            rx_path.write_text(json.dumps(rx_payload, ensure_ascii=False), encoding="utf-8")

            rx_inline = strict_json_loads(_run_cli("v3", "explain-rx", json.dumps(rx_payload, ensure_ascii=False), "--json"))
            rx_file = strict_json_loads(_run_cli("v3", "explain-rx", str(rx_path), "--json"))
            self.assertEqual(rx_inline["spoken_bangla"], rx_file["spoken_bangla"])
            self.assertIn("সকালে ১টি ও রাতে ১টি", _run_cli("v3", "explain-rx", str(rx_path)))

            wav_in = write_wav(tmp_dir / "in.wav", sample_rate=16000, n_frames=1600, amplitude=700)
            img_in = write_png(tmp_dir / "rx.png", width=8, height=8)
            clone_out = tmp_dir / "clone.wav"
            rx_out = tmp_dir / "rx_out.wav"

            asr_j = strict_json_loads(_run_cli("v3", "transcribe", str(wav_in), "--dry-run", "--json"))
            self.assertTrue(asr_j["dry_run"] and asr_j["text"])
            self.assertTrue(len(_run_cli("v3", "transcribe", str(wav_in), "--dry-run").strip()) > 0)

            doc_j = strict_json_loads(_run_cli("v3", "read-doc", str(img_in), "--mode", "prescription", "--dry-run", "--json"))
            self.assertTrue(doc_j["json_valid"] and len(doc_j["medicines"]) >= 2)
            porcha_txt = _run_cli("v3", "read-doc", str(img_in), "--mode", "porcha", "--dry-run")
            self.assertIn("<table>", porcha_txt)

            sc_j = strict_json_loads(_run_cli("v3", "speak-clone", "বাংলাদেশ", "--ref-audio", str(wav_in), "--out-wav", str(clone_out), "--dry-run", "--json"))
            self.assertTrue(clone_out.is_file() and sc_j["sample_rate"] == 24000)

            rp_j = strict_json_loads(_run_cli("v3", "read-prescription", str(img_in), "--ref-audio", str(wav_in), "--out-wav", str(rx_out), "--dry-run", "--json"))
            self.assertTrue(rx_out.is_file() and rp_j["workflow"] == "prescription_to_cloned_bangla_speech")
            self.assertIn("Napa", rp_j["spoken_bangla"])

            listen_j = strict_json_loads(_run_cli("v3", "listen", str(wav_in), "--tier", "mobile-q5_0", "--dry-run", "--json"))
            self.assertTrue(listen_j["dry_run"] and listen_j["status"] == "ok")
            self.assertEqual(listen_j["tier"], "mobile-q5_0")
            self.assertTrue(len(listen_j["text"]) > 0)

            tsv_tmp = tmp_dir / "v3_results.tsv"
            tsv_tmp.write_text("exp_id\ttrack\tstatus\nE1\tasr_mobile\tKEEP\n", encoding="utf-8")
            st_tmp = tmp_dir / "state.json"
            st_tmp.write_text(json.dumps({"status": "running", "active": {"E1": {}}}), encoding="utf-8")
            ar_j = strict_json_loads(_run_cli("v3", "autoresearch-status", "--tsv-path", str(tsv_tmp), "--state-path", str(st_tmp), "--json"))
            self.assertEqual(ar_j["status"], "ok")
            self.assertEqual(ar_j["count"], 1)
            self.assertEqual(ar_j["experiments"][0]["exp_id"], "E1")

    def test_v3_http_server_routes_and_openapi(self) -> None:
        from shobdo.server import ShobdoBackend
        from shobdo_v3 import V3_VERSION
        from shobdo_v3.pharma_bd import BD_MEDICINES

        with server_ctx(ShobdoBackend()) as (_srv, base):
            st_code, _, st_raw = http_request(f"{base}/v3/status")
            st_obj = strict_json_loads(st_raw.decode("utf-8"))
            assert_all_numbers_finite(st_obj)
            self.assertEqual((st_code, st_obj["status"], st_obj["version"], st_obj["dgda_catalog_count"]), (200, "ok", V3_VERSION, len(BD_MEDICINES)))

            g_code, _, g_raw = http_request(
                f"{base}/v3/pharma/ground",
                method="POST",
                data=json.dumps({"name": "Sergel 20mg"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            g_obj = strict_json_loads(g_raw.decode("utf-8"))
            self.assertEqual((g_code, g_obj["matched"], g_obj["entry"]["brand"]), (200, True, "Sergel"))

            e_code, _, e_raw = http_request(
                f"{base}/v3/prescription/explain",
                method="POST",
                data=json.dumps({
                    "doc_type": "prescription",
                    "medicines": [{"brand": "Napa", "dosage": "1+0+1", "timing": "খাওয়ার পর", "duration": "৫ দিন"}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            e_obj = strict_json_loads(e_raw.decode("utf-8"))
            self.assertEqual((e_code, e_obj["status"], e_obj["medicine_count"], e_obj["matched_count"]), (200, "ok", 1, 1))
            self.assertIn("সকালে ১টি ও রাতে ১টি", e_obj["spoken_bangla"])

            for route, bad_body in (
                ("/v3/pharma/ground", b"{}"),
                ("/v3/pharma/ground", b'{"name": "   "}'),
                ("/v3/prescription/explain", b"{}"),
                ("/v3/prescription/explain", b'{"medicines": "not-a-list"}'),
            ):
                b_code, _, b_raw = http_request(
                    f"{base}{route}",
                    method="POST",
                    data=bad_body,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(b_code, 400)
                self.assertIn("error", strict_json_loads(b_raw.decode("utf-8")))

            spec_code, _, spec_raw = http_request(f"{base}/v1/openapi.json")
            spec_obj = strict_json_loads(spec_raw.decode("utf-8"))
            self.assertEqual(spec_code, 200)
            for ep in ("/v3/status", "/v3/pharma/ground", "/v3/prescription/explain"):
                self.assertIn(ep, spec_obj["paths"])

            m_code, _, m_raw = http_request(f"{base}/v1/metrics")
            metrics = strict_json_loads(m_raw.decode("utf-8"))
            self.assertEqual(m_code, 200)
            self.assertNotIn("/unmatched", metrics["endpoints"])
            for ep in ("/v3/status", "/v3/pharma/ground", "/v3/prescription/explain"):
                self.assertIn(ep, metrics["endpoints"])


class TestLaunchV3JobSafetyParser(unittest.TestCase):
    def test_launch_v3_job_safety_constants(self) -> None:
        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py", "shobdo_test_launch_v3_job_const")
        self.assertEqual(mod.MAX_TOTAL_SHOBDO_VMS, 8)
        self.assertEqual(mod.MIN_RESERVE_FLOOR_CU, 1000.0)
        self.assertGreaterEqual(mod.DEFAULT_POLL_INTERVAL_S, 60)
        self.assertEqual(mod._tier_flags("CPU-HM"), (["--high-mem"], 45))
        self.assertEqual(mod._tier_flags("CPU"), ([], 45))
        help_res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py"), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(help_res.returncode, 0, help_res.stderr)
        self.assertIn("--stall-minutes", help_res.stdout)
        src = (REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py").read_text(encoding="utf-8")
        self.assertIn("--keep-warm", src)
        self.assertIn("/content/v3_out/eval_metrics.json", src)
        self.assertIn("STALL DETECTED", src)
        self.assertIn("pid_alive", src)
        self.assertIn("export USE_TF=0", src)
        self.assertIn("export TRANSFORMERS_NO_TF=1", src)
        self.assertIn("export USE_FLAX=0", src)
        self.assertIn("export USE_JAX=0", src)
        self.assertIn("export TRANSFORMERS_NO_FLAX=1", src)
        self.assertIn("export TRANSFORMERS_NO_JAX=1", src)
        self.assertIn("ml_dtypes>=0.5", src)

    def test_parse_owned_sessions_filters_maps_and_deduplicates(self) -> None:
        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py", "shobdo_test_launch_v3_job")
        sample_out = "\n".join([
            "[colab] checking sessions...",
            "Run `colab accounts` to inspect quotas.",
            "To silence warnings, set COLAB_SILENT=1.",
            "NAME                ENDPOINT        TIER",
            "----------------------------------------",
            "shobdo-asr          ep-abc123       H100",
            "[shobdo-doc]        ep-def456       A100",
            "other-team-vm       ep-zzz999       T4",
            "?                   ep-mapped       L4",
            "?                   ep-unmapped     T4",
            "shobdo-asr          ep-abc123       H100",
        ])
        ep_map = {"ep-mapped": "shobdo-tts"}
        parsed = mod._parse_owned_sessions(sample_out, endpoint_map=ep_map)
        self.assertEqual(parsed, ["shobdo-asr", "shobdo-doc", "shobdo-tts"])


class TestV3TrainingAndCardsRegressions(unittest.TestCase):
    def test_train_tts_v3_regression_guards(self) -> None:
        tts_path = REPO_ROOT / "scripts" / "v3" / "train_tts_v3.py"
        tts_src = tts_path.read_text(encoding="utf-8")
        self.assertFalse("টাকা টাকা" in tts_src, "Duplicate currency phrase 'টাকা টাকা' found in train_tts_v3.py")
        self.assertFalse("labels=codec_0_labels" in tts_src, "labels=codec_0_labels found in train_tts_v3.py")

        tree = ast.parse(tts_src, filename=str(tts_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "talker":
                for kw in node.keywords:
                    if kw.arg == "labels":
                        self.assertNotIn("codec_0_labels", ast.unparse(kw.value))

        tts_mod = load_script_module(tts_path, "shobdo_test_train_tts_v3")
        for prompt in tts_mod._EVAL_PROMPTS:
            self.assertFalse("টাকা টাকা" in prompt, f"Duplicate currency phrase in _EVAL_PROMPTS: {prompt}")

    def test_train_doc_v3_defaults_and_composite_score(self) -> None:
        doc_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_doc_v3.py", "shobdo_test_train_doc_v3")
        args = doc_mod.parse_args([])
        self.assertGreaterEqual(args.eval_max_tokens, 640)
        self.assertEqual(args.max_chaos_shards, 4)
        self.assertEqual(args.lora_r, 24)
        self.assertEqual(args.max_pixels, 0)
        self.assertEqual(args.lr, 0.0)
        self.assertFalse(args.fresh)
        self.assertEqual(args.hf_subdir, "")
        self.assertFalse(args.no_hf_upload)
        self.assertFalse(args.eval_only)
        self.assertFalse(args.task_balanced)
        self.assertTrue(doc_mod.parse_args(["--task-balanced"]).task_balanced)

        score = doc_mod._doc_composite_score({
            "bd_prescription_test": {"brand_f1": 0.8, "dosage_f1": 0.6},
            "porcha_table_test": {"cell_f1": 0.5},
            "bn_htrd_real_test": {"cer_pct": 20.0},
        })
        self.assertAlmostEqual(score, 0.40 * 0.8 + 0.25 * 0.6 + 0.25 * 0.5 + 0.10 * 0.8, places=6)

    def test_train_doc_v3_eval_token_caps(self) -> None:
        doc_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_doc_v3.py", "shobdo_test_train_doc_v3_eval")
        seen_caps: list[int] = []

        class _FakeTensor:
            def __init__(self, cols: int = 4) -> None:
                self.shape = (1, cols)

            def to(self, _dev):
                return self

            def __getitem__(self, _sl):
                return self

        class _FakeInputs(dict):
            def to(self, _dev):
                return self

        class _FakeModel:
            config = types.SimpleNamespace(use_cache=False)
            is_gradient_checkpointing = False

            def eval(self):
                return self

            def train(self):
                return self

            def generate(self, **kwargs):
                seen_caps.append(int(kwargs["max_new_tokens"]))
                return _FakeTensor(8)

        class _FakeProcessor:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return "prompt"

            def __call__(self, text, images, return_tensors="pt", padding=True):
                return _FakeInputs(input_ids=_FakeTensor(4))

            def decode(self, gen, skip_special_tokens=True):
                return '{"doc_type": "prescription", "medicines": [{"brand": "Napa", "dosage": "1+0+1"}]}'

        torch_mod = types.ModuleType("torch")
        torch_mod.inference_mode = contextlib.nullcontext
        jiwer_mod = types.ModuleType("jiwer")
        jiwer_mod.cer = lambda refs, hyps: 0.1
        jiwer_mod.wer = lambda refs, hyps: 0.2
        pil_pkg = types.ModuleType("PIL")
        pil_img = types.ModuleType("PIL.Image")
        pil_img.open = lambda _p: types.SimpleNamespace(convert=lambda _m: "img")
        pil_pkg.Image = pil_img

        eval_sets = {
            "bn_htrd_real_test": [{"image_path": "a.jpg", "prompt": "p", "target": "বাংলা"}],
            "porcha_table_test": [{"image_path": "b.jpg", "prompt": "p", "target": "<table><tr><td>১</td></tr></table>"}],
            "bd_prescription_test": [{"image_path": "c.jpg", "prompt": "p", "target": "{}", "meta": {"medicines": [{"brand": "Napa", "dosage": "1+0+1"}]}}],
        }
        with mock.patch.dict(sys.modules, {"torch": torch_mod, "jiwer": jiwer_mod, "PIL": pil_pkg, "PIL.Image": pil_img}):
            for eval_tok, expected in ((256, [384, 512, 640]), (640, [512, 640, 640]), (800, [512, 800, 800])):
                seen_caps.clear()
                res = doc_mod.evaluate_doc(_FakeModel(), _FakeProcessor(), eval_sets, device="cpu", eval_n=1, eval_max_tokens=eval_tok)
                self.assertEqual(seen_caps, expected, f"Unexpected token caps for eval_max_tokens={eval_tok}")
                self.assertEqual(res["metrics"]["bd_prescription_test"]["json_valid_pct"], 100.0)

    def test_publish_v3_cards_renders_optional_asr_and_tts_metrics(self) -> None:
        pub_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "publish_v3_cards.py", "shobdo_test_publish_v3_cards")
        em_dash = chr(0x2014)

        asr_base = {"fleurs_bn_test": {"wer_pct": 90.0, "cer_pct": 55.0, "n": 100}, "subakko_bd_test": {"wer_pct": 95.0, "cer_pct": 60.0, "n": 100}, "subakko_noisy_5db": {"wer_pct": 101.0, "cer_pct": 68.0, "n": 100}}
        asr_data_min = {"base_model": "openai/whisper-large-v3-turbo", "step": 100, "latest": {"step": 100, "metrics": asr_base}, "history": [{"step": 0, "metrics": asr_base}, {"step": 100, "metrics": asr_base}]}
        tts_data_min = {"base_model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base", "epoch": "epoch_1", "latest": {"epoch": 1, "metrics": {"roundtrip_wer_pct": 42.0, "roundtrip_cer_pct": 20.0, "n_samples": 6}}, "history": [{"epoch": 0, "elapsed_s": 10.0, "metrics": {"roundtrip_wer_pct": 80.0, "roundtrip_cer_pct": 50.0, "n_samples": 6}}, {"epoch": 1, "elapsed_s": 20.0, "metrics": {"roundtrip_wer_pct": 42.0, "roundtrip_cer_pct": 20.0, "n_samples": 6}}]}
        doc_sum = pub_mod._extract_doc_summary(None, None)

        asr_sum_min = pub_mod._extract_asr_summary(asr_data_min, None)
        tts_sum_min = pub_mod._extract_tts_summary(tts_data_min)
        asr_card_min = pub_mod.render_asr_card(asr_sum_min)
        tts_card_min = pub_mod.render_tts_card(tts_sum_min, [])
        roadmap_min = pub_mod.render_roadmap(asr_sum_min, doc_sum, tts_sum_min, None)
        self.assertNotIn("ben10_dialect_test", roadmap_min)
        self.assertNotIn("commonvoice_bn_test", roadmap_min)
        self.assertNotIn("Shobdo-ASR Round-Trip", tts_card_min)
        self.assertNotIn("Shobdo-ASR Round-Trip", roadmap_min)

        asr_ext = {**asr_base, "ben10_dialect_test": {"wer_pct": 31.2, "cer_pct": 14.5, "n": 50}, "commonvoice_bn_test": {"wer_pct": 22.8, "cer_pct": 9.1, "n": 50}}
        asr_data_ext = {"base_model": "openai/whisper-large-v3-turbo", "step": 200, "latest": {"step": 200, "metrics": asr_ext}, "history": [{"step": 0, "metrics": asr_base}, {"step": 200, "metrics": asr_ext}]}
        tts_data_ext = {"base_model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "epoch": "epoch_2", "latest": {"epoch": 2, "metrics": {"roundtrip_wer_pct": 28.0, "roundtrip_cer_pct": 12.0, "shobdo_asr_wer_pct": 19.5, "shobdo_asr_cer_pct": 7.4, "n_samples": 6}}, "history": [{"epoch": 0, "elapsed_s": 10.0, "metrics": {"roundtrip_wer_pct": 80.0, "roundtrip_cer_pct": 50.0, "shobdo_asr_wer_pct": 55.0, "shobdo_asr_cer_pct": 28.0, "n_samples": 6}}, {"epoch": 2, "elapsed_s": 30.0, "metrics": {"roundtrip_wer_pct": 28.0, "roundtrip_cer_pct": 12.0, "shobdo_asr_wer_pct": 19.5, "shobdo_asr_cer_pct": 7.4, "n_samples": 6}}]}

        asr_sum_ext = pub_mod._extract_asr_summary(asr_data_ext, None)
        tts_sum_ext = pub_mod._extract_tts_summary(tts_data_ext)
        asr_card_ext = pub_mod.render_asr_card(asr_sum_ext)
        tts_card_ext = pub_mod.render_tts_card(tts_sum_ext, [])
        roadmap_ext = pub_mod.render_roadmap(asr_sum_ext, doc_sum, tts_sum_ext, None)

        for label, txt in (("asr_min", asr_card_min), ("tts_min", tts_card_min), ("roadmap_min", roadmap_min), ("asr_ext", asr_card_ext), ("tts_ext", tts_card_ext), ("roadmap_ext", roadmap_ext)):
            self.assertNotIn(em_dash, txt, f"Em-dash in {label}")
        self.assertIn("31.20% / 14.50%", asr_card_ext)
        self.assertIn("22.80% / 9.10%", asr_card_ext)
        self.assertIn("`ben10_dialect_test`", roadmap_ext)
        self.assertIn("`commonvoice_bn_test`", roadmap_ext)
        self.assertIn("Shobdo-ASR Round-Trip WER", tts_card_ext)
        self.assertIn("19.50%", tts_card_ext)
        self.assertIn("7.40%", tts_card_ext)
        self.assertIn("Shobdo-ASR Round-Trip WER", roadmap_ext)
        self.assertIn("19.50%", roadmap_ext)

    def test_train_asr_v3_token_caps_and_wave4_flags(self) -> None:
        asr_path = REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py"
        asr_src = asr_path.read_text(encoding="utf-8")
        self.assertNotIn("max_new_tokens=192", asr_src)
        self.assertNotIn("max_new_tokens=200", asr_src)
        self.assertIn("input_ids[:440]", asr_src)

        tree = ast.parse(asr_src, filename=str(asr_path))
        gen_caps = [
            ast.unparse(kw.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "generate"
            for kw in node.keywords
            if kw.arg == "max_new_tokens"
        ]
        self.assertEqual(sorted(gen_caps), ["320", "320", "440"])

        asr_mod = load_script_module(asr_path, "shobdo_test_train_asr_v3")
        seen_caps: list[int] = []

        class _FakeTensor:
            def to(self, **_kw):
                return self

        class _FakeFeatures(dict):
            @property
            def input_features(self):
                return self["input_features"]

            def to(self, **_kw):
                return self["input_features"]

        seen_gen_kwargs: list[dict[str, object]] = []

        class _FakeModel:
            config = types.SimpleNamespace(use_cache=False)

            def eval(self):
                return self

            def train(self):
                return self

            def generate(self, **kwargs):
                seen_caps.append(int(kwargs["max_new_tokens"]))
                seen_gen_kwargs.append(dict(kwargs))
                return [[1, 2, 3]]

        class _FakeFeatureExtractor:
            def __call__(self, wavs, sampling_rate=16000, return_tensors="pt"):
                return _FakeFeatures(input_features=_FakeTensor())

        class _FakeProcessor:
            feature_extractor = _FakeFeatureExtractor()

            def batch_decode(self, gen, skip_special_tokens=True):
                return ["বাংলা"] * len(gen)

        torch_mod = types.ModuleType("torch")
        torch_mod.inference_mode = contextlib.nullcontext
        jiwer_mod = types.ModuleType("jiwer")
        jiwer_mod.wer = lambda refs, hyps: 0.0 if refs == hyps else 1.0
        jiwer_mod.cer = lambda refs, hyps: 0.0 if refs == hyps else 1.0

        with (
            mock.patch.dict(sys.modules, {"torch": torch_mod, "jiwer": jiwer_mod}),
            mock.patch.object(asr_mod, "_load_pcm16", return_value=[0.0] * 160),
        ):
            ev = asr_mod.evaluate_model(
                _FakeModel(),
                _FakeProcessor(),
                {"fleurs_bn_test": [{"path": "dummy.npy", "norm": "বাংলা"}]},
                device="cpu",
                dtype="fp32",
                eval_beams=2,
            )
            ev_greedy = asr_mod.evaluate_model(
                _FakeModel(),
                _FakeProcessor(),
                {"fleurs_bn_test": [{"path": "dummy.npy", "norm": "বাংলা"}]},
                device="cpu",
                dtype="fp32",
                eval_beams=0,
            )
        self.assertEqual(seen_caps, [440, 440])
        self.assertEqual(ev["fleurs_bn_test"]["wer_pct"], 0.0)
        self.assertEqual(ev_greedy["fleurs_bn_test"]["wer_pct"], 0.0)
        self.assertEqual(seen_gen_kwargs[0].get("num_beams"), 2)
        self.assertNotIn("no_repeat_ngram_size", seen_gen_kwargs[0])
        self.assertEqual(seen_gen_kwargs[1].get("num_beams"), 1)
        self.assertNotIn("no_repeat_ngram_size", seen_gen_kwargs[1])

        help_buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["train_asr_v3.py", "--help"]), contextlib.redirect_stdout(help_buf):
            with self.assertRaises(SystemExit) as ctx:
                asr_mod.main()
        self.assertEqual(ctx.exception.code, 0)
        help_txt = help_buf.getvalue()
        for flag in (
            "--full-finetune",
            "--source-balanced",
            "--include-fleurs-train",
            "--noise-prob",
            "--max-telecom",
            "--max-banglish",
            "--speed-perturb-prob",
            "--eval-beams",
            "--lora-train-embeddings",
        ):
            self.assertIn(flag, help_txt)

        seen_calls: list[tuple[bool, bool]] = []
        torch_stub = types.ModuleType("torch")
        torch_stub.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            get_device_capability=lambda _i=0: (7, 0),
            get_device_properties=lambda _i=0: types.SimpleNamespace(total_memory=0),
        )
        torch_stub.bfloat16 = "bf16"
        torch_stub.float16 = "fp16"
        torch_stub.float32 = "fp32"
        hf_stub = types.ModuleType("huggingface_hub")
        hf_stub.HfApi = object
        peft_stub = types.ModuleType("peft")
        peft_stub.LoraConfig = object
        peft_stub.PeftModel = object
        peft_stub.get_peft_model = lambda *a, **k: None
        tr_stub = types.ModuleType("transformers")
        tr_stub.WhisperForConditionalGeneration = object
        tr_stub.WhisperProcessor = object
        tr_stub.get_cosine_schedule_with_warmup = lambda *a, **k: None

        def _probe_build(_cache, **kwargs):
            seen_calls.append((seen_calls.pop()[0], bool(kwargs.get("include_fleurs_train"))))
            raise _GuardProbeStop()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)

            def _path_redirect(p):
                s = str(p)
                return (tmp_root / s.removeprefix("/content/")) if s.startswith("/content/") else Path(p)

            for argv_extra in (
                [],
                ["--full-finetune", "--source-balanced", "--include-fleurs-train", "--noise-prob", "0.35"],
            ):
                with (
                    mock.patch.dict(sys.modules, {"torch": torch_stub, "huggingface_hub": hf_stub, "peft": peft_stub, "transformers": tr_stub}),
                    mock.patch.object(asr_mod, "_ensure_deps", side_effect=lambda full_finetune=False: seen_calls.append((bool(full_finetune), False))),
                    mock.patch.object(asr_mod, "build_datasets", side_effect=_probe_build),
                    mock.patch.object(asr_mod, "Path", side_effect=_path_redirect),
                    mock.patch.object(sys, "argv", ["train_asr_v3.py", *argv_extra]),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    with self.assertRaises(_GuardProbeStop):
                        asr_mod.main()
        self.assertEqual(seen_calls, [(False, False), (True, True)])

    def test_train_doc_v3_task_balanced_flag(self) -> None:
        doc_path = REPO_ROOT / "scripts" / "v3" / "train_doc_v3.py"
        doc_src = doc_path.read_text(encoding="utf-8")
        self.assertIn("--task-balanced", doc_src)
        self.assertIn("args.task_balanced", doc_src)
        doc_mod = load_script_module(doc_path, "shobdo_test_train_doc_v3_tb")
        self.assertFalse(doc_mod.parse_args([]).task_balanced)
        self.assertTrue(doc_mod.parse_args(["--task-balanced"]).task_balanced)

    def test_train_tts_v3_token_caps_and_wave4_flags(self) -> None:
        tts_path = REPO_ROOT / "scripts" / "v3" / "train_tts_v3.py"
        tts_src = tts_path.read_text(encoding="utf-8")
        self.assertNotIn("max_new_tokens=192", tts_src)
        self.assertNotIn("max_new_tokens=200", tts_src)

        tree = ast.parse(tts_src, filename=str(tts_path))
        fn_map = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        whisper_caps = [
            ast.unparse(kw.value)
            for node in ast.walk(fn_map["_score_wavs_with_whisper"])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "generate"
            for kw in node.keywords
            if kw.arg == "max_new_tokens"
        ]
        self.assertEqual(whisper_caps, ["440", "440", "440"])
        for fn_name in ("_eval_existing_hf", "main"):
            tts_gen_caps = [
                ast.unparse(kw.value)
                for node in ast.walk(fn_map[fn_name])
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_generate_tts_samples"
                for kw in node.keywords
                if kw.arg == "max_new_tokens"
            ]
            self.assertEqual(tts_gen_caps, ["720"], f"Expected max_new_tokens=720 in {fn_name}")

        tts_mod = load_script_module(tts_path, "shobdo_test_train_tts_v3_caps")
        seen_whisper_caps: list[int] = []

        class _FakeTensor:
            def to(self, **_kw):
                return self

        class _FakeFeatures(dict):
            @property
            def input_features(self):
                return self["input_features"]

            def to(self, **_kw):
                return self["input_features"]

        class _FakeWhisperModel:
            def parameters(self):
                return iter([types.SimpleNamespace(device="cpu", dtype="fp32")])

            def disable_adapter(self):
                return contextlib.nullcontext()

            def generate(self, **kwargs):
                seen_whisper_caps.append(int(kwargs["max_new_tokens"]))
                return [[1, 2]]

        class _FakeWProc:
            feature_extractor = staticmethod(lambda wav, sampling_rate=16000, return_tensors="pt": _FakeFeatures(input_features=_FakeTensor()))

            def batch_decode(self, _gen, skip_special_tokens=True):
                return ["বাংলা"]

        torch_mod = types.ModuleType("torch")
        torch_mod.inference_mode = contextlib.nullcontext
        jiwer_mod = types.ModuleType("jiwer")
        jiwer_mod.wer = lambda refs, hyps: 0.0 if refs == hyps else 1.0
        jiwer_mod.cer = lambda refs, hyps: 0.0 if refs == hyps else 1.0
        librosa_mod = types.ModuleType("librosa")
        librosa_mod.resample = lambda wav, orig_sr, target_sr: wav

        with mock.patch.dict(sys.modules, {"torch": torch_mod, "jiwer": jiwer_mod, "librosa": librosa_mod}):
            r_base = tts_mod._score_wavs_with_whisper([("বাংলা", [0.1, -0.1], 24000)], w_proc=_FakeWProc(), w_model=_FakeWhisperModel(), has_shobdo_asr=False)
            r_dual = tts_mod._score_wavs_with_whisper([("বাংলা", [0.1, -0.1], 24000)], w_proc=_FakeWProc(), w_model=_FakeWhisperModel(), has_shobdo_asr=True)
        self.assertEqual(seen_whisper_caps, [440, 440, 440])
        self.assertEqual(r_base["roundtrip_wer_pct"], 0.0)
        self.assertEqual(r_dual["shobdo_asr_wer_pct"], 0.0)

        help_buf = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["train_tts_v3.py", "--help"]),
            contextlib.redirect_stdout(help_buf),
            self.assertRaises(SystemExit) as ctx,
        ):
            tts_mod.main()
        self.assertEqual(ctx.exception.code, 0)
        help_txt = help_buf.getvalue()
        for flag in ("--resume-hf", "--resume-subdir", "--eval-every-opt-steps"):
            self.assertIn(flag, help_txt)

        seen_tts_gen_caps: list[int] = []
        seen_allow_patterns: list[Any] = []
        torch_stub = types.ModuleType("torch")
        torch_stub.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            get_device_capability=lambda _i=0: (7, 0),
            get_device_properties=lambda _i=0: types.SimpleNamespace(total_memory=0),
        )
        torch_stub.bfloat16 = "bf16"
        torch_stub.float16 = "fp16"
        torch_stub.float32 = "fp32"
        torch_utils = types.ModuleType("torch.utils")
        torch_utils_data = types.ModuleType("torch.utils.data")
        torch_utils_data.DataLoader = object
        acc_mod = types.ModuleType("accelerate")
        acc_mod.Accelerator = object
        ds_mod = types.ModuleType("dataset")
        ds_mod.TTSDataset = object

        class _FakeHfApi:
            def __init__(self, **_kw) -> None:
                pass

            def list_repo_files(self, _repo):
                return ["challengers/tts_v4_polish/model.safetensors", "challengers/tts_v4_polish/config.json"]

        def _fake_snap(repo_id, **kwargs):
            local_dir = Path(kwargs["local_dir"])
            local_dir.mkdir(parents=True, exist_ok=True)
            if "allow_patterns" in kwargs:
                seen_allow_patterns.append(kwargs["allow_patterns"])
                cand = local_dir / "challengers" / "tts_v4_polish"
                cand.mkdir(parents=True, exist_ok=True)
                (cand / "model.safetensors").write_bytes(b"w")
                (cand / "config.json").write_text("{}", encoding="utf-8")
            return str(local_dir)

        hf_mod = types.ModuleType("huggingface_hub")
        hf_mod.HfApi = _FakeHfApi
        hf_mod.snapshot_download = _fake_snap
        qwen_pkg = types.ModuleType("qwen_tts")
        qwen_inf = types.ModuleType("qwen_tts.inference")
        qwen_m = types.ModuleType("qwen_tts.inference.qwen3_tts_model")
        qwen_m.Qwen3TTSModel = types.SimpleNamespace(
            from_pretrained=lambda *_a, **_k: types.SimpleNamespace(model=types.SimpleNamespace(to=lambda *_a, **_k: None))
        )
        st_pkg = types.ModuleType("safetensors")
        st_t = types.ModuleType("safetensors.torch")
        st_t.save_file = lambda *_a, **_k: None
        tr_mod = types.ModuleType("transformers")
        tr_mod.AutoConfig = types.SimpleNamespace(from_pretrained=lambda *_a, **_k: None)
        tr_mod.get_cosine_schedule_with_warmup = lambda *_a, **_k: None

        def _probe_gen_tts(*_a, **kwargs):
            seen_tts_gen_caps.append(int(kwargs["max_new_tokens"]))
            raise _GuardProbeStop()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            codes_p = tmp_root / "codes.jsonl"
            codes_p.write_text('{"text": "test"}\n', encoding="utf-8")

            def _path_redirect(p):
                s = str(p)
                return (tmp_root / s.removeprefix("/content/")) if s.startswith("/content/") else Path(p)

            patches = {
                "torch": torch_stub,
                "torch.utils": torch_utils,
                "torch.utils.data": torch_utils_data,
                "accelerate": acc_mod,
                "dataset": ds_mod,
                "huggingface_hub": hf_mod,
                "qwen_tts": qwen_pkg,
                "qwen_tts.inference": qwen_inf,
                "qwen_tts.inference.qwen3_tts_model": qwen_m,
                "safetensors": st_pkg,
                "safetensors.torch": st_t,
                "transformers": tr_mod,
            }
            with (
                mock.patch.dict(sys.modules, patches),
                mock.patch.object(tts_mod, "_ensure_deps", return_value=tmp_root / "Qwen3-TTS"),
                mock.patch.object(tts_mod, "Path", side_effect=_path_redirect),
                mock.patch.object(tts_mod, "build_tts_dataset", return_value={"codes_jsonl": str(codes_p), "eval_refs": [{"path": "r.wav"}]}),
                mock.patch.object(tts_mod, "_load_dual_whisper", return_value=(None, None, False)),
                mock.patch.object(tts_mod, "_generate_tts_samples", side_effect=_probe_gen_tts),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "train_tts_v3.py",
                        "--resume-hf",
                        "--resume-subdir",
                        "challengers/tts_v4_polish",
                        "--eval-every-opt-steps",
                        "250",
                    ],
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(_GuardProbeStop):
                    tts_mod.main()
        self.assertEqual(seen_allow_patterns, [["challengers/tts_v4_polish/*"]])
        self.assertEqual(seen_tts_gen_caps, [720])

    def test_publish_v3_cards_v4_mobile_offline_challengers_and_mid_epoch_tts(self) -> None:
        pub_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "publish_v3_cards.py", "shobdo_test_publish_v3_cards_v4")
        em_dash = chr(0x2014)

        self.assertEqual(pub_mod.HF_REPOS["asr_mobile"], "muhib-karim/shobdo-v3-asr-mobile")
        self.assertEqual(pub_mod._parse_epoch(0), 0.0)
        self.assertGreater(pub_mod._parse_epoch(0.352), 0.0)
        self.assertGreater(pub_mod._parse_epoch("e1_s250"), 0.0)

        asr_base = {"fleurs_bn_test": {"wer_pct": 90.0, "cer_pct": 55.0, "n": 100}, "subakko_bd_test": {"wer_pct": 95.0, "cer_pct": 60.0, "n": 100}, "subakko_noisy_5db": {"wer_pct": 101.0, "cer_pct": 68.0, "n": 100}}
        asr_best = {
            **asr_base,
            "fleurs_bn_test": {"wer_pct": 38.5, "cer_pct": 18.2, "n": 100},
            "ben10_dialect_test": {"wer_pct": 58.1, "cer_pct": 33.4, "n": 100},
            "commonvoice_bn_test": {"wer_pct": 29.4, "cer_pct": 11.2, "n": 100},
        }
        asr_data = {"track": "asr", "base_model": "openai/whisper-large-v3-turbo", "step": 300, "latest": {"step": 300, "metrics": asr_best}, "history": [{"step": 0, "metrics": asr_base}, {"step": 300, "metrics": asr_best}]}
        mob_data = {"track": "asr_mobile", "training_mode": "full_finetune", "base_model": "openai/whisper-small", "step": 500, "latest": {"step": 500, "metrics": asr_best}, "history": [{"step": 0, "metrics": asr_base}, {"step": 500, "metrics": asr_best}]}
        asr_v4_r64_data = {"track": "asr", "base_model": "openai/whisper-large-v3-turbo", "lora_r": 64, "hf_subdir": "challengers/asr_v4_r64", "step": 400, "latest": {"step": 400, "metrics": asr_best}, "history": [{"step": 0, "metrics": asr_base}, {"step": 400, "metrics": asr_best}]}

        offline_mobile = {
            "schema_version": 1,
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "artifacts": [
                {"rel_path": "gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin", "format": "ggml", "quant": "q4_k", "bytes": 149212365, "mb": 142.3, "sha256": "abc123def4567890"},
                {"name": "ctranslate2-int8", "path_in_repo": "exports/ctranslate2_int8", "format": "faster-whisper", "quant": "int8", "size_mb": 248.0, "is_dir": True, "status": "ok"},
                {"rel_path": "onnx-int8/encoder_model_quantized.onnx", "format": "onnx", "quant": "int8", "bytes": 103284736, "mb": 98.5, "sha256": "deadbeef12345678"},
            ],
        }
        offline_flagship = {
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "exports": {"ggml_q5_0": {"path": "exports/ggml/shobdo-asr-v3-q5_0.bin", "size_bytes": 550 * 1024 * 1024}},
        }

        tts_mid_data = {
            "base_model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "epoch": "e1_s250",
            "latest": {"epoch": 0.352, "sample_tag": "e1_s250", "opt_steps": 250, "metrics": {"roundtrip_wer_pct": 60.0, "roundtrip_cer_pct": 30.0, "shobdo_asr_wer_pct": 32.0, "shobdo_asr_cer_pct": 18.0, "n_samples": 6}},
            "history": [
                {"epoch": 0, "elapsed_s": 10.0, "metrics": {"roundtrip_wer_pct": 90.0, "roundtrip_cer_pct": 60.0, "shobdo_asr_wer_pct": 65.0, "shobdo_asr_cer_pct": 35.0, "n_samples": 6}},
                {"epoch": 0.352, "sample_tag": "e1_s250", "opt_steps": 250, "elapsed_s": 400.0, "metrics": {"roundtrip_wer_pct": 60.0, "roundtrip_cer_pct": 30.0, "shobdo_asr_wer_pct": 32.0, "shobdo_asr_cer_pct": 18.0, "n_samples": 6}},
                {"epoch": 1, "elapsed_s": 900.0, "metrics": {"roundtrip_wer_pct": 65.0, "roundtrip_cer_pct": 34.0, "shobdo_asr_wer_pct": 36.0, "shobdo_asr_cer_pct": 21.0, "n_samples": 6}},
            ],
        }
        tts_v4_polish_data = {**tts_mid_data, "hf_subdir": "challengers/tts_v4_polish"}
        tts_v4_scale_data = {
            "base_model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            "hf_subdir": "challengers/tts_v4_scale",
            "epoch": "epoch_1",
            "latest": {"epoch": 1, "metrics": {"roundtrip_wer_pct": 54.0, "roundtrip_cer_pct": 26.5, "n_samples": 6}},
            "history": [
                {"epoch": 0, "elapsed_s": 10.0, "metrics": {"roundtrip_wer_pct": 90.0, "roundtrip_cer_pct": 60.0, "n_samples": 6}},
                {"epoch": 1, "elapsed_s": 500.0, "metrics": {"roundtrip_wer_pct": 54.0, "roundtrip_cer_pct": 26.5, "n_samples": 6}},
            ],
        }
        tts_frac_no_tag_sum = pub_mod._extract_tts_summary({
            "base_model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "epoch": "0.45",
            "latest": {"epoch": 0.45, "metrics": {"roundtrip_wer_pct": 70.0, "roundtrip_cer_pct": 38.0, "n_samples": 2}},
            "history": [{"epoch": 0, "metrics": {"roundtrip_wer_pct": 90.0, "roundtrip_cer_pct": 60.0, "n_samples": 2}}, {"epoch": 0.45, "metrics": {"roundtrip_wer_pct": 70.0, "roundtrip_cer_pct": 38.0, "n_samples": 2}}],
        })
        frac_rows = pub_mod._resolve_tts_sample_rows(tts_frac_no_tag_sum, [])
        self.assertEqual(len(frac_rows), 2)

        asr_sum = pub_mod._extract_asr_summary(asr_data, None)
        mob_sum = pub_mod._extract_asr_summary(mob_data, None, default_base_model="openai/whisper-small", track="asr_mobile")
        doc_sum = pub_mod._extract_doc_summary(None, None)
        tts_sum = pub_mod._extract_tts_summary(tts_mid_data)
        self.assertEqual(tts_sum["best_entry"]["sample_tag"], "e1_s250")

        challengers = {
            "asr_v4_r64": pub_mod._extract_asr_summary(asr_v4_r64_data, None),
            "tts_v4_polish": pub_mod._extract_tts_summary(tts_v4_polish_data),
            "tts_v4_scale": pub_mod._extract_tts_summary(tts_v4_scale_data),
        }

        mob_pending_card = pub_mod.render_asr_card(mob_sum, track="asr_mobile", offline_exports=None)
        self.assertIn("One-Click Offline Mobile & Desktop Downloads (GGUF/GGML, faster-whisper CTranslate2 INT8, ONNX)", mob_pending_card)
        self.assertIn("docs/OFFLINE_MOBILE_DICTATION.md", mob_pending_card)
        self.assertIn("muhib-karim/shobdo-v3-asr-mobile", mob_pending_card)

        mob_card = pub_mod.render_asr_card(mob_sum, challengers=challengers, track="asr_mobile", offline_exports=offline_mobile)
        asr_card = pub_mod.render_asr_card(asr_sum, challengers=challengers, track="asr", offline_exports=offline_flagship)
        tts_card = pub_mod.render_tts_card(
            tts_sum,
            [
                "samples/epoch_0_baseline/sample_00.wav",
                "samples/e1_s250/sample_00.wav",
                "challengers/tts_v4_polish/samples/epoch_0_baseline/sample_00.wav",
                "challengers/tts_v4_polish/samples/e1_s250/sample_00.wav",
                "challengers/tts_v4_scale/samples/epoch_0_baseline/sample_00.wav",
                "challengers/tts_v4_scale/samples/epoch_1/sample_00.wav",
            ],
            challengers=challengers,
        )
        roadmap = pub_mod.render_roadmap(
            asr_sum,
            doc_sum,
            tts_sum,
            None,
            asr_mobile=mob_sum,
            offline_exports={"asr": offline_flagship, "asr_mobile": offline_mobile},
            challengers=challengers,
        )

        for label, txt in (("mob_pending", mob_pending_card), ("mob", mob_card), ("asr", asr_card), ("tts", tts_card), ("roadmap", roadmap)):
            self.assertNotIn(em_dash, txt, f"Em-dash in {label}")
        self.assertIn("gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin", mob_card)
        self.assertIn("142.3 MB (`abc123def456`)", mob_card)
        self.assertIn("whisper.cpp GGML", mob_card)
        self.assertIn("exports/ctranslate2_int8", mob_card)
        self.assertIn("onnx-int8/encoder_model_quantized.onnx", mob_card)
        self.assertNotIn("asr_v4_r64", mob_card)
        self.assertIn("challengers/asr_v4_r64", asr_card)
        self.assertIn("exports/ggml/shobdo-asr-v3-q5_0.bin", asr_card)
        self.assertIn("samples/e1_s250/sample_00.wav", tts_card)
        self.assertIn("challengers/tts_v4_polish/samples/e1_s250/sample_00.wav", tts_card)
        self.assertIn("challengers/tts_v4_scale", tts_card)
        for tok in (
            "muhib-karim/shobdo-v3-asr",
            "muhib-karim/shobdo-v3-asr-mobile",
            "muhib-karim/shobdo-v3-doc",
            "muhib-karim/shobdo-v3-tts",
            "https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio",
            "Free HF Static Space",
            "docs/OFFLINE_MOBILE_DICTATION.md",
            "challengers/asr_v4_r64",
            "challengers/tts_v4_polish",
            "challengers/tts_v4_scale",
            "samples/e1_s250/sample_00.wav",
            "challengers/tts_v4_polish/samples/e1_s250/sample_00.wav",
        ):
            self.assertIn(tok, roadmap)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            res_dir = tmp_root / "results"
            cards_dir = tmp_root / "cards"
            road_p = tmp_root / "ROADMAP.md"

            remote_payloads = {
                ("muhib-karim/shobdo-v3-asr", "eval_metrics.json"): asr_data,
                ("muhib-karim/shobdo-v3-asr", "offline_exports.json"): offline_flagship,
                ("muhib-karim/shobdo-v3-asr-mobile", "eval_metrics.json"): mob_data,
                ("muhib-karim/shobdo-v3-asr-mobile", "offline_exports.json"): offline_mobile,
                ("muhib-karim/shobdo-v3-doc", "eval_metrics.json"): {"base_model": "Qwen/Qwen3-VL-4B-Instruct", "step": 100, "latest": {"step": 100, "metrics": {}}, "history": []},
                ("muhib-karim/shobdo-v3-tts", "eval_metrics.json"): tts_mid_data,
                ("muhib-karim/shobdo-v3-asr", "baselines_v3.json"): {"asr": {}, "doc": {}},
                ("muhib-karim/shobdo-v3-asr", "challengers/asr_v4_r64/eval_metrics.json"): asr_v4_r64_data,
                ("muhib-karim/shobdo-v3-tts", "challengers/tts_v4_polish/eval_metrics.json"): tts_v4_polish_data,
                ("muhib-karim/shobdo-v3-tts", "challengers/tts_v4_scale/eval_metrics.json"): tts_v4_scale_data,
            }
            dl_cache = tmp_root / "hf_dl"
            dl_cache.mkdir(parents=True, exist_ok=True)
            uploaded: list[tuple[str, str]] = []

            def _fake_hf_dl(repo_id: str, filename: str, **_kw):
                key = (repo_id, filename)
                if key not in remote_payloads:
                    raise FileNotFoundError(str(key))
                out_f = dl_cache / f"{repo_id.replace('/', '__')}__{filename.replace('/', '__')}"
                out_f.write_text(json.dumps(remote_payloads[key]), encoding="utf-8")
                return str(out_f)

            class _FakeHfApi:
                def __init__(self, **_kw):
                    pass

                def list_repo_files(self, _repo, **_kw):
                    return ["samples/epoch_0_baseline/sample_00.wav", "samples/e1_s250/sample_00.wav"]

                def upload_file(self, **kwargs):
                    uploaded.append((kwargs["repo_id"], kwargs["path_in_repo"]))

            hf_stub = types.ModuleType("huggingface_hub")
            hf_stub.hf_hub_download = _fake_hf_dl
            hf_stub.HfApi = _FakeHfApi

            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": hf_stub}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = pub_mod.main([
                    "--results-dir", str(res_dir),
                    "--out-cards-dir", str(cards_dir),
                    "--roadmap-path", str(road_p),
                    "--fetch-hf",
                    "--push",
                ])
            self.assertEqual(rc, 0)
            for tr in ("asr", "asr_mobile", "doc", "tts"):
                card_txt = (cards_dir / tr / "README.md").read_text(encoding="utf-8")
                self.assertNotIn(em_dash, card_txt)
            self.assertNotIn(em_dash, road_p.read_text(encoding="utf-8"))
            self.assertEqual(
                sorted(uploaded),
                [
                    ("muhib-karim/shobdo-v3-asr", "README.md"),
                    ("muhib-karim/shobdo-v3-asr-mobile", "README.md"),
                    ("muhib-karim/shobdo-v3-doc", "README.md"),
                    ("muhib-karim/shobdo-v3-tts", "README.md"),
                ],
            )

            uploaded.clear()
            (res_dir / "asr_mobile" / "eval_metrics.json").unlink()
            (res_dir / "asr_mobile" / "offline_exports.json").unlink()
            (res_dir / "asr" / "offline_exports.json").unlink()
            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": hf_stub}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc2 = pub_mod.main([
                    "--results-dir", str(res_dir),
                    "--out-cards-dir", str(cards_dir),
                    "--roadmap-path", str(road_p),
                    "--push",
                ])
            self.assertEqual(rc2, 0)
            self.assertEqual(
                sorted(uploaded),
                [
                    ("muhib-karim/shobdo-v3-asr", "README.md"),
                    ("muhib-karim/shobdo-v3-doc", "README.md"),
                    ("muhib-karim/shobdo-v3-tts", "README.md"),
                ],
            )


class _GuardProbeStop(BaseException):
    """Sentinel raised in mocked training tests right after Wave-3 VRAM guards run."""


class TestHfSpaceAndWebStudioV3(unittest.TestCase):
    def test_hf_space_preserves_fixes_and_links(self) -> None:
        app_path = REPO_ROOT / "hf_space" / "app.py"
        readme_path = REPO_ROOT / "hf_space" / "README.md"
        app_src = app_path.read_text(encoding="utf-8")
        readme_src = readme_path.read_text(encoding="utf-8")
        em_dash = chr(0x2014)

        self.assertNotIn(em_dash, app_src)
        self.assertNotIn(em_dash, readme_src)
        self.assertGreaterEqual(app_src.count("get_device_capability(0)[0] >= 8"), 3)
        self.assertIn("max_new_tokens=1200", app_src)
        self.assertIn('"epoch_4"', app_src)

        required_links = (
            "muhib-karim/shobdo-v3-asr",
            "muhib-karim/shobdo-v3-doc",
            "muhib-karim/shobdo-v3-tts",
            "https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio",
        )
        for tok in required_links:
            self.assertIn(tok, app_src)
            self.assertIn(tok, readme_src)
        for repo in ("muhib-karim/shobdo-v3-asr", "muhib-karim/shobdo-v3-doc", "muhib-karim/shobdo-v3-tts"):
            self.assertIn(f"https://huggingface.co/{repo}", readme_src)

    def test_hf_space_fetch_hf_benchmarks_all_tracks_best_latest_and_fallback(self) -> None:
        app_mod = load_script_module(REPO_ROOT / "hf_space" / "app.py", "shobdo_test_hf_space_app")

        asr_base_3 = {
            "fleurs_bn_test": {"wer_pct": 90.23, "cer_pct": 55.62, "n": 100},
            "subakko_bd_test": {"wer_pct": 95.45, "cer_pct": 60.68, "n": 100},
            "subakko_noisy_5db": {"wer_pct": 101.37, "cer_pct": 68.28, "n": 100},
        }
        asr_best = {
            "fleurs_bn_test": {"wer_pct": 54.10, "cer_pct": 33.10, "n": 100},
            "subakko_bd_test": {"wer_pct": 53.20, "cer_pct": 37.00, "n": 100},
            "subakko_noisy_5db": {"wer_pct": 66.40, "cer_pct": 43.20, "n": 100},
            "ben10_dialect_test": {"wer_pct": 89.50, "cer_pct": 67.80, "n": 100},
            "commonvoice_bn_test": {"wer_pct": 48.75, "cer_pct": 15.90, "n": 100},
        }
        asr_lat = {
            "fleurs_bn_test": {"wer_pct": 55.39, "cer_pct": 34.33, "n": 100},
            "subakko_bd_test": {"wer_pct": 54.89, "cer_pct": 38.42, "n": 100},
            "subakko_noisy_5db": {"wer_pct": 68.32, "cer_pct": 44.51, "n": 100},
            "ben10_dialect_test": {"wer_pct": 92.16, "cer_pct": 70.11, "n": 100},
            "commonvoice_bn_test": {"wer_pct": 50.31, "cer_pct": 16.18, "n": 100},
        }
        asr_payload = {
            "track": "asr",
            "base_model": "openai/whisper-large-v3-turbo",
            "step": 428,
            "latest": {"step": 428, "metrics": asr_lat},
            "history": [
                {"step": 0, "metrics": asr_base_3},
                {"step": 300, "metrics": asr_best},
                {"step": 428, "metrics": asr_lat},
            ],
        }

        doc_base = {
            "bn_htrd_real_test": {"cer_pct": 79.65, "wer_pct": 98.27, "n": 15},
            "porcha_table_test": {"cer_pct": 46.98, "cell_f1": 0.1442, "n": 15},
            "bd_prescription_test": {"json_valid_pct": 40.0, "brand_f1": 0.3778, "dosage_f1": 0.1333, "n": 15},
        }
        doc_mid = {
            "bn_htrd_real_test": {"cer_pct": 67.76, "wer_pct": 84.43, "n": 15},
            "porcha_table_test": {"cer_pct": 3.15, "cell_f1": 0.9195, "n": 15},
            "bd_prescription_test": {"json_valid_pct": 46.67, "brand_f1": 0.4667, "dosage_f1": 0.4667, "n": 15},
        }
        doc_best = {
            "bn_htrd_real_test": {"cer_pct": 71.73, "wer_pct": 90.35, "n": 15},
            "porcha_table_test": {"cer_pct": 3.31, "cell_f1": 0.7682, "n": 15},
            "bd_prescription_test": {"json_valid_pct": 100.0, "brand_f1": 1.0, "dosage_f1": 0.7822, "n": 15},
        }
        doc_payload = {
            "track": "doc",
            "base_model": "Qwen/Qwen3-VL-4B-Instruct",
            "step": 300,
            "latest": {"step": 300, "metrics": doc_best},
            "history": [
                {"step": 0, "metrics": doc_base},
                {"step": 200, "metrics": doc_mid},
                {"step": 300, "metrics": doc_best},
            ],
        }

        tts_payload = {
            "track": "tts",
            "base_model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "epoch": "epoch_4",
            "latest": {
                "epoch": 4,
                "metrics": {
                    "roundtrip_wer_pct": 89.41,
                    "roundtrip_cer_pct": 48.04,
                    "shobdo_asr_wer_pct": 51.76,
                    "shobdo_asr_cer_pct": 33.61,
                    "n_samples": 6,
                },
            },
            "history": [
                {
                    "epoch": 0,
                    "metrics": {
                        "roundtrip_wer_pct": 111.76,
                        "roundtrip_cer_pct": 73.20,
                        "shobdo_asr_wer_pct": 67.06,
                        "shobdo_asr_cer_pct": 38.35,
                        "n_samples": 6,
                    },
                },
                {
                    "epoch": 3,
                    "metrics": {
                        "roundtrip_wer_pct": 83.53,
                        "roundtrip_cer_pct": 55.88,
                        "shobdo_asr_wer_pct": 48.24,
                        "shobdo_asr_cer_pct": 32.99,
                        "n_samples": 6,
                    },
                },
                {
                    "epoch": 4,
                    "metrics": {
                        "roundtrip_wer_pct": 89.41,
                        "roundtrip_cer_pct": 48.04,
                        "shobdo_asr_wer_pct": 51.76,
                        "shobdo_asr_cer_pct": 33.61,
                        "n_samples": 6,
                    },
                },
            ],
        }

        payload_map = {
            f"https://huggingface.co/{app_mod.ASR_REPO}/resolve/main/eval_metrics.json": asr_payload,
            f"https://huggingface.co/{app_mod.DOC_REPO}/resolve/main/eval_metrics.json": doc_payload,
            f"https://huggingface.co/{app_mod.TTS_REPO}/resolve/main/eval_metrics.json": tts_payload,
        }

        class _FakeResp:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *_exc) -> None:
                return None

        def _fake_urlopen(req, timeout=6.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url not in payload_map:
                raise RuntimeError(f"unexpected URL {url}")
            return _FakeResp(json.dumps(payload_map[url]).encode("utf-8"))

        with mock.patch.object(app_mod.urllib.request, "urlopen", side_effect=_fake_urlopen):
            summary, rows = app_mod.fetch_hf_benchmarks()

        self.assertIn("3 / 3", summary)
        self.assertIn("https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio", summary)
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(len(row), 7)
            joined = " | ".join(row)
            for bad in ("NaN", "None", "undefined", "Infinity", chr(0x2014)):
                self.assertNotIn(bad, joined)

        asr_row, doc_row, tts_row = rows
        self.assertIn("Best: Step 300", asr_row[3])
        self.assertIn("Ben-10 pending, CV-bn pending", asr_row[4])
        for tok in ("FLEURS WER 54.10%", "SUBAK WER 53.20%", "5dB WER 66.40%", "Ben-10 WER 89.50%", "CV-bn WER 48.75%"):
            self.assertIn(tok, asr_row[5])
        for tok in ("FLEURS WER 55.39%", "SUBAK WER 54.89%", "5dB WER 68.32%", "Ben-10 WER 92.16%", "CV-bn WER 50.31%"):
            self.assertIn(tok, asr_row[6])

        for tok in ("Rx JSON 100.00%", "Brand F1 1.0000", "Dosage F1 0.7822", "Porcha Cell F1 0.7682", "HTRd CER 71.73%"):
            self.assertIn(tok, doc_row[5])
            self.assertIn(tok, doc_row[6])

        self.assertIn("epoch_4", tts_row[3])
        self.assertIn("epoch_3", tts_row[3])
        self.assertIn("Whisper RT CER 48.04% / WER 89.41%", tts_row[5])
        self.assertIn("Best Shobdo-ASR @ epoch_3: CER 32.99% / WER 48.24%", tts_row[5])
        self.assertIn("Shobdo-ASR RT CER 33.61% / WER 51.76%", tts_row[6])

        with mock.patch.object(app_mod.urllib.request, "urlopen", side_effect=OSError("offline")):
            off_summary, off_rows = app_mod.fetch_hf_benchmarks()
        self.assertIn("0 / 3", off_summary)
        self.assertEqual(len(off_rows), 3)
        self.assertTrue(all(r[2] == "Awaiting live HF checkpoint" and len(r) == 7 for r in off_rows))

    def test_web_v3_bangla_studio_strict_csp_and_live_metrics_dom(self) -> None:
        html_path = REPO_ROOT / "web" / "apps" / "v3-bangla-studio.html"
        js_path = REPO_ROOT / "web" / "src" / "apps" / "v3_bangla_studio.js"
        html_src = html_path.read_text(encoding="utf-8")
        js_src = js_path.read_text(encoding="utf-8")
        em_dash = chr(0x2014)

        self.assertEqual(run_node_check(js_path).returncode, 0)
        self.assertNotIn(em_dash, html_src)
        self.assertNotIn(em_dash, js_src)
        self.assertIn('http-equiv="Content-Security-Policy"', html_src)
        self.assertNotIn("style=", html_src)
        self.assertIsNone(re.search(r"\son[a-z]+\s*=", html_src, re.IGNORECASE))
        self.assertIsNone(re.search(r"<script\b(?![^>]*\bsrc=)[^>]*>", html_src, re.IGNORECASE))
        for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", "Function("):
            self.assertNotIn(bad, js_src)
        for dom_id in ("v3-hf-cards", "v3-hf-table-mount", "v3-hf-details-mount", "v3-tts-epoch", "v3-tts-sample", "v3-tts-showcase-meta", "v3-tts-audio"):
            self.assertIn(f'id="{dom_id}"', html_src)

        node_script = """
import {
  V3_HF_REPOS,
  ASR_SPLIT_SPECS,
  TTS_SHOWCASE_SAMPLES,
  docCompositeScore,
  parseHfMetricsSnapshot,
  resolveTtsSampleUrls,
  renderBenchmarkGrid,
} from './web/src/apps/v3_bangla_studio.js';

if (ASR_SPLIT_SPECS.length !== 5) throw new Error('Expected 5 ASR splits');
if (TTS_SHOWCASE_SAMPLES.length !== 6) throw new Error('Expected 6 TTS showcase samples');

const urls = resolveTtsSampleUrls(null, 'sample_04.wav');
if (!urls[0].endsWith('/samples/epoch_4/sample_04.wav')) throw new Error('Expected epoch_4 first: ' + urls[0]);

const asrBase = {
  fleurs_bn_test: { wer_pct: 90.23, cer_pct: 55.62, n: 100 },
  subakko_bd_test: { wer_pct: 95.45, cer_pct: 60.68, n: 100 },
  subakko_noisy_5db: { wer_pct: 101.37, cer_pct: 68.28, n: 100 },
};
const asrBest = {
  fleurs_bn_test: { wer_pct: 54.0, cer_pct: 33.0, n: 100 },
  subakko_bd_test: { wer_pct: 53.5, cer_pct: 37.2, n: 100 },
  subakko_noisy_5db: { wer_pct: 66.0, cer_pct: 43.0, n: 100 },
  ben10_dialect_test: { wer_pct: 90.1, cer_pct: 68.2, n: 100 },
  commonvoice_bn_test: { wer_pct: 49.0, cer_pct: 15.8, n: 100 },
};
const asrLat = {
  ...asrBest,
  fleurs_bn_test: { wer_pct: 55.39, cer_pct: 34.33, n: 100 },
  subakko_noisy_5db: { wer_pct: 68.32, cer_pct: 44.51, n: 100 },
  commonvoice_bn_test: { wer_pct: 50.31, cer_pct: 16.18, n: 100 },
};
const asrSnap = parseHfMetricsSnapshot('asr', V3_HF_REPOS.asr, {
  base_model: 'openai/whisper-large-v3-turbo',
  step: 428,
  latest: { step: 428, metrics: asrLat },
  history: [{ step: 0, metrics: asrBase }, { step: 300, metrics: asrBest }, { step: 428, metrics: asrLat }],
});

const docBase = {
  bn_htrd_real_test: { cer_pct: 79.65, wer_pct: 98.27, n: 15 },
  porcha_table_test: { cer_pct: 46.98, cell_f1: 0.1442, n: 15 },
  bd_prescription_test: { json_valid_pct: 40.0, brand_f1: 0.3778, dosage_f1: 0.1333, n: 15 },
};
const docLat = {
  bn_htrd_real_test: { cer_pct: 71.73, wer_pct: 90.35, n: 15 },
  porcha_table_test: { cer_pct: 3.31, cell_f1: 0.7682, n: 15 },
  bd_prescription_test: { json_valid_pct: 100.0, brand_f1: 1.0, dosage_f1: 0.7822, n: 15 },
};
if (Math.abs(docCompositeScore(docLat) - 0.8159) > 0.002) throw new Error('Bad docCompositeScore');
const docSnap = parseHfMetricsSnapshot('doc', V3_HF_REPOS.doc, {
  base_model: 'Qwen/Qwen3-VL-4B-Instruct',
  step: 300,
  latest: { step: 300, metrics: docLat },
  history: [{ step: 0, metrics: docBase }, { step: 300, metrics: docLat }],
});

const ttsSnap = parseHfMetricsSnapshot('tts', V3_HF_REPOS.tts, {
  base_model: 'Qwen/Qwen3-TTS-12Hz-0.6B-Base',
  epoch: 'epoch_4',
  latest: {
    epoch: 4,
    metrics: {
      roundtrip_wer_pct: 89.41,
      roundtrip_cer_pct: 48.04,
      shobdo_asr_wer_pct: 51.76,
      shobdo_asr_cer_pct: 33.61,
      n_samples: 6,
      pairs: [{ ref: '<img src=x onerror=alert(1)>', hyp: 'hyp_w', shobdo_asr_hyp: 'hyp_s' }],
    },
  },
  history: [
    { epoch: 0, metrics: { roundtrip_wer_pct: 111.76, roundtrip_cer_pct: 73.20, shobdo_asr_wer_pct: 67.06, shobdo_asr_cer_pct: 38.35 } },
    { epoch: 3, metrics: { roundtrip_wer_pct: 83.53, roundtrip_cer_pct: 55.88, shobdo_asr_wer_pct: 48.24, shobdo_asr_cer_pct: 32.99 } },
    { epoch: 4, metrics: { roundtrip_wer_pct: 89.41, roundtrip_cer_pct: 48.04, shobdo_asr_wer_pct: 51.76, shobdo_asr_cer_pct: 33.61 } },
  ],
});

const cardsHost = new StrictDomNode('div');
const tableHost = new StrictDomNode('div');
const detailsHost = new StrictDomNode('div');
renderBenchmarkGrid(cardsHost, tableHost, [asrSnap, docSnap, ttsSnap], detailsHost);

const fullTxt = cardsHost.textContent + ' ' + tableHost.textContent + ' ' + detailsHost.textContent;
assertCleanText('V3StudioLive', fullTxt);
for (const tok of [
  '3 / 3', 'fleurs', 'subakko', 'noisy_5db', 'ben10', 'commonvoice',
  '55.39%', '54.00%', '68.32%', '90.10%', '50.31%',
  '1200-tok', '100.00%', '1.0000', '0.7822', '0.7682', '71.73%',
  '48.04%', '89.41%', '33.61%', '51.76%', '32.99%', '48.24%', 'epoch_3', 'epoch_4',
]) {
  if (!fullTxt.includes(tok)) throw new Error('Missing token: ' + tok);
}

const offlineSnap = parseHfMetricsSnapshot('asr', V3_HF_REPOS.asr, null, 'offline');
renderBenchmarkGrid(cardsHost, tableHost, [offlineSnap], detailsHost);
assertCleanText('V3StudioOffline', cardsHost.textContent + ' ' + tableHost.textContent);
console.log(JSON.stringify({ ok: true, asrSplits: asrSnap.splits.length, docTracks: docSnap.docTracks.length, ttsRows: ttsSnap.ttsRows.length }));
"""
        out = run_node_json(node_script, strict_dom=True)
        self.assertEqual((out["ok"], out["asrSplits"], out["docTracks"], out["ttsRows"]), (True, 5, 3, 2))


class TestWave3VramAndDatasetGuards(unittest.TestCase):
    def test_train_tts_v3_vram_guards(self) -> None:
        tts_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_tts_v3.py", "shobdo_test_tts_guards")

        def _probe_tts(vram_gb: float, cap_major: int, argv_extra: list[str]) -> tuple[str, str]:
            seen_base: list[str] = []

            class _CudaNs:
                @staticmethod
                def is_available() -> bool:
                    return True

                @staticmethod
                def get_device_capability(_idx: int = 0) -> tuple[int, int]:
                    return (cap_major, 0)

                @staticmethod
                def get_device_properties(_idx: int = 0):
                    return types.SimpleNamespace(total_memory=int(vram_gb * 1e9))

            torch_mod = types.ModuleType("torch")
            torch_mod.cuda = _CudaNs()
            torch_mod.bfloat16 = "bf16"
            torch_mod.float16 = "fp16"
            torch_mod.float32 = "fp32"
            torch_utils = types.ModuleType("torch.utils")
            torch_utils_data = types.ModuleType("torch.utils.data")
            torch_utils_data.DataLoader = object

            acc_mod = types.ModuleType("accelerate")
            acc_mod.Accelerator = object
            ds_mod = types.ModuleType("dataset")
            ds_mod.TTSDataset = object
            hf_mod = types.ModuleType("huggingface_hub")
            hf_mod.HfApi = object

            def _snap(model_id: str, **_kw):
                seen_base.append(model_id)
                raise _GuardProbeStop()

            hf_mod.snapshot_download = _snap
            qwen_pkg = types.ModuleType("qwen_tts")
            qwen_inf = types.ModuleType("qwen_tts.inference")
            qwen_m = types.ModuleType("qwen_tts.inference.qwen3_tts_model")
            qwen_m.Qwen3TTSModel = object
            st_pkg = types.ModuleType("safetensors")
            st_t = types.ModuleType("safetensors.torch")
            st_t.save_file = lambda *_a, **_k: None
            tr_mod = types.ModuleType("transformers")
            tr_mod.AutoConfig = object
            tr_mod.get_cosine_schedule_with_warmup = lambda *_a, **_k: None

            patches = {
                "torch": torch_mod,
                "torch.utils": torch_utils,
                "torch.utils.data": torch_utils_data,
                "accelerate": acc_mod,
                "dataset": ds_mod,
                "huggingface_hub": hf_mod,
                "qwen_tts": qwen_pkg,
                "qwen_tts.inference": qwen_inf,
                "qwen_tts.inference.qwen3_tts_model": qwen_m,
                "safetensors": st_pkg,
                "safetensors.torch": st_t,
                "transformers": tr_mod,
            }
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_root = Path(tmpdir)
                codes_p = tmp_root / "codes.jsonl"
                codes_p.write_text('{"text": "test"}\n', encoding="utf-8")

                def _path_redirect(p):
                    s = str(p)
                    if s.startswith("/content/"):
                        return tmp_root / s.removeprefix("/content/")
                    return Path(p)

                buf = io.StringIO()
                with (
                    mock.patch.dict(sys.modules, patches),
                    mock.patch.object(tts_mod, "_ensure_deps", return_value=tmp_root / "Qwen3-TTS"),
                    mock.patch.object(tts_mod, "Path", side_effect=_path_redirect),
                    mock.patch.object(tts_mod, "build_tts_dataset", return_value={"codes_jsonl": str(codes_p), "eval_refs": []}),
                    mock.patch.object(sys, "argv", ["train_tts_v3.py", *argv_extra]),
                    contextlib.redirect_stdout(buf),
                ):
                    with self.assertRaises(_GuardProbeStop):
                        tts_mod.main()
            return buf.getvalue(), seen_base[0]

        out_t4, base_t4 = _probe_tts(15.8, 7, ["--base-model", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"])
        self.assertIn("Auto-fallback 1.7B -> 0.6B", out_t4)
        self.assertEqual(base_t4, "Qwen/Qwen3-TTS-12Hz-0.6B-Base")
        self.assertIn("bf16=False", out_t4)
        self.assertIn("bs=1 grad_accum=16", out_t4)

        out_under22, base_under22 = _probe_tts(21.0, 8, ["--base-model", "Qwen/Qwen3-TTS-12Hz-0.6B-Base"])
        self.assertEqual(base_under22, "Qwen/Qwen3-TTS-12Hz-0.6B-Base")
        self.assertIn("bs=1 grad_accum=16", out_under22)

        out_l4_17b, base_l4_17b = _probe_tts(23.6, 8, ["--base-model", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"])
        self.assertNotIn("Auto-fallback", out_l4_17b)
        self.assertEqual(base_l4_17b, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        self.assertIn("bf16=True", out_l4_17b)
        self.assertIn("bs=1 grad_accum=16", out_l4_17b)

        out_l4_auto, base_l4_auto = _probe_tts(23.6, 8, ["--base-model", "auto"])
        self.assertEqual(base_l4_auto, "Qwen/Qwen3-TTS-12Hz-0.6B-Base")
        self.assertIn("bs=2 grad_accum=8", out_l4_auto)

        out_a100, base_a100 = _probe_tts(42.5, 8, ["--base-model", "auto"])
        self.assertEqual(base_a100, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        self.assertIn("bs=4 grad_accum=4", out_a100)

    def test_train_doc_v3_vram_guards_and_dataset_skips(self) -> None:
        doc_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_doc_v3.py", "shobdo_test_doc_guards")

        def _probe_doc(vram_gb: float, cap_major: int, argv_extra: list[str]) -> tuple[str, str, int]:
            seen_proc: list[tuple[str, int]] = []

            class _CudaNs:
                @staticmethod
                def is_available() -> bool:
                    return True

                @staticmethod
                def get_device_capability(_idx: int = 0) -> tuple[int, int]:
                    return (cap_major, 0)

                @staticmethod
                def get_device_properties(_idx: int = 0):
                    return types.SimpleNamespace(total_memory=int(vram_gb * 1e9))

            torch_mod = types.ModuleType("torch")
            torch_mod.cuda = _CudaNs()
            torch_mod.bfloat16 = "bf16"
            torch_mod.float16 = "fp16"

            hf_mod = types.ModuleType("huggingface_hub")
            hf_mod.HfApi = object
            peft_mod = types.ModuleType("peft")
            peft_mod.LoraConfig = object
            peft_mod.PeftModel = object
            peft_mod.get_peft_model = lambda *a, **k: None
            peft_mod.prepare_model_for_kbit_training = lambda m, **_k: m
            pil_pkg = types.ModuleType("PIL")
            pil_img = types.ModuleType("PIL.Image")
            pil_pkg.Image = pil_img

            class _FakeProc:
                @staticmethod
                def from_pretrained(model_id: str, **kwargs):
                    seen_proc.append((model_id, int(kwargs["max_pixels"])))
                    raise _GuardProbeStop()

            tr_mod = types.ModuleType("transformers")
            tr_mod.AutoProcessor = _FakeProc
            tr_mod.BitsAndBytesConfig = object
            tr_mod.get_cosine_schedule_with_warmup = lambda *_a, **_k: None
            tr_mod.Qwen3VLForConditionalGeneration = object

            patches = {
                "torch": torch_mod,
                "huggingface_hub": hf_mod,
                "peft": peft_mod,
                "PIL": pil_pkg,
                "PIL.Image": pil_img,
                "transformers": tr_mod,
            }
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_root = Path(tmpdir)

                def _path_redirect(p):
                    s = str(p)
                    if s.startswith("/content/"):
                        return tmp_root / s.removeprefix("/content/")
                    return Path(p)

                buf = io.StringIO()
                with (
                    mock.patch.dict(sys.modules, patches),
                    mock.patch.object(doc_mod, "_ensure_deps", return_value=None),
                    mock.patch.object(doc_mod, "Path", side_effect=_path_redirect),
                    mock.patch.object(doc_mod, "build_datasets", return_value={"train": [], "eval": {}}),
                    mock.patch.object(sys, "argv", ["train_doc_v3.py", *argv_extra]),
                    contextlib.redirect_stdout(buf),
                ):
                    with self.assertRaises(_GuardProbeStop):
                        doc_mod.main()
            return buf.getvalue(), seen_proc[0][0], seen_proc[0][1]

        out_t4, bm_t4, px_t4 = _probe_doc(15.8, 7, ["--base-model", "Qwen/Qwen3-VL-8B-Instruct"])
        self.assertIn("Auto-fallback 8B -> 4B", out_t4)
        self.assertEqual(bm_t4, "Qwen/Qwen3-VL-4B-Instruct")
        self.assertEqual(px_t4, 560 * 560)
        self.assertIn("max_pixels=313600 max_seq=1920 grad_accum=8", out_t4)

        out_eval_t4, bm_eval_t4, px_eval_t4 = _probe_doc(15.8, 7, ["--eval-only"])
        self.assertEqual(bm_eval_t4, "Qwen/Qwen3-VL-4B-Instruct")
        self.assertEqual(px_eval_t4, 768 * 768)
        self.assertIn("max_pixels=589824 max_seq=1920", out_eval_t4)

        out_l4, bm_l4, px_l4 = _probe_doc(23.6, 8, [])
        self.assertEqual(bm_l4, "Qwen/Qwen3-VL-4B-Instruct")
        self.assertEqual(px_l4, 768 * 768)
        self.assertIn("max_pixels=589824 max_seq=2304 grad_accum=8", out_l4)

        out_a100, bm_a100, px_a100 = _probe_doc(42.5, 8, ["--base-model", "Qwen/Qwen3-VL-8B-Instruct"])
        self.assertNotIn("Auto-fallback", out_a100)
        self.assertEqual(bm_a100, "Qwen/Qwen3-VL-8B-Instruct")
        self.assertEqual(px_a100, 1024 * 1024)
        self.assertIn("max_pixels=1048576 max_seq=2304 grad_accum=4", out_a100)

        # Verify build_datasets skips bengali-ocr-synthetic and sangraha downloads when max_printed=0 and n_doc=0
        seen_downloads: list[str] = []
        seen_trees: list[str] = []

        class _FakeHfApi:
            def list_repo_files(self, repo_id: str, **_kw):
                return []

            def list_repo_tree(self, repo_id: str, **_kw):
                seen_trees.append(repo_id)
                return []

        def _fake_download(repo_id: str, filename: str, **_kw):
            seen_downloads.append(repo_id)
            p = Path(_kw.get("local_dir", ".")) / Path(filename).name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"parquet")
            return str(p)

        class _FakeCol:
            def __init__(self, vals):
                self._vals = vals

            def to_pylist(self):
                return list(self._vals)

        class _FakeTbl:
            def column(self, name: str):
                if name == "image":
                    return _FakeCol([{"bytes": make_png_bytes(4, 4)}])
                return _FakeCol(["বাংলা টেস্ট লাইন"])

        pa_mod = types.ModuleType("pyarrow")
        pa_mod.default_memory_pool = lambda: types.SimpleNamespace(release_unused=lambda: None)
        pq_mod = types.ModuleType("pyarrow.parquet")
        pq_mod.read_table = lambda *_a, **_k: _FakeTbl()
        hf_mod = types.ModuleType("huggingface_hub")
        hf_mod.HfApi = _FakeHfApi
        hf_mod.hf_hub_download = _fake_download

        class _FakePilImg:
            def convert(self, _mode: str) -> "_FakePilImg":
                return self

            def save(self, fp, **_kw) -> None:
                Path(fp).write_bytes(make_png_bytes(4, 4))

        fake_img = _FakePilImg()
        pil_pkg = types.ModuleType("PIL")
        pil_img = types.ModuleType("PIL.Image")
        pil_img.Image = object
        pil_img.open = lambda _fp: fake_img
        pil_pkg.Image = pil_img

        doc_synth_mod = types.ModuleType("shobdo_v3.doc_synth")
        doc_synth_mod.discover_bangla_fonts = lambda: {"bn": ["fake.ttf"], "latin": ["fake.ttf"]}
        doc_synth_mod.render_prescription_page = lambda *_a, **_k: {"task": "prescription", "image": fake_img, "prompt": "p", "target": "{}", "meta": {}}
        doc_synth_mod.render_porcha_table_page = lambda *_a, **_k: {"task": "porcha_table", "image": fake_img, "prompt": "p", "target": "<table></table>", "meta": {}}
        doc_synth_mod.render_bangla_doc_page = lambda *_a, **_k: {"task": "bangla_doc", "image": fake_img, "prompt": "p", "target": "doc", "meta": {}}

        ds_patches = {
            "pyarrow": pa_mod,
            "pyarrow.parquet": pq_mod,
            "huggingface_hub": hf_mod,
            "PIL": pil_pkg,
            "PIL.Image": pil_img,
            "shobdo_v3.doc_synth": doc_synth_mod,
        }
        with mock.patch.dict(sys.modules, ds_patches), tempfile.TemporaryDirectory() as tmpdir:
            c0 = Path(tmpdir) / "skip"
            m0 = doc_mod.build_datasets(
                c0,
                max_htrd_shards=0,
                max_bong_shards=0,
                max_chaos_shards=0,
                max_printed=0,
                n_rx=0,
                n_porcha=0,
                n_doc=0,
                eval_n=0,
            )
            self.assertEqual(m0["train"], [])
            self.assertNotIn("rifathridoy/bengali-ocr-synthetic", seen_downloads)
            self.assertNotIn("ai4bharat/sangraha", seen_trees)

            seen_downloads.clear()
            seen_trees.clear()
            c1 = Path(tmpdir) / "fetch"
            m1 = doc_mod.build_datasets(
                c1,
                max_htrd_shards=0,
                max_bong_shards=0,
                max_chaos_shards=0,
                max_printed=1,
                n_rx=0,
                n_porcha=0,
                n_doc=1,
                eval_n=0,
            )
            self.assertEqual(len(m1["train"]), 2)
            self.assertIn("rifathridoy/bengali-ocr-synthetic", seen_downloads)
            self.assertIn("ai4bharat/sangraha", seen_trees)


class TestFleetConductorAndAttachResilience(unittest.TestCase):
    def test_launch_v3_job_attach_existing_cli_and_probe(self) -> None:
        help_res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py"), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--attach-existing", help_res.stdout)

        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py", "shobdo_test_launch_attach")
        calls: list[list[str]] = []

        def _fake_run(cmd, **_kwargs):
            calls.append(list(cmd))
            if len(calls) == 1:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="transient timeout")
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout='[colab] ok\nATTACH_JSON:{"alive": true, "pid": "602", "rc": null, "size": 8192}\n',
                stderr="",
            )

        with mock.patch.object(mod.subprocess, "run", side_effect=_fake_run), mock.patch.object(mod.time, "sleep"):
            info = mod._probe_remote_attach(["colab", "--account", "muhib"], "shobdo-v3-asr", {})
        self.assertEqual(len(calls), 2)
        self.assertEqual(info, {"alive": True, "pid": "602", "rc": None, "size": 8192})

    def test_fleet_conductor_adopt_sessions_and_pid_lock(self) -> None:
        help_res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "v3" / "fleet_conductor.py"), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--adopt-active", help_res.stdout)

        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "fleet_conductor.py", "shobdo_test_fleet_conductor")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "muhib_shobdo-v3-asr.json").write_text(
                json.dumps({"shobdo-v3-asr": {"endpoint": "ep-asr-1"}}), encoding="utf-8"
            )
            (tmp / "karim_shobdo-v3-tts.json").write_text(
                json.dumps({"shobdo-v3-tts": {"endpoint": "ep-tts-2"}}), encoding="utf-8"
            )

            def _fake_sessions(cmd, **_kwargs):
                acct = cmd[2]
                if acct == "muhib":
                    out = "? ep-asr-1 | Hardware: L4\n[foreign-vm] ep-ext-9 | Hardware: CPU\n"
                else:
                    out = "? ep-tts-2 | Hardware: L4\n[ep-v382-ship] ep-other | Hardware: T4\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

            with mock.patch.object(mod, "STATE_DIR", tmp), mock.patch.object(mod, "PID_PATH", tmp / "conductor.pid"):
                with mock.patch.object(mod.subprocess, "run", side_effect=_fake_sessions):
                    active = mod._find_active_shobdo_sessions()
                self.assertEqual(active, {("muhib", "shobdo-v3-asr"), ("karim", "shobdo-v3-tts")})

                dummy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)", "fleet_conductor.py"])
                try:
                    (tmp / "conductor.pid").write_text(str(dummy.pid), encoding="utf-8")
                    with self.assertRaises(SystemExit):
                        mod._acquire_pid_lock()
                finally:
                    dummy.terminate()
                    dummy.wait(timeout=5)

                (tmp / "conductor.pid").write_text("99999999", encoding="utf-8")
                mod._acquire_pid_lock()
                self.assertTrue((tmp / "conductor.pid").is_file())
                mod._release_pid_lock()
                self.assertFalse((tmp / "conductor.pid").exists())

    def test_check_fleet_safety_never_passes_config_to_sessions(self) -> None:
        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py", "shobdo_test_fleet_safety_nocfg")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg_p = tmp / "muhib_shobdo-v3-asr.json"
            cfg_p.write_text(json.dumps({"shobdo-v3-asr": {"endpoint": "ep-asr-1"}}), encoding="utf-8")
            seen_cmds: list[list[str]] = []

            def _fake_run(cmd, **_kwargs):
                seen_cmds.append(list(cmd))
                if cmd[:2] == ["colab", "accounts"]:
                    return subprocess.CompletedProcess(cmd, 0, stdout="TOTAL: 5000.00 CU | 5 active", stderr="")
                if "muhib" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="? ep-asr-1 | Hardware: L4", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch.object(mod.subprocess, "run", side_effect=_fake_run):
                cu, owned = mod.check_fleet_safety(config_path=cfg_p, cfg_dir=tmp)
            self.assertEqual(cu, 5000.0)
            self.assertEqual(owned, ["shobdo-v3-asr"])
            sess_cmds = [c for c in seen_cmds if "sessions" in c]
            self.assertEqual(len(sess_cmds), 2)
            for c in sess_cmds:
                self.assertNotIn("--config", c)


class TestAutoresearchV3Engine(unittest.TestCase):
    def test_cli_help_dry_run_and_trainer_research_flags(self) -> None:
        for script_rel, flag in (
            ("scripts/v3/autoresearch_v3.py", "--adopt-active"),
            ("scripts/v3/train_asr_v3.py", "--label-smoothing"),
            ("scripts/v3/train_asr_v3.py", "--specaug-prob"),
            ("scripts/v3/train_asr_v3.py", "--source-weights"),
            ("scripts/v3/train_asr_v3.py", "--warm-start-root"),
            ("scripts/v3/train_asr_v3.py", "--max-telecom"),
            ("scripts/v3/train_asr_v3.py", "--max-banglish"),
            ("scripts/v3/train_asr_v3.py", "--speed-perturb-prob"),
            ("scripts/v3/train_asr_v3.py", "--eval-beams"),
            ("scripts/v3/train_asr_v3.py", "--lora-train-embeddings"),
            ("scripts/v3/train_doc_v3.py", "--warm-start-root"),
            ("scripts/v3/train_doc_v3.py", "--htrd-weight"),
        ):
            res = subprocess.run(
                [sys.executable, str(REPO_ROOT / script_rel), "--help"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn(flag, res.stdout, f"Missing {flag} in {script_rel}")

        dry = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py"), "--dry-run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(dry.stdout)
        self.assertEqual(info["queue_len"], 6)
        for exp_id in (
            "V3-ASR-FULL-01",
            "V3-ASR-LV3-01",
            "V3-ASR-MED-01",
            "V3-MOB-V5-01",
            "V3-ASR-DIAL-V5",
            "V3-ASR-ROOT-V5",
        ):
            self.assertIn(exp_id, info["exp_ids"])

    def test_scoring_keep_discard_conflict_guard_and_tsv_append(self) -> None:
        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_autoresearch_v3")
        root_asr = {
            "history": [{
                "step": 1050,
                "metrics": {
                    "fleurs_bn_test": {"wer_pct": 30.16},
                    "subakko_bd_test": {"wer_pct": 26.81},
                    "subakko_noisy_5db": {"wer_pct": 45.65},
                    "ben10_dialect_test": {"wer_pct": 89.50},
                },
            }]
        }
        better_asr = {
            "history": [{
                "step": 1500,
                "metrics": {
                    "fleurs_bn_test": {"wer_pct": 24.00},
                    "subakko_bd_test": {"wer_pct": 21.00},
                    "subakko_noisy_5db": {"wer_pct": 38.00},
                    "ben10_dialect_test": {"wer_pct": 80.00},
                },
            }]
        }
        out_keep = mod.evaluate_experiment_outcome(
            {"exp_id": "V3-ASR-003", "track": "asr_dialects", "hf_repo": "muhib-karim/shobdo-v3-asr", "hf_subdir": "challengers/asr_v4_dialect"},
            better_asr,
            root_asr,
            40.21,
            rc=0,
        )
        self.assertEqual(out_keep["status"], "KEEP")
        self.assertTrue(out_keep["promote"])

        worse_doc = {
            "history": [{
                "step": 200,
                "metrics": {
                    "bn_htrd_real_test": {"cer_pct": 45.0},
                    "porcha_table_test": {"cer_pct": 8.0, "cell_f1": 0.92},
                    "bd_prescription_test": {"json_valid_pct": 100.0, "brand_f1": 0.95, "dosage_f1": 0.95},
                },
            }]
        }
        out_disc = mod.evaluate_experiment_outcome(
            {"exp_id": "V3-DOC-002", "track": "doc_v3", "hf_repo": "muhib-karim/shobdo-v3-doc", "hf_subdir": "challengers/doc_v4_htrd_hires"},
            worse_doc,
            {"history": [{"step": 600, "metrics": {"bn_htrd_real_test": {"cer_pct": 71.57}, "porcha_table_test": {"cer_pct": 0.7, "cell_f1": 0.904}, "bd_prescription_test": {"json_valid_pct": 100.0, "brand_f1": 1.0, "dosage_f1": 0.9778}}}]},
            0.8989,
            rc=0,
        )
        self.assertEqual(out_disc["status"], "DISCARD")
        self.assertFalse(out_disc["promote"])

        tts_better = {"history": [{"epoch": 0.57, "sample_tag": "e1_s250", "metrics": {"roundtrip_cer_pct": 35.05, "shobdo_asr_cer_pct": 19.18}}]}
        tts_root = {"history": [{"epoch": 1, "metrics": {"roundtrip_cer_pct": 43.51, "shobdo_asr_cer_pct": 31.75}}]}
        out_tts = mod.evaluate_experiment_outcome(
            {"exp_id": "V3-TTS-002", "track": "tts", "hf_repo": "muhib-karim/shobdo-v3-tts", "hf_subdir": "challengers/tts_v4_polish"},
            tts_better,
            tts_root,
            37.63,
            rc=0,
        )
        self.assertEqual(out_tts["status"], "KEEP")
        self.assertTrue(out_tts["promote"])

        q = [
            {"exp_id": "A", "hf_repo": "repo1", "hf_subdir": "", "preferred_account": "muhib"},
            {"exp_id": "B", "hf_repo": "repo2", "hf_subdir": "chal", "preferred_account": "karim"},
        ]
        active = {"X": {"spec": {"hf_repo": "repo1", "hf_subdir": "", "is_export": False}}}
        choice = mod._select_next_experiment(
            q, active, account_counts={"muhib": 1, "karim": 2}, backoff_until={"muhib": 0.0, "karim": 0.0}, now_mono=10.0
        )
        self.assertEqual(choice, (1, "karim"))

        with tempfile.TemporaryDirectory() as tmpdir:
            tsv = Path(tmpdir) / "res.tsv"
            mod.append_tsv_row({"exp_id": "T1", "track": "asr_flagship", "status": "KEEP"}, tsv_path=tsv)
            lines = tsv.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[1].startswith("T1\tasr_flagship"))

    def test_launch_hf_token_export_and_asr_429_retries(self) -> None:
        launch_src = (REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py").read_text(encoding="utf-8")
        self.assertIn(r'export HF_TOKEN=\"$(cat /content/.shobdo_hf_token)\"', launch_src)
        self.assertIn(r'export HUGGINGFACE_HUB_TOKEN=\"$HF_TOKEN\"', launch_src)
        self.assertNotIn("echo $HF_TOKEN", launch_src)
        self.assertNotIn("echo ${HF_TOKEN}", launch_src)

        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_hf_retry")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tok_file = tmp / "hf_tok"
            tok_file.write_text("dummy_token_for_unit_test_only\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {"SHOBDO_HF_TOKEN_FILE": str(tok_file)}, clear=True), mock.patch.object(
                Path, "home", return_value=tmp
            ):
                headers_with_tok = asr_mod._hf_auth_headers()
            self.assertEqual(headers_with_tok.get("Authorization"), "Bearer dummy_token_for_unit_test_only")

            with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(Path, "home", return_value=tmp):
                headers_no_tok = asr_mod._hf_auth_headers()
            self.assertNotIn("Authorization", headers_no_tok)
            self.assertEqual(headers_no_tok.get("User-Agent"), "shobdo-v3/1.0")

            seen_calls: list[dict[str, object]] = []

            class _FakeLocalEntryNotFoundError(Exception):
                pass

            _FakeLocalEntryNotFoundError.__name__ = "LocalEntryNotFoundError"

            def _flaky_hf_download(repo_id: str, filename: str, **kwargs):
                seen_calls.append({"repo_id": repo_id, "filename": filename, **kwargs})
                if len(seen_calls) == 1:
                    root_429 = RuntimeError("429 Client Error: Too Many Requests")
                    wrapped = _FakeLocalEntryNotFoundError("An error happened while trying to locate the file on the Hub.")
                    raise wrapped from root_429
                out = tmp / filename
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"parquet-ok")
                return str(out)

            hf_mod = types.ModuleType("huggingface_hub")
            hf_mod.hf_hub_download = _flaky_hf_download

            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": hf_mod}),
                mock.patch.dict(os.environ, {"SHOBDO_HF_TOKEN_FILE": str(tok_file)}, clear=True),
                mock.patch.object(Path, "home", return_value=tmp),
                mock.patch.object(asr_mod.time, "sleep") as mock_sleep,
            ):
                res_path = asr_mod._hf_download_retry(
                    "SUST-CSE-Speech/SUBAK.KO",
                    "data/train-00000-of-00047.parquet",
                    repo_type="dataset",
                    local_dir=str(tmp),
                )

            self.assertEqual(len(seen_calls), 2)
            self.assertEqual(seen_calls[0].get("token"), "dummy_token_for_unit_test_only")
            self.assertEqual(seen_calls[1].get("token"), "dummy_token_for_unit_test_only")
            mock_sleep.assert_called_once()
            self.assertEqual(res_path, tmp / "data/train-00000-of-00047.parquet")

    def test_asr_v5_weighted_wer_outliers_speed_perturb_and_cli_flags(self) -> None:
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_v5_helpers")

        full_metrics = {
            "subakko_bd_test": {"wer_pct": 10.0, "n": 100},
            "fleurs_bn_test": {"wer_pct": 20.0, "n": 100},
            "subakko_noisy_5db": {"wer_pct": 30.0, "n": 100},
            "commonvoice_bn_test": {"wer_pct": 40.0, "n": 100},
            "ben10_dialect_test": {"wer_pct": 50.0, "n": 100},
        }
        expected_full = 0.35 * 10.0 + 0.25 * 20.0 + 0.15 * 30.0 + 0.15 * 40.0 + 0.10 * 50.0
        self.assertAlmostEqual(asr_mod._asr_weighted_wer(full_metrics), expected_full, places=4)

        partial_metrics = {
            "subakko_bd_test": {"wer_pct": 12.0, "n": 50},
            "fleurs_bn_test": {"wer_pct": 24.0, "n": 50},
            "commonvoice_bn_test": {"wer_pct": 99.0, "n": 0},
        }
        self.assertAlmostEqual(asr_mod._asr_weighted_wer(partial_metrics), (0.35 * 12.0 + 0.25 * 24.0) / 0.60, places=4)
        self.assertEqual(asr_mod._asr_weighted_wer({}), 100.0)
        self.assertEqual(asr_mod._asr_weighted_wer({"fleurs_bn_test": {"wer_pct": 15.0, "n": 0}}), 100.0)

        items = [
            {"text": "আমি বাংলায় গান গাই", "norm": "আমি বাংলায় গান গাই", "dur": 2.0},
            {"text": "অ", "norm": "অ", "dur": 1.0},
            {"text": "আমি বাংলায় গান গাই", "norm": "আমি বাংলায় গান গাই", "dur": 2.0},
            {"text": "শব্দ বাংলা স্পিচ", "norm": "শব্দ বাংলা স্পিচ", "dur": 30.0},
            {"text": "এক দুই তিন চার পাঁচ ছয়", "norm": "এক দুই তিন চার পাঁচ ছয়", "dur": 0.4},
        ]
        tok_ids = [
            [1, 2, 3, 4],
            [1],
            list(range(431)),
            [1, 2, 3],
            [1, 2, 3, 4],
        ]
        f_items, f_toks = asr_mod._filter_asr_outliers(items, tok_ids)
        self.assertEqual(len(f_items), 1)
        self.assertEqual(f_toks, [[1, 2, 3, 4]])

        if importlib.util.find_spec("numpy") is not None:
            import numpy as np

            wav = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
            p_fast = asr_mod._apply_speed_perturb(wav, random.Random(1))
            p_slow = asr_mod._apply_speed_perturb(wav, random.Random(2))
            self.assertEqual(p_fast.dtype, np.float32)
            self.assertIn(len(p_fast), (int(round(1600 / 0.9)), int(round(1600 / 1.1))))
            self.assertIn(len(p_slow), (int(round(1600 / 0.9)), int(round(1600 / 1.1))))

        seen_build_kw: list[dict[str, object]] = []

        def _probe_v5(_cache, **kwargs):
            seen_build_kw.append(dict(kwargs))
            raise _GuardProbeStop()

        torch_stub = types.ModuleType("torch")
        torch_stub.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            get_device_capability=lambda _i=0: (7, 0),
            get_device_properties=lambda _i=0: types.SimpleNamespace(total_memory=0),
        )
        torch_stub.bfloat16 = "bf16"
        torch_stub.float16 = "fp16"
        torch_stub.float32 = "fp32"
        hf_stub = types.ModuleType("huggingface_hub")
        hf_stub.HfApi = object
        peft_stub = types.ModuleType("peft")
        peft_stub.LoraConfig = object
        peft_stub.PeftModel = object
        peft_stub.get_peft_model = lambda *a, **k: None
        tr_stub = types.ModuleType("transformers")
        tr_stub.WhisperForConditionalGeneration = object
        tr_stub.WhisperProcessor = object
        tr_stub.get_cosine_schedule_with_warmup = lambda *a, **k: None

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            with (
                mock.patch.dict(sys.modules, {"torch": torch_stub, "huggingface_hub": hf_stub, "peft": peft_stub, "transformers": tr_stub}),
                mock.patch.object(asr_mod, "_ensure_deps"),
                mock.patch.object(asr_mod, "build_datasets", side_effect=_probe_v5),
                mock.patch.object(asr_mod, "Path", side_effect=lambda p: (tmp_root / str(p).removeprefix("/content/")) if str(p).startswith("/content/") else Path(p)),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "train_asr_v3.py",
                        "--max-telecom", "4321",
                        "--max-banglish", "1234",
                        "--speed-perturb-prob", "0.35",
                        "--eval-beams", "2",
                        "--lora-train-embeddings",
                    ],
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(_GuardProbeStop):
                    asr_mod.main()
        self.assertEqual(seen_build_kw[0]["max_telecom"], 4321)
        self.assertEqual(seen_build_kw[0]["max_banglish"], 1234)

    def test_autoresearch_v5_wer_queue_cu_alert_cont_round_adopt_and_git_sync(self) -> None:
        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_autoresearch_v5")
        self.assertEqual(mod.MIN_CU_RESERVE, 1000.0)

        queue = mod._build_research_queue()
        self.assertEqual(len(queue), 6)
        self.assertTrue(all(q["script"] == "scripts/v3/train_asr_v3.py" for q in queue))
        self.assertFalse(any(q["track"] in ("doc_v3", "tts") for q in queue))

        r1 = mod._build_continuous_asr_round(1)
        by_id_r1 = {q["exp_id"]: q for q in r1}
        self.assertEqual(set(by_id_r1.keys()), {"V3-ASR-C1", "V3-MOB-C1", "V3-ASR-FULL-C1", "V3-ASR-MED-C1", "V3-ASR-LV3-C1"})
        expected_steps = {
            "V3-ASR-C1": "10000",
            "V3-MOB-C1": "11000",
            "V3-ASR-FULL-C1": "6500",
            "V3-ASR-MED-C1": "7500",
            "V3-ASR-LV3-C1": "5000",
        }
        for eid, exp_steps in expected_steps.items():
            args = by_id_r1[eid]["args"]
            self.assertEqual(args[args.index("--max-steps") + 1], exp_steps)
            lr_val = float(args[args.index("--lr") + 1])
            self.assertGreaterEqual(lr_val, 5e-6)

        r20 = {q["exp_id"]: q for q in mod._build_continuous_asr_round(20)}
        for q in r20.values():
            self.assertGreaterEqual(float(q["args"][q["args"].index("--lr") + 1]), 5e-6)

        with tempfile.TemporaryDirectory() as tmpdir:
            alert_p = Path(tmpdir) / "LOW_CU_ALERT.json"
            self.assertFalse(mod._maybe_write_low_cu_alert(1050.01, alert_path=alert_p))
            self.assertFalse(alert_p.exists())
            self.assertTrue(mod._maybe_write_low_cu_alert(1049.5, alert_path=alert_p))
            alert_obj = json.loads(alert_p.read_text(encoding="utf-8"))
            self.assertEqual(alert_obj["total_cu"], 1049.5)
            self.assertEqual(alert_obj["threshold_cu"], 1000.0)
            self.assertEqual(alert_obj["status"], "low_cu_alert")
            self.assertIn("timestamp_utc", alert_obj)

        adopt = mod._adopt_mapping()
        for key in (
            ("karim", "shobdo-v3-tts-17b"),
            ("karim", "shobdo-v3-doc-htrd"),
            ("muhib", "shobdo-v3-asr-dial"),
            ("muhib", "shobdo-v3-asr-r64"),
            ("muhib", "shobdo-v3-asr-full"),
            ("karim", "shobdo-v3-asr-lv3"),
            ("muhib", "shobdo-v3-asr-med"),
        ):
            self.assertIn(key, adopt)

        # Test _sync_git_best_effort safely with mocked subprocess.run
        git_calls: list[list[str]] = []

        def _fake_git_ok(cmd, **_kwargs):
            git_calls.append(list(cmd))
            if "status" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=" M autoresearch/v3_results.tsv\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(mod.subprocess, "run") as m_run:
            mod._sync_git_best_effort("V3-ASR-TEST")
            m_run.assert_not_called()

        out_buf = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"GITHUB_TOKEN": "ghp_secret_unit_test_value"}, clear=True),
            mock.patch.object(mod.subprocess, "run", side_effect=_fake_git_ok),
            contextlib.redirect_stdout(out_buf),
        ):
            mod._sync_git_best_effort("V3-ASR-TEST")
        self.assertNotIn("ghp_secret_unit_test_value", out_buf.getvalue())
        self.assertEqual(len(git_calls), 5)
        self.assertIn("add", git_calls[2])
        self.assertIn("autoresearch/v3_results.tsv", git_calls[2])
        self.assertIn("docs/SHOBDO_V3_ROADMAP.md", git_calls[2])
        self.assertIn("chore(v3): sync autoresearch metrics (V3-ASR-TEST)", git_calls[3])
        self.assertNotIn("ghp_secret_unit_test_value", " ".join(" ".join(c) for c in git_calls))

    def test_autoresearch_v5_carry_forward_preserves_state_and_tsv_bests(self) -> None:
        import inspect

        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_autoresearch_cf")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tsv_p = tmp / "v3_results.tsv"
            st_p = tmp / "autoresearch_v3_state.json"

            rows = [
                mod.TSV_HEADER,
                "\t".join(["V3-ASR-001B", "asr_flagship", "muhib-karim/shobdo-v3-asr", "root", "df9648c", "L4", "step_1200", "asr_composite_wer_pct", "39.02", "fleurs=31.76", "KEEP", "Flagship KEEP"]),
                "\t".join(["V3-MOB-001", "asr_mobile", "muhib-karim/shobdo-v3-asr-mobile", "root", "df9648c", "T4", "step_500", "mobile_composite_wer_pct", "35.23", "fleurs=36.33", "KEEP", "Mobile KEEP"]),
                "\t".join(["V3-DOC-002", "doc_v3", "muhib-karim/shobdo-v3-doc", "root", "df9648c", "L4", "step_900", "doc_composite_score", "0.9120", "porcha=0.31", "KEEP", "Doc KEEP"]),
                "\t".join(["V3-TTS-002", "tts", "muhib-karim/shobdo-v3-tts", "root", "df9648c", "L4", "e2_s750", "tts_mean_cer_pct", "26.91", "shobdo_cer=18.14", "KEEP", "TTS KEEP"]),
                "\t".join(["V3-EXP-FLAG", "asr_flagship", "muhib-karim/shobdo-v3-asr", "root", "df9648c", "L4", "export", "export_artifacts", "4", "verified_bn=True", "KEEP", "Export artifacts row"]),
                "\t".join(["V3-ASR-BAD", "asr_flagship", "muhib-karim/shobdo-v3-asr", "root", "df9648c", "T4", "step_99", "asr_composite_wer_pct", "10.00", "bad=10", "DISCARD", "Discarded row"]),
            ]
            tsv_p.write_text("\n".join(rows) + "\n", encoding="utf-8")

            st_p.write_text(
                json.dumps({
                    "experiments_completed": 9,
                    "track_bests": {"asr_flagship": 38.50, "asr_mobile": 29.80},
                    "exports": {
                        "mobile": {"done": True, "last_wer": 30.22},
                        "flagship": {"done": False, "last_wer": None},
                    },
                    "active": {
                        "V3-ASR-C2": {"account": "muhib", "session": "shobdo-v3-asr"},
                    },
                }),
                encoding="utf-8",
            )

            comp, bests, exp_state, prev_sess = mod._carry_forward_state(
                adopt_active=True,
                state_path=st_p,
                tsv_path=tsv_p,
            )
            self.assertEqual(comp, 9)
            self.assertEqual(bests["asr_flagship"], 38.50)
            self.assertEqual(bests["asr_mobile"], 29.80)
            self.assertEqual(bests["doc_v3"], 0.9120)
            self.assertEqual(bests["tts"], 26.91)
            self.assertEqual(exp_state["mobile"], {"done": True, "last_wer": 30.22})
            self.assertEqual(exp_state["flagship"], {"done": False, "last_wer": None})
            self.assertEqual(prev_sess, {"shobdo-v3-asr": "V3-ASR-C2"})

            comp_no, bests_no, exp_no, prev_no = mod._carry_forward_state(
                adopt_active=False,
                state_path=st_p,
                tsv_path=tsv_p,
            )
            self.assertEqual(comp_no, 0)
            self.assertEqual(bests_no["asr_flagship"], 39.02)
            self.assertEqual(bests_no["asr_mobile"], 35.23)
            self.assertEqual(bests_no["doc_v3"], 0.9120)
            self.assertEqual(bests_no["tts"], 26.91)
            self.assertEqual(exp_no["mobile"], {"done": False, "last_wer": None})
            self.assertEqual(prev_no, {})

        main_src = inspect.getsource(mod.main)
        idx_cf = main_src.find("_carry_forward_state(")
        idx_save = main_src.find("_save_state(")
        self.assertGreaterEqual(idx_cf, 0)
        self.assertGreater(idx_save, idx_cf)


class TestShobdoV35BreakthroughSuite(unittest.TestCase):
    def test_canonicalize_bangla_unicode_and_decode_wav_bytes(self) -> None:
        from shobdo_v3.postprocess import canonicalize_bangla_unicode

        self.assertEqual(canonicalize_bangla_unicode("ম\u09be\u09c7দী"), "মোদী")
        self.assertEqual(canonicalize_bangla_unicode("ম\u09c7\u09beদী"), "মোদী")
        self.assertEqual(canonicalize_bangla_unicode("ব\u09c7\u09d7"), "বৌ")
        self.assertEqual(canonicalize_bangla_unicode("ড\u09bcয\u09bc"), "ড়য়")
        self.assertEqual(canonicalize_bangla_unicode("র\u200d\u09cdযাব\u200b\ufeff"), "র\u200d\u09cdযাব")

        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_decode35")

        class _Arr:
            ndim = 1

            def __init__(self, data):
                self._d = [float(x) for x in data]

            def __len__(self):
                return len(self._d)

            def __getitem__(self, slc):
                return _Arr(self._d[slc])

            def __pow__(self, p):
                return _Arr([x ** p for x in self._d])

            def __truediv__(self, v):
                return _Arr([x / float(v) for x in self._d])

            def __mul__(self, v):
                return _Arr([x * float(v) for x in self._d])

            def astype(self, _dt):
                return self

        fake_np = types.ModuleType("numpy")
        fake_np.float32 = "float32"
        fake_np.asarray = lambda x, dtype=None: x if isinstance(x, _Arr) else _Arr(x)
        fake_np.sqrt = lambda x: float(x) ** 0.5
        fake_np.mean = lambda a: sum(a._d) / max(1, len(a._d))
        fake_np.max = lambda a: max(a._d)
        fake_np.abs = lambda a: _Arr([abs(x) for x in a._d])

        fake_sf = types.ModuleType("soundfile")
        fake_sf.read = lambda *_a, **_kw: (_Arr([0.1] * (35 * 16000)), 16000)
        fake_lr = types.ModuleType("librosa")
        fake_lr.load = lambda *_a, **_kw: (_Arr([0.1] * 16000), 16000)
        fake_lr.resample = lambda a, **_kw: a

        with mock.patch.dict(sys.modules, {"numpy": fake_np, "soundfile": fake_sf, "librosa": fake_lr}):
            dropped, dur_drop = asr_mod._decode_wav_bytes(b"wav", target_sr=16000, max_sec=29.5, drop_over_max=True)
            self.assertIsNone(dropped)
            self.assertEqual(dur_drop, 0.0)

            kept, dur_kept = asr_mod._decode_wav_bytes(b"wav", target_sr=16000, max_sec=30.0, drop_over_max=False)
            self.assertIsNotNone(kept)
            self.assertEqual(len(kept), 30 * 16000)
            self.assertAlmostEqual(dur_kept, 30.0, places=3)

    def test_shobdo_v3_ensemble_rover_and_lm_rerank(self) -> None:
        from shobdo_v3.ensemble import rerank_nbest_with_lm, rover_vote

        voted = rover_vote(
            ["আমি বাংলায় গান গাই", "আমি বাংলার গান গাই", "আমি ম\u09be\u09c7দী বাংলায় গান গাই"[0:4] + "বাংলায় গান গাই"],
            [1.4, 1.0, 1.2],
        )
        self.assertEqual(voted, "আমি বাংলায় গান গাই")
        self.assertEqual(rover_vote(["ম\u09be\u09c7দী দেশে", "মোদী দেশে"], [1.0, 1.2]), "মোদী দেশে")

        class _MockKenLM:
            def score(self, text: str) -> float:
                return 0.0 if "বাংলাদেশ" in text else -25.0

        best = rerank_nbest_with_lm(
            [("বাংলা দিশ সুন্দর", -1.0), ("বাংলাদেশ সুন্দর", -1.5)],
            _MockKenLM(),
            lm_weight=0.4,
        )
        self.assertEqual(best, "বাংলাদেশ সুন্দর")

    def test_research_graph_dag_pareto_prune_mutate_and_svg(self) -> None:
        import xml.etree.ElementTree as ET

        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_research_graph")
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_for_rg")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tsv_p = tmp / "v3_results.tsv"
            graph_p = tmp / "v3_graph.json"
            svg_p = tmp / "v3_graph.svg"
            tsv_p.write_text(
                ar.TSV_HEADER + "\n"
                + "\t".join(["V3-MOB-002", "asr_mobile", "muhib-karim/shobdo-v3-asr-mobile", "root", "abc", "T4", "step_1250", "mobile_composite_wer_pct", "24.61", "fleurs=26.87", "KEEP", "Mobile winner"]) + "\n"
                + "\t".join(["V3-ASR-003", "asr_dialects", "muhib-karim/shobdo-v3-asr", "challengers/asr_v4_dialect", "abc", "L4", "step_450", "asr_composite_wer_pct", "36.65", "fleurs=27.51", "KEEP", "Dialect winner"]) + "\n",
                encoding="utf-8",
            )
            g = rg.load_or_init_graph(graph_path=graph_p, tsv_path=tsv_p)
            self.assertIn("V3-MOB-002", g["nodes"])

            # Persisted pending and orphaned running nodes not in active_ids/pending_ids must re-propose on restart
            g["nodes"]["V3-CORPUS-PACK"] = {"exp_id": "V3-CORPUS-PACK", "track": "asr_corpus", "status": "pending"}
            g["nodes"]["V3-KENLM-5G"] = {"exp_id": "V3-KENLM-5G", "track": "asr_kenlm", "status": "running"}
            props0 = rg.propose_next_experiments(g, active_ids=set(), pending_ids=set(), corpus_ready=False, kenlm_ready=False)
            self.assertEqual([p["exp_id"] for p in props0[:2]], ["V3-CORPUS-PACK", "V3-KENLM-5G"])

            # Register & record a strong W2V-BERT winner + Whisper winner -> frontier, mutation, soup/pseudo/ensemble
            w_spec = {
                "exp_id": "V3-W2VBERT-01",
                "track": "asr_w2vbert",
                "hf_repo": "muhib-karim/shobdo-v3-asr-ctc",
                "hf_subdir": "",
                "script": "scripts/v3/train_w2vbert_ctc_v3.py",
                "args": ["--max-steps", "5000", "--lr", "8.0e-5"],
            }
            f_spec = {
                "exp_id": "V3-ASR-FULL-02",
                "track": "asr_full",
                "hf_repo": "muhib-karim/shobdo-v3-asr",
                "hf_subdir": "challengers/asr_v5_turbo_full",
                "script": "scripts/v3/train_asr_v3.py",
                "args": ["--max-steps", "4500", "--lr", "2.0e-5"],
            }
            rg.register_node(g, w_spec, status="running")
            rg.register_node(g, f_spec, status="running")
            rg.record_outcome(
                g, "V3-W2VBERT-01",
                {"status": "KEEP", "primary_metric": "asr_composite_wer_pct", "score": 16.5, "step_or_epoch": "step_2000"},
                {"history": [{"step": 2000, "metrics": {"fleurs_bn_test": {"wer_pct": 14.0}, "subakko_bd_test": {"wer_pct": 12.0}, "ben10_dialect_test": {"wer_pct": 45.0}}}]},
                gpu="L4", elapsed_s=320.0,
            )
            rg.record_outcome(
                g, "V3-ASR-FULL-02",
                {"status": "KEEP", "primary_metric": "asr_composite_wer_pct", "score": 18.2, "step_or_epoch": "step_2500"},
                {"history": [{"step": 2500, "metrics": {"fleurs_bn_test": {"wer_pct": 15.0}, "ben10_dialect_test": {"wer_pct": 48.0}}}]},
                gpu="L4", elapsed_s=410.0,
            )
            self.assertIn("V3-W2VBERT-01", g["pareto_frontier"])
            self.assertIn("V3-MOB-002", g["pareto_frontier"])

            # Prune stalled branch after 2 consecutive DISCARDs
            stalled_spec = {
                "exp_id": "V3-STALL-1",
                "track": "asr_medium",
                "hf_repo": "muhib-karim/shobdo-v3-asr",
                "hf_subdir": "challengers/stalled_branch",
                "script": "scripts/v3/train_asr_v3.py",
            }
            rg.register_node(g, stalled_spec, status="running")
            rg.record_outcome(g, "V3-STALL-1", {"status": "DISCARD", "score": 41.0})
            rg.record_outcome(g, "V3-STALL-1", {"status": "DISCARD", "score": 42.0})
            pruned = rg.prune_stalled_branches(g, max_consecutive_discards=2)
            self.assertIn("asr_medium::challengers/stalled_branch", pruned)

            props1 = rg.propose_next_experiments(g, active_ids=set(), pending_ids=set(), corpus_ready=True, kenlm_ready=True)
            prop_ids = {p["exp_id"] for p in props1}
            self.assertIn("V3-ASR-FULL-02-M1", prop_ids)
            self.assertIn("V3-SOUP-01", prop_ids)
            self.assertIn("V3-PSEUDO-01", prop_ids)
            self.assertIn("V3-ENS-EVAL-01", prop_ids)
            self.assertIn("V3-SOTA-BENCH-01", prop_ids)
            m1 = next(p for p in props1 if p["exp_id"] == "V3-ASR-FULL-02-M1")
            self.assertIn("ben10=0.36", " ".join(m1["args"]))

            rg.save_graph(g, graph_p)
            rg.render_graph_svg(g, svg_p)
            svg_txt = svg_p.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", svg_txt)
            root_el = ET.fromstring(svg_txt)
            self.assertTrue(root_el.tag.endswith("svg"))

    def test_autoresearch_v35_pool_alloc_recovery_tiers_and_outcomes(self) -> None:
        mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_autoresearch_v35")
        self.assertEqual(mod.MAX_CONCURRENT_VMS, 8)
        self.assertEqual(mod.MAX_PER_ACCOUNT, 4)
        self.assertEqual(mod.MIN_CU_RESERVE, 1000.0)

        self.assertTrue(mod._is_alloc_failure(1, "Tier L4 failed: Allocation refused (precondition failed)", None))
        self.assertFalse(mod._is_alloc_failure(1, "DETACHED_STARTED pid=42\nCUDA error", None))
        self.assertFalse(mod._is_alloc_failure(0, "Allocation refused", None))

        q: list[dict[str, object]] = []
        backoff = {"muhib": 0.0, "karim": 0.0}
        dead_tiers = {"muhib": 0.0, "karim": 0.0}
        spec_t = {"exp_id": "V3-W2VBERT-01", "preferred_account": "muhib", "tiers": "H100,A100,G4,L4,T4-HM,T4"}
        ok_req = mod._handle_alloc_failure(
            spec_t, "muhib", q, backoff, dead_tiers, "Tier H100 unavailable HTTP 503", 100.0
        )
        self.assertTrue(ok_req)
        self.assertEqual(q[0]["preferred_account"], "karim")
        self.assertEqual(q[0]["_alloc_retries"], 1)
        self.assertGreater(backoff["muhib"], 100.0)
        self.assertGreater(dead_tiers["muhib"], 100.0)
        self.assertEqual(mod._effective_tiers(spec_t, "muhib", dead_tiers, 200.0), "L4,T4-HM,T4")
        self.assertFalse(
            mod._handle_alloc_failure({**spec_t, "_alloc_retries": 6}, "muhib", [], backoff, dead_tiers, "Allocation refused", 100.0)
        )

        # Selection: <= 1 non-ASR cap + warm session reuse when account is at MAX_PER_ACCOUNT
        q_sel = [
            {"exp_id": "DOC-2", "track": "doc_v3", "hf_repo": "r/doc", "hf_subdir": "c2", "preferred_account": "karim"},
            {"exp_id": "ASR-2", "track": "asr_w2vbert", "hf_repo": "r/ctc", "hf_subdir": "", "preferred_account": "karim"},
        ]
        active = {
            "DOC-1": {"spec": {"track": "doc_v3", "hf_repo": "r/doc", "hf_subdir": ""}},
        }
        warm = {"muhib": [{"session": "shobdo-v3-pack", "gpu": "L4", "freed_mono": 500.0}], "karim": []}
        choice = mod._select_next_experiment(
            q_sel,
            active,
            account_counts={"muhib": 4, "karim": 4},
            backoff_until={"muhib": 0.0, "karim": 0.0},
            now_mono=520.0,
            warm_sessions=warm,
        )
        self.assertEqual(choice, (1, "muhib"))

        # Cleanup stops expired warm sessions (> 180s)
        with mock.patch.object(mod, "_stop_session_safe") as m_stop:
            stopped = mod._cleanup_warm_sessions(
                {"muhib": [{"session": "shobdo-s1", "freed_mono": 10.0}, {"session": "shobdo-s2", "freed_mono": 290.0}]},
                now_mono=300.0,
                max_idle_s=180.0,
            )
            self.assertEqual(stopped, [("muhib", "shobdo-s1")])
            m_stop.assert_called_once_with("muhib", "shobdo-s1")

        # _fetch_hf_json local fallback when HF hub download raises
        with tempfile.TemporaryDirectory() as tmpdir:
            lp = Path(tmpdir) / "eval_metrics.json"
            lp.write_text(json.dumps({"total_utts": 1234}), encoding="utf-8")
            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.hf_hub_download = mock.MagicMock(side_effect=RuntimeError("offline"))
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}), mock.patch.object(mod, "_hf_token", return_value="hf_tok"):
                got = mod._fetch_hf_json("muhib-karim/shobdo-v3-asr-corpus", "corpus_manifest.json", lp, repo_type="dataset")
                self.assertEqual(got, {"total_utts": 1234})

        # Outcomes for v3.5 infra and multi-arch tracks
        self.assertEqual(
            mod.evaluate_experiment_outcome({"track": "asr_corpus", "hf_repo": "r"}, {"total_utts": 210000, "total_hours": 710.5, "shard_count": 42}, None, None, rc=0)["status"],
            "KEEP",
        )
        self.assertEqual(
            mod.evaluate_experiment_outcome({"track": "asr_kenlm", "hf_repo": "r"}, {"perplexity": 84.2, "lines_used": 2000000, "order": 5}, None, None, rc=0)["status"],
            "KEEP",
        )
        self.assertEqual(
            mod.evaluate_experiment_outcome({"track": "asr_pseudo", "hf_repo": "r"}, {"kept_clips": 15000, "seen_clips": 25000, "agreement_rate_pct": 60.0}, None, None, rc=0)["status"],
            "KEEP",
        )
        self.assertEqual(
            mod.evaluate_experiment_outcome({"track": "asr_sota_bench", "hf_repo": "r"}, {"asr": {"BanglaASR": {"status": "ok"}, "tugstugi": {"status": "error"}}}, None, None, rc=0)["primary_val"],
            "1",
        )
        qwen_out = mod.evaluate_experiment_outcome(
            {"track": "asr_qwen3", "hf_repo": "muhib-karim/shobdo-v3-asr-qwen", "hf_subdir": "challengers/qwen3_06b"},
            {"history": [{"step": 500, "metrics": {"fleurs_bn_test": {"wer_pct": 14.0}, "subakko_bd_test": {"wer_pct": 16.0}}}]},
            {"history": [{"step": 500, "metrics": {"fleurs_bn_test": {"wer_pct": 10.0}, "subakko_bd_test": {"wer_pct": 10.0}}}]},
            18.0,
            rc=0,
        )
        self.assertEqual(qwen_out["status"], "KEEP")
        self.assertFalse(qwen_out["promote"])

        for extra_tr in ("asr_w2vbert", "asr_soup", "asr_ensemble"):
            res = mod.evaluate_experiment_outcome(
                {"track": extra_tr, "hf_repo": "r", "hf_subdir": ""},
                {"history": [{"step": 200, "metrics": {"fleurs_bn_test": {"wer_pct": 15.0}, "subakko_bd_test": {"wer_pct": 15.0}}}]},
                None,
                20.0,
                rc=0,
            )
            self.assertEqual(res["status"], "KEEP")

    def test_load_bn_htrd_lines_from_zip(self) -> None:
        import zipfile

        doc_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_doc_v3.py", "shobdo_test_doc_htrd_zip")

        class _FakeIm:
            def convert(self, _mode: str):
                return self

        fake_pil = types.SimpleNamespace(open=lambda _bio: _FakeIm())
        with tempfile.TemporaryDirectory() as tmpdir:
            zp = Path(tmpdir) / "BN-HTRd_Split.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("train/labels.csv", "file_name,text\nline_001.png,বাংলাদেশ সুন্দর দেশ\nline_002.png,ফাঁস হওয়া বাক্য\n")
                zf.writestr("train/line_001.png", b"PNG")
                zf.writestr("train/line_002.png", b"PNG")
                zf.writestr("train/line_003.png", b"PNG")
                zf.writestr("train/line_003.txt", "আমার বাংলা হাতের লেখা")
            counter = [0]

            def _save(_im):
                counter[0] += 1
                return f"/tmp/fake_{counter[0]}.jpg"

            rows = doc_mod._load_bn_htrd_lines_from_zip(
                zp,
                max_lines=10,
                held_texts={"ফাঁস হওয়া বাক্য"},
                save_img_fn=_save,
                pil_image_mod=fake_pil,
            )
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["target"] for r in rows}, {"বাংলাদেশ সুন্দর দেশ", "আমার বাংলা হাতের লেখা"})
            self.assertTrue(all(r["task"] == "htrd_real" for r in rows))

    def test_v35_new_scripts_cli_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cmds = [
                (["scripts/v3/pack_asr_corpus_v3.py", "--dry-run", "--out-dir", f"{tmpdir}/pack"], "total_utts"),
                (["scripts/v3/build_bangla_kenlm_v3.py", "--dry-run", "--out-dir", f"{tmpdir}/kenlm"], "perplexity"),
                (["scripts/v3/train_w2vbert_ctc_v3.py", "--dry-run", "--out-dir", f"{tmpdir}/w2v"], "best_composite_wer_pct"),
                (["scripts/v3/train_qwen3_asr_v3.py", "--dry-run", "--out-dir", f"{tmpdir}/qwen"], "best_composite_wer_pct"),
                (["scripts/v3/model_soup_v3.py", "--mode", "soup", "--dry-run", "--out-dir", f"{tmpdir}/soup"], "candidates"),
                (["scripts/v3/model_soup_v3.py", "--mode", "pseudo", "--dry-run", "--out-dir", f"{tmpdir}/pseudo"], "mode"),
                (["scripts/v3/model_soup_v3.py", "--mode", "ensemble-eval", "--dry-run", "--out-dir", f"{tmpdir}/ens"], "mode"),
            ]
            for argv, expected_key in cmds:
                res = subprocess.run([sys.executable, *argv], cwd=REPO_ROOT, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
                out_json = Path(argv[-1]) / "eval_metrics.json"
                self.assertTrue(out_json.is_file(), str(out_json))
                payload = strict_json_loads(out_json.read_text(encoding="utf-8"))
                self.assertTrue(payload["dry_run"])
                self.assertIn(expected_key, payload)

    def test_hf_uri_audio_resolution_and_cpu_warm_pool_isolation(self) -> None:
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_hf_uri")
        pack_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "pack_asr_corpus_v3.py", "shobdo_test_pack_hf_uri")
        rg_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_cpu")
        ar_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_cpu")

        for mod in (asr_mod, pack_mod):
            self.assertEqual(
                mod._hf_uri_to_resolve_url(
                    "hf://datasets/akhikhan123/BanglaEnglishMixedAsrDataset@650e7dfa/Speaker2/audio/recording 1.wav"
                ),
                "https://huggingface.co/datasets/akhikhan123/BanglaEnglishMixedAsrDataset/resolve/650e7dfa/Speaker2/audio/recording%201.wav",
            )
            self.assertEqual(
                mod._hf_uri_to_resolve_url("hf://datasets/owner/repo/path/a.wav"),
                "https://huggingface.co/datasets/owner/repo/resolve/main/path/a.wav",
            )
            for bad in ("", "https://huggingface.co/a.wav", "hf://models/owner/repo/a.bin", "hf://datasets/owner/repo/"):
                self.assertIsNone(mod._hf_uri_to_resolve_url(bad))

        # Test _fetch_hf_audio_bytes for inline bytes & mocked hf:// URI fetch
        self.assertEqual(asr_mod._fetch_hf_audio_bytes({"bytes": b"RIFFinline"}), b"RIFFinline")

        class _FakeResp:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self) -> bytes:
                return self._data

        seen_urls: list[str] = []

        def _fake_urlopen(req, timeout=20):
            seen_urls.append(req.full_url)
            return _FakeResp(b"RIFFremote")

        with mock.patch.object(asr_mod.urllib.request, "urlopen", side_effect=_fake_urlopen):
            got = asr_mod._fetch_hf_audio_bytes(
                {"bytes": None, "path": "hf://datasets/kawshikbuet17/bengali-telecom-customer-care-speech@rev1/data/001.wav"}
            )
            self.assertEqual(got, b"RIFFremote")
            self.assertEqual(
                seen_urls,
                ["https://huggingface.co/datasets/kawshikbuet17/bengali-telecom-customer-care-speech/resolve/rev1/data/001.wav"],
            )

        class _FakeTbl:
            column_names = ["text", "audio"]

            def to_pylist(self):
                return [
                    {"text": "প্রথম বাক্য", "audio": {"bytes": b"WAV1", "path": None}},
                    {"text": "দ্বিতীয় বাক্য", "audio": {"bytes": None, "path": "hf://datasets/o/r@r1/a b.wav"}},
                ]

        seen_sigs: set[tuple[str, int]] = set()
        with (
            mock.patch.object(asr_mod.urllib.request, "urlopen", side_effect=_fake_urlopen),
            mock.patch.object(asr_mod, "_decode_wav_bytes", return_value=([0.1] * 16000, 1.0)),
        ):
            items = list(
                asr_mod._iter_parquet_audio_rows(
                    _FakeTbl(),
                    text_cols=("text",),
                    max_needed=5,
                    seed=1,
                    normalize_fn=asr_mod.normalize_eval_text,
                    seen_sigs=seen_sigs,
                )
            )
        self.assertEqual(len(items), 2)
        self.assertEqual({it[1] for it in items}, {"প্রথম বাক্য", "দ্বিতীয় বাক্য"})

        # Verify CPU tier routing in catalog and warm GPU pool isolation
        cat = {c["exp_id"]: c for c in rg_mod._seed_v6_catalog()}
        for eid in ("V3-CORPUS-PACK", "V3-KENLM-5G"):
            self.assertTrue(cat[eid]["tiers"].startswith("CPU-HM,CPU,"))
            self.assertFalse(cat[eid]["keep_warm"])
            self.assertTrue(ar_mod._prefers_cpu_tier(cat[eid]))
        self.assertFalse(ar_mod._prefers_cpu_tier(cat["V3-W2VBERT-01"]))

        q_mix = [
            dict(cat["V3-CORPUS-PACK"]),
            dict(cat["V3-KENLM-5G"]),
            {"exp_id": "V3-GPU-NEXT", "track": "asr_w2vbert", "hf_repo": "r/ctc", "hf_subdir": "", "preferred_account": "muhib", "tiers": "L4,T4"},
        ]
        warm_only = {"muhib": [{"session": "shobdo-v3-asr-r64", "gpu": "T4", "freed_mono": 100.0}], "karim": []}
        # When both accounts are at MAX_PER_ACCOUNT (only warm GPU session is reusable), CPU jobs must NOT steal the warm GPU VM
        sel = ar_mod._select_next_experiment(
            q_mix,
            {},
            account_counts={"muhib": 4, "karim": 4},
            backoff_until={"muhib": 0.0, "karim": 0.0},
            now_mono=110.0,
            warm_sessions=warm_only,
        )
        self.assertEqual(sel, (2, "muhib"))

        # When only CPU jobs remain and only a warm GPU VM is free (both accounts full), return None
        sel_none = ar_mod._select_next_experiment(
            q_mix[:2],
            {},
            account_counts={"muhib": 4, "karim": 4},
            backoff_until={"muhib": 0.0, "karim": 0.0},
            now_mono=110.0,
            warm_sessions=warm_only,
        )
        self.assertIsNone(sel_none)

        # When karim has a fresh free slot, CPU job dispatches to karim without consuming muhib's warm GPU VM
        sel_cpu = ar_mod._select_next_experiment(
            q_mix[:2],
            {},
            account_counts={"muhib": 4, "karim": 2},
            backoff_until={"muhib": 0.0, "karim": 0.0},
            now_mono=110.0,
            warm_sessions=warm_only,
        )
        self.assertEqual(sel_cpu, (0, "karim"))

    def test_infra_requeue_and_progress_logging_guards(self) -> None:
        ar_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_infra_req")
        rg_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_infra_req")

        self.assertTrue(
            ar_mod._needs_infra_requeue(
                corpus_ready=False,
                kenlm_ready=True,
                active_ids=set(),
                queued_ids={"V3-W2VBERT-01", "V3-QWEN3-ASR-06B-01", "V3-ASR-FULL-02", "V3-ASR-MED-02"},
                infra_crash_retries={"V3-CORPUS-PACK": 1},
            )
        )
        self.assertFalse(
            ar_mod._needs_infra_requeue(
                corpus_ready=False,
                kenlm_ready=True,
                active_ids=set(),
                queued_ids=set(),
                infra_crash_retries={"V3-CORPUS-PACK": 3},
            )
        )
        self.assertFalse(
            ar_mod._needs_infra_requeue(
                corpus_ready=True,
                kenlm_ready=True,
                active_ids=set(),
                queued_ids=set(),
                infra_crash_retries={},
            )
        )

        cat = {c["exp_id"]: c for c in rg_mod._seed_v6_catalog()}
        self.assertGreaterEqual(float(cat["V3-CORPUS-PACK"]["max_hours"]), 5.0)

        pack_src = (REPO_ROOT / "scripts" / "v3" / "pack_asr_corpus_v3.py").read_text(encoding="utf-8")
        self.assertEqual(pack_src.count("ThreadPoolExecutor(max_workers=12)"), 2)
        self.assertIn("[corpus-pack] Ben-10 progress:", pack_src)

        for script_rel in (
            "scripts/v3/train_asr_v3.py",
            "scripts/v3/train_w2vbert_ctc_v3.py",
            "scripts/v3/train_qwen3_asr_v3.py",
        ):
            src = (REPO_ROOT / script_rel).read_text(encoding="utf-8")
            self.assertIn("eval {name}:", src, f"Missing per-split eval progress print in {script_rel}")

    def test_max_colab_utilization_scheduler_and_hf_resilience(self) -> None:
        import inspect

        ar_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_max_util")
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_max_util")

        # 1. CPU-only export jobs route to CPU-HM,CPU with keep_warm=False
        for kind in ("mobile", "flagship"):
            job = ar_mod._make_export_job(kind)
            self.assertEqual(job["tiers"], "CPU-HM,CPU")
            self.assertFalse(job["keep_warm"])
            self.assertTrue(ar_mod._prefers_cpu_tier(job))

        # 2. Precondition-failed alloc errors do NOT blacklist H100/A100/G4 and rotate to back of queue
        q = [{"exp_id": "OTHER", "preferred_account": "muhib"}]
        backoff = {"muhib": 0.0, "karim": 0.0}
        dead_tiers = {"muhib": 0.0, "karim": 0.0}
        spec = {"exp_id": "V3-ASR-FULL-02", "preferred_account": "muhib", "tiers": "H100,A100,G4,L4,T4-HM,T4"}
        self.assertEqual(ar_mod.ALLOC_BACKOFF_S, 90.0)
        ok_pre = ar_mod._handle_alloc_failure(
            spec,
            "muhib",
            q,
            backoff,
            dead_tiers,
            "Tier H100 unavailable (rc=1): [colab] Allocation refused (precondition failed)",
            100.0,
        )
        self.assertTrue(ok_pre)
        self.assertEqual(dead_tiers["muhib"], 0.0)
        self.assertAlmostEqual(backoff["muhib"], 190.0)
        self.assertEqual(q[-1]["exp_id"], "V3-ASR-FULL-02")
        self.assertEqual(q[0]["exp_id"], "OTHER")

        # 3. Genuine HTTP 503 outage sets dead_high_tiers_until
        ok_503 = ar_mod._handle_alloc_failure(
            spec,
            "karim",
            q,
            backoff,
            dead_tiers,
            "Tier H100 unavailable HTTP 503 Service Unavailable",
            200.0,
        )
        self.assertTrue(ok_503)
        self.assertGreater(dead_tiers["karim"], 200.0)

        # 4a. CPU-HM jobs still dispatch when both accounts are under GPU backoff
        exp_mob = ar_mod._make_export_job("mobile")
        gpu_job = {"exp_id": "V3-GPU-1", "track": "asr_full", "hf_repo": "r/asr", "hf_subdir": "c", "preferred_account": "karim", "tiers": "H100,A100,L4,T4"}
        sel_cpu_only = ar_mod._select_next_experiment(
            [gpu_job, exp_mob],
            {},
            account_counts={"muhib": 2, "karim": 1},
            backoff_until={"muhib": 500.0, "karim": 500.0},
            cpu_backoff_until={"muhib": 0.0, "karim": 0.0},
            now_mono=100.0,
            warm_sessions={},
        )
        self.assertEqual(sel_cpu_only, (1, "karim"))

        # 4b. Block 2nd fresh GPU provisioning on an account already provisioning a fresh GPU,
        # while allowing the sibling account or a CPU-HM job on that account
        active_prov = {
            "V3-GPU-PROV": {
                "account": "karim",
                "gpu": "provisioning",
                "spec": {"exp_id": "V3-GPU-PROV", "track": "asr_full", "hf_repo": "r/other", "hf_subdir": "c0", "tiers": "H100,A100,T4"},
            }
        }
        gpu_job_karim = {"exp_id": "V3-GPU-2", "track": "asr_largev3", "hf_repo": "r/lv3", "hf_subdir": "c2", "preferred_account": "karim", "tiers": "H100,A100,T4"}
        sel_other_acct = ar_mod._select_next_experiment(
            [gpu_job_karim],
            active_prov,
            account_counts={"muhib": 1, "karim": 2},
            backoff_until={"muhib": 0.0, "karim": 0.0},
            cpu_backoff_until={"muhib": 0.0, "karim": 0.0},
            now_mono=100.0,
            warm_sessions={},
        )
        self.assertEqual(sel_other_acct, (0, "muhib"))

        sel_same_cpu = ar_mod._select_next_experiment(
            [exp_mob],
            active_prov,
            account_counts={"muhib": 4, "karim": 2},
            backoff_until={"muhib": 0.0, "karim": 0.0},
            cpu_backoff_until={"muhib": 0.0, "karim": 0.0},
            now_mono=100.0,
            warm_sessions={},
        )
        self.assertEqual(sel_same_cpu, (0, "karim"))

        # 5. _is_transient_hf_crash classifies HF 429 / LocalEntryNotFoundError properly
        self.assertTrue(ar_mod._is_transient_hf_crash(1, "requests.exceptions.HTTPError: 429 Client Error: Too Many Requests"))
        self.assertTrue(ar_mod._is_transient_hf_crash(1, "huggingface_hub.errors.LocalEntryNotFoundError"))
        self.assertFalse(ar_mod._is_transient_hf_crash(0, "429 Client Error"))
        self.assertFalse(ar_mod._is_transient_hf_crash(124, "429 Client Error"))
        self.assertFalse(ar_mod._is_transient_hf_crash(137, "429 Client Error"))
        self.assertFalse(ar_mod._is_transient_hf_crash(1, "RuntimeError: CUDA out of memory"))

        # 6. launch_v3_job.py keeps rc=1 warm and stops on (124, 137)
        launch_src = (REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py").read_text(encoding="utf-8")
        self.assertIn("keep_vm_warm = remote_rc not in (124, 137)", launch_src)
        self.assertIn("if args.keep_warm and keep_vm_warm and not stop_requested:", launch_src)

        # 7. _hf_download_retry default max_attempts >= 8 and honors numeric Retry-After header
        sig = inspect.signature(asr_mod._hf_download_retry)
        self.assertGreaterEqual(int(sig.parameters["max_attempts"].default), 8)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            calls: list[int] = []

            class _RespWithRetryAfter:
                headers = {"Retry-After": "37"}

            class _Err429(Exception):
                response = _RespWithRetryAfter()
                code = 429

            def _fake_dl(_repo_id: str, filename: str, **_kw):
                calls.append(1)
                if len(calls) == 1:
                    raise _Err429("429 Client Error: Too Many Requests")
                out = tmp / filename
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"ok")
                return str(out)

            hf_mod = types.ModuleType("huggingface_hub")
            hf_mod.hf_hub_download = _fake_dl
            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": hf_mod}),
                mock.patch.dict(os.environ, {"HF_TOKEN": "tok"}, clear=True),
                mock.patch.object(asr_mod.time, "sleep") as mock_sleep,
            ):
                got = asr_mod._hf_download_retry("org/ds", "a.parquet", local_dir=str(tmp))
            self.assertEqual(got, tmp / "a.parquet")
            mock_sleep.assert_called_once_with(37.0)

    def test_v35_hf_call_retry_w2vbert_bucketing_qwen3_fast_prompt_and_autonomy(self) -> None:
        import random

        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_v35_retry")
        w2v_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_w2vbert_ctc_v3.py", "shobdo_test_w2v_v35")
        qwen_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_qwen3_asr_v3.py", "shobdo_test_qwen_v35")
        ar_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_v35_autonomy")
        rg_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_v35_autonomy")

        # 1. _hf_call_retry retries LocalEntryNotFoundError / 429 and returns result on success
        attempts: list[int] = []

        class _ErrNotFound(Exception):
            pass

        _ErrNotFound.__name__ = "LocalEntryNotFoundError"

        def _flaky_api(arg: str):
            attempts.append(1)
            if len(attempts) < 2:
                raise _ErrNotFound("429 Too Many Requests")
            return f"ok:{arg}"

        with mock.patch.object(asr_mod.time, "sleep") as m_sleep:
            out = asr_mod._hf_call_retry(_flaky_api, "snap", label="snapshot_test")
        self.assertEqual(out, "ok:snap")
        self.assertEqual(len(attempts), 2)
        m_sleep.assert_called_once()

        # 2. Duration bucketing packs same-length clips and caps batch size on long bins
        items = [
            {"dur": 2.0},
            {"dur": 3.5},
            {"dur": 6.0},
            {"dur": 10.0},
            {"dur": 18.0},
            {"dur": 25.0},
        ]
        buckets = w2v_mod.build_duration_buckets(items)
        self.assertEqual(buckets[0], [0, 1])
        self.assertEqual(buckets[1], [2])
        self.assertEqual(buckets[2], [3])
        self.assertEqual(buckets[3], [4])
        self.assertEqual(buckets[4], [5])
        rng = random.Random(42)
        short_only = [buckets[0], [], [], [], []]
        self.assertEqual(len(w2v_mod.sample_bucketed_microbatch_indices(short_only, rng=rng, base_bs=4, long_bs_cap=2)), 4)
        long_only = [[], [], [], buckets[3], []]
        self.assertEqual(len(w2v_mod.sample_bucketed_microbatch_indices(long_only, rng=rng, base_bs=4, long_bs_cap=2)), 2)

        # 3. Ensure kenlm / qwen-asr are decoupled from core pip installs and HF retry wraps uploads/snapshots
        for rel, tok in (
            ("scripts/v3/train_w2vbert_ctc_v3.py", "_hf_call_retry"),
            ("scripts/v3/train_qwen3_asr_v3.py", "_hf_call_retry"),
            ("scripts/v3/model_soup_v3.py", "_hf_call_retry"),
            ("scripts/v3/pack_asr_corpus_v3.py", "_hf_call_retry"),
            ("scripts/v3/export_asr_mobile.py", "_call_with_hf_retry"),
        ):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn(tok, src, f"Missing {tok} in {rel}")
        w2v_src = (REPO_ROOT / "scripts" / "v3" / "train_w2vbert_ctc_v3.py").read_text(encoding="utf-8")
        soup_src = (REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py").read_text(encoding="utf-8")
        qwen_src = (REPO_ROOT / "scripts" / "v3" / "train_qwen3_asr_v3.py").read_text(encoding="utf-8")
        self.assertIn("core_pkgs", w2v_src)
        self.assertIn("core_pkgs", soup_src)
        self.assertIn("core_pkgs", qwen_src)

        # 4. Qwen3 _format_prompt_and_target calls processor only ONCE on suffix match and masks prompt with -100
        proc_calls: list[str] = []

        class _FakeTok:
            eos_token = "<eos>"
            pad_token_id = 0

            def __call__(self, text: str, add_special_tokens: bool = False):
                assert not add_special_tokens
                return {"input_ids": [101, 102]}

        class _FakeInputIds:
            def __init__(self, row: list[int]) -> None:
                self._row = row
                self.shape = (1, len(row))

            def __getitem__(self, idx: int):
                return self

            def tolist(self) -> list[int]:
                return list(self._row)

        class _FakeProc:
            tokenizer = _FakeTok()

            def apply_chat_template(self, _msgs, add_generation_prompt: bool = True, tokenize: bool = False):
                return "PROMPT:"

            def __call__(self, text, audio, sampling_rate=16000, return_tensors="pt", padding=True):
                proc_calls.append(text[0])
                return {"input_ids": _FakeInputIds([11, 12, 13, 101, 102])}

        torch_stub = types.ModuleType("torch")
        torch_stub.long = "long"
        torch_stub.tensor = lambda data, dtype=None: {"data": data, "dtype": dtype}
        with mock.patch.dict(sys.modules, {"torch": torch_stub}):
            out_q, p_len = qwen_mod._format_prompt_and_target(_FakeProc(), [0.0] * 160, target_text="বাংলা")
        self.assertEqual(len(proc_calls), 1)
        self.assertEqual(p_len, 3)
        self.assertEqual(out_q["labels"]["data"], [[-100, -100, -100, 101, 102]])

        # 5. _refresh_report_best_effort runs reporting.cli --target charts & _sync_git_best_effort tracks TECHNICAL_REPORT.md
        refresh_cmds: list[list[str]] = []
        with mock.patch.object(
            ar_mod.subprocess,
            "run",
            side_effect=lambda cmd, **_kw: refresh_cmds.append(list(cmd)) or subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
        ):
            ar_mod._refresh_report_best_effort()
        self.assertEqual(len(refresh_cmds), 3)
        self.assertIn("scripts/v3/build_wer_trend.py", refresh_cmds[0][1])
        self.assertIn("scripts.reporting.cli", refresh_cmds[2])
        self.assertIn("--target", refresh_cmds[2])
        self.assertIn("charts", refresh_cmds[2])

        git_seen: list[list[str]] = []

        def _fake_git(cmd, **_kw):
            git_seen.append(list(cmd))
            if "status" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=" M autoresearch/v3_results.tsv\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with (
            mock.patch.dict(os.environ, {"GITHUB_TOKEN": "tok"}, clear=True),
            mock.patch.object(ar_mod.subprocess, "run", side_effect=_fake_git),
        ):
            ar_mod._sync_git_best_effort("V3-TEST-TR")
        self.assertIn("docs/TECHNICAL_REPORT.md", git_seen[2])

        # 6. V3-SOTA-BENCH-01 can trigger once corpus_ready=True
        g_mock = {"nodes": {}, "families": {}, "edges": [], "pareto_frontier": []}
        props = rg_mod.propose_next_experiments(g_mock, active_ids=set(), pending_ids=set(), corpus_ready=True, kenlm_ready=True)
        self.assertIn("V3-SOTA-BENCH-01", {p["exp_id"] for p in props})

    def test_export_adoption_and_graph_isolation(self) -> None:
        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_exp_iso")
        ar = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_exp_iso")

        # Adopted export specs reconstructed without explicit is_export must still score as KEEP exports
        adopted_mob = {
            "exp_id": "V3-EXP-MOB",
            "track": "asr_mobile",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "",
            "script": "scripts/v3/export_asr_mobile.py",
        }
        adopted_flag = {
            "exp_id": "V3-EXP-FLAG",
            "track": "asr_flagship",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "script": "scripts/v3/export_asr_mobile.py",
        }
        self.assertTrue(ar._is_export_spec(adopted_mob))
        self.assertTrue(ar._is_export_spec(adopted_flag))

        exp_payload = {"artifacts": [{"rel_path": f"a{i}"} for i in range(5)], "verified_bangla": True}
        out = ar.evaluate_experiment_outcome(adopted_mob, exp_payload, None, 24.61, rc=0)
        self.assertEqual(out["status"], "KEEP")
        self.assertEqual(out["primary_metric"], "export_artifacts")
        self.assertEqual(out["primary_val"], "5")

        # Export outcomes must neither enter pareto_frontier nor prune training branches
        g = {
            "nodes": {},
            "edges": [],
            "pareto_frontier": [],
            "families": {"asr_mobile::root": {"consecutive_discards": 1, "keeps": 0, "best_score": None, "pruned": False}},
        }
        rg.register_node(g, adopted_mob, status="running")
        self.assertTrue(g["nodes"]["V3-EXP-MOB"].get("is_export"))
        rg.record_outcome(g, "V3-EXP-MOB", out, exp_payload, gpu="CPU", elapsed_s=20.0)
        rg.record_outcome(g, "V3-EXP-FLAG", {"status": "DISCARD", "score": 99.0}, {}, gpu="CPU", elapsed_s=10.0)
        pruned = rg.prune_stalled_branches(g, max_consecutive_discards=2)
        self.assertEqual(pruned, [])
        self.assertFalse(g["families"]["asr_mobile::root"]["pruned"])
        self.assertEqual(g["families"]["asr_mobile::root"]["consecutive_discards"], 1)
        self.assertIsNone(g["nodes"]["V3-EXP-MOB"]["composite_wer"])
        self.assertNotIn("V3-EXP-MOB", g["pareto_frontier"])

    def test_packed_corpus_fast_loader_flac_eval_only_and_disk_guard(self) -> None:
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_packed_loader")

        # Static guard: model_soup_v3.py and bench_v3_baselines.py pass eval_only=True
        soup_src = (REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py").read_text(encoding="utf-8")
        bench_src = (REPO_ROOT / "scripts" / "v3" / "bench_v3_baselines.py").read_text(encoding="utf-8")
        self.assertEqual(soup_src.count("eval_only=True"), 3)
        self.assertIn("eval_only=True", bench_src)

        # 1. Verify _load_pcm16 supports .flac via soundfile.read and .npy via np.load in both modules
        bench_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "bench_v3_baselines.py", "shobdo_test_bench_pcm16")

        class _FakeArray:
            def __init__(self, vals):
                self.vals = vals
                self.ndim = 2 if (vals and isinstance(vals[0], list)) else 1

            def mean(self, axis=-1):
                return _FakeArray([sum(row) / len(row) for row in self.vals])

            def astype(self, _dt):
                return self

            def __truediv__(self, denom: float):
                return _FakeArray([v / denom for v in self.vals])

        sf_calls: list[str] = []
        np_calls: list[str] = []

        def _fake_sf_read(path_str: str, dtype: str = "float32", always_2d: bool = False):
            sf_calls.append(path_str)
            return [[0.2, 0.4], [-0.4, -0.2]], 16000

        np_stub = types.ModuleType("numpy")
        np_stub.float32 = "float32"
        np_stub.asarray = lambda arr, dtype=None: arr if isinstance(arr, _FakeArray) else _FakeArray(arr)
        np_stub.load = lambda p, allow_pickle=False: (np_calls.append(str(p)) or _FakeArray([3276.7, -3276.7]))
        sf_stub = types.ModuleType("soundfile")
        sf_stub.read = _fake_sf_read

        with mock.patch.dict(sys.modules, {"numpy": np_stub, "soundfile": sf_stub}):
            for mod in (asr_mod, bench_mod):
                flac_arr = mod._load_pcm16(Path("/tmp/sample.flac"))
                npy_arr = mod._load_pcm16(Path("/tmp/sample.npy"))
                self.assertEqual([round(x, 4) for x in flac_arr.vals], [0.3, -0.3])
                self.assertEqual([round(x, 4) for x in npy_arr.vals], [0.1, -0.1])
        self.assertEqual(len(sf_calls), 2)
        self.assertEqual(len(np_calls), 2)

        # 2. Test eval_only isolation, zero-decode FLAC train fast path, warm cache reuse, and disk guard
        eval_splits = (
            "ben10_dialect_test",
            "commonvoice_bn_test",
            "fleurs_bn_test",
            "subakko_bd_test",
            "subakko_noisy_5db",
        )
        repo_tables: dict[str, list[dict[str, object]]] = {
            f"eval/{sp}.parquet": [{"text": f"নমুনা {sp}", "audio_bytes": b"RIFF_EVAL"}]
            for sp in eval_splits
        }
        repo_tables["train/shard_0000.parquet"] = [
            {"text": "নমুনা fleurs_bn_test", "dur": 2.1, "source": "subakko", "audio_bytes": b"fLaC_LEAK"},
            {"text": "আমি বাংলায় কথা বলি এক", "dur": 2.4, "source": "subakko", "audio_bytes": b"fLaC_TRAIN_0"},
            {"text": "বাংলাদেশ সুন্দর দেশ দুই", "dur": 3.1, "source": "shrutilipi", "audio_bytes": b"fLaC_TRAIN_1"},
        ]
        repo_tables["train/shard_0001.parquet"] = [
            {"text": "নতুন বাক্য বাংলা তিন", "dur": 2.7, "source": "common_voice", "audio_bytes": b"fLaC_TRAIN_2"},
        ]
        repo_tables["train/shard_0002.parquet"] = [
            {"text": "শেষ বাক্য বাংলা চার", "dur": 2.9, "source": "telecom", "audio_bytes": b"fLaC_TRAIN_3"},
        ]

        list_calls: list[str] = []
        dl_calls: list[str] = []
        decode_calls: list[bytes] = []

        class _FakeHfApi:
            def __init__(self, token=None) -> None:
                self.token = token

            def list_repo_files(self, repo_id: str, repo_type: str = "dataset"):
                list_calls.append(repo_id)
                return sorted(repo_tables.keys())

        def _fake_hf_dl(repo_id: str, filename: str, repo_type: str = "dataset", local_dir: str = ".") -> Path:
            dl_calls.append(filename)
            out_p = Path(local_dir) / filename
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(filename, encoding="utf-8")
            return out_p

        def _fake_decode(raw_bytes: bytes, *, target_sr: int = 16000, max_sec: float = 30.0, drop_over_max: bool = False):
            decode_calls.append(raw_bytes)
            return [0.05, -0.05], 2.0

        def _fake_save(path: Path, _wav) -> None:
            Path(path).write_bytes(b"FAKE_NPY")

        pa_stub = types.ModuleType("pyarrow")
        pa_stub.default_memory_pool = lambda: types.SimpleNamespace(release_unused=lambda: None)
        pq_stub = types.ModuleType("pyarrow.parquet")
        pq_stub.read_table = lambda path: types.SimpleNamespace(
            to_pylist=lambda: list(repo_tables[Path(path).read_text(encoding="utf-8")])
        )
        pa_stub.parquet = pq_stub
        hf_stub = types.ModuleType("huggingface_hub")
        hf_stub.HfApi = _FakeHfApi

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            cache_eval = tmp_root / "eval_cache"
            (cache_eval / "pcm").mkdir(parents=True, exist_ok=True)
            sentinel_manifest = '{"train": [{"path": "sentinel"}], "eval": {}, "build_args": {"eval_n": 1}}'
            (cache_eval / "manifest.json").write_text(sentinel_manifest, encoding="utf-8")
            (cache_eval / "pcm" / "keep.npy").write_bytes(b"KEEP")

            with (
                mock.patch.dict(sys.modules, {"pyarrow": pa_stub, "pyarrow.parquet": pq_stub, "huggingface_hub": hf_stub}),
                mock.patch.object(asr_mod, "_hf_download_retry", side_effect=_fake_hf_dl),
                mock.patch.object(asr_mod, "_decode_wav_bytes", side_effect=_fake_decode),
                mock.patch.object(asr_mod, "_save_pcm16", side_effect=_fake_save),
            ):
                # A. eval_only downloads ONLY eval/*.parquet and leaves warm manifest.json/pcm untouched
                ev_res = asr_mod.build_datasets(
                    cache_eval,
                    corpus_repo="muhib-karim/shobdo-v3-asr-corpus",
                    max_subak_shards=0,
                    max_ben10=0,
                    max_cv=0,
                    max_indictts=0,
                    max_telecom=0,
                    max_banglish=0,
                    max_shrutilipi=0,
                    eval_n=1,
                    eval_only=True,
                )
                self.assertEqual(ev_res["train"], [])
                self.assertEqual(len(dl_calls), 5)
                self.assertTrue(all(fn.startswith("eval/") for fn in dl_calls))
                self.assertTrue((cache_eval / "eval_manifest.json").is_file())
                self.assertEqual((cache_eval / "manifest.json").read_text(encoding="utf-8"), sentinel_manifest)
                self.assertTrue((cache_eval / "pcm" / "keep.npy").is_file())

                # Second eval_only call hits eval_manifest.json with zero HF requests
                list_calls.clear()
                dl_calls.clear()
                ev_cached = asr_mod.build_datasets(
                    cache_eval,
                    corpus_repo="muhib-karim/shobdo-v3-asr-corpus",
                    eval_n=1,
                    eval_only=True,
                )
                self.assertEqual(list_calls, [])
                self.assertEqual(dl_calls, [])
                self.assertEqual(sorted(ev_cached["eval"].keys()), list(eval_splits))

                # B. Full corpus_repo load writes zero-decode .flac train files, filters leaks, cleans stale files
                cache_full = tmp_root / "full_cache"
                (cache_full / "pcm").mkdir(parents=True, exist_ok=True)
                stale_fp = cache_full / "pcm" / "stale_old.npy"
                stale_fp.write_bytes(b"STALE")
                decode_calls.clear()
                dl_calls.clear()
                list_calls.clear()
                with mock.patch.object(
                    asr_mod.shutil,
                    "disk_usage",
                    return_value=types.SimpleNamespace(total=80_000_000_000, used=20_000_000_000, free=50_000_000_000),
                ):
                    full_res = asr_mod.build_datasets(
                        cache_full,
                        corpus_repo="muhib-karim/shobdo-v3-asr-corpus",
                        max_cv=35000,
                        eval_n=1,
                        include_fleurs_train=True,
                    )
                self.assertFalse(stale_fp.exists())
                self.assertTrue(full_res.get("packed_corpus_loaded"))
                self.assertEqual(len(full_res["train"]), 4)
                self.assertTrue(all(str(it["path"]).endswith(".flac") and Path(it["path"]).is_file() for it in full_res["train"]))
                self.assertEqual(len(decode_calls), 5)  # eval rows only, 0 train rows decoded
                self.assertEqual(list((cache_full / "_raw").rglob("*.parquet")), [])

                # Warm cache reuse across legacy arg differences (max_cv=1500 vs 35000) & eval_only reuse from manifest.json
                list_calls.clear()
                dl_calls.clear()
                warm_res = asr_mod.build_datasets(
                    cache_full,
                    corpus_repo="muhib-karim/shobdo-v3-asr-corpus",
                    max_cv=1500,
                    eval_n=1,
                    include_fleurs_train=False,
                )
                warm_ev = asr_mod.build_datasets(
                    cache_full,
                    corpus_repo="muhib-karim/shobdo-v3-asr-corpus",
                    eval_n=1,
                    eval_only=True,
                )
                self.assertEqual(list_calls, [])
                self.assertEqual([f for f in dl_calls if f != "corpus_manifest.json"], [])
                self.assertEqual(len(warm_res["train"]), 4)
                self.assertEqual(warm_ev["train"], [])
                self.assertEqual(sorted(warm_ev["eval"].keys()), list(eval_splits))

                # C. Disk safety guard halts cleanly after shard 1 when free space falls below min_free_disk_gb
                cache_disk = tmp_root / "disk_guard_cache"
                dl_calls.clear()
                disk_iter = iter([
                    types.SimpleNamespace(total=80_000_000_000, used=55_000_000_000, free=25_000_000_000),
                    types.SimpleNamespace(total=80_000_000_000, used=72_000_000_000, free=8_000_000_000),
                    types.SimpleNamespace(total=80_000_000_000, used=72_000_000_000, free=8_000_000_000),
                ])
                with (
                    mock.patch.object(asr_mod.shutil, "disk_usage", side_effect=lambda _p: next(disk_iter, types.SimpleNamespace(total=80_000_000_000, used=72_000_000_000, free=8_000_000_000))),
                    contextlib.redirect_stdout(io.StringIO()) as disk_buf,
                ):
                    guard_res = asr_mod.build_datasets(
                        cache_disk,
                        corpus_repo="muhib-karim/shobdo-v3-asr-corpus",
                        eval_n=1,
                        min_free_disk_gb=12.0,
                    )
                self.assertIn("Disk safety stop", disk_buf.getvalue())
                self.assertEqual(len(guard_res["train"]), 2)
                self.assertNotIn("train/shard_0002.parquet", dl_calls)
                self.assertEqual(list((cache_disk / "_raw").rglob("*.parquet")), [])

    def test_preflight_timeout_retry_alloc_requeue_and_eval_progress(self) -> None:
        launch_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py", "shobdo_test_launch_timeout_retry")
        ar_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_timeout_retry")
        asr_path = REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py"
        asr_mod = load_script_module(asr_path, "shobdo_test_asr_eval_progress")

        # 1. check_fleet_safety retries transient subprocess.TimeoutExpired on pre-flight sessions probe
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "karim_shobdo-v3-asr.json").write_text(json.dumps({"shobdo-v3-asr": {"endpoint": "ep-karim-1"}}), encoding="utf-8")
            karim_calls = {"n": 0}
            sleep_calls: list[float] = []

            def _fake_run(cmd, **_kwargs):
                if cmd[:2] == ["colab", "accounts"]:
                    return subprocess.CompletedProcess(cmd, 0, stdout="TOTAL: 4950.00 CU | 2 active", stderr="")
                if "karim" in cmd:
                    karim_calls["n"] += 1
                    if karim_calls["n"] == 1:
                        raise subprocess.TimeoutExpired(cmd=cmd, timeout=45)
                    return subprocess.CompletedProcess(cmd, 0, stdout="? ep-karim-1 | Hardware: L4", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                mock.patch.object(launch_mod.subprocess, "run", side_effect=_fake_run),
                mock.patch.object(launch_mod.time, "sleep", side_effect=lambda s: sleep_calls.append(float(s))),
            ):
                cu, owned = launch_mod.check_fleet_safety(cfg_dir=tmp)
            self.assertEqual(cu, 4950.0)
            self.assertEqual(owned, ["shobdo-v3-asr"])
            self.assertEqual(karim_calls["n"], 2)
            self.assertEqual(sleep_calls, [4.0])

        # 2. _is_alloc_failure classifies pre-flight TimeoutExpired as retryable alloc failure, never after DETACHED_STARTED
        timeout_log = "subprocess.TimeoutExpired: Command ['colab', '--account', 'karim', 'sessions'] timed out after 30 seconds"
        self.assertTrue(ar_mod._is_alloc_failure(1, timeout_log, None))
        self.assertFalse(ar_mod._is_alloc_failure(1, f"[v3-launch] DETACHED_STARTED pid=123\n{timeout_log}", None))

        # 3. Greedy step-0 baseline guard + intra-split evaluate_model progress heartbeat with max_new_tokens=440
        asr_src = asr_path.read_text(encoding="utf-8")
        self.assertIn("step0_beams = 1 if (resumed_step == 0 and not resumed_from_hf and not branched_from_root) else args.eval_beams", asr_src)

        class _FakeTensor:
            def to(self, **_kw):
                return self

        class _FakeFeats(dict):
            @property
            def input_features(self):
                return self["input_features"]

        seen_caps: list[int] = []

        class _FakeModel:
            config = types.SimpleNamespace(use_cache=False)

            def eval(self):
                return self

            def train(self):
                return self

            def generate(self, **kwargs):
                seen_caps.append(int(kwargs["max_new_tokens"]))
                return [[1, 2]]

        class _FakeProc:
            feature_extractor = staticmethod(lambda _w, **_kw: _FakeFeats(input_features=_FakeTensor()))

            @staticmethod
            def batch_decode(gen, skip_special_tokens=True):
                return ["বাংলা"] * len(gen)

        torch_mod = types.ModuleType("torch")
        torch_mod.inference_mode = contextlib.nullcontext
        jiwer_mod = types.ModuleType("jiwer")
        jiwer_mod.wer = lambda refs, hyps: 0.0 if refs == hyps else 1.0
        jiwer_mod.cer = lambda refs, hyps: 0.0 if refs == hyps else 1.0
        mono_iter = iter([0.0, 200.0, 201.0, 202.0])

        with (
            mock.patch.dict(sys.modules, {"torch": torch_mod, "jiwer": jiwer_mod}),
            mock.patch.object(asr_mod, "_load_pcm16", return_value=[0.0] * 160),
            mock.patch.object(asr_mod.time, "monotonic", side_effect=lambda: next(mono_iter, 205.0)),
            contextlib.redirect_stdout(io.StringIO()) as out_buf,
        ):
            ev = asr_mod.evaluate_model(
                _FakeModel(),
                _FakeProc(),
                {"fleurs_bn_test": [{"path": "a.npy", "norm": "বাংলা"}, {"path": "b.npy", "norm": "বাংলা"}]},
                device="cpu",
                dtype="fp32",
                batch_size=1,
                eval_beams=1,
                chunk_eval_sec=11.0,
            )
        self.assertEqual(seen_caps, [440, 440])
        self.assertEqual(ev["fleurs_bn_test"]["wer_pct"], 0.0)
        self.assertIn("eval fleurs_bn_test: 1/2 windows...", out_buf.getvalue())

    def test_v3_scripts_pin_transformers_below_v5(self) -> None:
        doc_src = (REPO_ROOT / "scripts" / "v3" / "train_doc_v3.py").read_text(encoding="utf-8")
        self.assertIn('"transformers>=4.57.0,<5"', doc_src)
        for py_path in sorted((REPO_ROOT / "scripts" / "v3").glob("*.py")):
            src = py_path.read_text(encoding="utf-8")
            for spec in re.findall(r'["\'](transformers>=[^"\']+)["\']', src):
                self.assertIn(",<5", spec, f"Missing <5 upper pin on {spec!r} in {py_path.name}")

    def test_launcher_max_hours_eval_headroom_and_catalog_budget(self) -> None:
        launch_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py", "shobdo_test_launch_headroom")
        rg_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_headroom")

        self.assertEqual(launch_mod._effective_max_hours(3.5, ["--max-minutes", "195"]), 4.0)
        self.assertGreaterEqual(launch_mod._effective_max_hours(3.2, ["--max-minutes=185"]), 3.83)
        self.assertEqual(launch_mod._effective_max_hours(5.0, ["--max-minutes", "195"]), 5.0)
        self.assertEqual(launch_mod._effective_max_hours(2.0, []), 2.0)

        for spec in rg_mod._seed_v6_catalog():
            c_args = [str(a) for a in (spec.get("args") or [])]
            if "--max-minutes" in c_args:
                idx = c_args.index("--max-minutes")
                max_min = float(c_args[idx + 1])
                self.assertGreaterEqual(
                    float(spec["max_hours"]) * 60.0,
                    max_min + 40.0,
                    f"Insufficient eval headroom for {spec['exp_id']}",
                )


    def test_eval_chunking_29s_stitching_and_kenlm_deps(self) -> None:
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_chunk29")
        rg_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_chunk29")

        self.assertEqual(asr_mod._effective_chunk_eval_sec(0.0), 0.0)
        self.assertEqual(asr_mod._effective_chunk_eval_sec(11.0), 29.0)
        self.assertEqual(asr_mod._effective_chunk_eval_sec(29.0), 29.0)
        self.assertEqual(asr_mod._effective_chunk_eval_sec(32.5), 32.5)

        self.assertEqual(
            asr_mod._stitch_chunk_texts(["আমি বাংলায় কথা", "কথা বলছি আজ"]),
            "আমি বাংলায় কথা বলছি আজ",
        )
        self.assertEqual(
            asr_mod._stitch_chunk_texts(["আজ ঢাকায় বৃষ্টি হচ্ছে", "বৃষ্টি হচ্ছে এখন খুব"]),
            "আজ ঢাকায় বৃষ্টি হচ্ছে এখন খুব",
        )
        self.assertEqual(
            asr_mod._stitch_chunk_texts(["এক", "   ", "দুই"]),
            "এক দুই",
        )

        # 29.8s clip must absorb the 0.8s tail into 1 native <=30s window instead of a <2s hallucination sliver.
        wins_29_8 = asr_mod._split_eval_windows([0.0] * int(29.8 * 16000), max_sec=29.0)
        self.assertEqual(len(wins_29_8), 1)
        self.assertEqual(len(wins_29_8[0]), int(29.8 * 16000))

        for spec in rg_mod._seed_v6_catalog():
            c_args = [str(a) for a in (spec.get("args") or [])]
            if "--chunk-eval-sec" in c_args:
                idx = c_args.index("--chunk-eval-sec")
                self.assertGreaterEqual(float(c_args[idx + 1]), 29.0, f"Unexpected sub-29s chunk_eval_sec in {spec['exp_id']}")

        soup_src = (REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py").read_text(encoding="utf-8")
        w2v_src = (REPO_ROOT / "scripts" / "v3" / "train_w2vbert_ctc_v3.py").read_text(encoding="utf-8")
        for src in (soup_src, w2v_src):
            for tok in ("libeigen3-dev", "zlib1g-dev", "cython"):
                self.assertIn(tok, src)
        self.assertNotIn("chunk_eval_sec=11.0", soup_src)
        self.assertNotIn("max_sec=11.0", soup_src)
        self.assertIn("_stitch_chunk_texts", soup_src)

    def test_qwen3_language_fallback_sota_whisper_routing_and_v6_reruns(self) -> None:
        qwen_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_qwen3_asr_v3.py", "shobdo_test_qwen3_eval_fallback")
        bench_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "bench_v3_baselines.py", "shobdo_test_bench_routing")
        rg_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_reruns")
        real_asr_mod = importlib.import_module("scripts.v3.train_asr_v3")

        class _FakeTensor:
            shape = (1, 1)

            def to(self, **_kw):
                return self

        class _FakeGen:
            shape = (1, 3)

            def __getitem__(self, _idx):
                return [[10, 11]]

        class _FakeQwenModel:
            def eval(self):
                return self

            def train(self):
                return self

            def generate(self, **_kwargs):
                return _FakeGen()

        class _FakeQwenProc:
            def apply_chat_template(self, _msgs, add_generation_prompt=True, tokenize=False):
                return "<|audio_pad|>"

            def __call__(self, **_kwargs):
                return {"input_ids": _FakeTensor()}

            @staticmethod
            def batch_decode(_gen, skip_special_tokens=True):
                return ["language Bengali<asr_text>বাংলা পরীক্ষা"]

        seen_langs: list[Any] = []

        class _WrapperAutoLang:
            supported_languages = ["English", "Chinese"]

            def transcribe(self, *, audio, language=None):
                seen_langs.append(language)
                return [types.SimpleNamespace(text="বাংলা পরীক্ষা")]

        class _WrapperBroken:
            supported_languages = ["English", "Chinese"]

            def transcribe(self, *, audio, language=None):
                raise RuntimeError("wrapper decoder error")

        torch_mod = types.ModuleType("torch")
        torch_mod.inference_mode = contextlib.nullcontext
        jiwer_mod = types.ModuleType("jiwer")
        jiwer_mod.wer = lambda refs, hyps: 0.0 if refs == hyps else 1.0
        jiwer_mod.cer = lambda refs, hyps: 0.0 if refs == hyps else 1.0

        eval_sets = {"fleurs_bn_test": [{"path": "dummy.flac", "norm": "বাংলা পরীক্ষা"}]}
        with (
            mock.patch.dict(sys.modules, {"torch": torch_mod, "jiwer": jiwer_mod}),
            mock.patch.object(real_asr_mod, "_load_pcm16", return_value=[0.0] * 160),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            ev_wrap = qwen_mod.evaluate_qwen3(
                _FakeQwenModel(),
                _FakeQwenProc(),
                _WrapperAutoLang(),
                eval_sets,
                device="cpu",
                dtype="fp32",
            )
            ev_fallback = qwen_mod.evaluate_qwen3(
                _FakeQwenModel(),
                _FakeQwenProc(),
                _WrapperBroken(),
                eval_sets,
                device="cpu",
                dtype="fp32",
            )

        self.assertEqual(seen_langs, [None])
        self.assertEqual(ev_wrap["fleurs_bn_test"]["wer_pct"], 0.0)
        self.assertEqual(ev_fallback["fleurs_bn_test"]["wer_pct"], 0.0)

        bench_src = (REPO_ROOT / "scripts" / "v3" / "bench_v3_baselines.py").read_text(encoding="utf-8")
        self.assertFalse(bench_mod._is_ctc_model_type("whisper"))
        self.assertTrue(bench_mod._is_ctc_model_type("wav2vec2"))
        self.assertNotIn('model_id.endswith("BanglaASR")', bench_src)

        modern_gcfg = types.SimpleNamespace(
            is_multilingual=True,
            lang_to_id={"bn": 50302},
            language=None,
            task=None,
            forced_decoder_ids=[(1, 50259)],
        )
        legacy_gcfg = types.SimpleNamespace(
            is_multilingual=True,
            language="bn",
            task="transcribe",
            forced_decoder_ids=None,
        )
        fake_whisper_proc = types.SimpleNamespace(
            get_decoder_prompt_ids=lambda language="bn", task="transcribe": [(1, 50302), (2, 50359)],
        )

        kw_modern = bench_mod._prepare_whisper_generation_kwargs(
            types.SimpleNamespace(generation_config=modern_gcfg),
            fake_whisper_proc,
            max_new_tokens=440,
        )
        self.assertEqual(modern_gcfg.language, "bn")
        self.assertEqual(modern_gcfg.task, "transcribe")
        self.assertIsNone(modern_gcfg.forced_decoder_ids)
        self.assertEqual(kw_modern, {"max_new_tokens": 440, "language": "bn", "task": "transcribe"})

        kw_legacy = bench_mod._prepare_whisper_generation_kwargs(
            types.SimpleNamespace(generation_config=legacy_gcfg),
            fake_whisper_proc,
            max_new_tokens=440,
        )
        self.assertIsNone(legacy_gcfg.language)
        self.assertIsNone(legacy_gcfg.task)
        self.assertEqual(legacy_gcfg.forced_decoder_ids, [(1, 50302), (2, 50359)])
        self.assertEqual(kw_legacy, {"max_new_tokens": 440})

        # Un-pruned mobile DISCARD + partial SOTA (<6/6) cleanly queue V3-MOB-V6-02 and V3-SOTA-BENCH-02
        g_open = {
            "nodes": {
                "V3-MOB-V6-01": {"exp_id": "V3-MOB-V6-01", "track": "asr_mobile", "status": "DISCARD"},
                "V3-SOTA-BENCH-01": {"exp_id": "V3-SOTA-BENCH-01", "track": "asr_sota_bench", "status": "KEEP", "score": 4.0},
            },
            "families": {"asr_mobile::root": {"consecutive_discards": 0, "keeps": 3, "best_score": 24.61, "pruned": False}},
            "edges": [],
            "pareto_frontier": [],
        }
        props_open = rg_mod.propose_next_experiments(g_open, active_ids=set(), pending_ids=set(), corpus_ready=True, kenlm_ready=True)
        ids_open = {p["exp_id"] for p in props_open}
        self.assertIn("V3-MOB-V6-02", ids_open)
        self.assertIn("V3-SOTA-BENCH-02", ids_open)

        g_pruned_done = {
            "nodes": {
                "V3-MOB-V6-01": {"exp_id": "V3-MOB-V6-01", "track": "asr_mobile", "status": "DISCARD"},
                "V3-SOTA-BENCH-01": {"exp_id": "V3-SOTA-BENCH-01", "track": "asr_sota_bench", "status": "KEEP", "score": 6.0},
            },
            "families": {"asr_mobile::root": {"consecutive_discards": 2, "keeps": 0, "best_score": None, "pruned": True}},
            "edges": [],
            "pareto_frontier": [],
        }
        props_closed = rg_mod.propose_next_experiments(g_pruned_done, active_ids=set(), pending_ids=set(), corpus_ready=True, kenlm_ready=True)
        ids_closed = {p["exp_id"] for p in props_closed}
        self.assertNotIn("V3-MOB-V6-02", ids_closed)
        self.assertNotIn("V3-SOTA-BENCH-02", ids_closed)

    def test_launch_reuse_probe_retries_transient_timeout_and_stops_on_missing(self) -> None:
        launch_path = REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py"
        launch_mod = load_script_module(launch_path, "shobdo_test_launch_reuse_retry")

        transient_calls = 0

        def _fake_transient(*_a, **_kw):
            nonlocal transient_calls
            transient_calls += 1
            if transient_calls == 1:
                return subprocess.CompletedProcess([], 124, "", "timed out")
            return subprocess.CompletedProcess([], 0, "REUSE_OK\n", "")

        sleeps_ok: list[float] = []
        with (
            mock.patch.object(launch_mod.subprocess, "run", side_effect=_fake_transient),
            mock.patch.object(launch_mod.time, "sleep", side_effect=lambda s: sleeps_ok.append(float(s))),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            ok = launch_mod._probe_remote_reuse(["colab", "--account", "karim"], "shobdo-v3-asr-full", {})
        self.assertTrue(ok)
        self.assertEqual(transient_calls, 2)
        self.assertEqual(sleeps_ok, [4.0])

        missing_calls = 0

        def _fake_missing(*_a, **_kw):
            nonlocal missing_calls
            missing_calls += 1
            return subprocess.CompletedProcess([], 1, "", "Session 'shobdo-v3-asr-full' not found.")

        sleeps_missing: list[float] = []
        with (
            mock.patch.object(launch_mod.subprocess, "run", side_effect=_fake_missing),
            mock.patch.object(launch_mod.time, "sleep", side_effect=lambda s: sleeps_missing.append(float(s))),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            ok_missing = launch_mod._probe_remote_reuse(["colab", "--account", "karim"], "shobdo-v3-asr-full", {})
        self.assertFalse(ok_missing)
        self.assertEqual(missing_calls, 1)
        self.assertEqual(sleeps_missing, [])

        launch_src = launch_path.read_text(encoding="utf-8")
        self.assertIn("_probe_remote_reuse(", launch_src)

    def test_qwen3_enable_grad_checkpointing_handles_not_implemented_top_level(self) -> None:
        qwen_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_qwen3_asr_v3.py", "shobdo_test_qwen3_grad_ckpt")

        calls: list[str] = []

        class _ThinkerSuccess:
            def enable_input_require_grads(self) -> None:
                calls.append("thinker.enable_input_require_grads")

            def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
                calls.append(f"thinker.gradient_checkpointing_enable:{kwargs}")

        class _TopPeftSuccess:
            def __init__(self) -> None:
                self.base_model = types.SimpleNamespace(thinker=_ThinkerSuccess())

            def enable_input_require_grads(self) -> None:
                raise NotImplementedError("get_input_embeddings not auto-handled")

            def gradient_checkpointing_enable(self, **_kwargs: Any) -> None:
                raise NotImplementedError("top-level gc unsupported")

        res1 = qwen_mod._enable_qwen_grad_checkpointing(_TopPeftSuccess())
        self.assertEqual(res1, {"input_grads": True, "grad_ckpt": True})
        self.assertIn("thinker.enable_input_require_grads", calls)
        self.assertTrue(any(c.startswith("thinker.gradient_checkpointing_enable:") for c in calls))

        registered_hooks: list[Any] = []

        class _EmbMod:
            def register_forward_hook(self, hook: Any) -> None:
                registered_hooks.append(hook)

        class _ThinkerHookFallback:
            def enable_input_require_grads(self) -> None:
                raise NotImplementedError("disabled everywhere")

            def get_input_embeddings(self) -> _EmbMod:
                return _EmbMod()

            def gradient_checkpointing_enable(self, **_kwargs: Any) -> None:
                pass

        class _TopHookFallback:
            def __init__(self) -> None:
                self.thinker = _ThinkerHookFallback()

            def enable_input_require_grads(self) -> None:
                raise NotImplementedError("disabled everywhere")

            def get_input_embeddings(self) -> None:
                raise NotImplementedError("no top-level emb")

            def gradient_checkpointing_enable(self, **_kwargs: Any) -> None:
                raise NotImplementedError("no top-level gc")

        class _FakeTensor:
            def __init__(self) -> None:
                self.requires_grad = False

            def requires_grad_(self, val: bool = True) -> "_FakeTensor":
                self.requires_grad = bool(val)
                return self

        res2 = qwen_mod._enable_qwen_grad_checkpointing(_TopHookFallback())
        self.assertEqual(res2, {"input_grads": True, "grad_ckpt": True})
        self.assertEqual(len(registered_hooks), 1)
        fake_out = _FakeTensor()
        registered_hooks[0](None, (), fake_out)
        self.assertTrue(fake_out.requires_grad)


    def test_model_soup_shape_guard_and_crash_rerun_proposals(self) -> None:
        soup_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py", "shobdo_test_soup_shape_guard")
        rg_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_soup_rerun")

        class _FakeParam:
            def __init__(self, shape: tuple[int, ...], val: float = 1.0) -> None:
                self.shape = shape
                self.val = val

        sd_r32_a = {"lora_A.weight": _FakeParam((32, 8)), "lora_B.weight": _FakeParam((8, 32))}
        sd_r32_b = {"lora_A.weight": _FakeParam((32, 8)), "lora_B.weight": _FakeParam((8, 32))}
        sd_r64 = {"lora_A.weight": _FakeParam((64, 8)), "lora_B.weight": _FakeParam((8, 64))}

        self.assertTrue(soup_mod._state_dicts_compatible(sd_r32_a, sd_r32_b))
        self.assertFalse(soup_mod._state_dicts_compatible(sd_r32_a, sd_r64))
        with self.assertRaises(ValueError):
            soup_mod.average_state_dicts([sd_r32_a, sd_r64])

        soup_src = (REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py").read_text(encoding="utf-8")
        self.assertIn("_state_dicts_compatible(cand[\"sd\"], best_sd)", soup_src)

        g_crash = {
            "nodes": {
                "V3-ASR-ROOT-V6": {"exp_id": "V3-ASR-ROOT-V6", "track": "asr_flagship", "status": "KEEP"},
                "V3-ASR-003": {"exp_id": "V3-ASR-003", "track": "asr_dialects", "status": "KEEP"},
                "V3-SOUP-01": {"exp_id": "V3-SOUP-01", "track": "asr_soup", "status": "CRASH"},
                "V3-QWEN3-ASR-06B-01": {"exp_id": "V3-QWEN3-ASR-06B-01", "track": "asr_qwen3", "status": "CRASH"},
            },
            "families": {},
            "edges": [],
            "pareto_frontier": [],
        }
        props = rg_mod.propose_next_experiments(g_crash, active_ids=set(), pending_ids=set(), corpus_ready=True, kenlm_ready=True)
        prop_ids = {p["exp_id"] for p in props}
        self.assertIn("V3-SOUP-02", prop_ids)
        self.assertNotIn("V3-SOUP-01", prop_ids)
        self.assertIn("V3-QWEN3-ASR-06B-02", prop_ids)
        self.assertNotIn("V3-QWEN3-ASR-06B-01", prop_ids)

    def test_train_asr_v3_ema_eval_guard_skips_warmup_and_slow_final_eval(self) -> None:
        asr_path = REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py"
        asr_mod = load_script_module(asr_path, "shobdo_test_asr_ema_guard")

        self.assertFalse(asr_mod._should_eval_ema(False, 600, is_final_eval=False, raw_eval_s=100.0))
        self.assertFalse(asr_mod._should_eval_ema(True, 165, is_final_eval=True, raw_eval_s=400.0))
        self.assertFalse(asr_mod._should_eval_ema(True, 165, is_final_eval=True, raw_eval_s=4200.0))
        self.assertTrue(asr_mod._should_eval_ema(True, 600, is_final_eval=False, raw_eval_s=350.0))
        self.assertTrue(asr_mod._should_eval_ema(True, 1597, is_final_eval=True, raw_eval_s=350.0))
        self.assertFalse(asr_mod._should_eval_ema(True, 600, is_final_eval=True, raw_eval_s=1800.0))
        self.assertTrue(asr_mod._should_eval_ema(True, 600, is_final_eval=False, raw_eval_s=1800.0))

        asr_src = asr_path.read_text(encoding="utf-8")
        self.assertIn("_should_eval_ema(", asr_src)
        self.assertNotIn("step >= 400 or is_final_eval", asr_src)

    def test_doc_qlora_non_reentrant_grad_ckpt_and_pseudo_cv22_shard_selection(self) -> None:
        doc_path = REPO_ROOT / "scripts" / "v3" / "train_doc_v3.py"
        soup_path = REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py"
        doc_mod = load_script_module(doc_path, "shobdo_test_doc_grad_ckpt")
        soup_mod = load_script_module(soup_path, "shobdo_test_pseudo_cv22_shards")

        hooks: list[Any] = []
        gc_calls: list[dict[str, Any]] = []

        class _FakeEmb:
            def register_forward_hook(self, fn: Any) -> None:
                hooks.append(fn)

        class _FakeLangModel:
            def get_input_embeddings(self) -> _FakeEmb:
                return _FakeEmb()

            def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
                gc_calls.append(kwargs)

        class _FakeInner:
            language_model = _FakeLangModel()

            def enable_input_require_grads(self) -> None:
                raise NotImplementedError("outer wrapper lacks hook")

        class _FakePeft:
            model = _FakeInner()

            def enable_input_require_grads(self) -> None:
                raise NotImplementedError("peft wrapper lacks hook")

        info = doc_mod._enable_doc_grad_checkpointing(_FakePeft())
        self.assertEqual(info, {"input_grads": True, "grad_ckpt": True})
        self.assertEqual(len(hooks), 1)
        self.assertEqual(gc_calls, [{"gradient_checkpointing_kwargs": {"use_reentrant": False}}])

        doc_src = doc_path.read_text(encoding="utf-8")
        self.assertIn('gradient_checkpointing_kwargs={"use_reentrant": False}', doc_src)
        self.assertIn("_enable_doc_grad_checkpointing(", doc_src)

        cv22_25 = [f"audio/bn/other/bn_other_{i}.tar" for i in range(25)] + [
            "audio/bn/train/bn_train_0.tar",
            "audio/bn/test/bn_test_0.tar",
        ]
        sel_25 = soup_mod._select_pseudo_other_tars(cv22_25)
        self.assertEqual(len(sel_25), 25)
        self.assertEqual(sel_25[0], "audio/bn/other/bn_other_24.tar")
        self.assertEqual(sel_25[-1], "audio/bn/other/bn_other_0.tar")

        cv22_35 = [f"audio/bn/other/bn_other_{i}.tar" for i in range(35)]
        sel_35 = soup_mod._select_pseudo_other_tars(cv22_35)
        self.assertEqual(sel_35, [f"audio/bn/other/bn_other_{i}.tar" for i in range(30, 35)])

        soup_src = soup_path.read_text(encoding="utf-8")
        self.assertIn("_select_pseudo_other_tars(", soup_src)
        self.assertNotIn('.endswith(".tar")][30:]', soup_src)

    def test_qwen3_eval_unwraps_generate_decoder_only_output(self) -> None:
        qwen_path = REPO_ROOT / "scripts" / "v3" / "train_qwen3_asr_v3.py"
        qwen_mod = load_script_module(qwen_path, "shobdo_test_qwen3_seq_unwrap")
        real_asr_mod = importlib.import_module("scripts.v3.train_asr_v3")

        class _FakeGenTensor:
            shape = (1, 5)

            def __getitem__(self, item: Any) -> list[list[int]]:
                return [[10, 11, 12]]

        class _FakeInputIds:
            shape = (1, 2)

            def to(self, device: str = "cpu") -> "_FakeInputIds":
                return self

        class _FakePeftQwen:
            peft_config = {"default": {}}

            def eval(self) -> None:
                pass

            def train(self) -> None:
                pass

            def generate(self, **kwargs: Any) -> Any:
                return types.SimpleNamespace(sequences=_FakeGenTensor())

        class _FakeTok:
            def batch_decode(self, seqs: Any, skip_special_tokens: bool = True) -> list[str]:
                self.last_seqs = seqs
                return ["<asr_text>বাংলা পরীক্ষা"]

        class _FakeProc:
            tokenizer = _FakeTok()

            def __call__(self, **kwargs: Any) -> dict[str, Any]:
                return {"input_ids": _FakeInputIds()}

        torch_mod = types.ModuleType("torch")
        torch_mod.inference_mode = contextlib.nullcontext
        jiwer_mod = types.ModuleType("jiwer")
        jiwer_mod.wer = lambda refs, hyps: 0.0 if refs == hyps else 1.0
        jiwer_mod.cer = lambda refs, hyps: 0.0 if refs == hyps else 1.0

        eval_sets = {"fleurs_bn_test": [{"path": "x.flac", "norm": "বাংলা পরীক্ষা"}]}
        with (
            mock.patch.dict(sys.modules, {"torch": torch_mod, "jiwer": jiwer_mod}),
            mock.patch.object(real_asr_mod, "_load_pcm16", return_value=[0.0] * 160),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            ev = qwen_mod.evaluate_qwen3(_FakePeftQwen(), _FakeProc(), None, eval_sets, device="cpu", dtype="fp32")

        self.assertEqual(ev["fleurs_bn_test"]["wer_pct"], 0.0)
        self.assertEqual(ev["fleurs_bn_test"]["cer_pct"], 0.0)
        qwen_src = qwen_path.read_text(encoding="utf-8")
        self.assertIn('getattr(gen, "sequences", gen)', qwen_src)

    def test_qwen3_thinker_forward_patch_ema_guard_and_kenlm_cmake_policy(self) -> None:
        qwen_path = REPO_ROOT / "scripts" / "v3" / "train_qwen3_asr_v3.py"
        qwen_mod = load_script_module(qwen_path, "shobdo_test_qwen3_fwd_patch")

        seen_calls: list[dict[str, Any]] = []

        class _BaseUnimpl:
            def _forward_unimplemented(self, *args: Any, **kwargs: Any) -> Any:
                raise TypeError("_forward_unimplemented() got an unexpected keyword argument 'input_ids'")

            forward = _forward_unimplemented

        class _StubQwen(_BaseUnimpl):
            def __init__(self) -> None:
                self.thinker = lambda **kw: (seen_calls.append(kw) or {"loss": 0.42})

        stub = _StubQwen()
        self.assertTrue(qwen_mod._patch_qwen3_forward(stub))
        res = stub.forward(input_ids=[1, 2], labels=[1, 2])
        self.assertEqual(res, {"loss": 0.42})
        self.assertEqual(seen_calls, [{"input_ids": [1, 2], "labels": [1, 2]}])
        self.assertFalse(qwen_mod._patch_qwen3_forward(stub))

        class _HasOwnForward:
            def __init__(self) -> None:
                self.thinker = lambda **kw: {"loss": 9.99}

            def forward(self, **kwargs: Any) -> dict[str, Any]:
                return {"loss": 1.23}

        own = _HasOwnForward()
        self.assertFalse(qwen_mod._patch_qwen3_forward(own))
        self.assertEqual(own.forward(input_ids=[1]), {"loss": 1.23})

        qwen_src = qwen_path.read_text(encoding="utf-8")
        self.assertIn("_patch_qwen3_forward(base_model)", qwen_src)
        self.assertIn("_should_eval_ema(", qwen_src)
        self.assertNotIn("step >= 300 or is_final", qwen_src)

        for rel in ("scripts/v3/train_w2vbert_ctc_v3.py", "scripts/v3/model_soup_v3.py"):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("CMAKE_POLICY_VERSION_MINIMUM", src, f"Missing CMAKE_POLICY_VERSION_MINIMUM in {rel}")

    def test_qwen3_eval_enables_kv_cache_and_restores_grad_checkpointing(self) -> None:
        qwen_path = REPO_ROOT / "scripts" / "v3" / "train_qwen3_asr_v3.py"
        qwen_mod = load_script_module(qwen_path, "shobdo_test_qwen3_kv_cache")
        real_asr_mod = importlib.import_module("scripts.v3.train_asr_v3")

        captured_states: list[tuple[bool, bool, bool]] = []
        re_enable_kwargs: list[dict[str, Any]] = []
        train_called: list[bool] = []

        class _FakeGenTensor:
            shape = (1, 5)

            def __getitem__(self, item: Any) -> list[list[int]]:
                return [[10, 11, 12]]

        class _FakeInputIds:
            shape = (1, 2)

            def to(self, device: str = "cpu") -> "_FakeInputIds":
                return self

        class _FakeThinker:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(use_cache=False)
                self.is_gradient_checkpointing = True

            def gradient_checkpointing_disable(self) -> None:
                self.is_gradient_checkpointing = False

            def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
                self.is_gradient_checkpointing = True
                re_enable_kwargs.append(kwargs)

        class _FakePeftQwen:
            peft_config = {"default": {}}

            def __init__(self) -> None:
                self.config = types.SimpleNamespace(use_cache=False)
                self.thinker = _FakeThinker()

            def eval(self) -> None:
                pass

            def train(self) -> None:
                train_called.append(True)

            def generate(self, **kwargs: Any) -> Any:
                captured_states.append(
                    (self.config.use_cache, self.thinker.config.use_cache, self.thinker.is_gradient_checkpointing)
                )
                return types.SimpleNamespace(sequences=_FakeGenTensor())

        class _FakeTok:
            def batch_decode(self, seqs: Any, skip_special_tokens: bool = True) -> list[str]:
                return ["<asr_text>বাংলা পরীক্ষা"]

        class _FakeProc:
            tokenizer = _FakeTok()

            def __call__(self, **kwargs: Any) -> dict[str, Any]:
                return {"input_ids": _FakeInputIds()}

        torch_mod = types.ModuleType("torch")
        torch_mod.inference_mode = contextlib.nullcontext
        jiwer_mod = types.ModuleType("jiwer")
        jiwer_mod.wer = lambda refs, hyps: 0.0 if refs == hyps else 1.0
        jiwer_mod.cer = lambda refs, hyps: 0.0 if refs == hyps else 1.0

        stub = _FakePeftQwen()
        eval_sets = {"fleurs_bn_test": [{"path": "x.flac", "norm": "বাংলা পরীক্ষা"}]}
        with (
            mock.patch.dict(sys.modules, {"torch": torch_mod, "jiwer": jiwer_mod}),
            mock.patch.object(real_asr_mod, "_load_pcm16", return_value=[0.0] * 160),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            ev = qwen_mod.evaluate_qwen3(stub, _FakeProc(), None, eval_sets, device="cpu", dtype="fp32")

        self.assertEqual(ev["fleurs_bn_test"]["wer_pct"], 0.0)
        self.assertEqual(captured_states, [(True, True, False)])
        self.assertFalse(stub.config.use_cache)
        self.assertFalse(stub.thinker.config.use_cache)
        self.assertTrue(stub.thinker.is_gradient_checkpointing)
        self.assertEqual(re_enable_kwargs, [{"gradient_checkpointing_kwargs": {"use_reentrant": False}}])
        self.assertEqual(train_called, [True])

    def test_three_lane_scheduler_tpu_overflow_and_t4_release(self) -> None:
        ar_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py", "shobdo_test_ar_3lane")
        launch_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py", "shobdo_test_launch_3lane")

        # Hardware label classification
        for hi in ("H100", "NVIDIA A100-SXM4-80GB", "G4", "NVIDIA L4", "L4"):
            self.assertTrue(ar_mod._is_high_tier_gpu(hi), hi)
        for non_hi in ("T4", "T4-HM", "Tesla T4", "CPU", "CPU-HM", "TPU", "v5e-1", "provisioning", "warm", "Colab"):
            self.assertFalse(ar_mod._is_high_tier_gpu(non_hi), non_hi)
        for tpu_lbl in ("TPU", "v5e-1", "V5E1", "V6E1"):
            self.assertTrue(ar_mod._is_tpu_label(tpu_lbl), tpu_lbl)
        self.assertFalse(ar_mod._is_tpu_label("Tesla T4"))

        # TPU launcher flags
        self.assertEqual(launch_mod._tier_flags("V5E1"), (["--tpu", "v5e1"], 300))
        self.assertEqual(launch_mod._tier_flags("V6E1"), (["--tpu", "v6e1"], 240))

        # Smart 412 backoff only increases when has_active_gpu=True and not HTTP 503
        bo_default = {"muhib": 0.0, "karim": 0.0}
        dead_default = {"muhib": 0.0, "karim": 0.0}
        spec_gpu = {"exp_id": "G1", "track": "asr_flagship", "hf_repo": "r/a", "hf_subdir": "c", "preferred_account": "muhib", "script": "scripts/v3/train_asr_v3.py", "tiers": "H100,A100,G4,L4,T4-HM,T4"}
        ar_mod._handle_alloc_failure(spec_gpu, "muhib", [], bo_default, dead_default, "Allocation refused (precondition failed)", 100.0)
        self.assertAlmostEqual(bo_default["muhib"], 190.0)
        bo_active = {"muhib": 0.0, "karim": 0.0}
        ar_mod._handle_alloc_failure(spec_gpu, "muhib", [], bo_active, dead_default, "Allocation refused (precondition failed)", 100.0, has_active_gpu=True)
        self.assertAlmostEqual(bo_active["muhib"], 280.0)

        # TPU overflow while both accounts are under GPU 412 backoff
        spec_ctc = {"exp_id": "C1", "track": "asr_w2vbert", "hf_repo": "r/c", "hf_subdir": "", "preferred_account": "karim", "script": "scripts/v3/train_w2vbert_ctc_v3.py", "tiers": "H100,A100,G4,L4,T4-HM,T4"}
        spec_qwen = {"exp_id": "Q1", "track": "asr_qwen3", "hf_repo": "r/q", "hf_subdir": "", "preferred_account": "muhib", "script": "scripts/v3/train_qwen3_asr_v3.py", "tiers": "H100,A100,G4,L4,T4-HM,T4"}
        self.assertTrue(ar_mod._is_tpu_capable_spec(spec_gpu))
        self.assertTrue(ar_mod._is_tpu_capable_spec(spec_ctc))
        self.assertFalse(ar_mod._is_tpu_capable_spec(spec_qwen))

        sel_tpu = ar_mod._select_next_experiment(
            [spec_qwen, spec_ctc],
            {},
            account_counts={"muhib": 1, "karim": 1},
            backoff_until={"muhib": 900.0, "karim": 900.0},
            cpu_backoff_until={"muhib": 900.0, "karim": 900.0},
            tpu_backoff_until={"muhib": 0.0, "karim": 0.0},
            warm_sessions={},
            warm_tpu_sessions={},
            now_mono=100.0,
        )
        self.assertEqual(sel_tpu, (1, "karim"))
        lane = ar_mod._choose_dispatch_lane(
            spec_ctc,
            "karim",
            warm_sessions={},
            warm_tpu_sessions={},
            fresh_gpu_ok=False,
            fresh_tpu_ok=True,
        )
        self.assertEqual(lane, "tpu")

        # Keep T4s out of warm pool (verified via source contract)
        ar_src = (REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py").read_text(encoding="utf-8")
        self.assertIn("elif can_warm_base and _is_high_tier_gpu(str(gpu_used)):", ar_src)
        self.assertIn("if can_warm_base and _is_tpu_label(str(gpu_used)):", ar_src)
        self.assertEqual(ar_mod.DEAD_TIER_TTL_S, 600.0)

    def test_vram_and_tpu_batch_configs_and_oom_retry(self) -> None:
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_perf")
        qwen_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_qwen3_asr_v3.py", "shobdo_test_qwen_perf")
        ctc_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_w2vbert_ctc_v3.py", "shobdo_test_ctc_perf")
        soup_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py", "shobdo_test_soup_perf")

        # Whisper batch configs
        h100_cfg = asr_mod._compute_asr_batch_config("openai/whisper-large-v3-turbo", 80.0, False)
        self.assertEqual((h100_cfg["train_bs"], h100_cfg["eval_bs"], h100_cfg["use_grad_ckpt"]), (32, 48, False))
        a100_cfg = asr_mod._compute_asr_batch_config("openai/whisper-large-v3", 40.0, True)
        self.assertEqual((a100_cfg["train_bs"], a100_cfg["eval_bs"], a100_cfg["use_grad_ckpt"]), (8, 24, True))
        l4_cfg = asr_mod._compute_asr_batch_config("openai/whisper-small", 24.0, True)
        self.assertEqual((l4_cfg["train_bs"], l4_cfg["eval_bs"], l4_cfg["use_grad_ckpt"]), (8, 20, True))
        l4_lora_cfg = asr_mod._compute_asr_batch_config("openai/whisper-small", 24.0, False)
        self.assertEqual((l4_lora_cfg["train_bs"], l4_lora_cfg["eval_bs"], l4_lora_cfg["use_grad_ckpt"]), (16, 20, False))
        t4_cfg = asr_mod._compute_asr_batch_config("openai/whisper-large-v3-turbo", 15.0, False)
        self.assertEqual((t4_cfg["train_bs"], t4_cfg["eval_bs"], t4_cfg["use_grad_ckpt"]), (4, 12, True))
        tpu_sm = asr_mod._compute_asr_batch_config("openai/whisper-small", 16.0, True, backend="tpu")
        self.assertEqual((tpu_sm["train_bs"], tpu_sm["eval_bs"], tpu_sm["use_grad_ckpt"]), (8, 16, True))
        tpu_tb = asr_mod._compute_asr_batch_config("openai/whisper-large-v3-turbo", 16.0, False, backend="tpu")
        self.assertEqual((tpu_tb["train_bs"], tpu_tb["eval_bs"], tpu_tb["use_grad_ckpt"]), (4, 8, True))
        tpu_ft_v5 = asr_mod._compute_asr_batch_config("openai/whisper-large-v3-turbo", 16.0, True, backend="tpu")
        self.assertEqual((tpu_ft_v5["train_bs"], tpu_ft_v5["eval_bs"], tpu_ft_v5["use_grad_ckpt"]), (2, 8, True))
        tpu_tb_v6 = asr_mod._compute_asr_batch_config("openai/whisper-large-v3-turbo", 32.0, False, backend="tpu")
        self.assertEqual((tpu_tb_v6["train_bs"], tpu_tb_v6["eval_bs"], tpu_tb_v6["use_grad_ckpt"]), (8, 8, True))
        tpu_ft_v6 = asr_mod._compute_asr_batch_config("openai/whisper-large-v3-turbo", 32.0, True, backend="tpu")
        self.assertEqual((tpu_ft_v6["train_bs"], tpu_ft_v6["eval_bs"], tpu_ft_v6["use_grad_ckpt"]), (4, 8, True))

        # Qwen3 & CTC batch configs + --source-weights CLI
        self.assertEqual(qwen_mod._compute_qwen_batch_config("Qwen/Qwen3-ASR-1.7B", 80.0, False)["eval_bs"], 16)
        self.assertEqual(qwen_mod._compute_qwen_batch_config("Qwen/Qwen3-ASR-0.6B", 40.0, False)["use_grad_ckpt"], False)
        self.assertEqual(qwen_mod._compute_qwen_batch_config("Qwen/Qwen3-ASR-1.7B", 15.0, False)["train_bs"], 1)
        self.assertEqual(qwen_mod.build_parser().parse_args(["--source-weights", "ben10=0.4"]).source_weights, "ben10=0.4")
        self.assertEqual(ctc_mod._compute_ctc_batch_config(80.0)["train_bs"], 32)
        self.assertEqual(ctc_mod._compute_ctc_batch_config(16.0, backend="tpu")["eval_bs"], 8)
        self.assertEqual(ctc_mod.build_parser().parse_args(["--source-weights", "ben10=0.4"]).source_weights, "ben10=0.4")
        self.assertEqual(soup_mod._vram_eval_batch_size("cpu"), 8)

        # Native torch.accelerator TPU device detection
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            accelerator=types.SimpleNamespace(is_available=lambda: True, current_accelerator=lambda: "tpu"),
            tpu=types.SimpleNamespace(get_device_properties=lambda: types.SimpleNamespace(total_memory=17179869184)),
        )
        self.assertEqual(asr_mod._resolve_asr_device(fake_torch)[:3], ("tpu:0", "tpu", 17.179869184))

        # evaluate_model OOM half-batch retry
        seen_bs: list[int] = []

        class _FakeTensor:
            def to(self, **_kw: Any) -> Any:
                return self

        class _FakeFeats:
            def __init__(self, n: int) -> None:
                self.n = n

            @property
            def input_features(self) -> Any:
                return self

            def to(self, **_kw: Any) -> Any:
                return self

        class _FakeOomModel:
            config = types.SimpleNamespace(use_cache=False)

            def eval(self) -> None:
                pass

            def train(self) -> None:
                pass

            def generate(self, input_features: Any, **kwargs: Any) -> Any:
                seen_bs.append(input_features.n)
                if input_features.n > 2:
                    raise RuntimeError("CUDA out of memory")
                return ["ok"] * input_features.n

        class _FakeProc:
            class _FE:
                def __call__(self, wavs: list[Any], **_kw: Any) -> Any:
                    return _FakeFeats(len(wavs))

            feature_extractor = _FE()

            def batch_decode(self, gen: list[str], skip_special_tokens: bool = True) -> list[str]:
                return list(gen)

        t_mod = types.ModuleType("torch")
        t_mod.inference_mode = contextlib.nullcontext
        t_mod.cuda = types.SimpleNamespace(OutOfMemoryError=RuntimeError, empty_cache=lambda: None)
        j_mod = types.ModuleType("jiwer")
        j_mod.wer = lambda refs, hyps: 0.0
        j_mod.cer = lambda refs, hyps: 0.0
        with (
            mock.patch.dict(sys.modules, {"torch": t_mod, "jiwer": j_mod}),
            mock.patch.object(asr_mod, "_load_pcm16", return_value=[0.0] * 160),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            asr_mod.evaluate_model(
                _FakeOomModel(),
                _FakeProc(),
                {"fleurs_bn_test": [{"path": f"p{i}", "norm": "ok"} for i in range(4)]},
                device="cuda",
                dtype="fp16",
                batch_size=4,
            )
        self.assertEqual(seen_bs, [4, 2, 2])

    def test_qwen3_batched_eval_and_ensemble_guards(self) -> None:
        real_asr_mod = importlib.import_module("scripts.v3.train_asr_v3")
        qwen_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_qwen3_asr_v3.py", "shobdo_test_qbatch")
        soup_src = (REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py").read_text(encoding="utf-8")

        self.assertIn("_iter_qwen_submodules", soup_src)
        self.assertIn('gen_ids = getattr(gen_q, "sequences", gen_q)', soup_src)
        self.assertIn("turbo_soup", soup_src)

        pad_sides_seen: list[str] = []
        gen_kwargs_seen: list[dict[str, Any]] = []

        class _FakeIds:
            def __init__(self, rows: list[list[int]]) -> None:
                self._rows = rows
                self.shape = (len(rows), len(rows[0]))

            def to(self, **_kw: Any) -> Any:
                return self

            def __getitem__(self, sl: Any) -> Any:
                _, col_sl = sl
                return [r[col_sl] for r in self._rows]

        class _FakeTok:
            def __init__(self) -> None:
                self.padding_side = "right"
                self.pad_token_id = 0
                self.eos_token_id = 2

            def batch_decode(self, seqs: Any, skip_special_tokens: bool = True) -> list[str]:
                return [f"<asr_text>বাংলা" for _ in seqs]

        class _FakeProc:
            def __init__(self) -> None:
                self.tokenizer = _FakeTok()

            def __call__(self, text: list[str], **_kw: Any) -> dict[str, Any]:
                pad_sides_seen.append(self.tokenizer.padding_side)
                return {"input_ids": _FakeIds([[1, 2, 3] for _ in text])}

        class _FakeModel:
            def eval(self) -> None:
                pass

            def train(self) -> None:
                pass

            def generate(self, **kw: Any) -> Any:
                gen_kwargs_seen.append(dict(kw))
                if len(gen_kwargs_seen) == 1:
                    raise RuntimeError("simulated batch failure")
                return types.SimpleNamespace(sequences=_FakeIds([[1, 2, 3, 4]]))

        torch_mod = types.ModuleType("torch")
        torch_mod.inference_mode = contextlib.nullcontext
        j_mod = types.ModuleType("jiwer")
        j_mod.wer = lambda refs, hyps: 0.0 if refs == hyps else 1.0
        j_mod.cer = lambda refs, hyps: 0.0 if refs == hyps else 1.0

        proc = _FakeProc()
        eval_sets = {"fleurs_bn_test": [{"path": "a", "norm": "বাংলা"}, {"path": "b", "norm": "বাংলা"}]}
        with (
            mock.patch.dict(sys.modules, {"torch": torch_mod, "jiwer": j_mod}),
            mock.patch.object(real_asr_mod, "_load_pcm16", return_value=[0.0] * 160),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            ev = qwen_mod.evaluate_qwen3(_FakeModel(), proc, None, eval_sets, device="cpu", dtype="fp32", batch_size=2)
        self.assertEqual(ev["fleurs_bn_test"]["wer_pct"], 0.0)
        self.assertEqual(pad_sides_seen[0], "left")
        self.assertEqual(proc.tokenizer.padding_side, "right")
        self.assertTrue(all(kw.get("pad_token_id") == 0 for kw in gen_kwargs_seen))
        self.assertEqual(len(gen_kwargs_seen), 3)  # 1 failed batch + 2 single-item fallbacks

    def test_research_graph_wave2_expansions_and_branch_dedup(self) -> None:
        rg = load_script_module(REPO_ROOT / "scripts" / "v3" / "research_graph.py", "shobdo_test_rg_wave2")
        cat = {c["exp_id"]: c for c in rg._seed_v6_catalog()}
        g = {
            "nodes": {
                "V3-KENLM-5G": {"exp_id": "V3-KENLM-5G", "track": "asr_kenlm", "status": "KEEP"},
                "V3-ASR-FULL-02": {"exp_id": "V3-ASR-FULL-02", "track": "asr_full", "status": "DISCARD"},
                "V3-PSEUDO-01": {"exp_id": "V3-PSEUDO-01", "track": "asr_pseudo", "status": "KEEP"},
                "V3-ENS-EVAL-01": {"exp_id": "V3-ENS-EVAL-01", "track": "asr_ensemble", "status": "KEEP"},
                "V3-ASR-ROOT-V6": {
                    "exp_id": "V3-ASR-ROOT-V6",
                    "track": "asr_flagship",
                    "hf_repo": "muhib-karim/shobdo-v3-asr",
                    "hf_subdir": "",
                    "script": "scripts/v3/train_asr_v3.py",
                    "status": "KEEP",
                    "composite_wer": 36.5,
                    "split_wers": {"ben10": 77.0},
                    "args": list(cat["V3-ASR-ROOT-V6"]["args"]),
                },
                "V3-ASR-ROOT-V6-M1": {
                    "exp_id": "V3-ASR-ROOT-V6-M1",
                    "parent_id": "V3-ASR-ROOT-V6",
                    "track": "asr_flagship",
                    "hf_repo": "muhib-karim/shobdo-v3-asr",
                    "hf_subdir": "",
                    "script": "scripts/v3/train_asr_v3.py",
                    "status": "KEEP",
                    "composite_wer": 32.8,
                    "split_wers": {"ben10": 72.8},
                    "args": list(cat["V3-ASR-ROOT-V6"]["args"]),
                },
                "V3-W2VBERT-01": {
                    "exp_id": "V3-W2VBERT-01",
                    "track": "asr_w2vbert",
                    "hf_repo": "muhib-karim/shobdo-v3-asr-ctc",
                    "hf_subdir": "",
                    "script": "scripts/v3/train_w2vbert_ctc_v3.py",
                    "status": "KEEP",
                    "composite_wer": 41.9,
                    "split_wers": {"ben10": 83.4},
                    "args": list(cat["V3-W2VBERT-01"]["args"]),
                },
            },
            "families": {},
        }
        props = rg.propose_next_experiments(g, active_ids=set(), pending_ids=set(), corpus_ready=True, kenlm_ready=True)
        by_id = {p["exp_id"]: p for p in props}
        self.assertIn("V3-KENLM-5G-V2", by_id)
        self.assertEqual(by_id["V3-KENLM-5G-V2"]["tiers"], "CPU-HM,CPU")
        self.assertFalse(by_id["V3-KENLM-5G-V2"]["keep_warm"])
        self.assertIn("V3-ASR-FULL-03", by_id)
        self.assertIn("V3-ASR-DISTILL-01", by_id)
        self.assertIn("V3-ENS-EVAL-02", by_id)
        self.assertIn("V3-W2VBERT-01-M1", by_id)
        self.assertIn("--source-weights", by_id["V3-W2VBERT-01-M1"]["args"])
        # Branch dedup: only best flagship node (M1) spawns child, not V3-ASR-ROOT-V6
        self.assertIn("V3-ASR-ROOT-V6-M1-M1", by_id)
        self.assertNotIn("V3-ASR-ROOT-V6-M2", by_id)

    def test_launch_orphan_timeout_cleanup_and_tpu_timeouts(self) -> None:
        launch_path = REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py"
        launch_mod = load_script_module(launch_path, "shobdo_test_launch_tpu_orphan")
        launch_src = launch_path.read_text(encoding="utf-8")
        self.assertEqual(launch_mod._colab_env("muhib")["COLAB_CLI_REQUEST_TIMEOUT"], "55")
        self.assertEqual(launch_mod._tier_flags("V5E1"), (["--tpu", "v5e1"], 300))
        self.assertEqual(launch_mod._tier_flags("V6E1"), (["--tpu", "v6e1"], 240))
        tpu_env = launch_mod._tier_alloc_env({"COLAB_CLI_ASSIGN_RETRIES": "0"}, "V5E1", 300)
        self.assertEqual(tpu_env["COLAB_CLI_REQUEST_TIMEOUT"], "105")
        self.assertEqual(tpu_env["COLAB_CLI_ASSIGN_RETRIES"], "2")
        self.assertEqual(tpu_env["COLAB_CLI_RETRY_BACKOFF"], "15")
        gpu_env = launch_mod._tier_alloc_env({"COLAB_CLI_ASSIGN_RETRIES": "2"}, "H100", 45)
        self.assertEqual(gpu_env["COLAB_CLI_REQUEST_TIMEOUT"], "55")
        self.assertEqual(gpu_env["COLAB_CLI_ASSIGN_RETRIES"], "0")
        hi_env = launch_mod._tier_alloc_env({}, "H100", 150)
        self.assertEqual(hi_env["COLAB_CLI_REQUEST_TIMEOUT"], "65")
        self.assertEqual(hi_env["COLAB_CLI_ASSIGN_RETRIES"], "1")
        self.assertEqual(hi_env["COLAB_CLI_RETRY_BACKOFF"], "10")
        t4_env = launch_mod._tier_alloc_env({"COLAB_CLI_ASSIGN_RETRIES": "2"}, "T4", 45)
        self.assertEqual(t4_env["COLAB_CLI_ASSIGN_RETRIES"], "0")
        self.assertIn("tier_env = _tier_alloc_env(env, tier, tmo)", launch_src)
        self.assertEqual(launch_mod._tier_variant("V5E1"), "TPU")
        self.assertEqual(launch_mod._tier_variant("v6e1"), "TPU")
        self.assertEqual(launch_mod._tier_variant("CPU-HM"), "DEFAULT")
        self.assertEqual(launch_mod._tier_variant("T4-HM"), "GPU")

        sessions_out = (
            "[?] gpu-t4-hm-keep | Hardware: T4 | Shape: High-RAM | Variant: GPU\n"
            "[?] tpu-v5e1-old | Hardware: V5E1 | Shape: Standard | Variant: TPU\n"
            "[?] tpu-v5e1-known | Hardware: V5E1 | Shape: Standard | Variant: TPU\n"
            "[?] tpu-v5e1-orphan | Hardware: V5E1 | Shape: Standard | Variant: TPU\n"
            "[colab] Done.\n"
        )
        fake_res = subprocess.CompletedProcess(args=[], returncode=0, stdout=sessions_out, stderr="")
        with mock.patch.object(launch_mod.subprocess, "run", return_value=fake_res):
            tpu_eps = launch_mod._list_account_endpoints("muhib", {}, variant="TPU")
        self.assertEqual(tpu_eps, {"tpu-v5e1-old", "tpu-v5e1-known", "tpu-v5e1-orphan"})

        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp)
            (cfg_dir / "muhib_shobdo-v3-known.json").write_text(
                json.dumps({"shobdo-v3-known": {"endpoint": "tpu-v5e1-known"}}),
                encoding="utf-8",
            )
            calls: list[list[str]] = []

            def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                calls.append(list(cmd))
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

            with (
                mock.patch.object(launch_mod, "_list_account_endpoints", return_value=tpu_eps),
                mock.patch.object(launch_mod.subprocess, "run", side_effect=_fake_run),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                cleaned = launch_mod._cleanup_timed_out_orphans(
                    "muhib",
                    "V5E1",
                    {"tpu-v5e1-old"},
                    cfg_dir,
                    {},
                    settle_s=0.0,
                )
            self.assertEqual(cleaned, ["tpu-v5e1-orphan"])
            self.assertEqual(len(calls), 1)
            self.assertIn("stop", calls[0])
            self.assertIn("tpu-v5e1-orphan", calls[0])

    def test_tpu_whisper_hybrid_eval_precision_and_skip_step0(self) -> None:
        import copy

        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_asr_tpu_hybrid")
        fake_meta_versions = {"torch": "2.14.1+cpu", "torch_tpu": "0.2.0", "numpy": "2.4.6"}
        with (
            mock.patch.object(asr_mod.importlib.util, "find_spec", side_effect=lambda name: object() if name == "torch_tpu" else None),
            mock.patch.object(asr_mod.importlib.metadata, "version", side_effect=lambda pkg: fake_meta_versions[pkg]),
        ):
            c_args = asr_mod._tpu_constraint_args()
        self.assertEqual(c_args[0], "-c")
        c_txt = Path(c_args[1]).read_text(encoding="utf-8")
        self.assertIn("numpy==2.4.6", c_txt)
        self.assertIn("torch_tpu==0.2.0", c_txt)

        prec_calls: list[str] = []

        class _FakeTorch:
            float32 = "fp32"
            backends = types.SimpleNamespace(
                cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
                cudnn=types.SimpleNamespace(benchmark=False),
            )

            @staticmethod
            def set_float32_matmul_precision(val: str) -> None:
                prec_calls.append(val)

        asr_mod._configure_backend_precision(_FakeTorch, "tpu")
        self.assertEqual(prec_calls, ["medium"])
        self.assertFalse(_FakeTorch.backends.cuda.matmul.allow_tf32)
        asr_mod._configure_backend_precision(_FakeTorch, "cuda")
        self.assertEqual(prec_calls, ["medium", "high"])
        self.assertTrue(_FakeTorch.backends.cuda.matmul.allow_tf32)
        self.assertTrue(_FakeTorch.backends.cudnn.benchmark)

        self.assertFalse(
            asr_mod._should_run_initial_eval(
                False, resumed_step=0, resumed_from_hf=False, branched_from_root=False, history_len=0, backend="tpu"
            )
        )
        self.assertTrue(
            asr_mod._should_run_initial_eval(
                False, resumed_step=0, resumed_from_hf=False, branched_from_root=False, history_len=0, backend="cuda"
            )
        )
        self.assertTrue(
            asr_mod._should_run_initial_eval(
                False, resumed_step=200, resumed_from_hf=False, branched_from_root=True, history_len=1, backend="tpu"
            )
        )

        class _FakeTensor:
            def __init__(self, rows: list[list[float]], dtype: str = "bf16", device: str = "tpu:0") -> None:
                self._rows = rows
                self.shape = (len(rows), len(rows[0]) if rows else 0)
                self.dtype = dtype
                self.device = device

            def detach(self) -> "_FakeTensor":
                return self

            def cpu(self) -> "_FakeTensor":
                return _FakeTensor(copy.deepcopy(self._rows), dtype=self.dtype, device="cpu")

            def float(self) -> "_FakeTensor":
                return _FakeTensor(copy.deepcopy(self._rows), dtype="fp32", device=self.device)

            def to(self, device: str | None = None, dtype: str | None = None) -> "_FakeTensor":
                return _FakeTensor(
                    copy.deepcopy(self._rows),
                    dtype=(dtype or self.dtype),
                    device=(device or self.device),
                )

            def __getitem__(self, sl: Any) -> "_FakeTensor":
                return _FakeTensor(self._rows[sl], dtype=self.dtype, device=self.device)

        loaded_sds: list[dict[str, _FakeTensor]] = []
        merged_calls: list[bool] = []

        class _FakeWhisper:
            def __init__(self, cfg: Any) -> None:
                self.config = copy.deepcopy(cfg)
                self.generation_config = None
                self.is_eval = False

            def load_state_dict(self, sd: dict[str, _FakeTensor], strict: bool = True) -> None:
                self.assert_strict = strict
                loaded_sds.append(sd)

            def eval(self) -> "_FakeWhisper":
                self.is_eval = True
                return self

            def merge_and_unload(self) -> "_FakeWhisper":
                merged_calls.append(True)
                return self

        class _FakeTpuModel:
            def __init__(self, peft: bool = False) -> None:
                self.config = types.SimpleNamespace(use_cache=False)
                self.generation_config = types.SimpleNamespace(language="bn")
                if peft:
                    self.peft_config = {"default": {"r": 16}}
                    self.base_model = types.SimpleNamespace(model=types.SimpleNamespace(config=self.config))

            def state_dict(self) -> dict[str, _FakeTensor]:
                return {"w": _FakeTensor([[1.0, 2.0]], dtype="bf16", device="tpu:0")}

        tr_mod = types.ModuleType("transformers")
        tr_mod.WhisperForConditionalGeneration = _FakeWhisper
        peft_mod = types.ModuleType("peft")
        peft_mod.get_peft_model = lambda base, _cfg: base

        with mock.patch.dict(sys.modules, {"transformers": tr_mod, "peft": peft_mod}):
            orig_full = _FakeTpuModel(peft=False)
            cpu_full = asr_mod._build_cpu_eval_whisper(orig_full, _FakeTorch)
            self.assertTrue(cpu_full.is_eval and cpu_full.config.use_cache)
            self.assertFalse(orig_full.config.use_cache)
            self.assertEqual(loaded_sds[-1]["w"].device, "cpu")
            self.assertEqual(loaded_sds[-1]["w"].dtype, "fp32")

            orig_peft = _FakeTpuModel(peft=True)
            cpu_peft = asr_mod._build_cpu_eval_whisper(orig_peft, _FakeTorch)
            self.assertTrue(cpu_peft.is_eval and merged_calls == [True])
            self.assertFalse(orig_peft.config.use_cache)

        # Verify hybrid TPU-encoder static batching + CPU FP32 decoder slicing in evaluate_model
        enc_batch_shapes: list[tuple[int, ...]] = []
        cpu_enc_shapes: list[tuple[int, ...]] = []
        train_called: list[bool] = []

        class _FakeEvalModel:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(use_cache=False)

            def eval(self) -> None:
                pass

            def train(self) -> None:
                train_called.append(True)

            def get_encoder(self) -> Any:
                def _enc(feats: _FakeTensor) -> Any:
                    enc_batch_shapes.append(feats.shape)
                    return types.SimpleNamespace(last_hidden_state=feats)

                return _enc

        class _FakeCpuEval:
            def generate(self, **kw: Any) -> list[list[int]]:
                enc_out = kw["encoder_outputs"]
                cpu_enc_shapes.append(enc_out.last_hidden_state.shape)
                return [[1] for _ in range(enc_out.last_hidden_state.shape[0])]

        class _FakeProc:
            def feature_extractor(self, wavs: list[Any], sampling_rate: int = 16000, return_tensors: str = "pt") -> Any:
                return types.SimpleNamespace(input_features=_FakeTensor([[0.1, 0.2] for _ in wavs], dtype="fp32", device="cpu"))

            def batch_decode(self, gen: Any, skip_special_tokens: bool = True) -> list[str]:
                return ["বাংলা" for _ in gen]

        eval_torch = types.ModuleType("torch")
        eval_torch.inference_mode = contextlib.nullcontext
        eval_torch.zeros = lambda shape, dtype="fp32": _FakeTensor([[0.0] * shape[1] for _ in range(shape[0])], dtype=dtype, device="cpu")
        eval_torch.cat = lambda tensors, dim=0: _FakeTensor([r for t in tensors for r in t._rows], dtype=tensors[0].dtype, device=tensors[0].device)
        eval_torch.amp = types.SimpleNamespace(autocast=lambda *_a, **_kw: contextlib.nullcontext())

        j_mod = types.ModuleType("jiwer")
        j_mod.wer = lambda refs, hyps: 0.0 if refs == hyps else 1.0
        j_mod.cer = lambda refs, hyps: 0.0 if refs == hyps else 1.0

        eval_model = _FakeEvalModel()
        eval_sets = {
            "fleurs_bn_test": [
                {"path": "a", "norm": "বাংলা"},
                {"path": "b", "norm": "বাংলা"},
                {"path": "c", "norm": "বাংলা"},
            ]
        }
        with (
            mock.patch.dict(sys.modules, {"torch": eval_torch, "jiwer": j_mod}),
            mock.patch.object(asr_mod, "_load_pcm16", return_value=[0.0] * 160),
            mock.patch.object(asr_mod, "_sync_device"),
            mock.patch.object(asr_mod, "_build_cpu_eval_whisper", return_value=_FakeCpuEval()),
            mock.patch.object(asr_mod.gc, "collect") as mock_gc,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            ev = asr_mod.evaluate_model(eval_model, _FakeProc(), eval_sets, device="tpu:0", dtype="bf16", batch_size=2)
        self.assertEqual(ev["fleurs_bn_test"]["wer_pct"], 0.0)
        self.assertEqual(enc_batch_shapes, [(2, 2), (2, 2)])
        self.assertEqual(cpu_enc_shapes, [(2, 2), (1, 2)])
        self.assertFalse(eval_model.config.use_cache)
        self.assertEqual(train_called, [True])
        mock_gc.assert_called_once()

    def test_w2vbert_tpu_static_buckets_and_pyctcdecode_nodeps(self) -> None:
        w2v_path = REPO_ROOT / "scripts" / "v3" / "train_w2vbert_ctc_v3.py"
        w2v_mod = load_script_module(w2v_path, "shobdo_test_w2v_tpu_buckets")
        w2v_src = w2v_path.read_text(encoding="utf-8")
        soup_src = (REPO_ROOT / "scripts" / "v3" / "model_soup_v3.py").read_text(encoding="utf-8")

        self.assertEqual(
            w2v_mod._compute_ctc_batch_config(16.0, backend="tpu"),
            {"train_bs": 4, "grad_accum": 8, "eval_bs": 8, "use_grad_ckpt": True},
        )
        self.assertIn('"--no-deps", "pyctcdecode"', w2v_src)
        self.assertIn('"pygtrie", "hypothesis"', w2v_src)
        self.assertIn('if is_cuda:', w2v_src)
        self.assertNotIn('if device == "cuda":', w2v_src)
        self.assertIn('"--no-deps", "pyctcdecode"', soup_src)
        self.assertIn('"pygtrie", "hypothesis"', soup_src)
        self.assertIn("_tpu_constraint_args", soup_src)

        class _Arr:
            def __init__(self, shape: tuple[int, ...], dtype: str = "fp32", device: str = "cpu") -> None:
                self.shape = shape
                self.dtype = dtype
                self.device = device

            def __getitem__(self, sl: Any) -> "_Arr":
                if len(self.shape) == 3:
                    return _Arr((self.shape[0], sl[1].stop, self.shape[2]), dtype=self.dtype, device=self.device)
                return _Arr((self.shape[0], sl[1].stop), dtype=self.dtype, device=self.device)

        def _fake_cat(tensors: list[_Arr], dim: int = 0) -> _Arr:
            sh = list(tensors[0].shape)
            sh[dim] = sum(t.shape[dim] for t in tensors)
            return _Arr(tuple(sh), dtype=tensors[0].dtype, device=tensors[0].device)

        torch_mod = types.ModuleType("torch")
        torch_mod.zeros = lambda shape, dtype="fp32", device="cpu": _Arr(tuple(shape), dtype=dtype, device=device)
        torch_mod.cat = _fake_cat

        with mock.patch.dict(sys.modules, {"torch": torch_mod}):
            f1, a1 = w2v_mod._pad_ctc_features_for_tpu(_Arr((2, 300, 80)), _Arr((2, 300)), target_bs=4)
            f2, a2 = w2v_mod._pad_ctc_features_for_tpu(_Arr((2, 1200, 80)), _Arr((2, 1200)), target_bs=4)
        self.assertEqual(f1.shape, (4, 512, 80))
        self.assertEqual(a1.shape, (4, 512))
        self.assertEqual(f2.shape, (4, 1024, 80))
        self.assertEqual(a2.shape, (4, 1024))

    def test_autoresearch_tpu_busy_backoff_and_stale_running_reset(self) -> None:
        ar_path = REPO_ROOT / "scripts" / "v3" / "autoresearch_v3.py"
        ar_mod = load_script_module(ar_path, "shobdo_test_ar_tpu_backoff")
        ar_src = ar_path.read_text(encoding="utf-8")

        graph = {
            "nodes": {
                "KEEP-1": {"status": "KEEP"},
                "RUN-ACTIVE": {"status": "running"},
                "RUN-STALE": {"status": "running"},
            }
        }
        reset_ids = ar_mod._reset_stale_running_nodes(graph, {"RUN-ACTIVE"})
        self.assertEqual(reset_ids, ["RUN-STALE"])
        self.assertEqual(graph["nodes"]["RUN-STALE"]["status"], "pending")
        self.assertEqual(graph["nodes"]["RUN-ACTIVE"]["status"], "running")
        self.assertEqual(graph["nodes"]["KEEP-1"]["status"], "KEEP")

        backoff: dict[str, float] = {}
        dead_tiers: dict[str, float] = {}
        q: list[dict[str, Any]] = []
        spec = {"exp_id": "V3-TPU-TEST", "_alloc_retries": 0, "preferred_account": "muhib"}
        ok = ar_mod._handle_alloc_failure(
            spec,
            "muhib",
            q,
            backoff,
            dead_tiers,
            "Allocation refused (precondition failed)",
            100.0,
            max_retries=6,
            has_active_gpu=True,
        )
        self.assertTrue(ok)
        self.assertEqual(backoff["muhib"], 100.0 + ar_mod.ALLOC_BACKOFF_S * 2)
        self.assertIn("acct_has_active_tpu", ar_src)
        self.assertIn("has_active_gpu=(acct_has_active_gpu or acct_has_active_tpu)", ar_src)

    def test_train_asr_v3_load_peft_model_safe_remaps_tpu_device(self) -> None:
        asr_mod = load_script_module(REPO_ROOT / "scripts" / "v3" / "train_asr_v3.py", "shobdo_test_peft_tpu_safe")
        seen_devices: list[Any] = []
        seen_kwargs: list[dict[str, Any]] = []

        def _orig_safe_load(filename: Any, device: Any = "cpu", *_a: Any, **_k: Any) -> dict[str, Any]:
            seen_devices.append((filename, device))
            return {"ok": True}

        fake_st = types.ModuleType("safetensors")
        fake_st_torch = types.ModuleType("safetensors.torch")
        fake_st_torch.load_file = _orig_safe_load
        fake_peft = types.ModuleType("peft")
        fake_peft_utils = types.ModuleType("peft.utils")
        fake_sal = types.ModuleType("peft.utils.save_and_load")
        fake_sal.safe_load_file = _orig_safe_load

        class _FakePeftModel:
            @staticmethod
            def from_pretrained(_base: Any, model_id: str, **kwargs: Any) -> dict[str, Any]:
                seen_kwargs.append({"model_id": model_id, **kwargs})
                return fake_sal.safe_load_file(f"{model_id}/adapter_model.safetensors", device="tpu")

        with mock.patch.dict(
            sys.modules,
            {
                "safetensors": fake_st,
                "safetensors.torch": fake_st_torch,
                "peft": fake_peft,
                "peft.utils": fake_peft_utils,
                "peft.utils.save_and_load": fake_sal,
            },
        ):
            res = asr_mod._load_peft_model_safe(_FakePeftModel, object(), "/tmp/fake_adapter", is_trainable=True)

        self.assertEqual(res, {"ok": True})
        self.assertEqual(seen_kwargs[0]["torch_device"], "cpu")
        self.assertTrue(seen_kwargs[0]["is_trainable"])
        self.assertEqual(seen_devices, [("/tmp/fake_adapter/adapter_model.safetensors", "cpu")])
        self.assertIs(fake_st_torch.load_file, _orig_safe_load)
        self.assertIs(fake_sal.safe_load_file, _orig_safe_load)


if __name__ == "__main__":
    unittest.main()
