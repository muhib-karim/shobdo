"""Executable TypeScript/Node SDK tests and Android Kotlin ONNX/schema contract audits."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._helpers import EM_DASH, MODELS_DIR, REPO_ROOT, parse_onnx_io_schemas

PACKAGES_DIR = REPO_ROOT / "packages"
ANDROID_MAIN = REPO_ROOT / "android" / "shobdo-android" / "src" / "main" / "kotlin" / "dev" / "shobdo"
ANDROID_TEST = REPO_ROOT / "android" / "shobdo-android" / "src" / "test" / "kotlin" / "dev" / "shobdo"
SCHEMAS_PATH = REPO_ROOT / "schemas" / "symbols.json"
TS_PACKAGES = ("phonology", "web", "node")


def _find_tsc_binary() -> str | None:
    for cand in (os.environ.get("SHOBDO_TSC_BIN"), shutil.which("tsc"), str(REPO_ROOT / "node_modules" / ".bin" / "tsc")):
        try:
            if cand and Path(cand).is_file(): return cand
        except OSError: pass
    return None


def _extract_onnx_io_names(onnx_path: Path) -> tuple[list[str], list[str]]:
    ins, outs = parse_onnx_io_schemas(onnx_path)
    return list(ins.keys()), list(outs.keys())


def _assert_balanced_delimiters(source: str, label: str) -> None:
    stack, pairs, i, n, st = [], {")": "(", "}": "{", "]": "["}, 0, len(source), ""
    while i < n:
        ch, nxt = source[i], source[i + 1] if i + 1 < n else ""
        if st == "lc": st = "" if ch == "\n" else "lc"; i += 1
        elif st == "bc":
            if ch == "*" and nxt == "/": st = ""; i += 2
            else: i += 1
        elif st in ('"', "'"):
            if ch == "\\": i += 2
            else: st = "" if ch == st else st; i += 1
        elif ch == "/" and nxt == "/": st = "lc"; i += 2
        elif ch == "/" and nxt == "*": st = "bc"; i += 2
        elif ch in ('"', "'"): st = ch; i += 1
        elif ch in "({[": stack.append(ch); i += 1
        elif ch in ")}]":
            if not stack or stack[-1] != pairs[ch]: raise AssertionError(f"Unbalanced delimiter {ch!r} in {label}")
            stack.pop(); i += 1
        else: i += 1
    if stack: raise AssertionError(f"Unclosed delimiters {stack!r} in {label}")


class TestTypeScriptAndAndroidContracts(unittest.TestCase):
    def test_typescript_noemit_typecheck_all_packages(self) -> None:
        tsc_bin = _find_tsc_binary()
        if tsc_bin is None:
            self.skipTest("tsc binary not available in PATH")
        for pkg in TS_PACKAGES:
            tsconfig = PACKAGES_DIR / pkg / "tsconfig.json"
            self.assertTrue(tsconfig.is_file())
            res = subprocess.run([tsc_bin, "-p", str(tsconfig), "--noEmit"], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"tsc --noEmit failed for @shobdo/{pkg}:\n{res.stdout}\n{res.stderr}")

    def test_typescript_compile_and_node_test_suites(self) -> None:
        node_bin = shutil.which("node"); self.assertIsNotNone(node_bin); assert node_bin is not None
        test_files = [str(PACKAGES_DIR / p / "test" / f"{p}.test.mjs") for p in TS_PACKAGES]
        self.assertTrue(all(Path(tf).is_file() for tf in test_files))
        tsc_bin = _find_tsc_binary()
        if tsc_bin is not None:
            with tempfile.TemporaryDirectory(prefix="shobdo-ts-dist-") as tmpdir:
                env = os.environ.copy()
                for pkg in TS_PACKAGES:
                    out_dir = Path(tmpdir) / pkg
                    comp = subprocess.run([tsc_bin, "-p", str(PACKAGES_DIR / pkg / "tsconfig.json"), "--outDir", str(out_dir)], cwd=REPO_ROOT, capture_output=True, text=True)
                    self.assertEqual(comp.returncode, 0, comp.stderr)
                    js_entry, dts_entry = out_dir / "index.js", out_dir / "index.d.ts"
                    self.assertTrue(js_entry.is_file() and dts_entry.is_file())
                    env[f"SHOBDO_{pkg.upper()}_ENTRY"] = str(js_entry)
                run = subprocess.run([node_bin, "--test", *test_files], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
                self.assertTrue(run.returncode == 0 and "fail 0" in run.stdout, run.stdout + run.stderr)

        m = re.match(r"v(\d+)\.(\d+)\.(\d+)", subprocess.run([node_bin, "--version"], capture_output=True, text=True, check=True).stdout.strip())
        ver = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        if ver >= (22, 6):
            cmd = [node_bin] + (["--experimental-strip-types"] if ver[0] == 22 and ver[1] < 18 else []) + ["--test", *test_files]
            clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SHOBDO_") or not k.endswith("_ENTRY")}
            direct = subprocess.run(cmd, cwd=REPO_ROOT, env=clean_env, capture_output=True, text=True)
            self.assertTrue(direct.returncode == 0 and "fail 0" in direct.stdout, direct.stdout + direct.stderr)

    def test_android_voice_engine_matches_shipped_sidecars_and_onnx(self) -> None:
        voice_kt, phon_kt = (ANDROID_MAIN / "VoiceEngine.kt").read_text(encoding="utf-8"), (ANDROID_MAIN / "BanglaPhonology.kt").read_text(encoding="utf-8")
        symbols_schema = json.loads(SCHEMAS_PATH.read_text(encoding="utf-8"))
        for tok in (f"SCHEMA_V1_VOCAB = {len(symbols_schema['voice']['v1'])}", f"SCHEMA_V2_VOCAB = {len(symbols_schema['voice']['v2'])}", "stage1Unicode", "INVISIBLE_CONTROL_RE", "\\ufeff\\u200b\\u200e\\u200f\\u202a-\\u202e\\u2066-\\u2069", "RY_SEQ", *(f'"{s}", "{d}"' for s, d in (("\\u09a1\\u09bc", "\\u09dc"), ("\\u09a2\\u09bc", "\\u09dd"), ("\\u09af\\u09bc", "\\u09df")))):
            self.assertIn(tok, phon_kt)
        expected_inputs = ["tokens", "weight", "voice", "speed", "pitch_shift", "pitch_range"]
        for name in expected_inputs:
            self.assertIn(f'"{name}" to OnnxTensor.createTensor', voice_kt)

        fp_v1, fp_v2 = "c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d", "ebda3248dd817da20ecc2a4d0dfe6332c6942b556e6dd67c19465d8606ae66dd"
        for meta_name, exp_schema, exp_fp, exp_voices in (("shobdo-voice-v0.1.json", 1, fp_v1, ["female", "male"]), ("shobdo-voice-lite-v0.1.json", 1, fp_v1, ["female", "male"]), ("shobdo-voice-v2-lite-int8.json", 2, fp_v2, ["in_female", "in_male", "bd_female", "bd_male"]), ("shobdo-voice-v2-pro-int8.json", 2, fp_v2, ["in_female", "in_male", "bd_female", "bd_male"])):
            meta = json.loads((MODELS_DIR / meta_name).read_text(encoding="utf-8"))
            self.assertEqual((meta["inputs"], meta["outputs"], meta["voices"], meta["frontend_fingerprint"], int(meta.get("symbol_schema", 1))), (expected_inputs, ["audio", "durations"], exp_voices, exp_fp, exp_schema))
            onnx_file = (MODELS_DIR / meta_name).with_suffix(".onnx")
            if onnx_file.is_file(): self.assertEqual(_extract_onnx_io_names(onnx_file), (expected_inputs, ["audio", "durations"]))

    def test_android_sense_engine_and_frontend_match_sidecar_and_onnx(self) -> None:
        sense_kt, fe_kt = (ANDROID_MAIN / "SenseEngine.kt").read_text(encoding="utf-8"), (ANDROID_MAIN / "SenseFrontend.kt").read_text(encoding="utf-8")
        sense_meta, symbols_schema = json.loads((MODELS_DIR / "shobdo-sense-meta.json").read_text(encoding="utf-8")), json.loads(SCHEMAS_PATH.read_text(encoding="utf-8"))
        cfg = sense_meta["config"]
        for tok in (f"VOCAB_SIZE_V1 = {len(symbols_schema['sense']['v1'])}", f"VOCAB_SIZE_V2 = {len(symbols_schema['sense']['v2'])}", f"CHAR_FEAT_DIM = {cfg['feature_dim']}", *(f'"{m}"' for m in ("<bn>", "<mix>", "<dialect>", "<fix>", "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>"))):
            self.assertIn(tok, fe_kt)
        for tok in (f"decLayers: Int = {cfg['dec_layers']}", f"decHeads: Int = {cfg['dec_n_heads']}", f"decDKv: Int = {cfg['dec_d_kv']}", f"bosId: Long = {cfg['bos_id']}L", f"eosId: Long = {cfg['eos_id']}L", f"padId: Int = {cfg['pad_id']}", *(f'"{n}"' for n in ("src_ids", "src_feats", "src_mask", "cross_k_$i", "cross_v_$i", "token_id", "step_pos", "past_k_$i", "past_v_$i"))):
            self.assertIn(tok, sense_kt)

        dec_layers = int(cfg["dec_layers"])
        exp_cross = [f"cross_{kv}_{i}" for i in range(dec_layers) for kv in ("k", "v")]
        exp_past = [f"past_{kv}_{i}" for i in range(dec_layers) for kv in ("k", "v")]
        exp_pres = [f"present_{kv}_{i}" for i in range(dec_layers) for kv in ("k", "v")]
        enc_onnx, dec_onnx = MODELS_DIR / sense_meta["encoder_file"], MODELS_DIR / sense_meta["decoder_file"]
        if enc_onnx.is_file(): self.assertEqual(_extract_onnx_io_names(enc_onnx), (["src_ids", "src_feats", "src_mask"], exp_cross))
        if dec_onnx.is_file(): self.assertEqual(_extract_onnx_io_names(dec_onnx), (["token_id", "step_pos", "src_mask", *exp_cross, *exp_past], ["logits", *exp_pres]))

    def test_android_ear_engine_matches_v1_0_and_v1_1_stem_cache_contracts(self) -> None:
        from shobdo_ear import EarConfig

        ear_kt, ear_meta = (ANDROID_MAIN / "EarEngine.kt").read_text(encoding="utf-8"), json.loads((MODELS_DIR / "shobdo-ear-meta.json").read_text(encoding="utf-8"))
        self.assertTrue(str(ear_meta.get("version")) == "1.3" and "v1.0/v1.1/v1.2" not in ear_kt)
        for tok in ('MODEL_VERSION: String = "1.3"', 'LM_ARTIFACT_FILENAME: String = "shobdo-ear-lm-v1.json"', "10.90%", "9.49%", "9.33 ms/chunk", f"numLayers: Int = {ear_meta['num_layers']}", f"leftCtx: Int = {ear_meta['left_context_frames']}", f"dModel: Int = {ear_meta['d_model']}", f"convKernel: Int = {ear_meta['conv_kernel']}", f"chunkFrames: Int = {ear_meta['chunk_mel_frames']}", f"nMels: Int = {ear_meta['n_mels']}", f"numHeads: Int = {ear_meta['num_heads']}", '"mel"'):
            self.assertIn(tok, ear_kt)
        for key in EarConfig().cache_shapes():
            self.assertTrue(f'"{key}"' in ear_kt and f'"next_{key}"' in ear_kt)
        ear_onnx = MODELS_DIR / ear_meta["onnx_file"]
        if ear_onnx.is_file():
            ins, outs = _extract_onnx_io_names(ear_onnx)
            self.assertEqual((ins[0], outs[0]), ("mel", "log_probs"))
            for name in (*ins, *outs[1:]): self.assertIn(f'"{name}"', ear_kt)

    def test_android_read_engine_matches_dbnet_and_svtr_contracts(self) -> None:
        read_kt, read_meta = (ANDROID_MAIN / "ReadEngine.kt").read_text(encoding="utf-8"), json.loads((MODELS_DIR / "shobdo-read-meta.json").read_text(encoding="utf-8"))
        self.assertEqual((str(read_meta.get("version")), read_meta["vocab_size"], read_meta["symbols"][0]), ("2.3", len(read_meta["symbols"]), "<blank>"))
        for tok in ('MODEL_VERSION: String = "2.3"', "1.81%", "3.23%", "162.77 ms/page", "'\\u09c4'", "if (ch == prev && ch in KAR_SIGNS) return false", 'detector.run(mapOf("image" to tIn))', 'recognizer.run(mapOf("line_img" to tIn))', "height: Int = 48"):
            self.assertIn(tok, read_kt)
        det_onnx, rec_onnx = MODELS_DIR / read_meta["det_file"], MODELS_DIR / read_meta["rec_file"]
        if det_onnx.is_file(): self.assertEqual(_extract_onnx_io_names(det_onnx), (["image"], ["prob_map"]))
        if rec_onnx.is_file(): self.assertEqual(_extract_onnx_io_names(rec_onnx), (["line_img"], ["log_probs"]))

    def test_android_model_manager_allowlist_and_parity_v2_test_audit(self) -> None:
        mgr_kt, test_kt, manifest = (ANDROID_MAIN / "ShobdoModelManager.kt").read_text(encoding="utf-8"), (ANDROID_TEST / "ParityV2Test.kt").read_text(encoding="utf-8"), json.loads((MODELS_DIR / "manifest.v2.json").read_text(encoding="utf-8"))
        for kt_path in sorted([*ANDROID_MAIN.glob("*.kt"), *ANDROID_TEST.glob("*.kt")]):
            _assert_balanced_delimiters(kt_path.read_text(encoding="utf-8"), kt_path.name)
        for tok in ("MAX_FILE_BYTES: Long = 30_000_000L", "MAX_REDIRECTS: Int = 5", 'ALLOWED_HOST_SUFFIX: String = ".hf.co"', "instanceFollowRedirects = false", "validateUrl(nextUrl.toString())", "expectedSha256.length == 64", '"SHA-256"', '"$filename.part"'):
            self.assertIn(tok, mgr_kt)

        allowed_hosts = set(re.findall(r'"([a-z0-9.-]+)"', mgr_kt.split("ALLOWED_HOSTS", 1)[1].split(")", 1)[0]))
        for h in ("huggingface.co", "github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com", "cdn-lfs.hf.co", "cdn-lfs-us-1.hf.co", "cas-bridge.xethub.hf.co"):
            self.assertIn(h, allowed_hosts)
        checked_urls = 0
        for fam in manifest["families"].values():
            for variant in fam.values():
                for entry in variant["files"]:
                    for key in ("hf_url", "release_url"):
                        if url := entry.get(key):
                            checked_urls += 1; p = urlparse(url); host = (p.hostname or "").lower()
                            self.assertTrue(p.scheme == "https" and (host in allowed_hosts or (host.endswith(".hf.co") and len(host) > len(".hf.co"))))
        self.assertTrue(checked_urls >= 10 and "|| true" not in test_kt)
        for sym in ("BanglaPhonology", "BanglaNormalizer", "CalibratedRepairGuard", "VoiceEngine", "SenseFrontend", "SenseEngine", "EarEngine", "ReadEngine", "ShobdoModelManager", "in_female", "in_male", "bd_female", "bd_male", "ebda3248dd817da20ecc2a4d0dfe6332c6942b556e6dd67c19465d8606ae66dd", "c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d", "5019973461fce8a224a45f4dd08b27bee636f3b1ce80202690de799ea21157d8", "line_img", "cacheS1", "cacheS2", "cacheS3", "shobdo-ear-lm-v1.json", "stage1Unicode", "latin_token_deleted", "degenerate_repetition", "high_confidence_bypass", "-12.5%", "-42.5", "-৳50", "169.254.169.254", "file:///etc/passwd"):
            self.assertIn(sym, test_kt)

    def test_android_normalizer_repair_guard_and_readme_v1_parity(self) -> None:
        norm_kt, guard_kt = (ANDROID_MAIN / "BanglaNormalizer.kt").read_text(encoding="utf-8"), (ANDROID_MAIN / "CalibratedRepairGuard.kt").read_text(encoding="utf-8")
        readme_md = (REPO_ROOT / "android" / "shobdo-android" / "README.md").read_text(encoding="utf-8")
        self.assertTrue(all(EM_DASH not in p.read_text(encoding="utf-8") for p in sorted((REPO_ROOT / "android" / "shobdo-android").rglob("*")) if p.is_file()))
        self.assertNotIn("\u09bc", norm_kt)
        for tok in ('2 to "দ্বিতী\\u09df"', '3 to "তৃতী\\u09df"', "NEG_BOUNDARY", "BanglaPhonology.stage1Unicode", "PCT_RE", "DECIMAL_RE", "CURR_PREFIX_RE", "TATSAMA_ORD_RE", "মাইনাস"):
            self.assertIn(tok, norm_kt)
        for tok in ("CALIBRATED_CONF_THRESHOLD: Float = 0.60f", "CALIBRATED_MAX_EDIT_RATIO: Float = 0.08f", "fun calibrated(", "fun forOcr(", "fun forAsr(", "hasDegenerateRepetition", "hasSpuriousScriptSwitch", "hasDeletedLatinToken", '"high_confidence_bypass"', '"degenerate_repetition"', '"spurious_script_switch"', '"latin_token_deleted"', '"invalid_bengali_nfc"', '"length_ratio_out_of_bounds"', '"edit_ratio_exceeded"'):
            self.assertIn(tok, guard_kt)
        for tok in ("Ear v1.3", "10.90%", "9.49%", "9.33 ms/chunk", "shobdo-ear-lm-v1.json", "Read v2.1", "2.02%", "7.33%", "154.6 ms/page", "CalibratedRepairGuard", "BanglaNormalizer"):
            self.assertIn(tok, readme_md)
        self.assertTrue("Ear v1.2" not in readme_md and "Read v2.0" not in readme_md)

    def test_android_kn3_lm_and_ear_rescoring_contracts(self) -> None:
        kn_path = ANDROID_MAIN / "ModifiedKneserNeyLM.kt"; self.assertTrue(kn_path.is_file())
        kn_kt, ear_kt, test_kt = kn_path.read_text(encoding="utf-8"), (ANDROID_MAIN / "EarEngine.kt").read_text(encoding="utf-8"), (ANDROID_TEST / "ParityV2Test.kt").read_text(encoding="utf-8")
        _assert_balanced_delimiters(kn_kt, kn_path.name); self.assertNotIn(EM_DASH, kn_kt)
        for bad in ("org.json", "com.google.gson", "kotlinx.serialization", "com.squareup.moshi"): self.assertNotIn(bad, kn_kt)
        for tok in ("java.util.zip.GZIPInputStream", "java.text.Normalizer", "HashMap", "fun normalizeKnText(", "fun tokenizeKnText(", "fun banglaOrthographyPenaltyPerChar(", "class Char4GramBackoffLM", "class ModifiedKneserNeyLM", "fun rescoreCtcNbestWithKnLm(", "fun fromGzipBytes(", "fun fromFile(", "const val SCHEMA_VERSION: Int = 2", 'const val ARTIFACT_FILENAME: String = "shobdo-ear-kn3-lm.json.gz"', "const val DEFAULT_LM_WEIGHT: Double = 0.20", "const val DEFAULT_WORD_BONUS: Double = 0.15", "const val DEFAULT_CHAR_BACKOFF_WEIGHT: Double = 0.70", "const val FAST_CHAR_BACKOFF_WEIGHT: Double = 0.0"):
            self.assertIn(tok, kn_kt)
        for tok in ('MODEL_VERSION: String = "1.3"', 'LM_ARTIFACT_FILENAME: String = "shobdo-ear-lm-v1.json"', "knLm: ModifiedKneserNeyLM? = null", "KN3_LM_ARTIFACT_FILENAME", "fun rescoreHypothesesWithKnLm("):
            self.assertIn(tok, ear_kt)
        kn3_gz = MODELS_DIR / "shobdo-ear-kn3-lm.json.gz"
        if kn3_gz.is_file():
            payload = json.loads(gzip.decompress(kn3_gz.read_bytes()).decode("utf-8")); self.assertEqual(payload.get("schema_version"), 2)
            for key in ("v", "u", "b", "t", "c", "unk", "tail", "ceil", "slope", "cw", "d2", "d3"):
                self.assertTrue(key in payload and f'data["{key}"]' in kn_kt)
        for sym in ("ModifiedKneserNeyLM", "Char4GramBackoffLM", "normalizeKnText", "tokenizeKnText", "banglaOrthographyPenaltyPerChar", "rescoreCtcNbestWithKnLm", "rescoreHypothesesWithKnLm", "fromGzipBytes", "fromFile", "shobdo-ear-kn3-lm.json.gz"):
            self.assertIn(sym, test_kt)

    def test_android_sense_act_pareto_policy_matches_python_and_js(self) -> None:
        from shobdo import SENSE_ACT_EXIT_LOOP
        sense_kt, sense_js, test_kt = (ANDROID_MAIN / "SenseEngine.kt").read_text(encoding="utf-8"), (REPO_ROOT / "web" / "src" / "onnx_sense.js").read_text(encoding="utf-8"), (ANDROID_TEST / "ParityV2Test.kt").read_text(encoding="utf-8")
        for tok in ("const val ACT_MAX_LOOPS: Int = 4", "val SENSE_ACT_EXIT_LOOP: Map<String, Int>", "fun recommendActExitLoop(", "fun estimateActFlopsSavedPct(", "fun actTelemetry("):
            self.assertIn(tok, sense_kt)
        kt_policy = {m: int(loop) for m, loop in re.findall(r'"(<[a-z0-9_]+>)"\s+to\s+(\d+)', sense_kt.split("SENSE_ACT_EXIT_LOOP", 1)[1].split(")", 1)[0])}
        js_policy = {m: int(loop) for m, loop in re.findall(r'"(<[a-z0-9_]+>)"\s*:\s*(\d+)', sense_js.split("SENSE_ACT_EXIT_LOOP = Object.freeze({", 1)[1].split("});", 1)[0])}
        self.assertEqual((kt_policy, kt_policy, len(kt_policy)), (SENSE_ACT_EXIT_LOOP, js_policy, 10))
        for sym in ("recommendActExitLoop", "estimateActFlopsSavedPct", "SENSE_ACT_EXIT_LOOP", "actTelemetry"):
            self.assertIn(sym, test_kt)


if __name__ == "__main__":
    unittest.main()
