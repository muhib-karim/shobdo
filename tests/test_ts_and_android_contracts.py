"""Executable TypeScript/Node SDK tests and Android Kotlin ONNX/schema contract audits."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES_DIR = REPO_ROOT / "packages"
ANDROID_MAIN = REPO_ROOT / "android" / "shobdo-android" / "src" / "main" / "kotlin" / "dev" / "shobdo"
ANDROID_TEST = REPO_ROOT / "android" / "shobdo-android" / "src" / "test" / "kotlin" / "dev" / "shobdo"
MODELS_DIR = REPO_ROOT / "web" / "models"
SCHEMAS_PATH = REPO_ROOT / "schemas" / "symbols.json"

TS_PACKAGES = ("phonology", "web", "node")


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _find_tsc_binary() -> str | None:
    env_tsc = os.environ.get("SHOBDO_TSC_BIN")
    if env_tsc and _safe_is_file(Path(env_tsc)):
        return env_tsc
    if found := shutil.which("tsc"):
        return found
    local_tsc = REPO_ROOT / "node_modules" / ".bin" / "tsc"
    if _safe_is_file(local_tsc):
        return str(local_tsc)
    return None


def _node_version_tuple(node_bin: str) -> tuple[int, int, int]:
    res = subprocess.run([node_bin, "--version"], capture_output=True, text=True, check=True)
    m = re.match(r"v(\d+)\.(\d+)\.(\d+)", res.stdout.strip())
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _read_varint(buf: bytes, idx: int) -> tuple[int, int]:
    val, shift = 0, 0
    while True:
        byte = buf[idx]
        idx += 1
        val |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return val, idx
        shift += 7


def _iter_proto_fields(buf: bytes):
    idx, end = 0, len(buf)
    while idx < end:
        tag, idx = _read_varint(buf, idx)
        field_num, wire_type = tag >> 3, tag & 7
        if wire_type == 0:
            val, idx = _read_varint(buf, idx)
            yield field_num, wire_type, val
        elif wire_type == 1:
            yield field_num, wire_type, buf[idx : idx + 8]
            idx += 8
        elif wire_type == 2:
            length, idx = _read_varint(buf, idx)
            yield field_num, wire_type, buf[idx : idx + length]
            idx += length
        elif wire_type == 5:
            yield field_num, wire_type, buf[idx : idx + 4]
            idx += 4
        else:
            break


def _extract_onnx_io_names(onnx_path: Path) -> tuple[list[str], list[str]]:
    """Zero-dependency protobuf reader for ONNX GraphProto input/output tensor names."""
    raw = onnx_path.read_bytes()
    graph = b""
    for fn, wt, val in _iter_proto_fields(raw):
        if fn == 7 and wt == 2:
            graph = val
            break
    initializers: set[str] = set()
    inputs: list[str] = []
    outputs: list[str] = []
    for fn, wt, val in _iter_proto_fields(graph):
        if fn == 5 and wt == 2:  # TensorProto initializer (field 8 = name)
            for tfn, twt, tval in _iter_proto_fields(val):
                if tfn == 8 and twt == 2:
                    initializers.add(tval.decode("utf-8", errors="replace"))
        elif fn == 11 and wt == 2:  # ValueInfoProto input (field 1 = name)
            for vfn, vwt, vval in _iter_proto_fields(val):
                if vfn == 1 and vwt == 2:
                    inputs.append(vval.decode("utf-8", errors="replace"))
        elif fn == 12 and wt == 2:  # ValueInfoProto output (field 1 = name)
            for vfn, vwt, vval in _iter_proto_fields(val):
                if vfn == 1 and vwt == 2:
                    outputs.append(vval.decode("utf-8", errors="replace"))
    return [name for name in inputs if name not in initializers], outputs


def _assert_balanced_delimiters(source: str, label: str) -> None:
    """Verify balanced (), {}, [] in Kotlin source (ignoring strings and comments)."""
    stack: list[str] = []
    pairs = {")": "(", "}": "{", "]": "["}
    i, n = 0, len(source)
    in_line_comment = False
    in_block_comment = False
    in_string = False
    in_char = False
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_string:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if in_char:
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if ch == "'":
            in_char = True
            i += 1
            continue
        if ch in "({[":
            stack.append(ch)
        elif ch in ")}]":
            if not stack or stack[-1] != pairs[ch]:
                raise AssertionError(f"Unbalanced delimiter {ch!r} in {label}")
            stack.pop()
        i += 1
    if stack:
        raise AssertionError(f"Unclosed delimiters {stack!r} in {label}")


class TestTypeScriptAndAndroidContracts(unittest.TestCase):
    """Verify TS strict type-check, real node --test execution, and Android Kotlin ONNX/schema contracts."""

    def test_typescript_noemit_typecheck_all_packages(self) -> None:
        tsc_bin = _find_tsc_binary()
        if tsc_bin is None:
            self.skipTest("tsc binary not available in PATH")
        for pkg in TS_PACKAGES:
            tsconfig = PACKAGES_DIR / pkg / "tsconfig.json"
            self.assertTrue(tsconfig.is_file(), f"Missing {tsconfig}")
            res = subprocess.run(
                [tsc_bin, "-p", str(tsconfig), "--noEmit"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"tsc --noEmit failed for @shobdo/{pkg}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )

    def test_typescript_compile_and_node_test_suites(self) -> None:
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "Node.js binary is required to run TS/JS package tests")
        assert node_bin is not None

        test_files = [
            str(PACKAGES_DIR / "phonology" / "test" / "phonology.test.mjs"),
            str(PACKAGES_DIR / "web" / "test" / "web.test.mjs"),
            str(PACKAGES_DIR / "node" / "test" / "node.test.mjs"),
        ]
        for tf in test_files:
            self.assertTrue(Path(tf).is_file(), f"Missing Node test suite: {tf}")

        tsc_bin = _find_tsc_binary()
        if tsc_bin is not None:
            with tempfile.TemporaryDirectory(prefix="shobdo-ts-dist-") as tmpdir:
                tmp_path = Path(tmpdir)
                env = os.environ.copy()
                for pkg in TS_PACKAGES:
                    out_dir = tmp_path / pkg
                    comp = subprocess.run(
                        [tsc_bin, "-p", str(PACKAGES_DIR / pkg / "tsconfig.json"), "--outDir", str(out_dir)],
                        cwd=REPO_ROOT,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(
                        comp.returncode,
                        0,
                        f"tsc compile failed for @shobdo/{pkg}:\n{comp.stdout}\n{comp.stderr}",
                    )
                    js_entry = out_dir / "index.js"
                    dts_entry = out_dir / "index.d.ts"
                    self.assertTrue(js_entry.is_file(), f"Missing compiled JS output {js_entry}")
                    self.assertTrue(dts_entry.is_file(), f"Missing declaration output {dts_entry}")
                    env[f"SHOBDO_{pkg.upper()}_ENTRY"] = str(js_entry)

                run = subprocess.run(
                    [node_bin, "--test", *test_files],
                    cwd=REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    run.returncode,
                    0,
                    f"Compiled node --test suite failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
                )
                self.assertIn("fail 0", run.stdout)

        # Also run directly against TS sources (works in CI without tsc on Node >= 22.6)
        major, minor, _ = _node_version_tuple(node_bin)
        if (major, minor) >= (22, 6):
            direct_cmd = [node_bin]
            if major == 22 and minor < 18:
                direct_cmd.append("--experimental-strip-types")
            direct_cmd.extend(["--test", *test_files])
            clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SHOBDO_") or not k.endswith("_ENTRY")}
            direct = subprocess.run(
                direct_cmd,
                cwd=REPO_ROOT,
                env=clean_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                direct.returncode,
                0,
                f"Direct TS node --test suite failed:\nSTDOUT:\n{direct.stdout}\nSTDERR:\n{direct.stderr}",
            )
            self.assertIn("fail 0", direct.stdout)

    def test_android_voice_engine_matches_shipped_sidecars_and_onnx(self) -> None:
        voice_kt = (ANDROID_MAIN / "VoiceEngine.kt").read_text(encoding="utf-8")
        phon_kt = (ANDROID_MAIN / "BanglaPhonology.kt").read_text(encoding="utf-8")
        symbols_schema = json.loads(SCHEMAS_PATH.read_text(encoding="utf-8"))

        self.assertIn(f"SCHEMA_V1_VOCAB = {len(symbols_schema['voice']['v1'])}", phon_kt)
        self.assertIn(f"SCHEMA_V2_VOCAB = {len(symbols_schema['voice']['v2'])}", phon_kt)
        for src, dst in (("\\u09a1\\u09bc", "\\u09dc"), ("\\u09a2\\u09bc", "\\u09dd"), ("\\u09af\\u09bc", "\\u09df")):
            self.assertIn(f'"{src}", "{dst}"', phon_kt)
        for stage1_tok in ("stage1Unicode", "INVISIBLE_CONTROL_RE", "\\ufeff\\u200b\\u200e\\u200f\\u202a-\\u202e\\u2066-\\u2069", "RY_SEQ"):
            self.assertIn(stage1_tok, phon_kt, f"BanglaPhonology.kt missing Stage-1 sanitization token {stage1_tok!r}")

        expected_inputs = ["tokens", "weight", "voice", "speed", "pitch_shift", "pitch_range"]
        for name in expected_inputs:
            self.assertIn(f'"{name}" to OnnxTensor.createTensor', voice_kt)

        for meta_name, expected_schema, expected_fp, expected_voices in (
            (
                "shobdo-voice-v0.1.json",
                1,
                "c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d",
                ["female", "male"],
            ),
            (
                "shobdo-voice-lite-v0.1.json",
                1,
                "c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d",
                ["female", "male"],
            ),
            (
                "shobdo-voice-v2-lite-int8.json",
                2,
                "ebda3248dd817da20ecc2a4d0dfe6332c6942b556e6dd67c19465d8606ae66dd",
                ["in_female", "in_male", "bd_female", "bd_male"],
            ),
            (
                "shobdo-voice-v2-pro-int8.json",
                2,
                "ebda3248dd817da20ecc2a4d0dfe6332c6942b556e6dd67c19465d8606ae66dd",
                ["in_female", "in_male", "bd_female", "bd_male"],
            ),
        ):
            meta = json.loads((MODELS_DIR / meta_name).read_text(encoding="utf-8"))
            self.assertEqual(meta["inputs"], expected_inputs)
            self.assertEqual(meta["outputs"], ["audio", "durations"])
            self.assertEqual(meta["voices"], expected_voices)
            self.assertEqual(meta["frontend_fingerprint"], expected_fp)
            self.assertEqual(int(meta.get("symbol_schema", 1)), expected_schema)
            onnx_file = (MODELS_DIR / meta_name).with_suffix(".onnx")
            if onnx_file.is_file():
                ins, outs = _extract_onnx_io_names(onnx_file)
                self.assertEqual(ins, expected_inputs, f"ONNX input drift in {onnx_file.name}")
                self.assertEqual(outs, ["audio", "durations"], f"ONNX output drift in {onnx_file.name}")

    def test_android_sense_engine_and_frontend_match_sidecar_and_onnx(self) -> None:
        sense_kt = (ANDROID_MAIN / "SenseEngine.kt").read_text(encoding="utf-8")
        fe_kt = (ANDROID_MAIN / "SenseFrontend.kt").read_text(encoding="utf-8")
        sense_meta = json.loads((MODELS_DIR / "shobdo-sense-meta.json").read_text(encoding="utf-8"))
        symbols_schema = json.loads(SCHEMAS_PATH.read_text(encoding="utf-8"))

        cfg = sense_meta["config"]
        self.assertIn(f"VOCAB_SIZE_V1 = {len(symbols_schema['sense']['v1'])}", fe_kt)
        self.assertIn(f"VOCAB_SIZE_V2 = {len(symbols_schema['sense']['v2'])}", fe_kt)
        self.assertIn(f"CHAR_FEAT_DIM = {cfg['feature_dim']}", fe_kt)
        for mode in ("<bn>", "<mix>", "<dialect>", "<fix>", "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>"):
            self.assertIn(f'"{mode}"', fe_kt)

        self.assertIn(f"decLayers: Int = {cfg['dec_layers']}", sense_kt)
        self.assertIn(f"decHeads: Int = {cfg['dec_n_heads']}", sense_kt)
        self.assertIn(f"decDKv: Int = {cfg['dec_d_kv']}", sense_kt)
        self.assertIn(f"bosId: Long = {cfg['bos_id']}L", sense_kt)
        self.assertIn(f"eosId: Long = {cfg['eos_id']}L", sense_kt)
        self.assertIn(f"padId: Int = {cfg['pad_id']}", sense_kt)

        for tensor_name in ("src_ids", "src_feats", "src_mask", "cross_k_$i", "cross_v_$i", "token_id", "step_pos", "past_k_$i", "past_v_$i"):
            self.assertIn(f'"{tensor_name}"', sense_kt)

        enc_onnx = MODELS_DIR / sense_meta["encoder_file"]
        dec_onnx = MODELS_DIR / sense_meta["decoder_file"]
        dec_layers = int(cfg["dec_layers"])
        expected_cross = [f"cross_{kv}_{i}" for i in range(dec_layers) for kv in ("k", "v")]
        expected_past = [f"past_{kv}_{i}" for i in range(dec_layers) for kv in ("k", "v")]
        expected_present = [f"present_{kv}_{i}" for i in range(dec_layers) for kv in ("k", "v")]
        if enc_onnx.is_file():
            ins, outs = _extract_onnx_io_names(enc_onnx)
            self.assertEqual(ins, ["src_ids", "src_feats", "src_mask"])
            self.assertEqual(outs, expected_cross)
        if dec_onnx.is_file():
            ins, outs = _extract_onnx_io_names(dec_onnx)
            self.assertEqual(ins, ["token_id", "step_pos", "src_mask", *expected_cross, *expected_past])
            self.assertEqual(outs, ["logits", *expected_present])

    def test_android_ear_engine_matches_v1_0_and_v1_1_stem_cache_contracts(self) -> None:
        from shobdo_ear import EarConfig

        ear_kt = (ANDROID_MAIN / "EarEngine.kt").read_text(encoding="utf-8")
        ear_meta = json.loads((MODELS_DIR / "shobdo-ear-meta.json").read_text(encoding="utf-8"))

        self.assertEqual(str(ear_meta.get("version")), "1.3")
        self.assertIn('MODEL_VERSION: String = "1.3"', ear_kt)
        self.assertIn('LM_ARTIFACT_FILENAME: String = "shobdo-ear-lm-v1.json"', ear_kt)
        self.assertIn("10.90%", ear_kt)
        self.assertIn("9.49%", ear_kt)
        self.assertIn("9.33 ms/chunk", ear_kt)
        self.assertNotIn("v1.0/v1.1/v1.2", ear_kt)
        self.assertIn(f"numLayers: Int = {ear_meta['num_layers']}", ear_kt)
        self.assertIn(f"leftCtx: Int = {ear_meta['left_context_frames']}", ear_kt)
        self.assertIn(f"dModel: Int = {ear_meta['d_model']}", ear_kt)
        self.assertIn(f"convKernel: Int = {ear_meta['conv_kernel']}", ear_kt)
        self.assertIn(f"chunkFrames: Int = {ear_meta['chunk_mel_frames']}", ear_kt)
        self.assertIn(f"nMels: Int = {ear_meta['n_mels']}", ear_kt)
        self.assertIn(f"numHeads: Int = {ear_meta['num_heads']}", ear_kt)

        # Both v1.0 core caches and v1.1 stem caches must be supported
        cache_keys = list(EarConfig().cache_shapes().keys())
        self.assertIn('"mel"', ear_kt)
        for key in cache_keys:
            self.assertIn(f'"{key}"', ear_kt, f"EarEngine.kt missing input cache {key!r}")
            self.assertIn(f'"next_{key}"', ear_kt, f"EarEngine.kt missing output cache next_{key!r}")

        ear_onnx = MODELS_DIR / ear_meta["onnx_file"]
        if ear_onnx.is_file():
            ins, outs = _extract_onnx_io_names(ear_onnx)
            self.assertEqual(ins[0], "mel")
            self.assertEqual(outs[0], "log_probs")
            for name in ins:
                self.assertIn(f'"{name}"', ear_kt, f"Shipped Ear ONNX input {name!r} unhandled in EarEngine.kt")
            for name in outs[1:]:
                self.assertIn(f'"{name}"', ear_kt, f"Shipped Ear ONNX output {name!r} unhandled in EarEngine.kt")

    def test_android_read_engine_matches_dbnet_and_svtr_contracts(self) -> None:
        read_kt = (ANDROID_MAIN / "ReadEngine.kt").read_text(encoding="utf-8")
        read_meta = json.loads((MODELS_DIR / "shobdo-read-meta.json").read_text(encoding="utf-8"))

        self.assertEqual(str(read_meta.get("version")), "2.3")
        self.assertIn('MODEL_VERSION: String = "2.3"', read_kt)
        self.assertIn("1.81%", read_kt)
        self.assertIn("3.23%", read_kt)
        self.assertIn("162.77 ms/page", read_kt)
        self.assertIn("'\\u09c4'", read_kt, "ReadEngine.kt KAR_SIGNS missing U+09C4")
        self.assertIn("if (ch == prev && ch in KAR_SIGNS) return false", read_kt, "ReadEngine.kt missing duplicate-kar guard")
        self.assertEqual(read_meta["vocab_size"], len(read_meta["symbols"]))
        self.assertEqual(read_meta["symbols"][0], "<blank>")
        self.assertIn('detector.run(mapOf("image" to tIn))', read_kt)
        self.assertIn('recognizer.run(mapOf("line_img" to tIn))', read_kt)
        self.assertIn("height: Int = 48", read_kt)

        det_onnx = MODELS_DIR / read_meta["det_file"]
        rec_onnx = MODELS_DIR / read_meta["rec_file"]
        if det_onnx.is_file():
            ins, outs = _extract_onnx_io_names(det_onnx)
            self.assertEqual(ins, ["image"])
            self.assertEqual(outs, ["prob_map"])
        if rec_onnx.is_file():
            ins, outs = _extract_onnx_io_names(rec_onnx)
            self.assertEqual(ins, ["line_img"])
            self.assertEqual(outs, ["log_probs"])

    def test_android_model_manager_allowlist_and_parity_v2_test_audit(self) -> None:
        mgr_kt = (ANDROID_MAIN / "ShobdoModelManager.kt").read_text(encoding="utf-8")
        test_kt = (ANDROID_TEST / "ParityV2Test.kt").read_text(encoding="utf-8")
        manifest = json.loads((MODELS_DIR / "manifest.v2.json").read_text(encoding="utf-8"))

        # Static syntax sanity check across all Kotlin files
        for kt_path in sorted([*ANDROID_MAIN.glob("*.kt"), *ANDROID_TEST.glob("*.kt")]):
            _assert_balanced_delimiters(kt_path.read_text(encoding="utf-8"), kt_path.name)

        # ShobdoModelManager fail-closed security invariants
        for token in (
            "MAX_FILE_BYTES: Long = 30_000_000L",
            "MAX_REDIRECTS: Int = 5",
            'ALLOWED_HOST_SUFFIX: String = ".hf.co"',
            "instanceFollowRedirects = false",
            "validateUrl(nextUrl.toString())",
            'expectedSha256.length == 64',
            '"SHA-256"',
            '"$filename.part"',
        ):
            self.assertIn(token, mgr_kt, f"ShobdoModelManager.kt missing security invariant: {token}")

        allowed_hosts = set(re.findall(r'"([a-z0-9.-]+)"', mgr_kt.split("ALLOWED_HOSTS", 1)[1].split(")", 1)[0]))
        for expected_host in (
            "huggingface.co",
            "github.com",
            "objects.githubusercontent.com",
            "release-assets.githubusercontent.com",
            "cdn-lfs.hf.co",
            "cdn-lfs-us-1.hf.co",
            "cas-bridge.xethub.hf.co",
        ):
            self.assertIn(expected_host, allowed_hosts)

        # Every manifest.v2.json mirror URL must satisfy ShobdoModelManager's HTTPS allowlist
        checked_urls = 0
        for fam in manifest["families"].values():
            for variant in fam.values():
                for entry in variant["files"]:
                    for key in ("hf_url", "release_url"):
                        url = entry.get(key)
                        if not url:
                            continue
                        checked_urls += 1
                        parsed = urlparse(url)
                        self.assertEqual(parsed.scheme, "https", f"Non-HTTPS manifest URL: {url}")
                        host = (parsed.hostname or "").lower()
                        self.assertTrue(
                            host in allowed_hosts or (host.endswith(".hf.co") and len(host) > len(".hf.co")),
                            f"Manifest URL host {host!r} rejected by Android ShobdoModelManager allowlist",
                        )
        self.assertGreaterEqual(checked_urls, 10)

        # ParityV2Test.kt coverage audit (no tautologies, all 4 modalities + 4 speakers + redirect allowlist + v1.0.0 normalizer/guard)
        self.assertNotIn("|| true", test_kt, "ParityV2Test.kt must not contain tautological '|| true' assertions")
        for required_symbol in (
            "BanglaPhonology",
            "BanglaNormalizer",
            "CalibratedRepairGuard",
            "VoiceEngine",
            "SenseFrontend",
            "SenseEngine",
            "EarEngine",
            "ReadEngine",
            "ShobdoModelManager",
            "in_female",
            "in_male",
            "bd_female",
            "bd_male",
            "ebda3248dd817da20ecc2a4d0dfe6332c6942b556e6dd67c19465d8606ae66dd",
            "c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d",
            "5019973461fce8a224a45f4dd08b27bee636f3b1ce80202690de799ea21157d8",
            "line_img",
            "cacheS1",
            "cacheS2",
            "cacheS3",
            "shobdo-ear-lm-v1.json",
            "stage1Unicode",
            "latin_token_deleted",
            "degenerate_repetition",
            "high_confidence_bypass",
            "-12.5%",
            "-42.5",
            "-৳50",
            "169.254.169.254",
            "file:///etc/passwd",
        ):
            self.assertIn(required_symbol, test_kt, f"ParityV2Test.kt missing coverage for {required_symbol!r}")

    def test_android_normalizer_repair_guard_and_readme_v1_parity(self) -> None:
        norm_kt = (ANDROID_MAIN / "BanglaNormalizer.kt").read_text(encoding="utf-8")
        guard_kt = (ANDROID_MAIN / "CalibratedRepairGuard.kt").read_text(encoding="utf-8")
        readme_md = (REPO_ROOT / "android" / "shobdo-android" / "README.md").read_text(encoding="utf-8")

        # Zero Unicode em-dashes across every file under android/shobdo-android/
        for path in sorted((REPO_ROOT / "android" / "shobdo-android").rglob("*")):
            if path.is_file():
                self.assertNotIn("\u2014", path.read_text(encoding="utf-8"), f"Em-dash found in {path}")

        # BanglaNormalizer.kt composed-nukta idempotency & v1.0.0 fixes
        self.assertNotIn("\u09bc", norm_kt, "BanglaNormalizer.kt must keep composed nuktas for idempotency")
        for tok in (
            '2 to "দ্বিতী\\u09df"',
            '3 to "তৃতী\\u09df"',
            "NEG_BOUNDARY",
            "BanglaPhonology.stage1Unicode",
            "PCT_RE",
            "DECIMAL_RE",
            "CURR_PREFIX_RE",
            "TATSAMA_ORD_RE",
            "মাইনাস",
        ):
            self.assertIn(tok, norm_kt, f"BanglaNormalizer.kt missing v1.0.0 parity token {tok!r}")

        # CalibratedRepairGuard.kt 1:1 parity with shobdo/pipeline.py & web/src/repair_guard.js
        for tok in (
            "CALIBRATED_CONF_THRESHOLD: Float = 0.60f",
            "CALIBRATED_MAX_EDIT_RATIO: Float = 0.08f",
            "fun calibrated(",
            "fun forOcr(",
            "fun forAsr(",
            "hasDegenerateRepetition",
            "hasSpuriousScriptSwitch",
            "hasDeletedLatinToken",
            '"high_confidence_bypass"',
            '"degenerate_repetition"',
            '"spurious_script_switch"',
            '"latin_token_deleted"',
            '"invalid_bengali_nfc"',
            '"length_ratio_out_of_bounds"',
            '"edit_ratio_exceeded"',
        ):
            self.assertIn(tok, guard_kt, f"CalibratedRepairGuard.kt missing parity contract token {tok!r}")

        # README documents v1.0.0 Ear v1.3, Read v2.1, normalizer fixes, and CalibratedRepairGuard
        for tok in (
            "Ear v1.3",
            "10.90%",
            "9.49%",
            "9.33 ms/chunk",
            "shobdo-ear-lm-v1.json",
            "Read v2.1",
            "2.02%",
            "7.33%",
            "154.6 ms/page",
            "CalibratedRepairGuard",
            "BanglaNormalizer",
        ):
            self.assertIn(tok, readme_md, f"android/shobdo-android/README.md missing {tok!r}")
        self.assertNotIn("Ear v1.2", readme_md)
        self.assertNotIn("Read v2.0", readme_md)

    def test_android_kn3_lm_and_ear_rescoring_contracts(self) -> None:
        kn_path = ANDROID_MAIN / "ModifiedKneserNeyLM.kt"
        self.assertTrue(kn_path.is_file(), f"Missing {kn_path}")
        kn_kt = kn_path.read_text(encoding="utf-8")
        ear_kt = (ANDROID_MAIN / "EarEngine.kt").read_text(encoding="utf-8")
        test_kt = (ANDROID_TEST / "ParityV2Test.kt").read_text(encoding="utf-8")

        _assert_balanced_delimiters(kn_kt, kn_path.name)
        self.assertNotIn("\u2014", kn_kt)

        # Pure Kotlin/JVM stdlib zero-dependency contract (no org.json/gson/moshi/serialization)
        for forbidden in ("org.json", "com.google.gson", "kotlinx.serialization", "com.squareup.moshi"):
            self.assertNotIn(forbidden, kn_kt, f"ModifiedKneserNeyLM.kt must not depend on {forbidden}")
        for required_import in ("java.util.zip.GZIPInputStream", "java.text.Normalizer", "HashMap"):
            self.assertIn(required_import, kn_kt)

        # 1:1 shobdo/kn_lm.py API & operating-point constants
        for tok in (
            "fun normalizeKnText(",
            "fun tokenizeKnText(",
            "fun banglaOrthographyPenaltyPerChar(",
            "class Char4GramBackoffLM",
            "class ModifiedKneserNeyLM",
            "fun rescoreCtcNbestWithKnLm(",
            "fun fromGzipBytes(",
            "fun fromFile(",
            "const val SCHEMA_VERSION: Int = 2",
            'const val ARTIFACT_FILENAME: String = "shobdo-ear-kn3-lm.json.gz"',
            "const val DEFAULT_LM_WEIGHT: Double = 0.20",
            "const val DEFAULT_WORD_BONUS: Double = 0.15",
            "const val DEFAULT_CHAR_BACKOFF_WEIGHT: Double = 0.70",
            "const val FAST_CHAR_BACKOFF_WEIGHT: Double = 0.0",
        ):
            self.assertIn(tok, kn_kt, f"ModifiedKneserNeyLM.kt missing required contract token {tok!r}")

        # EarEngine exposes optional knLm & rescoreHypothesesWithKnLm while preserving v1.3 contracts
        for tok in (
            'MODEL_VERSION: String = "1.3"',
            'LM_ARTIFACT_FILENAME: String = "shobdo-ear-lm-v1.json"',
            "knLm: ModifiedKneserNeyLM? = null",
            "KN3_LM_ARTIFACT_FILENAME",
            "fun rescoreHypothesesWithKnLm(",
        ):
            self.assertIn(tok, ear_kt, f"EarEngine.kt missing KN3 contract token {tok!r}")

        # Cross-check shipped shobdo-ear-kn3-lm.json.gz schema_version=2 fields
        kn3_gz = MODELS_DIR / "shobdo-ear-kn3-lm.json.gz"
        if kn3_gz.is_file():
            payload = json.loads(gzip.decompress(kn3_gz.read_bytes()).decode("utf-8"))
            self.assertEqual(payload.get("schema_version"), 2)
            for key in ("v", "u", "b", "t", "c", "unk", "tail", "ceil", "slope", "cw", "d2", "d3"):
                self.assertIn(key, payload)
                self.assertIn(f'data["{key}"]', kn_kt)

        # ParityV2Test.kt KN3 coverage audit
        for sym in (
            "ModifiedKneserNeyLM",
            "Char4GramBackoffLM",
            "normalizeKnText",
            "tokenizeKnText",
            "banglaOrthographyPenaltyPerChar",
            "rescoreCtcNbestWithKnLm",
            "rescoreHypothesesWithKnLm",
            "fromGzipBytes",
            "fromFile",
            "shobdo-ear-kn3-lm.json.gz",
        ):
            self.assertIn(sym, test_kt, f"ParityV2Test.kt missing KN3 test coverage for {sym!r}")

    def test_android_sense_act_pareto_policy_matches_python_and_js(self) -> None:
        from shobdo import SENSE_ACT_EXIT_LOOP

        sense_kt = (ANDROID_MAIN / "SenseEngine.kt").read_text(encoding="utf-8")
        sense_js = (REPO_ROOT / "web" / "src" / "onnx_sense.js").read_text(encoding="utf-8")
        test_kt = (ANDROID_TEST / "ParityV2Test.kt").read_text(encoding="utf-8")

        for tok in (
            "const val ACT_MAX_LOOPS: Int = 4",
            "val SENSE_ACT_EXIT_LOOP: Map<String, Int>",
            "fun recommendActExitLoop(",
            "fun estimateActFlopsSavedPct(",
            "fun actTelemetry(",
        ):
            self.assertIn(tok, sense_kt, f"SenseEngine.kt missing ACT helper token {tok!r}")

        kt_block = sense_kt.split("SENSE_ACT_EXIT_LOOP", 1)[1].split(")", 1)[0]
        kt_policy = {m: int(loop) for m, loop in re.findall(r'"(<[a-z0-9_]+>)"\s+to\s+(\d+)', kt_block)}
        js_block = sense_js.split("SENSE_ACT_EXIT_LOOP = Object.freeze({", 1)[1].split("});", 1)[0]
        js_policy = {m: int(loop) for m, loop in re.findall(r'"(<[a-z0-9_]+>)"\s*:\s*(\d+)', js_block)}

        self.assertEqual(kt_policy, SENSE_ACT_EXIT_LOOP, "Android SenseEngine ACT policy drifted from Python shobdo")
        self.assertEqual(kt_policy, js_policy, "Android SenseEngine ACT policy drifted from JS onnx_sense.js")
        self.assertEqual(len(kt_policy), 10)

        for sym in ("recommendActExitLoop", "estimateActFlopsSavedPct", "SENSE_ACT_EXIT_LOOP", "actTelemetry"):
            self.assertIn(sym, test_kt, f"ParityV2Test.kt missing ACT test coverage for {sym!r}")


if __name__ == "__main__":
    unittest.main()
