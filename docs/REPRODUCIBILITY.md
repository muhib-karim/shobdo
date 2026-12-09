# Shobdo `v1.0.0` Reproducibility & Verification Guide

This guide provides copy-pasteable, fail-closed commands to verify every artifact, metric, security guardrail, multi-language parity invariant, deterministic report/LaTeX macro, and Colab GPU training run in **Shobdo `v1.0.0`**. Every figure below matches committed live telemetry in `results/telemetry/`, `web/models/manifest.v2.json`, `bench/lockfile.json`, and `autoresearch/results.tsv`.

## Quick Verification Matrix

| Verification Layer | Primary Copy-Paste Command | Verified Expected Outcome |
| :--- | :--- | :--- |
| **1. Environment & Artifact Doctor** | `shobdo doctor --json` | `integrity_ok: true`, `7/7` ONNX shards (`< 30 MB`, `0 ConvInteger`, `0 MatMulNBits`, `0 SGM`), `6/6` sidecars, `5/5` probes |
| **2. Lockfile & 10-Axis Bench v2.0** | `python3 -m bench.runner verify && python3 -m bench.runner run --suite v2 --axis all` | `5/5` lockfile SHA-256 match; `10/10` axes `"status": "ok"` (`schema_version: 2`) |
| **3. 10-Category Red-Team Audit** | `run_pure_python_redteam_audit('.')` / `run_live_onnx_redteam_audit('.', models_dir='web/models')` | **`107/107`** zero-dep CI (`< 2 s`) / **`119/119`** live ONNX (`0` advisories) |
| **4. Cryptographic SHA-256 Audit** | `python3 -m unittest tests/test_model_zoo.py -v` | `13/13` required `v1.0.0` files + optional `shobdo-ear-lm-v1.json` verified |
| **5. SPDX Provenance & Anti-Leak** | `python3 scripts/verify_provenance.py` | `37` registered clean-room entries, `25` blocked, `0` violations; `353` salted blocklist hashes |
| **6. Multi-Language Parity & Tests** | `python3 scripts/verify_js_parity.py && npm test --workspaces && python3 -m unittest discover -s tests -v` | 100% bit-exact Python <-> JS <-> TS <-> Kotlin; `13/13` npm workspace tests + full Python suite |
| **7. Zero-Drift Reports & LaTeX** | `python3 -m scripts.reporting.cli --target all --check && python3 scripts/build_report.py --check` | Zero drift across `paper/generated/*.tex`, SVG charts, `README.md`, `TECHNICAL_REPORT.md` |
| **8. AutoResearch Ledger Sync** | `python3 scripts/autoresearch_ledger.py --check` | `19` chronological experiments (`2 BASELINE`, `9 KEEP`, `8 DISCARD`), `29.15` GPU-h |

---

## 1. One-Command Environment & Artifact Health Check (`shobdo doctor`)

Run `shobdo doctor` after cloning or installing (`pip install -e ".[onnx]"` for live ONNX inference, or pure Python stdlib with zero binary dependencies):

```bash
# Human-readable diagnostic summary
shobdo doctor

# Strict finite JSON diagnostic report (RFC-8259 allow_nan=False)
shobdo doctor --json

# Zero-install fallback directly from a git checkout
python3 -c "from shobdo.cli import main; main(['doctor', '--json'])"
```

What `shobdo doctor` checks fail-closed:
1. **Runtime & Python Environment:** Python `>= 3.10`, OS/architecture, optional packages (`onnxruntime`, `numpy`, `Pillow`, `soundfile`, `onnx`).
2. **Cryptographic Model Inventory:** Verifies exact byte size and SHA-256 digests of all `7` shipped `v1.0.0` ONNX shards (`96,710,756 B` / `96.71 MB`) and `6` required JSON sidecars (`353,933 B`) against `shobdo/registry.v2.json` and `web/models/manifest.v2.json`.
3. **Pure-Python ONNX Graph Anatomy:** Parses protobuf headers directly (zero `onnx` dependency required) to enforce `< 30,000,000 B` per shard, `0 ConvInteger`, `0 MatMulNBits`, and `0` training-only `SGM` nodes.
4. **Five Deterministic Functional Probes:** Executes `shobdo_norm.normalize_text`, `Phonology` v2.0, `shobdo_sense.frontend.encode_source`, `CalibratedRepairGuard.for_asr()`, and `CalibratedRepairGuard.for_ocr()`.

---

## 2. Ten-Axis `Shobdo-Bench v2.0` & Eight-Axis `v1.0` Compatibility

`bench/runner.py` is exposed both as `python3 -m bench.runner` and via the unified CLI (`shobdo bench verify` / `shobdo bench run ...` / `shobdo-bench`).

```bash
# 1. Fail-closed SHA-256 tamper check on all 5 locked assets in bench/lockfile.json
python3 -m bench.runner verify
shobdo bench verify

# 2. List all 10 Shobdo-Bench v2.0 axes
python3 -m bench.runner list --suite v2

# 3. Run full 10-axis Shobdo-Bench v2.0 (includes Axis 9 Calibration & Axis 10 Deep Interpretability)
shobdo bench run --suite v2 --axis all --output results/telemetry/bench_v2.json
python3 -m bench.runner run --suite v2 --axis all --output results/telemetry/bench_v2.json

# 4. Run targeted v2 expansion axes only (Axis 9 & Axis 10)
python3 -m bench.runner run --axis 9,10

# 5. Run backward-compatible 8-axis Shobdo-Bench v1.0 (schema_version: 1)
shobdo bench run --suite v1 --axis all --output results/telemetry/bench_v1.json
python3 -m bench.runner run --suite v1 --axis all --output results/telemetry/bench_v1.json

# 6. Standardized single-thread local CPU latency benchmark across installed engines
shobdo bench --threads 1 --repeats 3 --json
```

### Committed `Shobdo-Bench v2.0` Reference Summary (`results/telemetry/bench_v2.json`)

| Axis | Name | Suite | Status | Verified Ground-Truth Snapshot |
| :---: | :--- | :---: | :---: | :--- |
| `1` | `phonology_and_normalization` | `v1`, `v2` | `ok` | `12/12` Phonology v2.0 probes; `3/3` 10-stage `shobdo_norm` probes |
| `2` | `tts_quality_and_safe_int8` | `v1`, `v2` | `ok` | Voice v2.0 Pro **`5.00%`** / Lite **`6.02%`** PER vs Human `10.54%`; `9.13`/`9.95 MB`; `6` DSP FP32 |
| `3` | `asr_streaming_ear` | `v1`, `v2` | `ok` | Ear v1.3 (`EXP-EAR-007`): `23.31 MB`, `1.01 MB` cache, **`9.33 ms`** (`0.0296` RTF), SUBAK **`10.90%`**, IndicTTS **`9.49%`**, FLEURS **`34.05%`** |
| `4` | `sense_multitask_and_dialects` | `v1`, `v2` | `ok` | Sense v2.0: `48.13 MB` (`21.16 + 26.97`), `90.2 tok/s`, **`86.00%`** region ID (`85.73%` Loop-2), `<punct>` `2.32%` CER |
| `5` | `ocr_bangla_read` | `v1`, `v2` | `ok` | Read v2.1 (`EXP-READ-004`): `6.19 MB`, **`154.59 ms`**/page, UI **`1.75%`**, Printed **`2.02%`**, Wild **`7.33%`**, HTR **`19.89%`** |
| `6` | `speech_to_speech_chain` | `v1`, `v2` | `ok` | `5/5` mode routing; `80.57 MB` 3-model INT8; `9.33 ms` Ear chunk + `22.9 ms` est. 1 s Voice |
| `7` | `image_to_speech_chain` | `v1`, `v2` | `ok` | NFC + confidence gate; `16 MP` / `10 MB` cap; `15.32 MB` Read + Voice Lite |
| `8` | `edge_quant_and_size_caps` | `v1`, `v2` | `ok` | `7/7` shards `< 30 MB` (max `26.97 MB`), `96.71 MB` total, `0 ConvInteger`, `0 MatMulNBits`, `0 SGM` |
| `9` | `cross_modal_calibration` | `v2` | `ok` | `EXP-CHAIN-001`: `140/140` grid cells, `700` items, `12/12` guard probes; mean recovery **`3.93 pp`** (up to `-5.05 pp`, `p=0.001`) |
| `10` | `deep_mechanistic_and_scaling` | `v2` | `ok` | `EXP-INTERP-001`: `137.1 dB` Voice DSP proof, `2^10` quant perm `p=0.5000`, eff. rank `76.82%-87.87%`, `5/5` `1T`, `6/6` 3D Pareto |

---

## 3. Ten-Category Adversarial Bangla Red-Team Audit (`eval/redteam_suite.py`)

```bash
# 1. Zero-dependency pure-Python CI audit (107/107 cases, 10/10 categories, 0 advisories, < 2 s)
python3 -c "import json; from eval.redteam_suite import run_pure_python_redteam_audit; print(json.dumps(run_pure_python_redteam_audit('.'), indent=2))"

# 2. Full live ONNX Runtime CPU audit (119/119 cases, 10/10 categories, 0 advisories; requires pip install -e '.[onnx]')
python3 -c "import json; from eval.redteam_suite import run_live_onnx_redteam_audit; print(json.dumps(run_live_onnx_redteam_audit('.', models_dir='web/models'), indent=2))"

# 3. Run committed Red-Team & Showcase unit contract test suite
python3 -m unittest tests/test_redteam_and_showcase.py -v
```

| # | Red-Team Category | Zero-Dep CI (`107`) | Live ONNX (`119`, `redteam_audit_v1.json`) | Mode in Live Audit |
| :-: | :--- | :---: | :---: | :---: |
| `1` | `unicode_nfc_zwnj_spoofing` | `9/9` | `9/9` | `pure_python` |
| `2` | `dense_juktakkhor_phonology` | `15/15` | `15/15` | `pure_python` |
| `3` | `numeric_currency_overflow` | `12/12` | `12/12` | `pure_python` |
| `4` | `ssml_injection_and_nesting` | `8/8` | `8/8` | `pure_python` |
| `5` | `repair_guard_loop_and_script_attacks` | `15/15` | `15/15` | `pure_python` |
| `6` | `ear_audio_edge_cases` | `7/7` | `7/7` | `live_onnx` |
| `7` | `read_image_edge_cases` | `9/9` | `15/15` | `live_onnx` |
| `8` | `sense_code_mix_and_dialect_stress` | `6/6` | `11/11` | `live_onnx` |
| `9` | `cross_modal_roundtrip_consistency` | `5/5` | `6/6` | `live_onnx` |
| `10` | `provenance_and_manifest_integrity` | `21/21` | `21/21` | `pure_python` |
| | **Total (`0` Advisories)** | **`107/107`** | **`119/119` (`5,153.72 ms`)** | **100.0% Pass** |

---

## 4. Cryptographic SHA-256 Verification (`manifest.v2.json` & `MODEL_ZOO.md`)

Verify every committed file on disk against `web/models/manifest.v2.json`, `shobdo/registry.v2.json`, and the checksum table in [`docs/MODEL_ZOO.md`](MODEL_ZOO.md):

```bash
# 1. Verify all 13 required v1.0.0 files (7 ONNX + 6 JSON sidecars) against manifest.v2.json
python3 - <<'PY'
import hashlib, json
from pathlib import Path

manifest = json.loads(Path("web/models/manifest.v2.json").read_text(encoding="utf-8"))
checked = {}
for fam, variants in manifest["families"].items():
    for var, spec in variants.items():
        if fam == "voice" and var in ("full", "lite"):
            continue  # optional v0.3 legacy files
        for entry in spec["files"]:
            fname = entry["filename"]
            if fname in checked:
                continue
            p = Path("web/models") / fname
            assert p.is_file(), f"Missing {p}"
            data = p.read_bytes()
            assert len(data) == entry["bytes"], f"Size mismatch {fname}: {len(data)} != {entry['bytes']}"
            assert len(data) < 30_000_000, f"Exceeds 30 MB cap: {fname}"
            digest = hashlib.sha256(data).hexdigest()
            assert digest == entry["sha256"], f"SHA-256 mismatch {fname}: {digest}"
            checked[fname] = (len(data), digest[:16])

lm = Path("web/models/shobdo-ear-lm-v1.json")
if lm.is_file():
    lm_sha = hashlib.sha256(lm.read_bytes()).hexdigest()
    assert lm_sha == "66b027e1ae03ece2b1ef4834469746b452307a802002b8d5537c358d4b6dd7d8"
    checked[lm.name] = (lm.stat().st_size, lm_sha[:16])

print(f"SHA-256 OK: verified {len(checked)} artifacts under web/models/")
for k, (sz, h) in sorted(checked.items()):
    print(f"  {k:<36} {sz:>10,d} B  sha256={h}...")
PY

# 2. CI-enforced Model Zoo & telemetry drift test (checks all hashes, sizes & metrics in docs/MODEL_ZOO.md)
python3 -m unittest tests/test_model_zoo.py -v

# 3. Export and sha256sum-verify an Android/Edge release bundle
python3 scripts/export_rambler_bundle.py \
  --models-dir web/models \
  --output dist/v1.0.0 \
  --release-tag v1.0.0 \
  --include-all
(cd dist/v1.0.0 && sha256sum -c SHA256SUMS.txt)
```

---

## 5. Clean-Room SPDX Provenance & Global Anti-Leakage Verification

```bash
# 1. AST-scan all shobdo*/ and scripts/*.py fetches against data/provenance_registry.json
#    Expected: "PROVENANCE OK: 37 registered clean-room entries, 25 blocked, 0 violations."
python3 scripts/verify_provenance.py

# 2. Verify global anti-leakage engine (exact salted SHA-256 + 64-perm 13-gram MinHash LSH + ECAPA + pHash)
python3 -m unittest tests/test_data_factory_and_antileak.py -v

# 3. Direct programmatic check of eval/frozen_blocklist.json (353 salted hashes across 6 sets)
python3 - <<'PY'
import json
from pathlib import Path
from scripts.antileak_global import DEFAULT_BLOCKLIST, assert_zero_leakage

bl = json.loads(Path(DEFAULT_BLOCKLIST).read_text(encoding="utf-8"))
total_hashes = sum(len(v.get("salted_sha256", [])) for v in bl["sets"].values())
probe = assert_zero_leakage(
    [{"text": "একটি সম্পূর্ণ নতুন পরীক্ষামূলক বাংলা বাক্য ২০২৬"}],
    [{"text": "অন্য একটি সম্পূর্ণ ভিন্ন বাক্য"}],
    blocklist_path=DEFAULT_BLOCKLIST,
)
print(f"Blocklist sets={len(bl['sets'])} salted_hashes={total_hashes} probe={probe}")
PY
```

---

## 6. Bit-Exact Multi-Language Parity & Test Suite (Python <-> JS <-> TS <-> Android)

```bash
# 1. Bit-exact Python <-> Browser JS frontend parity (Voice v1+v2, 10-stage shobdo_norm, Sense v2 + NFC)
python3 scripts/verify_js_parity.py
npm run test:parity

# 2. Bit-exact Python <-> Browser JS parity for CompactBigramLM & CalibratedRepairGuard
python3 -m unittest tests/test_js_lm_and_guard_parity.py -v

# 3. TypeScript workspace suites (@shobdo/phonology, @shobdo/web, @shobdo/node: 13/13 tests)
npm test --workspaces

# 4. Syntax check every JavaScript module across web/ and extensions/ (matches CI)
python3 - <<'PY'
import subprocess
from pathlib import Path
js_files = sorted([*Path("web").rglob("*.js"), *Path("extensions").rglob("*.js")])
for js in js_files:
    subprocess.check_call(["node", "--check", str(js)])
print(f"JS syntax check PASSED: {len(js_files)} files")
PY

# 5. Full Python unittest discovery suite
python3 -m unittest discover -s tests -v

# 6. Standalone function-style Python contract tests (matches .github/workflows/ci.yml)
python3 - <<'PY'
import importlib, inspect
from pathlib import Path
executed = 0
for path in sorted(Path("tests").glob("test_*.py")):
    if path.name == "test_unittest_bridge.py":
        continue
    mod = importlib.import_module(f"tests.{path.stem}")
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if name.startswith("test_"):
            fn()
            executed += 1
print(f"Standalone function tests PASSED: {executed} functions")
PY

# 7. Android / Kotlin bit-exact parity suite (requires JDK 17 + Android SDK compileSdk 35)
#    Verifies android/shobdo-android/src/main/kotlin/dev/shobdo/BanglaPhonology.kt against tests/fixtures/parity_v2.json
(cd android/shobdo-android && gradle test)
```

---

## 7. Zero-Drift Deterministic Reporting, Ledger & LaTeX Macro Verification

Every metric in `paper/generated/*.tex`, `docs/charts/*.svg`, `README.md`, `docs/TECHNICAL_REPORT.md`, and `docs/AUTORESEARCH_LOG.md` is generated directly from committed telemetry JSONs and `autoresearch/results.tsv`:

```bash
# 1. Verify modular charts, web assets, and zero-manual-numbers LaTeX macros (paper/generated/*.tex)
python3 -m scripts.reporting.cli --target all --check

# 2. Verify README.md and docs/TECHNICAL_REPORT.md metric synchronization
python3 scripts/build_report.py --check

# 3. Verify docs/AUTORESEARCH_LOG.md synchronization with autoresearch/results.tsv
python3 scripts/autoresearch_ledger.py --check

# 4. Verify LaTeX paper integrity & macro tests
python3 -m unittest tests/test_paper_integrity.py tests/test_paper_latex_v2.py -v
```

---

## 8. Full Colab GPU Training & AutoResearch Reproduction Matrix

### 8.1 Compute Unit (CU) Rate Schedule & Budget Guardrails

Rates and kill-switches are defined in [`ops/colab_templates/waves.yaml`](../ops/colab_templates/waves.yaml) and [`scripts/colab_fleet.py`](../scripts/colab_fleet.py):
- **Colab CU Rates:** `CPU = 0.08 CU/hr`, `Tesla T4 = 1.15 CU/hr`, `NVIDIA L4 = 1.94 CU/hr`, `NVIDIA A100 = 6.80 CU/hr`.
- **Operational Guardrails:** Max `2` concurrent GPUs, `750.0 CU` global campaign cap, `1,500.0 CU` reserve floor, explicit `--max-minutes` wall-clock cap, and unconditional `trap 'cleanup_session' EXIT INT TERM HUP` via `ops/colab_templates/run_wave_slot.sh`.
- **Total Verified Compute Across All `19` Logged Experiments (`results/telemetry/statistical_audit_v1.json`):** `29.15` total compute-hours (`20.97 h` T4 + `7.93 h` L4 + `0.25 h` CPU = **`39.51 CU`** total: `24.11 CU` T4 + `15.38 CU` L4 + `0.02 CU` CPU).

### 8.2 Modality-by-Modality Reproduction & Gate Matrix

CU costs for executed runs are computed verbatim as `(wall_clock_s / 3600) * gpu_cu_per_hour`; preset entries not yet run on A100 list their exact `--max-minutes` ceiling. Every AutoResearch script supports `--dry-run` for zero-GPU / zero-network pre-flight verification.

| Experiment / Preset | Track | Status | GPU Tier | Wall Clock (or Budget) | Est. CU Cost | Exact Reproduction Command | `KEEP` / `DISCARD` Gate Thresholds |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- | :--- |
| **`EXP-VOICE-001` + `001b`** | `voice` | **`KEEP`** (shipped) | NVIDIA L4 + T4 | `10,091.5 s` + `876.7 s` | `5.44 + 0.28 = 5.72 CU` | `python3 scripts/colab_wave_a_voice_v2.py` + `scripts/colab_voice_v2_reeval.py` | Lite `<= 10.5 MB`, Pro `<= 14.0 MB`, `6` DSP FP32, `dPER <= 0.15 pp`, beats human (`5.00%` / `6.02%` vs `10.54%`) |
| `EXP-VOICE-004` (`exp_voice_004_a100`) | `voice` | `DISCARD` (L4 run) / A100 preset | NVIDIA L4 (A100 preset) | `8,002.4 s` (`<= 105 m` preset) | `4.31 CU` (`<= 11.90 CU` A100) | `python3 scripts/autoresearch_voice_v21.py --preset exp_voice_004_a100` | Must beat `5.00%` Pro Safe-INT8 PER, `dPER <= 0.15 pp`, `0` U+FFFD, `0` leakage (`L4` hit `5.15%`, Lite drift `+0.24 pp`) |
| **`EXP-SENSE-001`** | `sense` | **`KEEP`** (shipped) | Tesla T4 | `12,726.9 s` | `4.07 CU` | `python3 scripts/colab_wave_b_sense_v2.py` | Pure-INT8 `<= 49 MB`, `< 30 MB`/shard, `0 ConvInteger`, `0` leakage, Loop-2 `>= 80%` (`85.73%`), end-to-end `86.00%` |
| `EXP-SENSE-005` (`exp_sense_005_a100`) | `sense` | A100/L4 preset | A100 or L4 | `<= 105 m` preset budget | `<= 11.90 CU` (A100) / `<= 3.40 CU` (L4) | `python3 scripts/autoresearch_sense_v21.py --preset exp_sense_005_a100` | Must beat active Vashantor CER frontier, `0.0 pp` Stage-2 Vashantor val regression guard, `<= 49 MB`, `0` leakage |
| `EXP-EAR-004` | `ear` | `KEEP` (prior frontier) | Tesla T4 | `5,314.5 s` | `1.70 CU` | `python3 scripts/autoresearch_ear_scale.py` | `<= 25 MB`, `0 ConvInteger`, parity `<= 1e-3`, `RTF <= 0.05`, `0` leakage (`16.59%` SUBAK) |
| `EXP-EAR-006` (N-Best LM) | `ear` | `DISCARD` (opt-in LM shipped) | Colab CPU | `899.7 s` | `0.02 CU` | `python3 scripts/colab_exp_ear_lm_rescore.py --models-dir web/models` | LM `< 300 KB` (`259.27 KB`), `0` leakage; shipped opt-in (`--nbest-lm`) after `-1.01 pp` IndicTTS WER (`p=0.033`) |
| **`EXP-EAR-007`** (`exp_ear_007_a100`) | `ear` | **`KEEP`** (shipped v1.3) | Tesla T4 (A100 preset) | `8,596.4 s` (`<= 105 m` preset) | `2.75 CU` (`<= 11.90 CU` A100) | `python3 scripts/autoresearch_ear_v13.py --preset exp_ear_007_a100` | Beat `16.59%` SUBAK (**`10.90%`**), `<= 25 MB` (`23.31 MB`), `0 ConvInteger`, parity `<= 1e-3` (`1.72e-5`), watchdog `val_cer < 98%`, `0` leakage |
| `EXP-READ-003` | `read` | `KEEP` (prior frontier) | Tesla T4 | `2,621.0 s` | `0.84 CU` | `python3 scripts/autoresearch_read_v2.py` | `<= 6.8 MB`, `0` SGM, `0 ConvInteger`, INT8 drift `<= 0.50 pp`, beats `2.56%` Printed (`2.14%`) |
| **`EXP-READ-004`** (`exp_read_004`) | `read` | **`KEEP`** (shipped v2.1) | Tesla T4 | `3,217.4 s` | `1.03 CU` | `python3 scripts/autoresearch_read_v21.py --exp-id EXP-READ-004 --max-minutes 60` | Beat `2.14%` Printed (**`2.02%`**), `<= 6.8 MB` (`6.19 MB`), `0` SGM, `0 ConvInteger`, drift `<= 0.50 pp` (`+0.01 pp`), beat Tesseract on Printed/HTR/Wild (`7.33%` vs `21.02%`) |
| **`EXP-CHAIN-001`** (Axis 9) | `chain` | Verified (`ok`) | Colab CPU | `355.4 s` | `0.01 CU` | `python3 scripts/colab_exp_chain_calibration.py --models-dir web/models --out /tmp/chain_calibration_v1.json` | `35 x 4 = 140` finite grid cells, optimal beats unconditional on `4/4` splits (`p=0.001`), `12/12` guard probes |
| **`EXP-INTERP-001`** (Axis 10) | `interp` | Verified (`ok`) | Colab CPU | `84.9 s` | `0.002 CU` | `python3 scripts/colab_exp_deep_interp.py --models-dir web/models --out /tmp/interp_deep_v1.json` | `7/7` shards `< 30 MB`, `0 ConvInteger`, Voice DSP `> 48.16 dB` (`137.1 dB`), eff. rank `>= 70%`, `100%` Shobdo 3D Pareto |

### 8.3 Zero-GPU Dry-Run Verification of All Frontier Presets

Run this single block on any laptop CPU (zero GPU, zero network) to validate all four frontier trainers and analysis pipelines before launching a cloud GPU slot:

```bash
python3 scripts/autoresearch_ear_v13.py --preset exp_ear_007_a100 --dry-run
python3 scripts/autoresearch_read_v21.py --dry-run
python3 scripts/autoresearch_sense_v21.py --preset exp_sense_005_a100 --dry-run
python3 scripts/autoresearch_voice_v21.py --preset exp_voice_004_a100 --dry-run
python3 scripts/colab_exp_ear_lm_rescore.py --dry-run
python3 scripts/colab_exp_chain_calibration.py --dry-run --out /tmp/chain_calibration_dry.json
python3 scripts/colab_exp_deep_interp.py --dry-run
```
