"""Tests for the Shobdo v1.0 Production ML Deployment & Developer Ergonomics Kit."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

from shobdo.server import ShobdoBackend
from tests._helpers import EM_DASH, REPO_ROOT, server_ctx, strict_json_loads

OWNED_KIT_FILES = (
    REPO_ROOT / "Dockerfile", REPO_ROOT / "docker-compose.yml", REPO_ROOT / ".dockerignore",
    REPO_ROOT / "Makefile", REPO_ROOT / "examples" / "production_multimodal_pipeline.py", REPO_ROOT / "tests" / "test_deployment_kit.py",
)
EXPECTED_MAKE_TARGETS = ("help", "install", "doctor", "test", "test-ts", "parity", "provenance", "bench", "redteam", "charts", "report", "ci", "serve", "profile")
_SECRET_PATTERNS = (
    re.compile(r"AKIA[0-9A-Z]{16}"), re.compile(r"ghp_[A-Za-z0-9]{20,}"), re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"BEGIN\s+(?:RSA|EC|OPENSSH)\s+PRIVATE\s+KEY"),
    re.compile(r"(?i)(?:AWS_SECRET_ACCESS_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|DB_PASSWORD)\s*[:=]\s*['\"]?[^\s'\"]{6,}"),
)


def _extract_healthcheck_cmd(dockerfile_text: str) -> list[str]:
    m = re.search(r"^HEALTHCHECK\b.*?\bCMD\s+(\[.*\])\s*$", re.sub(r"\\\r?\n\s*", " ", dockerfile_text), flags=re.MULTILINE)
    assert m is not None
    cmd = json.loads(m.group(1))
    assert isinstance(cmd, list) and all(isinstance(x, str) for x in cmd)
    return cmd


class TestDeploymentKit(unittest.TestCase):
    def test_zero_em_dashes_and_utf8_across_all_owned_files(self) -> None:
        for p in OWNED_KIT_FILES:
            self.assertTrue(p.is_file() and EM_DASH not in p.read_text(encoding="utf-8"), p)

    def test_dockerfile_multistage_security_and_runtime_contract(self) -> None:
        text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        from_lines = re.findall(r"^FROM\s+([^\s]+)(?:\s+AS\s+([^\s]+))?", text, flags=re.MULTILINE | re.IGNORECASE)
        self.assertGreaterEqual(len(from_lines), 2)
        for img, _ in from_lines:
            self.assertTrue(img == "python:3.12-slim" and (":" + "latest") not in img.lower())
        for tok in ("COPY --from=builder", ".[onnx]", "PYTHONDONTWRITEBYTECODE=1", "PYTHONUNBUFFERED=1", "HEALTHCHECK",
                    'CMD ["shobdo", "serve", "--models-dir", "/models", "--host", "0.0.0.0", "--port", "8080"]'):
            self.assertIn(tok, text)
        self.assertTrue(re.search(r'(?m)^VOLUME\s+\["/models"\]', text) and re.search(r"(?m)^EXPOSE\s+8080\b", text))
        user_lines = re.findall(r"^USER\s+([^\s]+)", text, flags=re.MULTILINE)
        self.assertTrue(user_lines and user_lines[-1] == "shobdo" and user_lines[-1].lower() != "root")
        for pat in _SECRET_PATTERNS:
            self.assertIsNone(pat.search(text))

    def test_dockerfile_healthcheck_probe_executes_against_live_server(self) -> None:
        cmd = _extract_healthcheck_cmd((REPO_ROOT / "Dockerfile").read_text(encoding="utf-8"))
        self.assertEqual(cmd[:2], ["python3", "-c"])
        probe_code = cmd[2]
        for tok in ("/health", "/v1/health", "'/'"):
            self.assertIn(tok, probe_code)
        with server_ctx(ShobdoBackend()) as (_srv, base):
            live_code = probe_code.replace("127.0.0.1:8080", base.split("://", 1)[1])
            ok = subprocess.run([sys.executable, "-c", live_code], capture_output=True, text=True, timeout=10)
            self.assertEqual(ok.returncode, 0, ok.stderr)
        dead = subprocess.run([sys.executable, "-c", live_code], capture_output=True, text=True, timeout=10)
        self.assertNotEqual(dead.returncode, 0)

    def test_docker_compose_privacy_loopback_ro_mount_and_limits(self) -> None:
        compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r'^\s*-\s*["\']?(?:0\.0\.0\.0:)?8080:8080["\']?\s*$', compose, flags=re.MULTILINE))
        for tok in ('"127.0.0.1:8080:8080"', '"./web/models:/models:ro"', "restart: unless-stopped", "mem_limit:", "memory:", "read_only: true", "no-new-privileges:true", "healthcheck:"):
            self.assertIn(tok, compose)
        self.assertNotIn(":" + "latest", compose.lower())
        for pat in _SECRET_PATTERNS:
            self.assertIsNone(pat.search(compose))

    def test_dockerignore_excludes_heavy_and_ephemeral_paths(self) -> None:
        lines = [l.strip() for l in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines() if l.strip() and not l.strip().startswith("#")]
        for req in (".git", "results/telemetry/ar_*", "*.tar.gz", "__pycache__", "node_modules", ".pytest_cache", "dist/"):
            self.assertIn(req, lines)
        for keep in ("pyproject.toml", "README.md", "shobdo", "shobdo/"):
            self.assertNotIn(keep, lines)

    def test_makefile_targets_and_dry_run_recipes(self) -> None:
        makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
        phony_m = re.search(r"^\.PHONY:\s*(.+)$", makefile, flags=re.MULTILINE)
        self.assertIsNotNone(phony_m)
        phony = set(phony_m.group(1).split())
        for t in EXPECTED_MAKE_TARGETS:
            self.assertIn(t, phony)
        expected = {
            "ci": ("unittest discover -s tests -v", "scripts/verify_provenance.py", "scripts/verify_js_parity.py", "scripts.reporting.cli --target all --check",
                   "scripts/build_report.py --check", "scripts/autoresearch_ledger.py --check", "bench.runner verify", "node --test", '"--check"'),
            "doctor": ("shobdo.cli", "doctor --models-dir"), "bench": ("bench.runner verify", "bench --models-dir"), "redteam": ("run_pure_python_redteam_audit",),
        }
        if shutil.which("make") is None:
            expanded = makefile
            for k, v in (
                ("$(NODE)", "node"),
                ("$(PYTHON)", "python3"),
                ("$(NPM)", "npm"),
                ("$(MODELS_DIR)", "web/models"),
                ("$(SHOBDO_CLI)", "python3 -c 'import sys; from shobdo.cli import main; main(sys.argv[1:])'"),
            ):
                expanded = expanded.replace(k, v)
            for target, snippets in expected.items():
                self.assertIn(f"{target}:", expanded)
                for sn in snippets:
                    self.assertIn(sn, expanded)
            return
        help_p = subprocess.run(["make", "help"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(help_p.returncode, 0, help_p.stderr)
        for t in EXPECTED_MAKE_TARGETS:
            self.assertRegex(help_p.stdout, rf"(?m)^\s+{re.escape(t)}\s+")
        for target, snippets in expected.items():
            p = subprocess.run(["make", "-n", target], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
            self.assertEqual(p.returncode, 0, f"`make -n {target}` failed: {p.stderr}")
            for sn in snippets:
                self.assertIn(sn, p.stdout)

    def test_production_multimodal_pipeline_dry_run_json_end_to_end(self) -> None:
        proc = subprocess.run([sys.executable, str(REPO_ROOT / "examples" / "production_multimodal_pipeline.py"), "--dry-run", "--json"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
        self.assertTrue(proc.returncode == 0 and EM_DASH not in proc.stdout, proc.stderr)
        p = strict_json_loads(proc.stdout)
        self.assertTrue(p["schema_version"] == 1 and p["mode"] == "dry_run" and p["dry_run"] and p["all_passed"] and p["stages_passed"] == 4 and p["stages_total"] == 4 and p["total_latency_ms"] > 0.0)
        self.assertTrue(len(p["scorecard"]) == 4 and all(r["status"] == "PASS" for r in p["scorecard"]))
        s1, s2, s3, s4 = (p["stages"][k] for k in ("stage_1_norm_phonology", "stage_2_read_ocr_guard", "stage_3_sense_dialect_voice", "stage_4_ear_asr_lm_guard"))
        self.assertTrue(s1["passed"] and s1["norm_rewrites"] > 0 and s1["phoneme_schema"] == 2 and s1["phoneme_token_count"] > 10 and s1["phonology_rule_events"] > 0)
        self.assertTrue(s2["passed"] and s2["security_16mp_cap_verified"] and s2["high_conf_bypass_verified"] and s2["low_conf_nfc_repair_verified"] and s2["loop_attack_rejected"] and s2["loop_probe_decision"]["reason"] == "degenerate_repetition")
        self.assertEqual((s3["passed"], s3["dialects_verified"], s3["modes_verified"], s3["region_ema_top"], s3["sample_rate"]), (True, 5, 10, "Sylhet", 24000))
        self.assertGreater(s3["audio_samples"], 0)
        self.assertTrue(s4["passed"] and s4["sample_rate_hz"] == 16000 and s4["lm"]["enabled"] and s4["lm"]["source"] == "artifact" and s4["lm"]["vocab_size"] > 1000)
        self.assertTrue(s4["lm_promoted_rank1"] and s4["repair_decision"]["reason"] == "accepted" and s4["script_attack_rejected"] and s4["routing_passed"] == s4["routing_total"])

    def test_production_pipeline_dry_run_wav_and_inline_lm_fallback(self) -> None:
        script = REPO_ROOT / "examples" / "production_multimodal_pipeline.py"
        with tempfile.TemporaryDirectory() as tmp:
            out_wav = Path(tmp) / "out_24k.wav"
            proc = subprocess.run([sys.executable, str(script), "--dry-run", "--json", "--models-dir", tmp, "--output-wav", str(out_wav)], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            p = strict_json_loads(proc.stdout)
            self.assertTrue(p["all_passed"] and p["stages"]["stage_4_ear_asr_lm_guard"]["lm"]["source"] == "inline_fallback" and out_wav.is_file())
            with wave.open(str(out_wav), "rb") as wf:
                self.assertTrue(wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 24000 and wf.getnframes() > 0)
        tp = subprocess.run([sys.executable, str(script), "--dry-run"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
        self.assertTrue(tp.returncode == 0 and "Status: PASS (4/4)" in tp.stdout and EM_DASH not in tp.stdout, tp.stderr)


if __name__ == "__main__":
    unittest.main()
