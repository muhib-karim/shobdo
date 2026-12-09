"""Tests for the Shobdo v1.0 Production ML Deployment & Developer Ergonomics Kit."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import unittest
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo.server import ShobdoBackend, create_server  # noqa: E402

_EM_DASH = "\u2014"

OWNED_KIT_FILES: tuple[Path, ...] = (
    REPO_ROOT / "Dockerfile",
    REPO_ROOT / "docker-compose.yml",
    REPO_ROOT / ".dockerignore",
    REPO_ROOT / "Makefile",
    REPO_ROOT / "examples" / "production_multimodal_pipeline.py",
    REPO_ROOT / "tests" / "test_deployment_kit.py",
)

EXPECTED_MAKE_TARGETS: tuple[str, ...] = (
    "help",
    "install",
    "doctor",
    "test",
    "test-ts",
    "parity",
    "provenance",
    "bench",
    "redteam",
    "charts",
    "report",
    "ci",
    "serve",
    "profile",
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"BEGIN\s+(?:RSA|EC|OPENSSH)\s+PRIVATE\s+KEY"),
    re.compile(r"(?i)(?:AWS_SECRET_ACCESS_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|DB_PASSWORD)\s*[:=]\s*['\"]?[^\s'\"]{6,}"),
)


def _strict_json_loads(raw: str) -> dict:
    def _reject_constant(token: str):
        raise ValueError(f"Non-finite JSON constant rejected: {token!r}")

    data = json.loads(raw, parse_constant=_reject_constant)
    if not isinstance(data, dict):
        raise AssertionError(f"Expected JSON object, got {type(data).__name__}")
    return data


def _extract_healthcheck_cmd(dockerfile_text: str) -> list[str]:
    joined = re.sub(r"\\\r?\n\s*", " ", dockerfile_text)
    match = re.search(r"^HEALTHCHECK\b.*?\bCMD\s+(\[.*\])\s*$", joined, flags=re.MULTILINE)
    if match is None:
        raise AssertionError("Dockerfile missing exec-form HEALTHCHECK CMD [...]")
    cmd = json.loads(match.group(1))
    if not isinstance(cmd, list) or not all(isinstance(x, str) for x in cmd):
        raise AssertionError(f"Invalid HEALTHCHECK CMD JSON array: {cmd!r}")
    return cmd


class TestDeploymentKit(unittest.TestCase):
    def test_zero_em_dashes_and_utf8_across_all_owned_files(self) -> None:
        for path in OWNED_KIT_FILES:
            self.assertTrue(path.is_file(), f"Missing owned deployment kit file: {path}")
            content = path.read_text(encoding="utf-8")
            self.assertNotIn(_EM_DASH, content, f"Forbidden em-dash found in {path.relative_to(REPO_ROOT)}")

    def test_dockerfile_multistage_security_and_runtime_contract(self) -> None:
        dockerfile = REPO_ROOT / "Dockerfile"
        text = dockerfile.read_text(encoding="utf-8")

        from_lines = re.findall(r"^FROM\s+([^\s]+)(?:\s+AS\s+([^\s]+))?", text, flags=re.MULTILINE | re.IGNORECASE)
        self.assertGreaterEqual(len(from_lines), 2, "Dockerfile must be multi-stage (>= 2 FROM directives)")
        for image_ref, _stage in from_lines:
            self.assertEqual(image_ref, "python:3.12-slim", f"Base image must be pinned python:3.12-slim, got {image_ref!r}")
            self.assertNotIn(":latest", image_ref.lower(), f"Unpinned :latest tag forbidden: {image_ref!r}")

        self.assertIn("COPY --from=builder", text)
        self.assertIn(".[onnx]", text)
        self.assertIn("PYTHONDONTWRITEBYTECODE=1", text)
        self.assertIn("PYTHONUNBUFFERED=1", text)
        self.assertRegex(text, r'(?m)^VOLUME\s+\["/models"\]', "Dockerfile must declare /models volume")
        self.assertRegex(text, r"(?m)^EXPOSE\s+8080\b", "Dockerfile must expose port 8080")

        user_lines = re.findall(r"^USER\s+([^\s]+)", text, flags=re.MULTILINE)
        self.assertTrue(user_lines, "Dockerfile must declare non-root USER")
        self.assertEqual(user_lines[-1], "shobdo", f"Final USER must be non-root 'shobdo', got {user_lines[-1]!r}")
        self.assertNotEqual(user_lines[-1].lower(), "root")

        self.assertIn("HEALTHCHECK", text)
        self.assertIn('CMD ["shobdo", "serve", "--models-dir", "/models", "--host", "0.0.0.0", "--port", "8080"]', text)

        for pat in _SECRET_PATTERNS:
            self.assertIsNone(pat.search(text), f"Potential secret pattern matched in Dockerfile: {pat.pattern}")

    def test_dockerfile_healthcheck_probe_executes_against_live_server(self) -> None:
        text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        cmd = _extract_healthcheck_cmd(text)
        self.assertEqual(cmd[:2], ["python3", "-c"])
        probe_code = cmd[2]
        self.assertIn("/health", probe_code)
        self.assertIn("/v1/health", probe_code)
        self.assertIn("'/'", probe_code)

        server = create_server("127.0.0.1", 0, backend=ShobdoBackend())
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            live_code = probe_code.replace("127.0.0.1:8080", f"127.0.0.1:{port}")
            ok_proc = subprocess.run([sys.executable, "-c", live_code], capture_output=True, text=True, timeout=10)
            self.assertEqual(
                ok_proc.returncode,
                0,
                f"HEALTHCHECK probe failed against live shobdo server: stderr={ok_proc.stderr!r}",
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        dead_proc = subprocess.run([sys.executable, "-c", live_code], capture_output=True, text=True, timeout=10)
        self.assertNotEqual(dead_proc.returncode, 0, "HEALTHCHECK probe must fail when server is stopped")

    def test_docker_compose_privacy_loopback_ro_mount_and_limits(self) -> None:
        compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn('"127.0.0.1:8080:8080"', compose)
        self.assertIsNone(
            re.search(r'^\s*-\s*["\']?(?:0\.0\.0\.0:)?8080:8080["\']?\s*$', compose, flags=re.MULTILINE),
            "docker-compose.yml must never expose port 8080 on all interfaces",
        )
        self.assertIn('"./web/models:/models:ro"', compose)
        self.assertIn("restart: unless-stopped", compose)
        self.assertIn("mem_limit:", compose)
        self.assertIn("memory:", compose)
        self.assertIn("read_only: true", compose)
        self.assertIn("no-new-privileges:true", compose)
        self.assertIn("healthcheck:", compose)
        self.assertNotIn(":latest", compose.lower())
        for pat in _SECRET_PATTERNS:
            self.assertIsNone(pat.search(compose), f"Potential secret pattern matched in docker-compose.yml: {pat.pattern}")

    def test_dockerignore_excludes_heavy_and_ephemeral_paths(self) -> None:
        lines = [
            line.strip()
            for line in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for required in (
            ".git",
            "results/telemetry/ar_*",
            "*.tar.gz",
            "__pycache__",
            "node_modules",
            ".pytest_cache",
            "dist/",
        ):
            self.assertIn(required, lines, f".dockerignore missing required exclusion: {required}")
        for must_keep in ("pyproject.toml", "README.md", "shobdo", "shobdo/"):
            self.assertNotIn(must_keep, lines, f".dockerignore must not exclude build input {must_keep!r}")

    def test_makefile_targets_and_dry_run_recipes(self) -> None:
        makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
        phony_match = re.search(r"^\.PHONY:\s*(.+)$", makefile, flags=re.MULTILINE)
        self.assertIsNotNone(phony_match, "Makefile missing .PHONY declaration")
        phony_targets = set(phony_match.group(1).split())
        for target in EXPECTED_MAKE_TARGETS:
            self.assertIn(target, phony_targets, f"Makefile .PHONY missing target {target!r}")

        help_proc = subprocess.run(["make", "help"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
        for target in EXPECTED_MAKE_TARGETS:
            self.assertRegex(help_proc.stdout, rf"(?m)^\s+{re.escape(target)}\s+", f"`make help` missing {target!r}")

        expected_snippets: dict[str, tuple[str, ...]] = {
            "ci": (
                "unittest discover -s tests -v",
                "scripts/verify_provenance.py",
                "scripts/verify_js_parity.py",
                "scripts.reporting.cli --target all --check",
                "scripts/build_report.py --check",
                "scripts/autoresearch_ledger.py --check",
                "bench.runner verify",
                "node --test",
                '"--check"',
            ),
            "doctor": ("shobdo.cli", "doctor --models-dir"),
            "bench": ("bench.runner verify", "bench --models-dir"),
            "redteam": ("run_pure_python_redteam_audit",),
        }
        for target, snippets in expected_snippets.items():
            proc = subprocess.run(["make", "-n", target], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 0, f"`make -n {target}` failed: {proc.stderr}")
            for snippet in snippets:
                self.assertIn(snippet, proc.stdout, f"`make -n {target}` missing expected command snippet {snippet!r}")

    def test_production_multimodal_pipeline_dry_run_json_end_to_end(self) -> None:
        script = REPO_ROOT / "examples" / "production_multimodal_pipeline.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--dry-run", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"Dry-run JSON failed: stderr={proc.stderr!r}")
        self.assertNotIn(_EM_DASH, proc.stdout)

        payload = _strict_json_loads(proc.stdout)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["mode"], "dry_run")
        self.assertTrue(payload["dry_run"])
        self.assertTrue(payload["all_passed"])
        self.assertEqual(payload["stages_passed"], 4)
        self.assertEqual(payload["stages_total"], 4)
        self.assertGreater(payload["total_latency_ms"], 0.0)
        self.assertEqual(len(payload["scorecard"]), 4)
        self.assertTrue(all(row["status"] == "PASS" for row in payload["scorecard"]))

        stages = payload["stages"]
        s1 = stages["stage_1_norm_phonology"]
        self.assertTrue(s1["passed"])
        self.assertGreater(s1["norm_rewrites"], 0)
        self.assertEqual(s1["phoneme_schema"], 2)
        self.assertGreater(s1["phoneme_token_count"], 10)
        self.assertGreater(s1["phonology_rule_events"], 0)

        s2 = stages["stage_2_read_ocr_guard"]
        self.assertTrue(s2["passed"])
        self.assertTrue(s2["security_16mp_cap_verified"])
        self.assertTrue(s2["high_conf_bypass_verified"])
        self.assertTrue(s2["low_conf_nfc_repair_verified"])
        self.assertTrue(s2["loop_attack_rejected"])
        self.assertEqual(s2["loop_probe_decision"]["reason"], "degenerate_repetition")

        s3 = stages["stage_3_sense_dialect_voice"]
        self.assertTrue(s3["passed"])
        self.assertEqual(s3["dialects_verified"], 5)
        self.assertEqual(s3["modes_verified"], 10)
        self.assertEqual(s3["region_ema_top"], "Sylhet")
        self.assertEqual(s3["sample_rate"], 24000)
        self.assertGreater(s3["audio_samples"], 0)

        s4 = stages["stage_4_ear_asr_lm_guard"]
        self.assertTrue(s4["passed"])
        self.assertEqual(s4["sample_rate_hz"], 16000)
        self.assertTrue(s4["lm"]["enabled"])
        self.assertEqual(s4["lm"]["source"], "artifact")
        self.assertGreater(s4["lm"]["vocab_size"], 1000)
        self.assertTrue(s4["lm_promoted_rank1"])
        self.assertEqual(s4["repair_decision"]["reason"], "accepted")
        self.assertTrue(s4["script_attack_rejected"])
        self.assertEqual(s4["routing_passed"], s4["routing_total"])

    def test_production_pipeline_dry_run_wav_and_inline_lm_fallback(self) -> None:
        script = REPO_ROOT / "examples" / "production_multimodal_pipeline.py"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_wav = tmp_dir / "out_24k.wav"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--dry-run",
                    "--json",
                    "--models-dir",
                    str(tmp_dir),
                    "--output-wav",
                    str(out_wav),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = _strict_json_loads(proc.stdout)
            self.assertTrue(payload["all_passed"])
            self.assertEqual(payload["stages"]["stage_4_ear_asr_lm_guard"]["lm"]["source"], "inline_fallback")
            self.assertTrue(out_wav.is_file(), "Expected dry-run WAV to be written when --output-wav is given")
            with wave.open(str(out_wav), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), 24000)
                self.assertGreater(wf.getnframes(), 0)

        text_proc = subprocess.run(
            [sys.executable, str(script), "--dry-run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(text_proc.returncode, 0, text_proc.stderr)
        self.assertIn("Status: PASS (4/4)", text_proc.stdout)
        self.assertNotIn(_EM_DASH, text_proc.stdout)


if __name__ == "__main__":
    unittest.main()
