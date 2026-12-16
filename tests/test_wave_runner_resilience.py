"""Regression tests for Colab wave runner resilience against broken PTYs / closed stdout."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tarfile
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE_SCRIPT = REPO_ROOT / "ops" / "colab_templates" / "run_wave_slot.sh"
HARVEST_SCRIPT = REPO_ROOT / "ops" / "colab_templates" / "harvest_wave_slot.sh"
BOOTSTRAP_SCRIPT = REPO_ROOT / "ops" / "colab_templates" / "bootstrap.sh"
WAVES_YAML = REPO_ROOT / "ops" / "colab_templates" / "waves.yaml"
PATH_FALLBACK_LINE = 'command -v colab >/dev/null 2>&1 || export PATH="${PATH}:/home/ubuntu/.local/bin"'


def _write_fake_colab(bin_dir: Path, *, fail_gpu: str = "") -> Path:
    fake_colab = bin_dir / "colab"
    fake_colab.write_text(
        "#!/usr/bin/env python3\nimport os, sys\nargs = sys.argv[1:]\n"
        "with open(os.environ['FAKE_COLAB_LOG'], 'a', encoding='utf-8') as f: f.write(' '.join(args) + '\\n')\n"
        "if os.environ.get('FAKE_COLAB_PATH_LOG'):\n"
        "    with open(os.environ['FAKE_COLAB_PATH_LOG'], 'a', encoding='utf-8') as pf: pf.write(os.environ.get('PATH', '') + '\\n')\n"
        "print('[fake-colab]', ' '.join(args), flush=True)\n"
        f"fail_gpu = {fail_gpu!r}\n"
        "if fail_gpu and 'new' in args and '--gpu' in args:\n"
        "    idx = args.index('--gpu')\n"
        "    if idx + 1 < len(args) and args[idx + 1] == fail_gpu:\n"
        "        print(f'Quota unavailable for {fail_gpu}', file=sys.stderr, flush=True); sys.exit(1)\n"
        "if 'exec' in args:\n"
        "    body = sys.stdin.read()\n"
        "    print('KERNEL_READY' if 'KERNEL_READY' in body else '[remote-ok] done', flush=True)\n"
        "elif 'download' in args:\n"
        "    dst = args[-1]; os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
        "    open(dst, 'w', encoding='utf-8').write('{\"ok\": true}\\n')\n",
        encoding="utf-8",
    )
    fake_colab.chmod(fake_colab.stat().st_mode | stat.S_IXUSR)
    return fake_colab


class TestWaveRunnerResilience(unittest.TestCase):
    def test_wave_script_syntax_and_pty_guards(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(WAVE_SCRIPT)], capture_output=True, text=True, check=False).returncode, 0)
        src = WAVE_SCRIPT.read_text(encoding="utf-8")
        self.assertTrue(all(tok in src for tok in ("trap '' PIPE HUP", "run_logged()", "wave_exec_${SESSION_NAME}.log")) and "| tee " not in src)

    def test_wave_runner_harvests_and_stops_when_stdout_stderr_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir, out_dir, calls_log, src_tar = root / "bin", root / "out", root / "colab_calls.log", root / "src.tar.gz"
            bin_dir.mkdir()
            _write_fake_colab(bin_dir)
            with tarfile.open(src_tar, "w:gz"):
                pass
            env = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}", "FAKE_COLAB_LOG": str(calls_log)}
            cmd = f'bash "{WAVE_SCRIPT}" test-sess L4 "{root / "slot.json"}" "{src_tar}" scripts/dummy.py "{out_dir}" result.json 1>&- 2>&-'
            self.assertEqual(subprocess.run(["bash", "-c", cmd], env=env, capture_output=False, check=False).returncode, 0)
            self.assertEqual((out_dir / "result.json").read_text(encoding="utf-8").strip(), '{"ok": true}')
            self.assertTrue((out_dir / "wave_exec_test-sess.log").is_file() and (out_dir / "wave_runner_test-sess.log").is_file())
            calls = calls_log.read_text(encoding="utf-8")
            self.assertTrue("new -s test-sess --gpu L4" in calls and "--high-mem" not in calls
                            and "download -s test-sess /content/shobdo/out/result.json" in calls and "stop -s test-sess" in calls)

    def test_h100_and_g4_tier_provisioning_and_waves_cu_rates(self) -> None:
        rates = json.loads(WAVES_YAML.read_text(encoding="utf-8"))["gpu_cu_per_hour"]
        for tier in ("CPU", "T4", "L4", "G4", "A100", "H100"):
            self.assertGreater(float(rates[tier]), 0.0)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir, out_dir, calls_log, src_tar = root / "bin", root / "out", root / "colab_calls.log", root / "src.tar.gz"
            bin_dir.mkdir()
            _write_fake_colab(bin_dir)
            with tarfile.open(src_tar, "w:gz"):
                pass
            env = {k: v for k, v in os.environ.items() if k != "COLAB_HIGH_MEM"}
            env.update({"PATH": f"{bin_dir}:{env.get('PATH', '')}", "FAKE_COLAB_LOG": str(calls_log)})

            res = subprocess.run(["bash", str(WAVE_SCRIPT), "test-h100", "H100", str(root / "slot.json"), str(src_tar),
                                  "scripts/dummy.py", str(out_dir), "result.json"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = calls_log.read_text(encoding="utf-8")
            self.assertTrue("new -s test-h100 --gpu H100\n" in calls and "--high-mem" not in calls)

            dummy_py = root / "dummy.py"
            dummy_py.write_text("print('ok')\n", encoding="utf-8")
            calls_log.write_text("", encoding="utf-8")
            for tier in ("H100", "G4"):
                self.assertEqual(subprocess.run(["bash", str(BOOTSTRAP_SCRIPT), f"boot-{tier.lower()}", tier, str(root / "slot.json"), str(dummy_py)],
                                                env=env, capture_output=True, text=True, check=False).returncode, 0)
            bcalls = calls_log.read_text(encoding="utf-8")
            self.assertTrue("new -s boot-h100 --gpu H100" in bcalls and "new -s boot-g4 --gpu G4" in bcalls)

            bad = subprocess.run(["bash", str(WAVE_SCRIPT), "test-bad", "H200", str(root / "slot.json"), str(src_tar),
                                  "scripts/dummy.py", str(out_dir), "result.json"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("Disallowed GPU tier: H200", bad.stderr)

    def test_colab_high_mem_opt_in_and_l4_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir, out_dir, calls_log, src_tar = root / "bin", root / "out", root / "colab_calls.log", root / "src.tar.gz"
            bin_dir.mkdir()
            _write_fake_colab(bin_dir)
            with tarfile.open(src_tar, "w:gz"):
                pass
            env = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}", "FAKE_COLAB_LOG": str(calls_log), "COLAB_HIGH_MEM": "1"}

            for sess, tier, expected, forbidden in (
                ("hm-h100", "H100", "new -s hm-h100 --gpu H100 --high-mem\n", None),
                ("hm-cpu", "CPU", "new -s hm-cpu --high-mem\n", None),
                ("hm-l4", "L4", "new -s hm-l4 --gpu L4\n", "--high-mem"),
            ):
                calls_log.write_text("", encoding="utf-8")
                self.assertEqual(subprocess.run(["bash", str(WAVE_SCRIPT), sess, tier, str(root / "slot.json"), str(src_tar),
                                                 "scripts/dummy.py", str(out_dir), "result.json"], env=env, capture_output=True, text=True, check=False).returncode, 0)
                c = calls_log.read_text(encoding="utf-8")
                self.assertIn(expected, c)
                if forbidden:
                    self.assertNotIn(forbidden, c)

            _write_fake_colab(bin_dir, fail_gpu="H100")
            calls_log.write_text("", encoding="utf-8")
            self.assertEqual(subprocess.run(["bash", str(WAVE_SCRIPT), "hm-fb", "H100,L4", str(root / "slot.json"), str(src_tar),
                                             "scripts/dummy.py", str(out_dir), "result.json"], env=env, capture_output=True, text=True, check=False).returncode, 0)
            fb = calls_log.read_text(encoding="utf-8")
            self.assertTrue("new -s hm-fb --gpu H100 --high-mem\n" in fb and "new -s hm-fb --gpu L4\n" in fb)

    def test_local_bin_path_fallback_and_mock_bin_precedence(self) -> None:
        for script in (WAVE_SCRIPT, HARVEST_SCRIPT, BOOTSTRAP_SCRIPT):
            self.assertEqual(subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False).returncode, 0)
            src = script.read_text(encoding="utf-8")
            self.assertTrue(PATH_FALLBACK_LINE in src and 'PATH="/home/ubuntu/.local/bin:' not in src)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_bin, mock_bin, calls_log, path_log, src_tar = root / "empty_bin", root / "mock_bin", root / "c.log", root / "p.log", root / "src.tar.gz"
            empty_bin.mkdir(); mock_bin.mkdir()
            _write_fake_colab(mock_bin)
            bash_bin = shutil.which("bash") or "/bin/bash"

            self.assertEqual(subprocess.run([bash_bin, "-euo", "pipefail", "-c", f'{PATH_FALLBACK_LINE}; printf "%s" "$PATH"'],
                                            env={"PATH": str(empty_bin)}, capture_output=True, text=True, check=False).stdout,
                             f"{empty_bin}:/home/ubuntu/.local/bin")
            self.assertEqual(subprocess.run([bash_bin, "-euo", "pipefail", "-c", f'{PATH_FALLBACK_LINE}; printf "%s" "$PATH"'],
                                            env={"PATH": str(mock_bin)}, capture_output=True, text=True, check=False).stdout, str(mock_bin))

            with tarfile.open(src_tar, "w:gz"):
                pass
            env = {**os.environ, "PATH": f"{mock_bin}:{os.environ.get('PATH', '')}", "FAKE_COLAB_LOG": str(calls_log), "FAKE_COLAB_PATH_LOG": str(path_log)}
            self.assertEqual(subprocess.run(["bash", str(WAVE_SCRIPT), "path-check", "T4", str(root / "slot.json"), str(src_tar),
                                             "scripts/dummy.py", str(root / "out"), "result.json"], env=env, capture_output=True, text=True, check=False).returncode, 0)
            lines = path_log.read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines and lines[0].split(":")[0] == str(mock_bin))


if __name__ == "__main__":
    unittest.main()
