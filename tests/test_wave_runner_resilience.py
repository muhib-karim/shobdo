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
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['FAKE_COLAB_LOG'], 'a', encoding='utf-8') as f:\n"
        "    f.write(' '.join(args) + '\\n')\n"
        "if os.environ.get('FAKE_COLAB_PATH_LOG'):\n"
        "    with open(os.environ['FAKE_COLAB_PATH_LOG'], 'a', encoding='utf-8') as pf:\n"
        "        pf.write(os.environ.get('PATH', '') + '\\n')\n"
        "print('[fake-colab]', ' '.join(args), flush=True)\n"
        f"fail_gpu = {fail_gpu!r}\n"
        "if fail_gpu and 'new' in args and '--gpu' in args:\n"
        "    idx = args.index('--gpu')\n"
        "    if idx + 1 < len(args) and args[idx + 1] == fail_gpu:\n"
        "        print(f'Quota unavailable for {fail_gpu}', file=sys.stderr, flush=True)\n"
        "        sys.exit(1)\n"
        "if 'exec' in args:\n"
        "    body = sys.stdin.read()\n"
        "    if 'KERNEL_READY' in body:\n"
        "        print('KERNEL_READY', flush=True)\n"
        "    else:\n"
        "        print('[remote-ok] done', flush=True)\n"
        "elif 'download' in args:\n"
        "    dst = args[-1]\n"
        "    os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
        "    with open(dst, 'w', encoding='utf-8') as out:\n"
        "        out.write('{\"ok\": true}\\n')\n",
        encoding="utf-8",
    )
    fake_colab.chmod(fake_colab.stat().st_mode | stat.S_IXUSR)
    return fake_colab


class TestWaveRunnerResilience(unittest.TestCase):
    def test_wave_script_syntax_and_pty_guards(self) -> None:
        res = subprocess.run(["bash", "-n", str(WAVE_SCRIPT)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)
        src = WAVE_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("trap '' PIPE HUP", src)
        self.assertIn("run_logged()", src)
        self.assertIn("wave_exec_${SESSION_NAME}.log", src)
        self.assertNotIn("| tee ", src)

    def test_wave_runner_harvests_and_stops_when_stdout_stderr_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            calls_log = root / "colab_calls.log"
            fake_colab = bin_dir / "colab"
            fake_colab.write_text(
                "#!/usr/bin/env python3\n"
                "import os, sys\n"
                "args = sys.argv[1:]\n"
                "with open(os.environ['FAKE_COLAB_LOG'], 'a', encoding='utf-8') as f:\n"
                "    f.write(' '.join(args) + '\\n')\n"
                "# Print to stdout to prove run_wave_slot redirects colab output away from closed FDs\n"
                "print('[fake-colab]', ' '.join(args), flush=True)\n"
                "if 'exec' in args:\n"
                "    body = sys.stdin.read()\n"
                "    if 'KERNEL_READY' in body:\n"
                "        print('KERNEL_READY', flush=True)\n"
                "    else:\n"
                "        print('[remote-ok] done', flush=True)\n"
                "elif 'download' in args:\n"
                "    dst = args[-1]\n"
                "    os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
                "    with open(dst, 'w', encoding='utf-8') as out:\n"
                "        out.write('{\"ok\": true}\\n')\n",
                encoding="utf-8",
            )
            fake_colab.chmod(fake_colab.stat().st_mode | stat.S_IXUSR)

            src_tar = root / "src.tar.gz"
            with tarfile.open(src_tar, "w:gz") as tf:
                pass
            out_dir = root / "out"
            slot_cfg = root / "slot.json"
            env = {
                **os.environ,
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                "FAKE_COLAB_LOG": str(calls_log),
            }
            # Close stdout and stderr (1>&- 2>&-) to simulate a deleted controlling PTY (EIO/EBADF).
            cmd = (
                f'bash "{WAVE_SCRIPT}" test-sess L4 "{slot_cfg}" "{src_tar}" '
                f'scripts/dummy.py "{out_dir}" result.json 1>&- 2>&-'
            )
            res = subprocess.run(["bash", "-c", cmd], env=env, capture_output=False, check=False)
            self.assertEqual(res.returncode, 0)
            self.assertTrue((out_dir / "result.json").is_file())
            self.assertEqual((out_dir / "result.json").read_text(encoding="utf-8").strip(), '{"ok": true}')
            self.assertTrue((out_dir / "wave_exec_test-sess.log").is_file())
            self.assertTrue((out_dir / "wave_runner_test-sess.log").is_file())
            calls = calls_log.read_text(encoding="utf-8")
            self.assertIn("new -s test-sess --gpu L4", calls)
            self.assertNotIn("--high-mem", calls)
            self.assertIn("download -s test-sess /content/shobdo/out/result.json", calls)
            self.assertIn("stop -s test-sess", calls)

    def test_h100_and_g4_tier_provisioning_and_waves_cu_rates(self) -> None:
        waves = json.loads(WAVES_YAML.read_text(encoding="utf-8"))
        rates = waves["gpu_cu_per_hour"]
        for tier in ("CPU", "T4", "L4", "G4", "A100", "H100"):
            self.assertIn(tier, rates)
            self.assertGreater(float(rates[tier]), 0.0)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            calls_log = root / "colab_calls.log"
            _write_fake_colab(bin_dir)

            src_tar = root / "src.tar.gz"
            with tarfile.open(src_tar, "w:gz"):
                pass
            out_dir = root / "out"
            slot_cfg = root / "slot.json"
            env = {
                **os.environ,
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                "FAKE_COLAB_LOG": str(calls_log),
            }
            env.pop("COLAB_HIGH_MEM", None)

            # Default H100 provisioning stays byte-exact without --high-mem
            res = subprocess.run(
                [
                    "bash", str(WAVE_SCRIPT), "test-h100", "H100",
                    str(slot_cfg), str(src_tar), "scripts/dummy.py", str(out_dir), "result.json",
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = calls_log.read_text(encoding="utf-8")
            self.assertIn("new -s test-h100 --gpu H100\n", calls)
            self.assertNotIn("--high-mem", calls)

            # Bootstrap also accepts H100 and G4 and rejects disallowed tiers
            dummy_py = root / "dummy.py"
            dummy_py.write_text("print('ok')\n", encoding="utf-8")
            calls_log.write_text("", encoding="utf-8")
            for tier in ("H100", "G4"):
                bres = subprocess.run(
                    ["bash", str(BOOTSTRAP_SCRIPT), f"boot-{tier.lower()}", tier, str(slot_cfg), str(dummy_py)],
                    env=env, capture_output=True, text=True, check=False,
                )
                self.assertEqual(bres.returncode, 0, bres.stderr)
            bcalls = calls_log.read_text(encoding="utf-8")
            self.assertIn("new -s boot-h100 --gpu H100", bcalls)
            self.assertIn("new -s boot-g4 --gpu G4", bcalls)

            bad_res = subprocess.run(
                [
                    "bash", str(WAVE_SCRIPT), "test-bad", "H200",
                    str(slot_cfg), str(src_tar), "scripts/dummy.py", str(out_dir), "result.json",
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(bad_res.returncode, 2)
            self.assertIn("Disallowed GPU tier: H200", bad_res.stderr)

    def test_colab_high_mem_opt_in_and_l4_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            calls_log = root / "colab_calls.log"
            _write_fake_colab(bin_dir)

            src_tar = root / "src.tar.gz"
            with tarfile.open(src_tar, "w:gz"):
                pass
            out_dir = root / "out"
            slot_cfg = root / "slot.json"
            base_env = {
                **os.environ,
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                "FAKE_COLAB_LOG": str(calls_log),
                "COLAB_HIGH_MEM": "1",
            }

            # H100 with COLAB_HIGH_MEM=1 appends --high-mem
            res_h100 = subprocess.run(
                [
                    "bash", str(WAVE_SCRIPT), "hm-h100", "H100",
                    str(slot_cfg), str(src_tar), "scripts/dummy.py", str(out_dir), "result.json",
                ],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_h100.returncode, 0, res_h100.stderr)
            self.assertIn("new -s hm-h100 --gpu H100 --high-mem\n", calls_log.read_text(encoding="utf-8"))

            # CPU with COLAB_HIGH_MEM=1 appends --high-mem without --gpu
            calls_log.write_text("", encoding="utf-8")
            res_cpu = subprocess.run(
                [
                    "bash", str(WAVE_SCRIPT), "hm-cpu", "CPU",
                    str(slot_cfg), str(src_tar), "scripts/dummy.py", str(out_dir), "result.json",
                ],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_cpu.returncode, 0, res_cpu.stderr)
            self.assertIn("new -s hm-cpu --high-mem\n", calls_log.read_text(encoding="utf-8"))

            # L4 with COLAB_HIGH_MEM=1 must NOT append --high-mem
            calls_log.write_text("", encoding="utf-8")
            res_l4 = subprocess.run(
                [
                    "bash", str(WAVE_SCRIPT), "hm-l4", "L4",
                    str(slot_cfg), str(src_tar), "scripts/dummy.py", str(out_dir), "result.json",
                ],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_l4.returncode, 0, res_l4.stderr)
            l4_calls = calls_log.read_text(encoding="utf-8")
            self.assertIn("new -s hm-l4 --gpu L4\n", l4_calls)
            self.assertNotIn("--high-mem", l4_calls)

            # Fallback H100,L4 with COLAB_HIGH_MEM=1 passes --high-mem on H100 then drops it on L4
            _write_fake_colab(bin_dir, fail_gpu="H100")
            calls_log.write_text("", encoding="utf-8")
            res_fb = subprocess.run(
                [
                    "bash", str(WAVE_SCRIPT), "hm-fb", "H100,L4",
                    str(slot_cfg), str(src_tar), "scripts/dummy.py", str(out_dir), "result.json",
                ],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_fb.returncode, 0, res_fb.stderr)
            fb_calls = calls_log.read_text(encoding="utf-8")
            self.assertIn("new -s hm-fb --gpu H100 --high-mem\n", fb_calls)
            self.assertIn("new -s hm-fb --gpu L4\n", fb_calls)

    def test_local_bin_path_fallback_and_mock_bin_precedence(self) -> None:
        for script in (WAVE_SCRIPT, HARVEST_SCRIPT, BOOTSTRAP_SCRIPT):
            chk = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
            self.assertEqual(chk.returncode, 0, f"{script.name}: {chk.stderr}")
            src = script.read_text(encoding="utf-8")
            self.assertIn(PATH_FALLBACK_LINE, src, f"{script.name} missing safe PATH fallback")
            self.assertNotIn('PATH="/home/ubuntu/.local/bin:', src, f"{script.name} must not prepend .local/bin")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_bin = root / "empty_bin"
            empty_bin.mkdir()
            mock_bin = root / "mock_bin"
            mock_bin.mkdir()
            calls_log = root / "colab_calls.log"
            path_log = root / "colab_path.log"
            _write_fake_colab(mock_bin)

            bash_bin = shutil.which("bash") or "/bin/bash"

            # When colab is absent from PATH, the fallback appends /home/ubuntu/.local/bin
            res_missing = subprocess.run(
                [bash_bin, "-euo", "pipefail", "-c", f'{PATH_FALLBACK_LINE}; printf "%s" "$PATH"'],
                env={"PATH": str(empty_bin)},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_missing.returncode, 0, res_missing.stderr)
            self.assertEqual(res_missing.stdout, f"{empty_bin}:/home/ubuntu/.local/bin")

            # When colab is already on PATH (e.g. mock bin), PATH is untouched and mock bin keeps precedence
            res_present = subprocess.run(
                [bash_bin, "-euo", "pipefail", "-c", f'{PATH_FALLBACK_LINE}; printf "%s" "$PATH"'],
                env={"PATH": str(mock_bin)},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_present.returncode, 0, res_present.stderr)
            self.assertEqual(res_present.stdout, str(mock_bin))

            # End-to-end check that run_wave_slot.sh keeps mock_bin ahead of /home/ubuntu/.local/bin
            src_tar = root / "src.tar.gz"
            with tarfile.open(src_tar, "w:gz"):
                pass
            out_dir = root / "out"
            slot_cfg = root / "slot.json"
            env = {
                **os.environ,
                "PATH": f"{mock_bin}:{os.environ.get('PATH', '')}",
                "FAKE_COLAB_LOG": str(calls_log),
                "FAKE_COLAB_PATH_LOG": str(path_log),
            }
            res = subprocess.run(
                [
                    "bash", str(WAVE_SCRIPT), "path-check", "T4",
                    str(slot_cfg), str(src_tar), "scripts/dummy.py", str(out_dir), "result.json",
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            recorded_paths = path_log.read_text(encoding="utf-8").splitlines()
            self.assertGreater(len(recorded_paths), 0)
            self.assertEqual(recorded_paths[0].split(":")[0], str(mock_bin))


if __name__ == "__main__":
    unittest.main()
