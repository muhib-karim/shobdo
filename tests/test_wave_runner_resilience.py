"""Regression tests for Colab wave runner resilience against broken PTYs / closed stdout."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess
import tarfile
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE_SCRIPT = REPO_ROOT / "ops" / "colab_templates" / "run_wave_slot.sh"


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
            self.assertIn("download -s test-sess /content/shobdo/out/result.json", calls)
            self.assertIn("stop -s test-sess", calls)


if __name__ == "__main__":
    unittest.main()
