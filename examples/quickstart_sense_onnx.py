"""Run Shobdo Sense v2.0 tasks locally on CPU via split INT8 ONNX (<30 MB/file)."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo import SenseONNX  # noqa: E402

sense = SenseONNX("web/models", threads=1)

DEMOS = [
    ("<bn>", "ami banglay gan gai, ami banglar gan gai"),
    ("<mix>", "kal amar office e meeting ache"),
    ("<dialect>", "afne kila asoin?"),
    ("<fix>", "আমি আজ সকালে বারি যাব কাল কে।"),
    ("<punct>", "আমি বাংলায় গান গাই তুমি কি শুনছ"),
]

for mode, text in DEMOS:
    print(f"[{mode}] {text}\n  -> {sense.run(text, mode=mode)}\n")
