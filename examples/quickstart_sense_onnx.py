"""Run all four Shobdo Sense tasks locally on CPU via split INT8 ONNX (<30 MB/file)."""

from shobdo import SenseONNX

sense = SenseONNX("web/models", threads=1)

DEMOS = [
    ("<bn>", "ami banglay gan gai, ami banglar gan gai"),
    ("<mix>", "kal amar office e meeting ache"),
    ("<dialect>", "afne kila asoin?"),
    ("<fix>", "আমি আজ সকালে বারি যাব কাল কে।"),
]

for mode, text in DEMOS:
    print(f"[{mode}] {text}\n  -> {sense.run(text, mode=mode)}\n")
