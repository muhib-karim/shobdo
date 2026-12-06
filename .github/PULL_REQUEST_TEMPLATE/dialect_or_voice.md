## Dialect / Voice Contribution Checklist

- [ ] Registered upstream dataset/voice in `data/provenance_registry.json` (`Apache-2.0`, `MIT`, `CC-BY-4.0`, `CC0-1.0`, or `OFL-1.1` only)
- [ ] Passed `python3 scripts/verify_provenance.py`
- [ ] Passed `scripts/antileak_global.py` with `0` overlaps against `eval/frozen_blocklist.json`
- [ ] Verified every ONNX file is `< 30,000,000` bytes with SHA-256 checksum
- [ ] Passed `python3 -m unittest discover -s tests -q`
