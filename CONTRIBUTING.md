# Contributing to Shobdo

Thank you for helping improve **Shobdo (শব্দ)**, an open-source Apache-2.0 project bringing compact Bengali speech synthesis and script intelligence to local browsers, Python, and Android devices.

## 1. Development Environment Setup

Shobdo keeps core phonology and repository contract tests **100% dependency-free** (Python >= 3.10 standard library + Node.js >= 20 for JavaScript parity checks).

```bash
git clone https://github.com/muhib-karim/shobdo.git
cd shobdo

# Optional: install local ONNX CPU inference runtime + editable SDK
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[onnx]"

# Optional: full GPU training & evaluation dependencies
pip install -e ".[train]"
```

## 2. Running Tests & Verification Gates

Every pull request must pass all checks enforced by [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

```bash
# 1. All Python unit, edge-case, SDK, governance, and repository contract tests
python3 - <<'PY'
import inspect
from tests import (
    test_phonology,
    test_phonology_edge_cases,
    test_sense_frontend,
    test_repo_contracts,
    test_sdk,
    test_model_cards_and_governance,
)
for mod in (
    test_phonology,
    test_phonology_edge_cases,
    test_sense_frontend,
    test_repo_contracts,
    test_sdk,
    test_model_cards_and_governance,
):
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if name.startswith("test_"):
            fn()
            print(f"PASS {mod.__name__}.{name}")
PY

# 2. 100% bit-for-bit Python <-> JavaScript frontend parity (Voice + Sense)
python3 scripts/verify_js_parity.py

# 3. Verify generated README.md and docs/TECHNICAL_REPORT.md match web/assets/metrics.json
python3 scripts/build_report.py --check

# 4. Optional local ONNX CPU latency benchmark (if onnxruntime is installed)
python3 scripts/benchmark_local_onnx.py --models-dir web/models --threads 1 4
```

### Critical Frontend Parity Rule

If you modify any rule in [`shobdo_voice/text.py`](shobdo_voice/text.py) or [`shobdo_sense/frontend.py`](shobdo_sense/frontend.py), you **must** mirror the exact change in [`web/src/phonology.js`](web/src/phonology.js) or [`web/src/sense_frontend.js`](web/src/sense_frontend.js) and add regression coverage in `tests/` and `scripts/verify_js_parity.py`. Never reorder existing symbols in `SYMBOLS` without bumping `FRONTEND_VERSION` and retraining checkpoints.

### Telemetry & Generated Docs Rule

- Never hand-edit benchmark tables inside `README.md` or `docs/TECHNICAL_REPORT.md`. Those files are generated deterministically from `web/assets/metrics.json` and `web/assets/inside_data.json` via `python3 scripts/build_report.py`.
- Never fabricate or extrapolate evaluation metrics. Every reported figure in docs or model cards must trace directly to committed telemetry JSONs.

## 3. Semantic Versioning & `CHANGELOG.md` Policy

Shobdo follows [Semantic Versioning 2.0.0](https://semver.org/) and [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/) with strict automated version sync (`tests/test_repo_contracts.py::test_version_consistency_and_changelog`):

1. **Single Source of Truth:** `shobdo/_version.py` defines `__version__` (PEP 440, e.g., `0.2.0.dev0` on development `main` and `0.2.0` on release tags). `pyproject.toml` reads this dynamically.
2. **Synchronized Metadata:** `CITATION.cff` tracks the matching SemVer string (`.devN` mapped to `-dev`).
3. **Changelog Discipline:** Record user-visible additions, changes, and bug fixes under `## [Unreleased]` in `CHANGELOG.md` as PRs land. On release, move `Unreleased` entries under `## [X.Y.Z] - YYYY-MM-DD`, verify SHA-256 checksums, and bump the browser Cache API namespace when ONNX binaries change.
4. **ONNX `<30 MB`/File Contract:** Any ONNX model committed to `web/models/` or packaged via `scripts/export_rambler_bundle.py` must stay under `30 MB` per file to preserve zero-CORS GitHub Pages hosting and Android edge packaging.

## 4. Apache-2.0 Clean-Room Data & Weight Policy

To guarantee that Shobdo's code and released model weights remain cleanly usable under **Apache-2.0** for academic, community, and commercial applications:

- **Allowed Training Data & Base Weights:** Permissively licensed public resources only (`Apache-2.0`, `MIT`, `BSD`, `CC0`, `CC-BY-4.0`, and public domain), with explicit attribution added to [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Explicitly Excluded:**
  - Share-Alike (`CC-BY-SA-*`, `GPL`, `AGPL`) audio/text corpora that could create copyleft ambiguity for released weights.
  - Non-commercial (`CC-BY-NC-*`) datasets or proprietary scraped corpora without explicit redistribution rights.
  - Closed-model distillation outputs whose terms restrict open-weight training.
  - Private, personally identifiable, or non-consensual voice recordings.
- **Split Isolation:** Any new dataset source must enforce strict train/validation/test separation (e.g., official splits or SHA-256 text-hash deduplication across voices).

## 5. Pull Request Checklist

- Keep PRs focused and well-scoped; open an issue first for major architectural changes or new dataset additions.
- Follow the checklist in [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md).
- Ensure all unit tests, JS parity checks, and `build_report.py --check` pass before requesting review.
