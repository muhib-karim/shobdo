.PHONY: help install doctor test test-ts parity provenance bench redteam stress openapi-check hf-check charts report ci serve profile

.DEFAULT_GOAL := help

PYTHON ?= python3
NODE ?= node
NPM ?= npm
EXTRAS ?= onnx
MODELS_DIR ?= web/models
HOST ?= 127.0.0.1
PORT ?= 8080
THREADS ?= 1

SHOBDO_CLI = $(PYTHON) -c 'import sys; from shobdo.cli import main; main(sys.argv[1:])'

help: ## Show available Shobdo development and deployment targets
	@awk 'BEGIN {FS = ":.*##"; printf "Shobdo v1.0 Developer & Deployment Makefile\n\nTargets:\n"} /^[a-zA-Z0-9_-]+:.*##/ {printf "  %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Install Shobdo locally in editable mode (override EXTRAS=onnx|ocr|serve|all)
	$(PYTHON) -m pip install -e ".[$(EXTRAS)]"

doctor: ## Run Shobdo environment, SHA-256 integrity, ONNX op, and zero-dep probe checks
	$(SHOBDO_CLI) doctor --models-dir $(MODELS_DIR)

test: ## Run full unittest discovery and standalone function test suites (mirrors CI)
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) -c 'import importlib, inspect; from pathlib import Path; mods = [importlib.import_module("tests." + p.stem) for p in sorted(Path("tests").glob("test_*.py")) if p.name != "test_unittest_bridge.py"]; fns = [fn for m in mods for n, fn in inspect.getmembers(m, inspect.isfunction) if n.startswith("test_")]; [fn() for fn in fns]; assert fns, "No standalone function tests were executed."; print("Standalone function tests PASSED: %d functions" % len(fns))'

test-ts: ## Run Node/TypeScript workspace tests and syntax-check web + extension JS
	$(NODE) --test packages/phonology/test/phonology.test.mjs packages/web/test/web.test.mjs packages/node/test/node.test.mjs
	$(PYTHON) -c 'import subprocess; from pathlib import Path; js = sorted([*Path("web").rglob("*.js"), *Path("extensions").rglob("*.js")]); assert js, "No JavaScript files found to syntax-check."; [subprocess.check_call(["$(NODE)", "--check", str(p)]) for p in js]; print("JS syntax check PASSED: %d files" % len(js))'

parity: ## Verify 100% Python-to-JavaScript bit-for-bit frontend parity
	$(PYTHON) scripts/verify_js_parity.py

provenance: ## Verify clean-room Apache-2.0 dataset and model provenance registry
	$(PYTHON) scripts/verify_provenance.py

bench: ## Verify Shobdo-Bench SHA-256 lockfile and run standardized local benchmarks
	$(PYTHON) -m bench.runner verify
	$(SHOBDO_CLI) bench --models-dir $(MODELS_DIR) --threads $(THREADS)

redteam: ## Run 10-category pure-Python adversarial Bangla red-team audit (fail-closed on advisories)
	$(PYTHON) -c 'from eval.redteam_suite import run_pure_python_redteam_audit; r = run_pure_python_redteam_audit("."); ok = bool(r["all_passed"] and r["advisories_count"] == 0); st = "PASS" if ok else "FAIL"; print("REDTEAM %s: %d/%d categories, %d/%d cases (%.2f%%), %d advisories, %.1f ms" % (st, r["categories_passed"], r["categories_total"], r["cases_passed"], r["cases_total"], r["pass_rate_pct"], r["advisories_count"], r["elapsed_ms"])); raise SystemExit(0 if ok else 1)'

stress: ## Run 142-case Bengali linguistic stress suite (fail-closed on advisories)
	$(PYTHON) -c 'import json, subprocess, sys; p = subprocess.run([sys.executable, "eval/bangla_linguistic_stress_suite.py", "--json"], capture_output=True, text=True); assert p.returncode == 0, p.stderr or p.stdout; r = json.loads(p.stdout); ok = bool(r["all_passed"] and r["advisories_count"] == 0); st = "PASS" if ok else "FAIL"; print("STRESS %s: %d/%d categories, %d/%d cases (%.2f%%), %d advisories, %.1f ms" % (st, r["categories_passed"], r["categories_total"], r["cases_passed"], r["cases_total"], r["pass_rate_pct"], r["advisories_count"], r["elapsed_ms"])); raise SystemExit(0 if ok else 1)'

openapi-check: ## Verify deterministic OpenAPI 3.1.0 JSON specification (zero drift)
	$(PYTHON) -m shobdo.openapi_spec --check

hf-check: ## Verify Hugging Face Model Hub card and manifest SHA-256 artifacts
	$(PYTHON) scripts/export_hf_release_pack.py --check

charts: ## Regenerate all telemetry-driven SVG charts under docs/charts
	$(PYTHON) scripts/generate_charts.py
	$(PYTHON) -m scripts.reporting.cli --target charts

report: ## Regenerate modular web/paper reports, README.md, TECHNICAL_REPORT.md, and ledger
	$(PYTHON) -m scripts.reporting.cli --target all
	$(PYTHON) scripts/build_report.py
	$(PYTHON) scripts/v3/build_wer_trend.py
	$(PYTHON) scripts/autoresearch_ledger.py

ci: test provenance parity test-ts openapi-check hf-check redteam stress ## Run all read-only CI verification gates (mirrors .github/workflows/ci.yml)
	$(PYTHON) -m scripts.reporting.cli --target all --check
	$(PYTHON) scripts/build_report.py --check
	$(PYTHON) scripts/v3/build_wer_trend.py --check
	$(PYTHON) scripts/autoresearch_ledger.py --check
	$(PYTHON) -m bench.runner verify
	$(PYTHON) scripts/verify_packaging.py
	$(PYTHON) examples/openai_sdk_quickstart.py --dry-run
	$(PYTHON) examples/production_multimodal_pipeline.py --dry-run
	$(NPM) test --workspaces --if-present

serve: ## Start local privacy-first OpenAI-compatible HTTP server (127.0.0.1:8080)
	$(SHOBDO_CLI) serve --models-dir $(MODELS_DIR) --host $(HOST) --port $(PORT) --threads $(THREADS)

profile: ## Profile end-to-end 4-modality pipeline latency and pure-Python frontend hot paths
	$(PYTHON) examples/production_multimodal_pipeline.py --dry-run
	$(PYTHON) -c 'import cProfile, pstats; from examples.production_multimodal_pipeline import build_parser, run_dry_run; pr = cProfile.Profile(); pr.enable(); run_dry_run(build_parser().parse_args(["--dry-run"])); pr.disable(); pstats.Stats(pr).sort_stats("cumtime").print_stats(15)'
	$(SHOBDO_CLI) bench --models-dir $(MODELS_DIR) --threads $(THREADS)
