## Summary
Describe the changes in this pull request and why they are needed.

## Scope & Files Changed
- [ ] `shobdo/` (SDK / CLI)
- [ ] `shobdo_voice/` (Voice architecture / phonology / training)
- [ ] `shobdo_sense/` (Sense architecture / frontend / training)
- [ ] `web/` (Browser Studio / Inside Lab / Benchmarks / Docs)
- [ ] `docs/` / Model Cards / Governance
- [ ] `scripts/` / `tests/` / CI

## Verification Checklist
- [ ] All test modules in `tests/` pass locally
- [ ] `python3 scripts/verify_js_parity.py` passes (100% Python <-> JS parity)
- [ ] `python3 scripts/build_report.py --check` passes (no drift vs `web/assets/metrics.json`)
- [ ] Any new figures/benchmarks trace directly to committed telemetry JSON (zero fabricated numbers)
- [ ] Any new training data/weights comply with the Apache-2.0 clean-room policy in `CONTRIBUTING.md`
- [ ] `CHANGELOG.md` updated under `## [Unreleased]` if user-facing

## Verification Output
Paste concise command output showing passing tests and checks.
