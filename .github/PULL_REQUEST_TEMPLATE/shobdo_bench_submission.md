## Shobdo-Bench v1.0 Submission Checklist

- [ ] Validated JSON with `python3 scripts/validate_bench_submission.py <submission.json>`
- [ ] Confirmed `license` is clean-room permissive (`Apache-2.0` / `MIT` / `CC-BY-4.0` / `CC0-1.0`)
- [ ] Confirmed `leakage_violations == 0`
- [ ] Included 95% bootstrap confidence intervals (`ci95`) on all reported axes
- [ ] Confirmed `max_onnx_file_bytes < 30,000,000`
