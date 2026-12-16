# Copyright 2026 Muhib Karim and Shobdo Contributors
# Licensed under the Apache License, Version 2.0
"""Tests for enterprise billing, Kubernetes/Helm/Grafana deploy kit, commercial playbook, and vertical demos."""

from __future__ import annotations

import json
import math
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tempfile
import threading
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo.billing import API_KEY_PREFIX, BDT_PER_USD, BillingManager, PLAN_TIERS, USAGE_METRICS  # noqa: E402
from tests._helpers import EM_DASH, strict_json_loads  # noqa: E402

_EXPECTED_METRICS = ("asr_audio_sec", "tts_1k_chars", "ocr_pages", "sense_1k_tokens", "embed_1k_tokens", "guard_scans", "rag_queries", "doc_extractions")
VERTICAL_SCRIPTS = tuple(REPO_ROOT / "examples" / "verticals" / f for f in (
    "bd_fintech_kyc_pipeline.py", "bangla_call_center_copilot.py", "offline_bangla_rag_assistant.py"))
OWNED_FILES = (
    REPO_ROOT / "shobdo" / "billing.py", REPO_ROOT / "deploy" / "k8s" / "deployment.yaml",
    REPO_ROOT / "deploy" / "k8s" / "service-hpa.yaml", REPO_ROOT / "deploy" / "helm" / "shobdo" / "Chart.yaml",
    REPO_ROOT / "deploy" / "helm" / "shobdo" / "values.yaml", REPO_ROOT / "deploy" / "grafana" / "shobdo-dashboard.json",
    REPO_ROOT / "docs" / "COMMERCIAL_PLAYBOOK.md", *VERTICAL_SCRIPTS, REPO_ROOT / "tests" / "test_billing_and_verticals.py",
)


def _assert_yaml(text: str, filename: str) -> list[str]:
    assert "\t" not in text, f"Forbidden tab indentation in {filename}"
    docs = [d for d in re.split(r"(?m)^---\s*$", text) if d.strip()]
    assert docs, f"No YAML content in {filename}"
    for doc in docs:
        has_kv = False
        for ln, raw in enumerate(doc.splitlines(), start=1):
            st = raw.strip()
            if not st or st.startswith("#"):
                continue
            assert (len(raw) - len(raw.lstrip(" "))) % 2 == 0, f"Odd YAML indent at {filename}:{ln}"
            if not st.startswith("- "):
                assert ":" in st, f"Expected key: value at {filename}:{ln}"
                has_kv = True
        assert has_kv, f"No key/value pairs in {filename}"
    return docs


class TestEnterpriseBilling(unittest.TestCase):
    def test_plan_tiers_cover_all_plans_currencies_and_modalities(self) -> None:
        self.assertEqual((set(PLAN_TIERS.keys()), USAGE_METRICS), ({"free", "starter", "pro", "enterprise"}, _EXPECTED_METRICS))
        for plan, (usd, bdt, rpm, allow_ov) in (("free", (0.0, 0.0, 15, False)), ("starter", (49.0, 5900.0, 120, True)),
                                                 ("pro", (299.0, 35900.0, 600, True)), ("enterprise", (1999.0, 239900.0, 3000, True))):
            t = PLAN_TIERS[plan]
            self.assertEqual((t["monthly_usd"], t["monthly_bdt"], t["rpm_limit"], t["allow_overage"],
                              set(t["included_quotas"]), set(t["overage_rates_usd"]), set(t["overage_rates_bdt"])),
                             (usd, bdt, rpm, allow_ov, set(_EXPECTED_METRICS), set(_EXPECTED_METRICS), set(_EXPECTED_METRICS)))
            for m in _EXPECTED_METRICS:
                self.assertGreater(t["included_quotas"][m], 0.0)
                if plan != "free":
                    self.assertGreater(t["overage_rates_usd"][m], 0.0)
                    self.assertAlmostEqual(t["overage_rates_bdt"][m], t["overage_rates_usd"][m] * BDT_PER_USD, places=5)

    def test_key_lifecycle_salted_hash_verification_and_revocation(self) -> None:
        with BillingManager(":memory:") as bm:
            self.assertEqual(bm.create_tenant("t_dhaka_fin", name="Dhaka FinTech", plan="starter")["plan"], "starter")
            issued = bm.issue_key("t_dhaka_fin", label="prod-gateway")
            api_key = issued["api_key"]
            self.assertTrue(api_key.startswith(API_KEY_PREFIX))

            rows = bm._conn.execute("SELECT salt_hex, key_hash_hex, key_prefix FROM api_keys").fetchall()
            self.assertEqual((len(rows), len(rows[0]["salt_hex"]), len(rows[0]["key_hash_hex"])), (1, 32, 64))
            self.assertNotIn(api_key, "|".join(str(x) for x in tuple(rows[0])))
            ok = bm.verify_key(api_key)
            self.assertEqual((ok["valid"], ok["tenant_id"], ok["plan"]), (True, "t_dhaka_fin", "starter"))

            tampered = api_key[:-4] + ("0000" if not api_key.endswith("0000") else "1111")
            self.assertEqual((bm.verify_key(tampered)["valid"], bm.verify_key(tampered)["status_code"],
                              bm.verify_key("bad_prefix_123")["valid"], bm.verify_key(API_KEY_PREFIX + "f" * 48)["valid"]),
                             (False, 401, False, False))
            self.assertTrue(bm.revoke_key(issued["key_id"])["revoked"])
            after = bm.verify_key(api_key)
            self.assertEqual((after["valid"], after["reason"], after["status_code"]), (False, "revoked_key", 401))

    def test_sliding_window_429_rate_limit_and_recovery(self) -> None:
        with BillingManager(":memory:") as bm:
            bm.create_tenant("t_free_rpm", plan="free")
            key, t0 = bm.issue_key("t_free_rpm")["api_key"], 1_760_000_000.0
            for i in range(15):
                r = bm.authorize_request(key, "guard_scans", 1.0, now=t0 + i * 0.5, record=False)
                self.assertEqual((r["allowed"], r["status_code"]), (True, 200))
            blocked = bm.authorize_request(key, "guard_scans", 1.0, now=t0 + 10.0, record=False)
            self.assertEqual((blocked["allowed"], blocked["status_code"], blocked["error"]), (False, 429, "rate_limit_exceeded"))
            self.assertTrue(45.0 < blocked["retry_after_s"] <= 60.0)
            rec = bm.authorize_request(key, "guard_scans", 1.0, now=t0 + 60.5, record=False)
            self.assertEqual((rec["allowed"], rec["status_code"]), (True, 200))

    def test_monthly_quota_402_exceeded_and_spend_limit(self) -> None:
        with BillingManager(":memory:") as bm:
            bm.create_tenant("t_free_quota", plan="free")
            k_free, month = bm.issue_key("t_free_quota")["api_key"], "2026-12"
            self.assertTrue(bm.authorize_request(k_free, "ocr_pages", 50.0, month=month, record=True)["allowed"])
            over = bm.authorize_request(k_free, "ocr_pages", 1.0, month=month, record=True)
            self.assertEqual((over["allowed"], over["status_code"], over["error"], over["quota"]["quota_remaining"]),
                             (False, 402, "monthly_quota_exceeded", 0.0))

            bm.create_tenant("t_capped_paid", plan="starter", spend_limit_usd=50.0)
            cap = bm.authorize_request(bm.issue_key("t_capped_paid")["api_key"], "ocr_pages", 3000.0, month=month, record=True)
            self.assertEqual((cap["allowed"], cap["status_code"], cap["error"]), (False, 402, "spend_limit_exceeded"))

    def test_sqlite_wal_persistence_invoice_usd_bdt_margin_and_stripe_export(self) -> None:
        month = "2026-12"
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "billing.sqlite3"
            with BillingManager(db_file) as bm:
                self.assertEqual(bm.journal_mode, "wal")
                bm.create_tenant("t_pro_bank", name="Sonar Bank BD", plan="starter", stripe_customer_id="cus_sonar_bd_001")
                for idx, (met, val) in enumerate((("ocr_pages", 3000.0), ("asr_audio_sec", 46000.0), ("guard_scans", 5000.0),
                                                  ("tts_1k_chars", 400.0), ("sense_1k_tokens", 4000.0), ("doc_extractions", 1000.0)), 1):
                    bm.record_usage("t_pro_bank", met, val, month=month, request_id=f"req_{idx}")

            with BillingManager(db_file) as bm2:
                s = bm2.get_usage_summary("t_pro_bank", month=month)
                for k, exp, pl in (("base_fee_usd", 49.0, 4), ("base_fee_bdt", 5900.0, 2), ("overage_usd", 1.60, 6),
                                   ("overage_bdt", 192.0, 4), ("subtotal_usd", 50.60, 6), ("subtotal_bdt", 6092.0, 4)):
                    self.assertAlmostEqual(s[k], exp, places=pl)
                self.assertEqual((s["quota_remaining"]["ocr_pages"], s["quota_remaining"]["guard_scans"]), (0.0, 20000.0))
                self.assertGreater(s["cloud_baseline_usd"], s["subtotal_usd"])
                self.assertTrue(85.0 <= s["gross_margin_pct"] <= 99.0)
                strict_json_loads(json.dumps(s, ensure_ascii=False, allow_nan=False))

                events = bm2.export_stripe_meter_events("t_pro_bank", month=month, mark_exported=True)
                self.assertEqual((len(events), events[0]["object"], events[0]["event_name"],
                                  events[0]["payload"]["stripe_customer_id"], events[0]["payload"]["value"],
                                  events[0]["timestamp"].endswith("Z"), bm2.export_stripe_meter_events("t_pro_bank", unexported_only=True)),
                                 (6, "v2.billing.meter_event", "shobdo.ocr_pages", "cus_sonar_bd_001", "3000", True, []))

    def test_concurrent_sqlite_wal_usage_recording_and_input_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with BillingManager(Path(tmp) / "concurrent.sqlite3") as bm:
                bm.create_tenant("t_concurrent", plan="enterprise")
                errs: list[Exception] = []

                def _worker() -> None:
                    try:
                        for _ in range(15):
                            bm.record_usage("t_concurrent", "rag_queries", 2.0, month="2026-12")
                    except Exception as exc:
                        errs.append(exc)

                threads = [threading.Thread(target=_worker) for _ in range(4)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=10)
                self.assertEqual(errs, [])
                self.assertAlmostEqual(bm.get_usage_summary("t_concurrent", month="2026-12")["usage"]["rag_queries"]["used"], 120.0, places=6)
                for met, val in (("rag_queries", float("nan")), ("rag_queries", -1.0), ("unknown_metric", 1.0)):
                    with self.assertRaises(ValueError):
                        bm.record_usage("t_concurrent", met, val)


class TestDeployPlaybookAndVerticals(unittest.TestCase):
    def test_zero_em_dashes_and_no_latest_or_external_urls_in_owned_files(self) -> None:
        url_re = re.compile(r"https?://", re.IGNORECASE)
        for path in OWNED_FILES:
            self.assertTrue(path.is_file(), f"Missing {path}")
            txt = path.read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, txt, f"Em-dash in {path.relative_to(REPO_ROOT)}")
            self.assertNotIn(":" + "latest", txt.lower())
            if path.suffix in (".yaml", ".yml", ".json"):
                self.assertIsNone(url_re.search(txt))

    def test_k8s_and_helm_manifests_structure_and_security_contract(self) -> None:
        dep = (REPO_ROOT / "deploy" / "k8s" / "deployment.yaml").read_text(encoding="utf-8")
        _assert_yaml(dep, "deploy/k8s/deployment.yaml")
        for tok in ("kind: Deployment", "containerPort: 8080", "/v1/health", "/v1/metrics?format=prometheus",
                    'prometheus.io/scrape: "true"', "runAsNonRoot: true", "runAsUser: 10001", "readOnlyRootFilesystem: true",
                    "allowPrivilegeEscalation: false", "OMP_NUM_THREADS", "readOnly: true", "shobdo:1.0.0-onnx"):
            self.assertIn(tok, dep)

        svc = (REPO_ROOT / "deploy" / "k8s" / "service-hpa.yaml").read_text(encoding="utf-8")
        self.assertEqual(len(_assert_yaml(svc, "deploy/k8s/service-hpa.yaml")), 2)
        for tok in ("kind: Service", "kind: HorizontalPodAutoscaler", "apiVersion: autoscaling/v2", "targetPort: 8080",
                    "minReplicas: 2", "maxReplicas: 20", "/v1/metrics?format=prometheus"):
            self.assertIn(tok, svc)

        chart = (REPO_ROOT / "deploy" / "helm" / "shobdo" / "Chart.yaml").read_text(encoding="utf-8")
        _assert_yaml(chart, "deploy/helm/shobdo/Chart.yaml")
        self.assertTrue("apiVersion: v2" in chart and "name: shobdo" in chart)

        vals = (REPO_ROOT / "deploy" / "helm" / "shobdo" / "values.yaml").read_text(encoding="utf-8")
        _assert_yaml(vals, "deploy/helm/shobdo/values.yaml")
        for tok in ('tag: "1.0.0-onnx"', "/v1/health", "/v1/metrics?format=prometheus", 'OMP_NUM_THREADS: "1"', "billing:"):
            self.assertIn(tok, vals)

    def test_grafana_dashboard_json_valid_and_covers_all_required_signals(self) -> None:
        raw = (REPO_ROOT / "deploy" / "grafana" / "shobdo-dashboard.json").read_text(encoding="utf-8")
        self.assertNotIn(EM_DASH, raw)
        dash = strict_json_loads(raw)
        self.assertEqual(dash["uid"], "shobdo-enterprise-v1")
        panels = dash.get("panels", [])
        self.assertGreaterEqual(len(panels), 8)
        expr_blob = "\n".join(str(t.get("expr", "")) for p in panels for t in p.get("targets", []))
        for req in ("shobdo_http_requests_total", "shobdo_http_request_duration_ms", 'quantile="0.95"',
                    "shobdo_http_errors_total", "shobdo_http_responses_total", "shobdo_billing_usage_units_total", "402", "429"):
            self.assertIn(req, expr_blob)

    def test_commercial_playbook_completeness(self) -> None:
        pb = (REPO_ROOT / "docs" / "COMMERCIAL_PLAYBOOK.md").read_text(encoding="utf-8")
        self.assertNotIn(EM_DASH, pb)
        for req in ("Apache-2.0", "$49", "5,900 BDT", "$299", "35,900 BDT", "$1,999", "239,900 BDT", "85%", "95%",
                    "OpenAI Whisper", "ElevenLabs", "Google Cloud Vision", "GPT-4o", "bKash", "Sylhet", *_EXPECTED_METRICS):
            self.assertIn(req, pb)

    def test_all_three_vertical_demos_compile_and_dry_run_strict_finite_json(self) -> None:
        for script in VERTICAL_SCRIPTS:
            py_compile.compile(str(script), doraise=True)
            proc = subprocess.run([sys.executable, str(script), "--dry-run"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertNotIn(EM_DASH, proc.stdout)
            p = strict_json_loads(proc.stdout)
            self.assertTrue(p["dry_run"] and p["passed"] and p["latency_ms"]["total"] > 0.0 and math.isfinite(p["billing_meter"]["subtotal_usd"]))
            if script.name == "bd_fintech_kyc_pipeline.py":
                self.assertEqual((p["kyc_verified"], p["oversize_image_blocked"], p["loop_attack_blocked"],
                                  p["extracted_fields"]["arithmetic_reconciled"], p["guard_report"]["pii_redacted_count"]),
                                 (True, True, True, True, 2))
            elif script.name == "bangla_call_center_copilot.py":
                self.assertEqual((p["pulse"]["barge_in_verified"], p["ear"]["routed_sense_mode"], p["sense"]["region_ema_top"],
                                  p["guard"]["pii_masked"], p["voice"]["sample_rate_hz"]), (True, "<dialect>", "Sylhet", True, 24000))
                self.assertGreater(p["voice"]["wav_bytes"], 44)
            elif script.name == "offline_bangla_rag_assistant.py":
                self.assertEqual((p["injection_blocked"], p["pii_redacted_total"], p["queries_tested"],
                                  p["retrieval_results"][0]["top_doc_id"], p["retrieval_results"][1]["top_doc_id"]),
                                 (True, 2, 3, "SOP-KYC-01", "SOP-LOAN-02"))


if __name__ == "__main__":
    unittest.main()
