# Copyright 2026 Muhib Karim and Shobdo Contributors
# Licensed under the Apache License, Version 2.0

"""Tests for enterprise billing, Kubernetes/Helm/Grafana deploy kit, commercial playbook, and vertical demos."""

from __future__ import annotations

import json
import math
from pathlib import Path
import py_compile
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo.billing import (  # noqa: E402
    API_KEY_PREFIX,
    BDT_PER_USD,
    BillingManager,
    PLAN_TIERS,
    USAGE_METRICS,
)

_EM_DASH = "\u2014"
_EXPECTED_METRICS: tuple[str, ...] = (
    "asr_audio_sec",
    "tts_1k_chars",
    "ocr_pages",
    "sense_1k_tokens",
    "embed_1k_tokens",
    "guard_scans",
    "rag_queries",
    "doc_extractions",
)

OWNED_FILES: tuple[Path, ...] = (
    REPO_ROOT / "shobdo" / "billing.py",
    REPO_ROOT / "deploy" / "k8s" / "deployment.yaml",
    REPO_ROOT / "deploy" / "k8s" / "service-hpa.yaml",
    REPO_ROOT / "deploy" / "helm" / "shobdo" / "Chart.yaml",
    REPO_ROOT / "deploy" / "helm" / "shobdo" / "values.yaml",
    REPO_ROOT / "deploy" / "grafana" / "shobdo-dashboard.json",
    REPO_ROOT / "docs" / "COMMERCIAL_PLAYBOOK.md",
    REPO_ROOT / "examples" / "verticals" / "bd_fintech_kyc_pipeline.py",
    REPO_ROOT / "examples" / "verticals" / "bangla_call_center_copilot.py",
    REPO_ROOT / "examples" / "verticals" / "offline_bangla_rag_assistant.py",
    REPO_ROOT / "tests" / "test_billing_and_verticals.py",
)

VERTICAL_SCRIPTS: tuple[Path, ...] = (
    REPO_ROOT / "examples" / "verticals" / "bd_fintech_kyc_pipeline.py",
    REPO_ROOT / "examples" / "verticals" / "bangla_call_center_copilot.py",
    REPO_ROOT / "examples" / "verticals" / "offline_bangla_rag_assistant.py",
)

_URL_RE = re.compile(r"https?://", re.IGNORECASE)


def _strict_json_loads(raw: str) -> dict:
    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant rejected: {token!r}")

    data = json.loads(raw, parse_constant=_reject_constant)
    if not isinstance(data, dict):
        raise AssertionError(f"Expected JSON object, got {type(data).__name__}")
    return data


def _assert_lightweight_yaml_structure(text: str, filename: str) -> list[str]:
    """Validate YAML formatting and indentation using pure Python stdlib (no PyYAML required)."""
    assert "\t" not in text, f"Forbidden tab indentation in {filename}"
    docs = [doc for doc in re.split(r"(?m)^---\s*$", text) if doc.strip()]
    assert docs, f"No YAML document content in {filename}"
    for doc in docs:
        has_kv = False
        for lineno, raw_line in enumerate(doc.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(raw_line) - len(raw_line.lstrip(" "))
            assert indent % 2 == 0, f"Odd YAML indentation at {filename}:{lineno}: {raw_line!r}"
            if stripped.startswith("- "):
                continue
            assert ":" in stripped, f"Expected key: value mapping at {filename}:{lineno}: {raw_line!r}"
            has_kv = True
        assert has_kv, f"YAML document in {filename} contains no key/value pairs"
    return docs


class TestEnterpriseBilling(unittest.TestCase):
    def test_plan_tiers_cover_all_plans_currencies_and_modalities(self) -> None:
        self.assertEqual(set(PLAN_TIERS.keys()), {"free", "starter", "pro", "enterprise"})
        self.assertEqual(USAGE_METRICS, _EXPECTED_METRICS)

        expected = {
            "free": (0.0, 0.0, 15, False),
            "starter": (49.0, 5900.0, 120, True),
            "pro": (299.0, 35900.0, 600, True),
            "enterprise": (1999.0, 239900.0, 3000, True),
        }
        for plan, (usd, bdt, rpm, allow_ov) in expected.items():
            tier = PLAN_TIERS[plan]
            self.assertEqual(tier["monthly_usd"], usd)
            self.assertEqual(tier["monthly_bdt"], bdt)
            self.assertEqual(tier["rpm_limit"], rpm)
            self.assertEqual(tier["allow_overage"], allow_ov)
            self.assertEqual(set(tier["included_quotas"].keys()), set(_EXPECTED_METRICS))
            self.assertEqual(set(tier["overage_rates_usd"].keys()), set(_EXPECTED_METRICS))
            self.assertEqual(set(tier["overage_rates_bdt"].keys()), set(_EXPECTED_METRICS))
            for m in _EXPECTED_METRICS:
                self.assertGreater(tier["included_quotas"][m], 0.0)
                if plan != "free":
                    self.assertGreater(tier["overage_rates_usd"][m], 0.0)
                    self.assertAlmostEqual(
                        tier["overage_rates_bdt"][m],
                        tier["overage_rates_usd"][m] * BDT_PER_USD,
                        places=5,
                    )

    def test_key_lifecycle_salted_hash_verification_and_revocation(self) -> None:
        with BillingManager(":memory:") as bm:
            tenant = bm.create_tenant("t_dhaka_fin", name="Dhaka FinTech", plan="starter")
            self.assertEqual(tenant["plan"], "starter")

            issued = bm.issue_key("t_dhaka_fin", label="prod-gateway")
            api_key = issued["api_key"]
            self.assertTrue(api_key.startswith(API_KEY_PREFIX))

            # Verify plaintext key is never stored in SQLite
            rows = bm._conn.execute("SELECT salt_hex, key_hash_hex, key_prefix FROM api_keys").fetchall()
            self.assertEqual(len(rows), 1)
            row_blob = "|".join(str(x) for x in tuple(rows[0]))
            self.assertNotIn(api_key, row_blob)
            self.assertEqual(len(rows[0]["salt_hex"]), 32)
            self.assertEqual(len(rows[0]["key_hash_hex"]), 64)

            ok = bm.verify_key(api_key)
            self.assertTrue(ok["valid"])
            self.assertEqual(ok["tenant_id"], "t_dhaka_fin")
            self.assertEqual(ok["plan"], "starter")

            # Reject wrong secret with same prefix, bad format, and unknown keys
            tampered = api_key[:-4] + ("0000" if not api_key.endswith("0000") else "1111")
            self.assertFalse(bm.verify_key(tampered)["valid"])
            self.assertEqual(bm.verify_key(tampered)["status_code"], 401)
            self.assertFalse(bm.verify_key("bad_prefix_123")["valid"])
            self.assertFalse(bm.verify_key(API_KEY_PREFIX + "f" * 48)["valid"])

            # Revoke key and confirm immediate rejection
            rev = bm.revoke_key(issued["key_id"])
            self.assertTrue(rev["revoked"])
            after_rev = bm.verify_key(api_key)
            self.assertFalse(after_rev["valid"])
            self.assertEqual(after_rev["reason"], "revoked_key")
            self.assertEqual(after_rev["status_code"], 401)

    def test_sliding_window_429_rate_limit_and_recovery(self) -> None:
        with BillingManager(":memory:") as bm:
            bm.create_tenant("t_free_rpm", plan="free")
            issued = bm.issue_key("t_free_rpm")
            t0 = 1_760_000_000.0

            # Free tier allows 15 RPM
            for i in range(15):
                res = bm.authorize_request(
                    issued["api_key"],
                    "guard_scans",
                    1.0,
                    now=t0 + (i * 0.5),
                    record=False,
                )
                self.assertTrue(res["allowed"], f"Request {i} should succeed")
                self.assertEqual(res["status_code"], 200)

            # 16th request inside 60s window must fail with HTTP 429 and retry_after_s
            blocked = bm.authorize_request(
                issued["api_key"],
                "guard_scans",
                1.0,
                now=t0 + 10.0,
                record=False,
            )
            self.assertFalse(blocked["allowed"])
            self.assertEqual(blocked["status_code"], 429)
            self.assertEqual(blocked["error"], "rate_limit_exceeded")
            self.assertGreater(blocked["retry_after_s"], 45.0)
            self.assertLessEqual(blocked["retry_after_s"], 60.0)

            # Once the oldest event (at t0) ages past 60s, a new slot opens
            recovered = bm.authorize_request(
                issued["api_key"],
                "guard_scans",
                1.0,
                now=t0 + 60.5,
                record=False,
            )
            self.assertTrue(recovered["allowed"])
            self.assertEqual(recovered["status_code"], 200)

    def test_monthly_quota_402_exceeded_and_spend_limit(self) -> None:
        with BillingManager(":memory:") as bm:
            bm.create_tenant("t_free_quota", plan="free")
            k_free = bm.issue_key("t_free_quota")["api_key"]
            month = "2026-12"

            # Free tier includes 50 ocr_pages and disallows overage
            ok = bm.authorize_request(k_free, "ocr_pages", 50.0, month=month, record=True)
            self.assertTrue(ok["allowed"])

            over = bm.authorize_request(k_free, "ocr_pages", 1.0, month=month, record=True)
            self.assertFalse(over["allowed"])
            self.assertEqual(over["status_code"], 402)
            self.assertEqual(over["error"], "monthly_quota_exceeded")
            self.assertEqual(over["quota"]["quota_remaining"], 0.0)

            # Paid starter tenant with spend_limit_usd also enforces 402 when limit breached
            bm.create_tenant("t_capped_paid", plan="starter", spend_limit_usd=50.0)
            k_paid = bm.issue_key("t_capped_paid")["api_key"]
            # Starter includes 2000 ocr_pages; 3000 pages = 1000 overage * $0.0012 = $1.20 -> $50.20 > $50.00
            cap_hit = bm.authorize_request(k_paid, "ocr_pages", 3000.0, month=month, record=True)
            self.assertFalse(cap_hit["allowed"])
            self.assertEqual(cap_hit["status_code"], 402)
            self.assertEqual(cap_hit["error"], "spend_limit_exceeded")

    def test_sqlite_wal_persistence_invoice_usd_bdt_margin_and_stripe_export(self) -> None:
        month = "2026-12"
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "billing.sqlite3"
            with BillingManager(db_file) as bm:
                self.assertEqual(bm.journal_mode, "wal")
                bm.create_tenant(
                    "t_pro_bank",
                    name="Sonar Bank BD",
                    plan="starter",
                    stripe_customer_id="cus_sonar_bd_001",
                )
                # Starter: $49 / 5,900 BDT. Included ocr_pages=2000, asr_audio_sec=36000.
                # Record 3,000 ocr_pages (1,000 overage * $0.0012 = $1.20 / 144 BDT)
                # Record 46,000 asr_audio_sec (10,000 overage * $0.00004 = $0.40 / 48 BDT)
                # Also record within-quota tts/sense/guard/doc usage for realistic cloud baseline comparison
                bm.record_usage("t_pro_bank", "ocr_pages", 3000.0, month=month, request_id="req_1")
                bm.record_usage("t_pro_bank", "asr_audio_sec", 46000.0, month=month, request_id="req_2")
                bm.record_usage("t_pro_bank", "guard_scans", 5000.0, month=month, request_id="req_3")
                bm.record_usage("t_pro_bank", "tts_1k_chars", 400.0, month=month, request_id="req_4")
                bm.record_usage("t_pro_bank", "sense_1k_tokens", 4000.0, month=month, request_id="req_5")
                bm.record_usage("t_pro_bank", "doc_extractions", 1000.0, month=month, request_id="req_6")

            # Reopen SQLite WAL database from disk to confirm durability
            with BillingManager(db_file) as bm2:
                summary = bm2.get_usage_summary("t_pro_bank", month=month)
                self.assertAlmostEqual(summary["base_fee_usd"], 49.0, places=4)
                self.assertAlmostEqual(summary["base_fee_bdt"], 5900.0, places=2)
                self.assertAlmostEqual(summary["overage_usd"], 1.60, places=6)
                self.assertAlmostEqual(summary["overage_bdt"], 192.0, places=4)
                self.assertAlmostEqual(summary["subtotal_usd"], 50.60, places=6)
                self.assertAlmostEqual(summary["subtotal_bdt"], 6092.0, places=4)
                self.assertEqual(summary["quota_remaining"]["ocr_pages"], 0.0)
                self.assertEqual(summary["quota_remaining"]["guard_scans"], 20000.0)
                self.assertGreater(summary["cloud_baseline_usd"], summary["subtotal_usd"])
                self.assertGreaterEqual(summary["gross_margin_pct"], 85.0)
                self.assertLessEqual(summary["gross_margin_pct"], 99.0)

                # Verify strict finite JSON serialization of summary
                _strict_json_loads(json.dumps(summary, ensure_ascii=False, allow_nan=False))

                # Stripe v2 Billing Meter Event export
                events = bm2.export_stripe_meter_events("t_pro_bank", month=month, mark_exported=True)
                self.assertEqual(len(events), 6)
                self.assertEqual(events[0]["object"], "v2.billing.meter_event")
                self.assertEqual(events[0]["event_name"], "shobdo.ocr_pages")
                self.assertEqual(events[0]["payload"]["stripe_customer_id"], "cus_sonar_bd_001")
                self.assertEqual(events[0]["payload"]["value"], "3000")
                self.assertTrue(events[0]["timestamp"].endswith("Z"))

                # Subsequent unexported_only query returns empty after mark_exported=True
                remaining_events = bm2.export_stripe_meter_events("t_pro_bank", unexported_only=True)
                self.assertEqual(remaining_events, [])

    def test_concurrent_sqlite_wal_usage_recording_and_input_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "concurrent.sqlite3"
            with BillingManager(db_file) as bm:
                bm.create_tenant("t_concurrent", plan="enterprise")
                errs: list[Exception] = []

                def _worker() -> None:
                    try:
                        for _ in range(15):
                            bm.record_usage("t_concurrent", "rag_queries", 2.0, month="2026-12")
                    except Exception as exc:  # pragma: no cover
                        errs.append(exc)

                threads = [threading.Thread(target=_worker) for _ in range(4)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=10)
                self.assertEqual(errs, [])
                summary = bm.get_usage_summary("t_concurrent", month="2026-12")
                self.assertAlmostEqual(summary["usage"]["rag_queries"]["used"], 120.0, places=6)

                with self.assertRaises(ValueError):
                    bm.record_usage("t_concurrent", "rag_queries", float("nan"))
                with self.assertRaises(ValueError):
                    bm.record_usage("t_concurrent", "rag_queries", -1.0)
                with self.assertRaises(ValueError):
                    bm.record_usage("t_concurrent", "unknown_metric", 1.0)


class TestDeployPlaybookAndVerticals(unittest.TestCase):
    def test_zero_em_dashes_and_no_latest_or_external_urls_in_owned_files(self) -> None:
        for path in OWNED_FILES:
            self.assertTrue(path.is_file(), f"Missing owned file: {path}")
            content = path.read_text(encoding="utf-8")
            rel = path.relative_to(REPO_ROOT)
            self.assertNotIn(_EM_DASH, content, f"Forbidden em-dash found in {rel}")
            self.assertNotIn(":" + "latest", content.lower(), f"Forbidden unpinned image tag in {rel}")
            if path.suffix in (".yaml", ".yml", ".json"):
                self.assertIsNone(_URL_RE.search(content), f"Unexpected external URL in {rel}")

    def test_k8s_and_helm_manifests_structure_and_security_contract(self) -> None:
        dep_text = (REPO_ROOT / "deploy" / "k8s" / "deployment.yaml").read_text(encoding="utf-8")
        _assert_lightweight_yaml_structure(dep_text, "deploy/k8s/deployment.yaml")
        for token in (
            "kind: Deployment",
            "containerPort: 8080",
            "/v1/health",
            "/v1/metrics?format=prometheus",
            'prometheus.io/scrape: "true"',
            "runAsNonRoot: true",
            "runAsUser: 10001",
            "readOnlyRootFilesystem: true",
            "allowPrivilegeEscalation: false",
            "OMP_NUM_THREADS",
            "readOnly: true",
            "shobdo:1.0.0-onnx",
        ):
            self.assertIn(token, dep_text, f"deployment.yaml missing {token!r}")

        svc_hpa_text = (REPO_ROOT / "deploy" / "k8s" / "service-hpa.yaml").read_text(encoding="utf-8")
        docs = _assert_lightweight_yaml_structure(svc_hpa_text, "deploy/k8s/service-hpa.yaml")
        self.assertEqual(len(docs), 2, "service-hpa.yaml must contain Service and HorizontalPodAutoscaler documents")
        for token in (
            "kind: Service",
            "kind: HorizontalPodAutoscaler",
            "apiVersion: autoscaling/v2",
            "targetPort: 8080",
            "minReplicas: 2",
            "maxReplicas: 20",
            "/v1/metrics?format=prometheus",
        ):
            self.assertIn(token, svc_hpa_text, f"service-hpa.yaml missing {token!r}")

        chart_text = (REPO_ROOT / "deploy" / "helm" / "shobdo" / "Chart.yaml").read_text(encoding="utf-8")
        _assert_lightweight_yaml_structure(chart_text, "deploy/helm/shobdo/Chart.yaml")
        self.assertIn("apiVersion: v2", chart_text)
        self.assertIn("name: shobdo", chart_text)

        values_text = (REPO_ROOT / "deploy" / "helm" / "shobdo" / "values.yaml").read_text(encoding="utf-8")
        _assert_lightweight_yaml_structure(values_text, "deploy/helm/shobdo/values.yaml")
        for token in ("tag: \"1.0.0-onnx\"", "/v1/health", "/v1/metrics?format=prometheus", "OMP_NUM_THREADS: \"1\"", "billing:"):
            self.assertIn(token, values_text, f"values.yaml missing {token!r}")

    def test_grafana_dashboard_json_valid_and_covers_all_required_signals(self) -> None:
        dash_path = REPO_ROOT / "deploy" / "grafana" / "shobdo-dashboard.json"
        raw = dash_path.read_text(encoding="utf-8")
        self.assertNotIn(_EM_DASH, raw)
        dash = _strict_json_loads(raw)
        self.assertEqual(dash["uid"], "shobdo-enterprise-v1")
        panels = dash.get("panels", [])
        self.assertGreaterEqual(len(panels), 8)

        expr_blob = "\n".join(
            str(target.get("expr", ""))
            for panel in panels
            for target in panel.get("targets", [])
        )
        for required_metric in (
            "shobdo_http_requests_total",
            "shobdo_http_request_duration_ms",
            'quantile="0.95"',
            "shobdo_http_errors_total",
            "shobdo_http_responses_total",
            "shobdo_billing_usage_units_total",
            "402",
            "429",
        ):
            self.assertIn(required_metric, expr_blob, f"Grafana dashboard missing query coverage for {required_metric!r}")

    def test_commercial_playbook_completeness(self) -> None:
        playbook = (REPO_ROOT / "docs" / "COMMERCIAL_PLAYBOOK.md").read_text(encoding="utf-8")
        self.assertNotIn(_EM_DASH, playbook)
        for required in (
            "Apache-2.0",
            "$49",
            "5,900 BDT",
            "$299",
            "35,900 BDT",
            "$1,999",
            "239,900 BDT",
            "85%",
            "95%",
            "OpenAI Whisper",
            "ElevenLabs",
            "Google Cloud Vision",
            "GPT-4o",
            "bKash",
            "Sylhet",
            *_EXPECTED_METRICS,
        ):
            self.assertIn(required, playbook, f"COMMERCIAL_PLAYBOOK.md missing {required!r}")

    def test_all_three_vertical_demos_compile_and_dry_run_strict_finite_json(self) -> None:
        for script in VERTICAL_SCRIPTS:
            py_compile.compile(str(script), doraise=True)
            proc = subprocess.run(
                [sys.executable, str(script), "--dry-run"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{script.name} --dry-run failed: stderr={proc.stderr!r}")
            self.assertNotIn(_EM_DASH, proc.stdout, f"Em-dash found in stdout of {script.name}")
            payload = _strict_json_loads(proc.stdout)
            self.assertTrue(payload["dry_run"], f"{script.name} dry_run flag must be True")
            self.assertTrue(payload["passed"], f"{script.name} passed must be True")
            self.assertGreater(payload["latency_ms"]["total"], 0.0)
            self.assertTrue(math.isfinite(payload["billing_meter"]["subtotal_usd"]))

            if script.name == "bd_fintech_kyc_pipeline.py":
                self.assertTrue(payload["kyc_verified"])
                self.assertTrue(payload["oversize_image_blocked"])
                self.assertTrue(payload["loop_attack_blocked"])
                self.assertTrue(payload["extracted_fields"]["arithmetic_reconciled"])
                self.assertEqual(payload["guard_report"]["pii_redacted_count"], 2)
            elif script.name == "bangla_call_center_copilot.py":
                self.assertTrue(payload["pulse"]["barge_in_verified"])
                self.assertEqual(payload["ear"]["routed_sense_mode"], "<dialect>")
                self.assertEqual(payload["sense"]["region_ema_top"], "Sylhet")
                self.assertTrue(payload["guard"]["pii_masked"])
                self.assertEqual(payload["voice"]["sample_rate_hz"], 24000)
                self.assertGreater(payload["voice"]["wav_bytes"], 44)
            elif script.name == "offline_bangla_rag_assistant.py":
                self.assertTrue(payload["injection_blocked"])
                self.assertEqual(payload["pii_redacted_total"], 2)
                self.assertEqual(payload["queries_tested"], 3)
                self.assertEqual(payload["retrieval_results"][0]["top_doc_id"], "SOP-KYC-01")
                self.assertEqual(payload["retrieval_results"][1]["top_doc_id"], "SOP-LOAN-02")


if __name__ == "__main__":
    unittest.main()
