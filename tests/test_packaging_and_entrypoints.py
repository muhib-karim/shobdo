"""Tests for `GET /docs` offline API explorer and PyPI/npm packaging & CLI entrypoint verification."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import threading
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestApiDocsExplorerAndPackaging(unittest.TestCase):
    def test_api_docs_html_zero_cdn_zero_innerhtml_and_live_route(self) -> None:
        from shobdo.api_docs_html import API_DOCS_CSP, render_api_docs_html
        from shobdo.server import ShobdoBackend, create_server

        html_doc = render_api_docs_html()
        self.assertIn("Shobdo Local Inference API Explorer", html_doc)
        self.assertIn("/v1/openapi.json", html_doc)
        self.assertNotIn("innerHTML", html_doc)
        self.assertNotIn("outerHTML", html_doc)
        self.assertNotIn("https://cdn.", html_doc)
        self.assertNotIn("http://", html_doc)
        self.assertNotIn("\u2014", html_doc)

        srv = create_server(host="127.0.0.1", port=0, backend=ShobdoBackend())
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/docs")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("text/html", resp.getheader("Content-Type", ""))
            self.assertEqual(resp.getheader("Content-Security-Policy"), API_DOCS_CSP)
            self.assertEqual(resp.getheader("X-Content-Type-Options"), "nosniff")
            self.assertEqual(body, html_doc)

            # Verify /docs is tracked in ServerMetrics and listed in /v1/openapi.json
            conn.request("GET", "/v1/metrics")
            mresp = conn.getresponse()
            metrics = json.loads(mresp.read().decode("utf-8"))
            self.assertIn("/docs", metrics["endpoints"])
            self.assertEqual(metrics["endpoints"]["/docs"]["requests"], 1)

            conn.request("GET", "/v1/openapi.json")
            sresp = conn.getresponse()
            spec = json.loads(sresp.read().decode("utf-8"))
            self.assertIn("/docs", spec["paths"])
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)

    def test_verify_packaging_and_cli_entrypoints_smoke(self) -> None:
        from scripts.verify_packaging import verify_packaging

        report = verify_packaging(REPO_ROOT, run_help_smoke=True)
        self.assertTrue(report["ok"], f"Packaging errors: {report['errors']}")
        self.assertGreaterEqual(len(report["packages"]), 8)
        self.assertGreaterEqual(len(report["package_data_files"]), 3)
        self.assertGreaterEqual(len(report["console_scripts"]), 7)
        for cli in ("shobdo", "shobdo-phonology", "shobdo-voice", "shobdo-sense", "shobdo-ear", "shobdo-read", "shobdo-bench"):
            self.assertIn(cli, report["console_scripts"])


if __name__ == "__main__":
    unittest.main()
