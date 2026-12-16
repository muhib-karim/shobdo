"""Security, supply-chain integrity, XSS escaping, manifest v2, and binary-size invariants."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_html_pages_enforce_csp_and_sri_on_external_scripts():
    for html in sorted((REPO_ROOT / "web").glob("*.html")):
        if html.name == "404.html":
            continue
        txt = html.read_text(encoding="utf-8")
        assert 'http-equiv="Content-Security-Policy"' in txt, f"Missing CSP meta tag in {html.name}"
        for m in re.finditer(r'<script\b[^>]*src="https://[^"]+"[^>]*>', txt):
            tag = m.group(0)
            assert 'integrity="sha384-' in tag, f"External script missing SHA-384 SRI in {html.name}: {tag}"
            assert 'crossorigin="anonymous"' in tag, f"External script missing crossorigin in {html.name}: {tag}"


def test_shared_js_xss_escaping_sha256_and_zero_ram_spike():
    shared_src = (REPO_ROOT / "web" / "src" / "shared.js").read_text(encoding="utf-8")
    assert "resp.arrayBuffer()).byteLength" not in shared_src, "inspectModelCache still calls .arrayBuffer() to count bytes"
    assert not re.search(r"catch\s*\([^)]*\)\s*\{\s*\}", shared_src), "Found bare silent catch in web/src/shared.js"

    node_code = (
        "import { esc, svgEl, verifySha256Hex } from './web/src/shared.js';\n"
        "if (esc(\"a'b\\\"<>&\") !== 'a&#39;b&quot;&lt;&gt;&amp;') process.exit(2);\n"
        "const el = svgEl('text', { title: '\" onclick=\"alert(1)' }, 'ok');\n"
        "if (el.includes('\" onclick=\"')) process.exit(3);\n"
        "const buf = new TextEncoder().encode('shobdo').buffer;\n"
        "const goodHex = '4d12f1a71f72b5e6318cc4853b31df91c7c1cf5c82807a32200a5875f8026f37';\n"
        "const crypto = globalThis.crypto;\n"
        "const h = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', buf))).map(b=>b.toString(16).padStart(2,'0')).join('');\n"
        "await verifySha256Hex(buf, h);\n"
        "let threw = false;\n"
        "try { await verifySha256Hex(buf, '0'.repeat(64)); } catch (e) { threw = String(e.message).includes('ERR_HASH_MISMATCH'); }\n"
        "if (!threw) process.exit(4);\n"
        "console.log('SHARED_SEC_OK');\n"
    )
    res = subprocess.run(["node", "--input-type=module", "-e", node_code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert res.returncode == 0, f"shared.js security check failed: {res.stderr}"
    assert "SHARED_SEC_OK" in res.stdout


def test_manifest_v2_schema_size_caps_and_exact_sha256_sync():
    mp = REPO_ROOT / "web" / "models" / "manifest.v2.json"
    assert mp.is_file(), "Missing web/models/manifest.v2.json"
    assert mp.stat().st_size < 36_000, "manifest.v2.json unexpectedly large"  # expanded to 10 families
    m = json.loads(mp.read_text(encoding="utf-8"))
    assert m["schema_version"] == 2
    assert "voice" in m["families"] and "sense" in m["families"]

    seen = 0
    for fam in m["families"].values():
        for variant in fam.values():
            for f in variant["files"]:
                seen += 1
                assert 0 < int(f["bytes"]) < 30_000_000, f"File exceeds 30MB cap: {f}"
                assert re.fullmatch(r"[0-9a-f]{64}", f["sha256"]), f"Invalid SHA-256 in manifest: {f}"
                assert f["release_url"].startswith("https://github.com/muhib-karim/shobdo/releases/download/")
                local = REPO_ROOT / "web" / "models" / f["filename"]
                if local.is_file():
                    actual = hashlib.sha256(local.read_bytes()).hexdigest()
                    assert actual == f["sha256"], f"SHA mismatch for {f['filename']}: {actual} != {f['sha256']}"
                    assert local.stat().st_size == f["bytes"]
    assert seen >= 8


def test_bundler_hard_asserts_30mb_cap_and_pages_caps_400mb():
    from scripts.export_rambler_bundle import MAX_EDGE_FILE_BYTES, export_bundle

    assert MAX_EDGE_FILE_BYTES == 30_000_000
    with tempfile.TemporaryDirectory() as tmp:
        d, out = Path(tmp) / "m", Path(tmp) / "out"
        d.mkdir()
        (d / "shobdo-sense-encoder-int8.onnx").write_bytes(b"0" * 16)
        # Sparse oversized file (30,000,001 bytes)
        with (d / "shobdo-sense-decoder-int8.onnx").open("wb") as fh:
            fh.seek(30_000_000)
            fh.write(b"\0")
        (d / "shobdo-sense-tokenizer.json").write_text("{}", encoding="utf-8")
        (d / "shobdo-sense-meta.json").write_text("{}", encoding="utf-8")
        try:
            export_bundle(d, out, release_tag="v0.3.0")
            raise AssertionError("export_bundle must reject files >= 30,000,000 bytes")
        except ValueError as exc:
            assert "30,000,000" in str(exc) or "30000000" in str(exc) or "30 MB" in str(exc)

    pages_yml = (REPO_ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    assert "400000000" in pages_yml or "400_000_000" in pages_yml
    assert "30000000" in pages_yml or "30_000_000" in pages_yml


def test_all_torch_loads_require_weights_only():
    scan_dirs = [p for p in REPO_ROOT.iterdir() if p.is_dir() and (p.name.startswith("shobdo") or p.name == "scripts")]
    bad: list[str] = []
    for d in scan_dirs:
        for py in sorted(d.rglob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if isinstance(node.func, ast.Attribute) and node.func.attr == "load" and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                    kw_names = {kw.arg for kw in node.keywords}
                    if "weights_only" not in kw_names:
                        bad.append(f"{py.relative_to(REPO_ROOT)}:{node.lineno}")
    assert bad == [], f"Unsafe torch.load() missing weights_only=: {bad}"
