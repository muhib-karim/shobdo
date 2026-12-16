"""Integrity tests for Studio Pro v2 web assets, Service Worker precache, manifest.v2.json SHA-256, and MV3 extensions."""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests._helpers import MODELS_DIR, WEB_DIR, run_node_check, run_node_json, sha256_file  # noqa: E402

SAMPLES_DIR = WEB_DIR / "assets" / "samples"
EXTENSIONS_DIR = REPO_ROOT / "extensions"
MAX_EDGE_MODEL_BYTES = 30_000_000


class _AssetAttrParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.refs: list[tuple[str, str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for attr, val in attrs:
            if attr in ("href", "src") and val:
                self.refs.append((tag, attr, val.strip()))


def _is_external_or_virtual(ref: str) -> bool:
    return not ref or ref.startswith(("#", "http://", "https://", "mailto:", "tel:", "data:", "blob:", "javascript:")) or "${" in ref


class TestWebAssetsIntegrity(unittest.TestCase):
    def test_all_relative_html_src_and_href_resolve_inside_web(self) -> None:
        html_pages = sorted(list(WEB_DIR.glob("*.html")) + list((WEB_DIR / "apps").rglob("*.html")))
        expected = {WEB_DIR / p for p in ("index.html", "inside.html", "benchmarks.html", "docs.html",
                                          "apps/a11y-reader.html", "apps/dialect-translator.html",
                                          "apps/ime-sandbox.html", "apps/narrator.html", "apps/voice-typing.html")}
        self.assertTrue(expected.issubset(set(html_pages)))
        web_root, checked = WEB_DIR.resolve(), 0
        for page in html_pages:
            parser = _AssetAttrParser()
            parser.feed(page.read_text(encoding="utf-8"))
            for tag, attr, raw_ref in parser.refs:
                if _is_external_or_virtual(raw_ref):
                    continue
                clean = raw_ref.split("#", 1)[0].split("?", 1)[0]
                if not clean:
                    continue
                resolved = (page.parent / clean).resolve()
                resolved.relative_to(web_root)
                target = (resolved / "index.html") if clean.endswith("/") else resolved
                self.assertTrue(target.is_file(), f"Broken {tag}[{attr}]={raw_ref!r} in {page.name}")
                checked += 1
        self.assertGreaterEqual(checked, 40)

    def test_sw_precache_entries_all_exist_and_cover_web_sources(self) -> None:
        sw_text = (WEB_DIR / "sw.js").read_text(encoding="utf-8")
        m = re.search(r"const\s+PRECACHE_URLS\s*=\s*\[(.*?)\];", sw_text, flags=re.DOTALL)
        self.assertIsNotNone(m)
        urls = re.findall(r"""["']([^"']+)["']""", m.group(1))
        self.assertTrue(len(urls) >= 40 and len(urls) == len(set(urls)))

        web_root, resolved_set = WEB_DIR.resolve(), set()
        for url in urls:
            if url in ("./", "."):
                self.assertTrue((WEB_DIR / "index.html").is_file())
                continue
            self.assertTrue(url.startswith("./"))
            target = (WEB_DIR / url[2:]).resolve()
            target.relative_to(web_root)
            self.assertTrue(target.is_file(), url)
            resolved_set.add(target)

        for folder, pat in ((WEB_DIR / "src", "*.js"), (WEB_DIR / "apps", "*.html")):
            for fp in sorted(folder.rglob(pat)):
                self.assertIn(fp.resolve(), resolved_set)

    def test_manifest_v2_models_exist_under_30mb_and_match_sha256(self) -> None:
        manifest = json.loads((MODELS_DIR / "manifest.v2.json").read_text(encoding="utf-8"))
        self.assertEqual((manifest.get("schema_version"), manifest.get("max_file_bytes")), (2, MAX_EDGE_MODEL_BYTES))
        families = manifest.get("families", {})
        for fam in ("voice", "sense", "ear", "read"):
            self.assertIn(fam, families)

        verified: set[str] = set()
        for variants in families.values():
            for var_data in variants.values():
                files = var_data.get("files", [])
                self.assertGreater(len(files), 0)
                for entry in files:
                    fn, dec_b, dec_sha = entry["filename"], int(entry["bytes"]), str(entry["sha256"]).lower()
                    self.assertRegex(dec_sha, r"^[0-9a-f]{64}$")
                    mp = MODELS_DIR / fn
                    self.assertTrue(mp.is_file())
                    act_b = mp.stat().st_size
                    self.assertTrue(0 < act_b < MAX_EDGE_MODEL_BYTES and act_b == dec_b and sha256_file(mp) == dec_sha)
                    verified.add(fn)
        self.assertGreaterEqual(len(verified), 15)

        for lm_name in ("shobdo-ear-lm-v1.json", "shobdo-ear-kn3-lm.json.gz"):
            lp = MODELS_DIR / lm_name
            if lp.is_file():
                self.assertTrue(0 < lp.stat().st_size < MAX_EDGE_MODEL_BYTES)
                verified.add(lm_name)

        for js_file in sorted((WEB_DIR / "src").rglob("*.js")):
            for m in re.finditer(r"(shobdo-[a-z0-9_.-]+\.(?:onnx|json(?:\.gz)?))", js_file.read_text(encoding="utf-8")):
                self.assertIn(m.group(1), verified)

        wavs = sorted(set(re.findall(r"""["']([A-Za-z0-9_.-]+\.wav)["']""", (WEB_DIR / "src" / "app.js").read_text(encoding="utf-8"))))
        self.assertGreaterEqual(len(wavs), 14)
        for wav in wavs:
            self.assertTrue((SAMPLES_DIR / wav).is_file())

    def test_mv3_extension_manifests_and_referenced_assets_valid(self) -> None:
        for ext_name in ("shobdo-ime", "shobdo-a11y"):
            ext_dir = EXTENSIONS_DIR / ext_name
            mf = json.loads((ext_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(mf.get("manifest_version"), 3)
            self.assertTrue(str(mf.get("name", "")).strip() and str(mf.get("version", "")).strip() and not mf.get("host_permissions"))

            refs: list[str] = []
            if isinstance(mf.get("background"), dict) and mf["background"].get("service_worker"):
                refs.append(mf["background"]["service_worker"])
            if isinstance(mf.get("action"), dict):
                if mf["action"].get("default_popup"):
                    refs.append(mf["action"]["default_popup"])
                di = mf["action"].get("default_icon")
                if isinstance(di, str):
                    refs.append(di)
                elif isinstance(di, dict):
                    refs.extend(str(v) for v in di.values())
            if isinstance(mf.get("side_panel"), dict) and mf["side_panel"].get("default_path"):
                refs.append(mf["side_panel"]["default_path"])
            if isinstance(mf.get("icons"), dict):
                refs.extend(str(v) for v in mf["icons"].values())
            if mf.get("options_page"):
                refs.append(str(mf["options_page"]))
            if isinstance(mf.get("options_ui"), dict) and mf["options_ui"].get("page"):
                refs.append(str(mf["options_ui"]["page"]))
            cjs_files = []
            for cs in mf.get("content_scripts", []):
                for jr in cs.get("js", []):
                    refs.append(jr); cjs_files.append(ext_dir / jr)
                refs.extend(cs.get("css", []))
            for war in mf.get("web_accessible_resources", []):
                refs.extend(r for r in war.get("resources", []) if "*" not in r)

            self.assertGreater(len(refs), 0)
            ext_root = ext_dir.resolve()
            for rel in refs:
                t = (ext_dir / rel).resolve()
                t.relative_to(ext_root)
                self.assertTrue(t.is_file(), rel)
            for cjs in cjs_files:
                self.assertIsNone(re.search(r"^\s*export\s+", cjs.read_text(encoding="utf-8"), flags=re.MULTILINE))
            for jf in sorted(ext_dir.glob("*.js")):
                self.assertEqual(run_node_check(jf).returncode, 0)

    def test_all_web_esm_modules_import_cleanly_and_narrator_ssml_works(self) -> None:
        out = run_node_json(r"""
import fs from 'node:fs';
import path from 'node:path';
function walk(dir) {
  const out = [];
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, ent.name);
    if (ent.isDirectory()) out.push(...walk(p));
    else if (p.endsWith('.js')) out.push(p);
  }
  return out;
}
const files = walk('web/src').filter((f) => !f.includes('worklets')).sort();
for (const f of files) await import(path.resolve(f));
const { planNarrationSegments } = await import(path.resolve('web/src/apps/narrator.js'));
const segs = planNarrationSegments('ড. করিম। <break time="300ms"/> <prosody rate="0.9">আজ সুন্দর দিন।</prosody>');
if (!segs.some((s) => s.pauseMs === 300) || !segs.some((s) => Math.abs(s.speed - 0.9) < 1e-6 && s.text.includes('সুন্দর'))) {
  throw new Error('Narrator SSML failed');
}
console.log(JSON.stringify({ n: files.length }));
""")
        self.assertGreater(out["n"], 10)


if __name__ == "__main__":
    unittest.main()
