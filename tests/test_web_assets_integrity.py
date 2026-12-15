"""Integrity tests for Studio Pro v2 web assets, Service Worker precache, manifest.v2.json SHA-256, and MV3 extensions."""

from __future__ import annotations

import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "web"
MODELS_DIR = WEB_DIR / "models"
SAMPLES_DIR = WEB_DIR / "assets" / "samples"
EXTENSIONS_DIR = REPO_ROOT / "extensions"
MAX_EDGE_MODEL_BYTES = 30_000_000


class _AssetAttrParser(HTMLParser):
    """Collect real HTML src/href attribute values (ignoring inline script text)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.refs: list[tuple[str, str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for attr, val in attrs:
            if attr in ("href", "src") and val:
                self.refs.append((tag, attr, val.strip()))


def _is_external_or_virtual(ref: str) -> bool:
    return (
        not ref
        or ref.startswith(("#", "http://", "https://", "mailto:", "tel:", "data:", "blob:", "javascript:"))
        or "${" in ref
    )


def _extract_precache_urls(sw_text: str) -> list[str]:
    match = re.search(r"const\s+PRECACHE_URLS\s*=\s*\[(.*?)\];", sw_text, flags=re.DOTALL)
    if not match:
        raise AssertionError("web/sw.js is missing const PRECACHE_URLS = [...]")
    return re.findall(r"""["']([^"']+)["']""", match.group(1))


class TestWebAssetsIntegrity(unittest.TestCase):
    def test_all_relative_html_src_and_href_resolve_inside_web(self) -> None:
        html_pages = sorted(list(WEB_DIR.glob("*.html")) + list((WEB_DIR / "apps").rglob("*.html")))
        expected_pages = {
            WEB_DIR / "index.html",
            WEB_DIR / "inside.html",
            WEB_DIR / "benchmarks.html",
            WEB_DIR / "docs.html",
            WEB_DIR / "apps" / "a11y-reader.html",
            WEB_DIR / "apps" / "dialect-translator.html",
            WEB_DIR / "apps" / "ime-sandbox.html",
            WEB_DIR / "apps" / "narrator.html",
            WEB_DIR / "apps" / "voice-typing.html",
        }
        self.assertTrue(expected_pages.issubset(set(html_pages)), f"Missing expected HTML pages: {expected_pages - set(html_pages)}")

        web_root_resolved = WEB_DIR.resolve()
        checked = 0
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
                try:
                    resolved.relative_to(web_root_resolved)
                except ValueError as exc:
                    self.fail(
                        f"Relative {tag}[{attr}]={raw_ref!r} in {page.relative_to(REPO_ROOT)} escapes web/: {resolved}"
                    )
                if clean.endswith("/"):
                    target = resolved / "index.html"
                else:
                    target = resolved
                self.assertTrue(
                    target.is_file(),
                    f"Broken relative {tag}[{attr}]={raw_ref!r} in {page.relative_to(REPO_ROOT)} -> {target}",
                )
                checked += 1
        self.assertGreaterEqual(checked, 40, "Expected at least 40 relative HTML src/href references across web/")

    def test_sw_precache_entries_all_exist_and_cover_web_sources(self) -> None:
        sw_path = WEB_DIR / "sw.js"
        self.assertTrue(sw_path.is_file(), "Missing web/sw.js")
        sw_text = sw_path.read_text(encoding="utf-8")
        urls = _extract_precache_urls(sw_text)
        self.assertGreaterEqual(len(urls), 40)
        self.assertEqual(len(urls), len(set(urls)), "Duplicate entries in web/sw.js PRECACHE_URLS")

        web_root_resolved = WEB_DIR.resolve()
        resolved_set: set[Path] = set()
        for url in urls:
            if url in ("./", "."):
                self.assertTrue((WEB_DIR / "index.html").is_file())
                continue
            self.assertTrue(url.startswith("./"), f"SW precache entry must be relative './...': {url!r}")
            target = (WEB_DIR / url[2:]).resolve()
            try:
                target.relative_to(web_root_resolved)
            except ValueError as exc:
                self.fail(f"SW precache entry {url!r} escapes web/: {target}")
            self.assertTrue(target.is_file(), f"Missing SW precache asset on disk: {url!r} -> {target}")
            resolved_set.add(target)

        # Every JS source module under web/src/ and every app HTML must be precached for offline mode
        for js_file in sorted((WEB_DIR / "src").rglob("*.js")):
            self.assertIn(
                js_file.resolve(),
                resolved_set,
                f"JS module missing from web/sw.js PRECACHE_URLS: {js_file.relative_to(WEB_DIR)}",
            )
        for app_html in sorted((WEB_DIR / "apps").rglob("*.html")):
            self.assertIn(
                app_html.resolve(),
                resolved_set,
                f"Offline app HTML missing from web/sw.js PRECACHE_URLS: {app_html.relative_to(WEB_DIR)}",
            )

    def test_manifest_v2_models_exist_under_30mb_and_match_sha256(self) -> None:
        manifest_path = MODELS_DIR / "manifest.v2.json"
        self.assertTrue(manifest_path.is_file(), f"Missing {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest.get("schema_version"), 2)
        self.assertEqual(manifest.get("max_file_bytes"), MAX_EDGE_MODEL_BYTES)

        families = manifest.get("families", {})
        for fam in ("voice", "sense", "ear", "read"):
            self.assertIn(fam, families, f"manifest.v2.json missing family {fam!r}")

        verified_files: set[str] = set()
        for fam_name, variants in families.items():
            for var_name, var_data in variants.items():
                files = var_data.get("files", [])
                self.assertGreater(len(files), 0, f"Empty files list for {fam_name}/{var_name}")
                for entry in files:
                    filename = entry["filename"]
                    declared_bytes = int(entry["bytes"])
                    declared_sha = str(entry["sha256"]).lower()
                    self.assertRegex(declared_sha, r"^[0-9a-f]{64}$", f"Malformed SHA-256 for {filename}")

                    model_path = MODELS_DIR / filename
                    self.assertTrue(
                        model_path.is_file(),
                        f"manifest.v2.json file missing on disk ({fam_name}/{var_name}): {model_path}",
                    )
                    actual_bytes = model_path.stat().st_size
                    self.assertGreater(actual_bytes, 0, f"Empty model file: {model_path}")
                    self.assertLess(
                        actual_bytes,
                        MAX_EDGE_MODEL_BYTES,
                        f"Model file {filename} ({actual_bytes:,} B) exceeds {MAX_EDGE_MODEL_BYTES:,} B cap",
                    )
                    self.assertEqual(
                        actual_bytes,
                        declared_bytes,
                        f"Byte size mismatch for {filename}: disk={actual_bytes} manifest={declared_bytes}",
                    )
                    actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
                    self.assertEqual(
                        actual_sha,
                        declared_sha,
                        f"SHA-256 mismatch for {filename}: disk={actual_sha} manifest={declared_sha}",
                    )
                    verified_files.add(filename)

        self.assertGreaterEqual(len(verified_files), 15)

        # Optional shipped Ear LM artifacts (gzipped KN3 & compact bigram) live in web/models/
        optional_lm_files = ("shobdo-ear-lm-v1.json", "shobdo-ear-kn3-lm.json.gz")
        for lm_name in optional_lm_files:
            lm_path = MODELS_DIR / lm_name
            if lm_path.is_file():
                self.assertGreater(lm_path.stat().st_size, 0, f"Empty LM file: {lm_path}")
                self.assertLess(
                    lm_path.stat().st_size,
                    MAX_EDGE_MODEL_BYTES,
                    f"LM file {lm_name} exceeds {MAX_EDGE_MODEL_BYTES:,} B cap",
                )
                verified_files.add(lm_name)

        # Every model filename referenced in web/src/**/*.js must exist in manifest.v2.json (or verified LMs)
        for js_file in sorted((WEB_DIR / "src").rglob("*.js")):
            txt = js_file.read_text(encoding="utf-8")
            for match in re.finditer(r"(shobdo-[a-z0-9_.-]+\.(?:onnx|json(?:\.gz)?))", txt):
                fn = match.group(1)
                self.assertIn(
                    fn,
                    verified_files,
                    f"Model file {fn!r} referenced in {js_file.relative_to(REPO_ROOT)} missing from manifest.v2.json",
                )

        # Every WAV audio sample referenced in app.js must exist under web/assets/samples/
        app_js = (WEB_DIR / "src" / "app.js").read_text(encoding="utf-8")
        wavs = sorted(set(re.findall(r"""["']([A-Za-z0-9_.-]+\.wav)["']""", app_js)))
        self.assertGreaterEqual(len(wavs), 14)
        for wav in wavs:
            self.assertTrue((SAMPLES_DIR / wav).is_file(), f"Missing sample WAV on disk: {SAMPLES_DIR / wav}")

    def test_mv3_extension_manifests_and_referenced_assets_valid(self) -> None:
        ext_names = ("shobdo-ime", "shobdo-a11y")
        for ext_name in ext_names:
            ext_dir = EXTENSIONS_DIR / ext_name
            manifest_path = ext_dir / "manifest.json"
            self.assertTrue(manifest_path.is_file(), f"Missing MV3 manifest: {manifest_path}")
            mf = json.loads(manifest_path.read_text(encoding="utf-8"))

            self.assertEqual(mf.get("manifest_version"), 3, f"{ext_name} must be Manifest V3")
            self.assertTrue(str(mf.get("name", "")).strip(), f"{ext_name} missing name")
            self.assertTrue(str(mf.get("version", "")).strip(), f"{ext_name} missing version")
            self.assertFalse(mf.get("host_permissions"), f"Offline extension {ext_name} must not declare host_permissions")

            referenced_paths: list[str] = []
            bg = mf.get("background")
            if isinstance(bg, dict) and bg.get("service_worker"):
                referenced_paths.append(bg["service_worker"])

            action = mf.get("action")
            if isinstance(action, dict):
                if action.get("default_popup"):
                    referenced_paths.append(action["default_popup"])
                def_icon = action.get("default_icon")
                if isinstance(def_icon, str):
                    referenced_paths.append(def_icon)
                elif isinstance(def_icon, dict):
                    referenced_paths.extend(str(v) for v in def_icon.values())

            side_panel = mf.get("side_panel")
            if isinstance(side_panel, dict) and side_panel.get("default_path"):
                referenced_paths.append(side_panel["default_path"])

            icons = mf.get("icons")
            if isinstance(icons, dict):
                referenced_paths.extend(str(v) for v in icons.values())

            if mf.get("options_page"):
                referenced_paths.append(str(mf["options_page"]))
            if isinstance(mf.get("options_ui"), dict) and mf["options_ui"].get("page"):
                referenced_paths.append(str(mf["options_ui"]["page"]))

            content_js_files: list[Path] = []
            for cs in mf.get("content_scripts", []):
                for js_rel in cs.get("js", []):
                    referenced_paths.append(js_rel)
                    content_js_files.append(ext_dir / js_rel)
                for css_rel in cs.get("css", []):
                    referenced_paths.append(css_rel)

            for war in mf.get("web_accessible_resources", []):
                for res in war.get("resources", []):
                    if "*" not in res:
                        referenced_paths.append(res)

            self.assertGreater(len(referenced_paths), 0, f"{ext_name} manifest references no scripts or HTML files")
            ext_root = ext_dir.resolve()
            for rel in referenced_paths:
                target = (ext_dir / rel).resolve()
                try:
                    target.relative_to(ext_root)
                except ValueError as exc:
                    self.fail(f"{ext_name} manifest path {rel!r} escapes extension directory")
                self.assertTrue(target.is_file(), f"{ext_name} manifest references missing file: {rel!r} -> {target}")

            # MV3 content_scripts are loaded as classic scripts (top-level export causes Chrome SyntaxError)
            for cjs in content_js_files:
                src = cjs.read_text(encoding="utf-8")
                self.assertIsNone(
                    re.search(r"^\s*export\s+", src, flags=re.MULTILINE),
                    f"MV3 content script {cjs.relative_to(REPO_ROOT)} must not contain top-level ESM export",
                )

            for js_file in sorted(ext_dir.glob("*.js")):
                chk = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
                self.assertEqual(chk.returncode, 0, f"node --check failed for {js_file}: {chk.stderr}")

    def test_all_web_esm_modules_import_cleanly_and_narrator_ssml_works(self) -> None:
        node_script = """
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
for (const f of files) {
  await import(path.resolve(f));
}

const { planNarrationSegments } = await import(path.resolve('web/src/apps/narrator.js'));
const segs = planNarrationSegments('ড. করিম। <break time="300ms"/> <prosody rate="0.9">আজ সুন্দর দিন।</prosody>');
if (!segs.some((s) => s.pauseMs === 300)) throw new Error('Narrator missed <break time="300ms"/>');
if (!segs.some((s) => Math.abs(s.speed - 0.9) < 1e-6 && s.text.includes('সুন্দর'))) {
  throw new Error('Narrator missed <prosody rate="0.9"> segment');
}
console.log('WEB_ESM_OK:' + files.length);
"""
        res = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"Web ESM import/narrator check failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("WEB_ESM_OK:", res.stdout)


if __name__ == "__main__":
    unittest.main()
