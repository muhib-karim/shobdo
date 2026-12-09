"""Tests for flagship README artistic visuals, Research Atlas & Architecture Deep Dive hubs, and build_report sync."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
_PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|pending)\b", flags=re.IGNORECASE)

REQUIRED_ARTISTIC_SVGS = (
    "docs/charts/shobdo_hero_banner.svg",
    "docs/charts/v2_pareto_frontier.svg",
    "docs/charts/v2_autoresearch_trajectory.svg",
    "docs/charts/v2_multimodal_pipeline.svg",
    "docs/charts/v2_dialect_map_and_modes.svg",
    "docs/charts/v2_mechanistic_xray.svg",
)

REQUIRED_SHOWCASE_AND_CALIBRATION_SVGS = (
    "docs/charts/v2_live_outputs_gallery.svg",
    "docs/charts/v2_live_voice_spectrogram.svg",
    "docs/charts/v2_live_ocr_gallery.svg",
    "docs/charts/v2_calibration_heatmap.svg",
    "docs/charts/v2_cka_and_scaling.svg",
    "docs/charts/v2_redteam_and_error_anatomy.svg",
    "docs/charts/v2_bangla_linguistic_anatomy.svg",
    "docs/charts/v2_pareto_and_multimodal_frontier.svg",
    "docs/charts/v2_onnx_graph_roofline.svg",
    "docs/charts/v2_causal_patching_and_act_frontier.svg",
    "docs/charts/v2_sota_pareto_head_to_head.svg",
)

REQUIRED_AUDIO_WAVS = (
    "docs/samples/audio/voice_bd_female.wav",
    "docs/samples/audio/voice_bd_male.wav",
    "docs/samples/audio/voice_in_female.wav",
    "docs/samples/audio/voice_in_male.wav",
)

REQUIRED_DEEP_CHARTS = (
    "docs/charts/architecture_overview.svg",
    "docs/charts/v2_voice_per.svg",
    "docs/charts/v2_ear_footprint.svg",
    "docs/charts/v2_read_footprint.svg",
    "docs/charts/v2_sense_dialects.svg",
    "docs/charts/v2_edge_sizes.svg",
    "docs/charts/layer_lesion_sweep.svg",
    "docs/charts/sense_convergence.svg",
)


class TestReadmeVisualsAndDocs(unittest.TestCase):
    def test_readme_embeds_hero_banner_artistic_svgs_and_doc_hubs(self) -> None:
        readme_path = REPO_ROOT / "README.md"
        self.assertTrue(readme_path.is_file(), "Missing README.md")
        readme = readme_path.read_text(encoding="utf-8")

        self.assertNotIn("\u2014", readme, "README.md must not contain em-dashes")
        self.assertIsNone(
            _PLACEHOLDER_RE.search(readme),
            f"Placeholder found in README.md: {_PLACEHOLDER_RE.findall(readme)}",
        )

        # Centered hero banner + shields badges + section nav
        self.assertIn('<p align="center">', readme)
        self.assertIn("docs/charts/shobdo_hero_banner.svg", readme)
        self.assertIn("img.shields.io/badge/", readme)

        # All 6 flagship artistic SVG visuals + 5 live showcase/calibration SVGs + core deep telemetry charts
        for svg_rel in (*REQUIRED_ARTISTIC_SVGS, *REQUIRED_SHOWCASE_AND_CALIBRATION_SVGS, *REQUIRED_DEEP_CHARTS):
            self.assertIn(svg_rel, readme, f"README.md missing embedded visual {svg_rel!r}")

        # All 4 playable 24 kHz Voice v2.0 WAV audio links + CLI doctor
        for wav_rel in REQUIRED_AUDIO_WAVS:
            self.assertIn(wav_rel, readme, f"README.md missing playable audio link {wav_rel!r}")
            wav_path = REPO_ROOT / wav_rel
            self.assertTrue(wav_path.is_file(), f"Missing WAV audio asset on disk: {wav_rel}")
            self.assertGreater(wav_path.stat().st_size, 100_000, f"WAV audio unexpectedly small: {wav_rel}")
        self.assertIn("shobdo doctor", readme, "README.md missing `shobdo doctor` diagnostic command")

        # Direct links to flagship documentation hubs & LaTeX paper
        for doc_rel in (
            "docs/SHOWCASE_OUTPUTS.md",
            "docs/RESEARCH_ATLAS.md",
            "docs/BANGLA_LINGUISTIC_ERROR_ANATOMY.md",
            "docs/ARCHITECTURE_DEEP_DIVE.md",
            "docs/REPRODUCIBILITY.md",
            "docs/TECHNICAL_REPORT.md",
            "docs/SHOBDO_BENCH.md",
            "docs/AUTORESEARCH_LOG.md",
            "paper/shobdo_paper.tex",
        ):
            self.assertIn(doc_rel, readme, f"README.md missing hub link {doc_rel!r}")

        # All 6 Colab notebooks linked
        for nb_idx in ("01_", "02_", "03_", "04_", "05_", "06_"):
            self.assertIn(
                f"https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/{nb_idx}",
                readme,
                f"README.md missing Colab notebook {nb_idx}*",
            )

    def test_research_atlas_and_architecture_deep_dive_complete_and_clean(self) -> None:
        atlas_path = REPO_ROOT / "docs" / "RESEARCH_ATLAS.md"
        deep_path = REPO_ROOT / "docs" / "ARCHITECTURE_DEEP_DIVE.md"
        for p in (atlas_path, deep_path):
            self.assertTrue(p.is_file(), f"Missing documentation hub: {p}")
            txt = p.read_text(encoding="utf-8")
            self.assertGreater(len(txt.strip()), 8000, f"{p.name} unexpectedly short")
            self.assertNotIn("\u2014", txt, f"Found em-dash in {p.name}")
            self.assertIsNone(
                _PLACEHOLDER_RE.search(txt),
                f"Placeholder found in {p.name}: {_PLACEHOLDER_RE.findall(txt)}",
            )
            self.assertIn("```mermaid", txt, f"{p.name} should contain at least one Mermaid diagram")

        atlas = atlas_path.read_text(encoding="utf-8")
        for needle in (
            "charts/shobdo_hero_banner.svg",
            "charts/v2_pareto_frontier.svg",
            "charts/v2_autoresearch_trajectory.svg",
            "charts/v2_multimodal_pipeline.svg",
            "charts/v2_dialect_map_and_modes.svg",
            "charts/v2_mechanistic_xray.svg",
            "EXP-EAR-001",
            "EXP-READ-002",
            "EXP-VOICE-002",
            "EXP-SENSE-003",
            "EXP-EAR-004",
            "EXP-READ-003",
            "EXP-VOICE-001b",
            "EXP-SENSE-001",
            "MinHash",
            "pHash",
            "ECAPA",
            "Apache-2.0",
        ):
            self.assertIn(needle, atlas, f"docs/RESEARCH_ATLAS.md missing {needle!r}")

        deep = deep_path.read_text(encoding="utf-8")
        for needle in (
            "Safe-INT8",
            "Loop-2",
            "Myers",
            "cache_s1",
            "cache_len",
            "Beam-8",
            "DBNet-Lite",
            "SVTR-LCNet",
            "SGMHead",
            "0.92",
            "ConvInteger",
            "26,973,260",
            "1.01",
            "ear_mel_golden.bin",
            "read_canvas_golden.bin",
        ):
            self.assertIn(needle, deep, f"docs/ARCHITECTURE_DEEP_DIVE.md missing {needle!r}")

    def test_present_artistic_svgs_parse_as_valid_xml(self) -> None:
        for svg_rel in (*REQUIRED_ARTISTIC_SVGS, *REQUIRED_SHOWCASE_AND_CALIBRATION_SVGS):
            svg_path = REPO_ROOT / svg_rel
            self.assertTrue(svg_path.is_file(), f"Missing required SVG visual: {svg_rel}")
            raw = svg_path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", raw, f"Found em-dash in SVG {svg_rel}")
            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg"), f"Invalid SVG root tag in {svg_rel}")

    def test_showcase_outputs_doc_complete_real_and_clean(self) -> None:
        sc_path = REPO_ROOT / "docs" / "SHOWCASE_OUTPUTS.md"
        self.assertTrue(sc_path.is_file(), "Missing docs/SHOWCASE_OUTPUTS.md")
        txt = sc_path.read_text(encoding="utf-8")
        self.assertGreater(len(txt.strip()), 10_000, "docs/SHOWCASE_OUTPUTS.md unexpectedly short")
        self.assertNotIn("\u2014", txt, "Found em-dash in docs/SHOWCASE_OUTPUTS.md")
        self.assertNotIn("/home/ubuntu", txt, "Machine-local path found in docs/SHOWCASE_OUTPUTS.md")
        self.assertIsNone(
            _PLACEHOLDER_RE.search(txt),
            f"Placeholder found in docs/SHOWCASE_OUTPUTS.md: {_PLACEHOLDER_RE.findall(txt)}",
        )
        for needle in (
            "charts/v2_live_outputs_gallery.svg",
            "charts/v2_live_voice_spectrogram.svg",
            "charts/v2_live_ocr_gallery.svg",
            "charts/v2_calibration_heatmap.svg",
            "charts/v2_cka_and_scaling.svg",
            "samples/audio/voice_bd_female.wav",
            "samples/audio/voice_bd_male.wav",
            "samples/audio/voice_in_female.wav",
            "samples/audio/voice_in_male.wav",
            "Barishal",
            "Chittagong",
            "Mymensingh",
            "Noakhali",
            "Sylhet",
            "<bn>",
            "<mix>",
            "<dialect>",
            "<fix>",
            "<roman>",
            "<norm>",
            "<g2p>",
            "<en>",
            "<register>",
            "<punct>",
            "EXP-SENSE-005",
            "EXP-CHAIN-001",
            "EXP-INTERP-001",
            "137.1 dB",
            "18.89 -> 8.23",
            "9.29 -> 29.11",
            "shobdo doctor",
            "Shobdo-Bench v2.0",
            "redteam_audit_v1.json",
        ):
            self.assertIn(needle, txt, f"docs/SHOWCASE_OUTPUTS.md missing {needle!r}")

    def test_technical_report_clean_and_linked(self) -> None:
        tech_path = REPO_ROOT / "docs" / "TECHNICAL_REPORT.md"
        self.assertTrue(tech_path.is_file(), "Missing docs/TECHNICAL_REPORT.md")
        txt = tech_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", txt, "docs/TECHNICAL_REPORT.md must not contain em-dashes")
        self.assertIsNone(
            _PLACEHOLDER_RE.search(txt),
            f"Placeholder found in docs/TECHNICAL_REPORT.md: {_PLACEHOLDER_RE.findall(txt)}",
        )
        self.assertIn("SHOWCASE_OUTPUTS.md", txt)
        self.assertIn("RESEARCH_ATLAS.md", txt)
        self.assertIn("ARCHITECTURE_DEEP_DIVE.md", txt)

    def test_build_report_check_passes_cleanly(self) -> None:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "build_report.py"), "--check"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"build_report.py --check failed:\n{res.stdout}\n{res.stderr}")


if __name__ == "__main__":
    unittest.main()
