"""Tests for flagship README artistic visuals, Research Atlas & Architecture Deep Dive hubs, and build_report sync."""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET

from tests._helpers import EM_DASH, REPO_ROOT

_PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|pending)\b", flags=re.IGNORECASE)
REQUIRED_ARTISTIC_SVGS = (
    "docs/charts/shobdo_hero_banner.svg", "docs/charts/v2_pareto_frontier.svg", "docs/charts/v2_autoresearch_trajectory.svg",
    "docs/charts/v2_multimodal_pipeline.svg", "docs/charts/v2_dialect_map_and_modes.svg", "docs/charts/v2_mechanistic_xray.svg",
)
REQUIRED_SHOWCASE_AND_CALIBRATION_SVGS = (
    "docs/charts/v2_live_outputs_gallery.svg", "docs/charts/v2_live_voice_spectrogram.svg", "docs/charts/v2_live_ocr_gallery.svg",
    "docs/charts/v2_calibration_heatmap.svg", "docs/charts/v2_cka_and_scaling.svg", "docs/charts/v2_redteam_and_error_anatomy.svg",
    "docs/charts/v2_bangla_linguistic_anatomy.svg", "docs/charts/v2_pareto_and_multimodal_frontier.svg",
    "docs/charts/v2_onnx_graph_roofline.svg", "docs/charts/v2_causal_patching_and_act_frontier.svg", "docs/charts/v2_sota_pareto_head_to_head.svg",
)
REQUIRED_AUDIO_WAVS = ("docs/samples/audio/voice_bd_female.wav", "docs/samples/audio/voice_bd_male.wav", "docs/samples/audio/voice_in_female.wav", "docs/samples/audio/voice_in_male.wav")
REQUIRED_DEEP_CHARTS = ("docs/charts/architecture_overview.svg", "docs/charts/v2_voice_per.svg", "docs/charts/v2_ear_footprint.svg", "docs/charts/v2_read_footprint.svg",
                        "docs/charts/v2_sense_dialects.svg", "docs/charts/v2_edge_sizes.svg", "docs/charts/layer_lesion_sweep.svg", "docs/charts/sense_convergence.svg")


class TestReadmeVisualsAndDocs(unittest.TestCase):
    def test_readme_embeds_hero_banner_artistic_svgs_and_doc_hubs(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertTrue(EM_DASH not in readme and _PLACEHOLDER_RE.search(readme) is None)
        for tok in ('<p align="center">', "docs/charts/shobdo_hero_banner.svg", "https://badge-service.ai-dev-2024.workers.dev/muhib-karim/shobdo.svg", "docs/badge-version.svg", "shobdo doctor",
                    *REQUIRED_ARTISTIC_SVGS, *REQUIRED_SHOWCASE_AND_CALIBRATION_SVGS, *REQUIRED_DEEP_CHARTS,
                    "docs/SHOWCASE_OUTPUTS.md", "docs/RESEARCH_ATLAS.md", "docs/BANGLA_LINGUISTIC_ERROR_ANATOMY.md",
                    "docs/ARCHITECTURE_DEEP_DIVE.md", "docs/REPRODUCIBILITY.md", "docs/TECHNICAL_REPORT.md",
                    "docs/SHOBDO_BENCH.md", "docs/AUTORESEARCH_LOG.md", "paper/shobdo_paper.tex",
                    *(f"https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/{n}" for n in ("01_", "02_", "03_", "04_", "05_", "06_"))):
            self.assertIn(tok, readme)
        for wav_rel in REQUIRED_AUDIO_WAVS:
            wp = REPO_ROOT / wav_rel
            self.assertTrue(wav_rel in readme and wp.is_file() and wp.stat().st_size > 100_000, wav_rel)

    def test_research_atlas_and_architecture_deep_dive_complete_and_clean(self) -> None:
        atlas_p, deep_p = REPO_ROOT / "docs" / "RESEARCH_ATLAS.md", REPO_ROOT / "docs" / "ARCHITECTURE_DEEP_DIVE.md"
        for p in (atlas_p, deep_p):
            txt = p.read_text(encoding="utf-8")
            self.assertTrue(p.is_file() and len(txt.strip()) > 8000 and EM_DASH not in txt and _PLACEHOLDER_RE.search(txt) is None and "```mermaid" in txt)
        atlas, deep = atlas_p.read_text(encoding="utf-8"), deep_p.read_text(encoding="utf-8")
        for needle in ("charts/shobdo_hero_banner.svg", "charts/v2_pareto_frontier.svg", "charts/v2_autoresearch_trajectory.svg",
                       "charts/v2_multimodal_pipeline.svg", "charts/v2_dialect_map_and_modes.svg", "charts/v2_mechanistic_xray.svg",
                       "EXP-EAR-001", "EXP-READ-002", "EXP-VOICE-002", "EXP-SENSE-003", "EXP-EAR-004", "EXP-READ-003",
                       "EXP-VOICE-001b", "EXP-SENSE-001", "MinHash", "pHash", "ECAPA", "Apache-2.0"):
            self.assertIn(needle, atlas)
        for needle in ("Safe-INT8", "Loop-2", "Myers", "cache_s1", "cache_len", "Beam-8", "DBNet-Lite", "SVTR-LCNet",
                       "SGMHead", "0.92", "ConvInteger", "26,973,260", "1.01", "ear_mel_golden.bin", "read_canvas_golden.bin"):
            self.assertIn(needle, deep)

    def test_present_artistic_svgs_parse_as_valid_xml(self) -> None:
        for svg_rel in (*REQUIRED_ARTISTIC_SVGS, *REQUIRED_SHOWCASE_AND_CALIBRATION_SVGS):
            raw = (REPO_ROOT / svg_rel).read_text(encoding="utf-8")
            self.assertTrue(EM_DASH not in raw and ET.fromstring(raw).tag.endswith("svg"), svg_rel)

    def test_showcase_outputs_doc_complete_real_and_clean(self) -> None:
        txt = (REPO_ROOT / "docs" / "SHOWCASE_OUTPUTS.md").read_text(encoding="utf-8")
        self.assertTrue(len(txt.strip()) > 10_000 and EM_DASH not in txt and "/home/ubuntu" not in txt and _PLACEHOLDER_RE.search(txt) is None)
        for needle in (
            "charts/v2_live_outputs_gallery.svg", "charts/v2_live_voice_spectrogram.svg", "charts/v2_live_ocr_gallery.svg",
            "charts/v2_calibration_heatmap.svg", "charts/v2_cka_and_scaling.svg", "samples/audio/voice_bd_female.wav",
            "samples/audio/voice_bd_male.wav", "samples/audio/voice_in_female.wav", "samples/audio/voice_in_male.wav",
            "Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet", "<bn>", "<mix>", "<dialect>", "<fix>", "<roman>",
            "<norm>", "<g2p>", "<en>", "<register>", "<punct>", "EXP-SENSE-005", "EXP-CHAIN-001", "EXP-INTERP-001",
            "137.1 dB", "18.89 -> 8.23", "9.29 -> 29.11", "shobdo doctor", "Shobdo-Bench v2.0", "redteam_audit_v1.json",
        ):
            self.assertIn(needle, txt)

    def test_technical_report_clean_and_linked(self) -> None:
        txt = (REPO_ROOT / "docs" / "TECHNICAL_REPORT.md").read_text(encoding="utf-8")
        self.assertTrue(EM_DASH not in txt and _PLACEHOLDER_RE.search(txt) is None)
        for tok in ("SHOWCASE_OUTPUTS.md", "RESEARCH_ATLAS.md", "ARCHITECTURE_DEEP_DIVE.md"):
            self.assertIn(tok, txt)

    def test_build_report_check_passes_cleanly(self) -> None:
        res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "build_report.py"), "--check"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)


if __name__ == "__main__":
    unittest.main()
