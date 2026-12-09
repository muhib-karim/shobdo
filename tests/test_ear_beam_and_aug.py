"""Unit tests for Shobdo Ear CTC Prefix Beam Search (Py <-> JS 1:1 parity), acoustic augmentation/EMA, LOC budgets, and clean-room provenance."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _probs_to_log_probs(rows: list[list[float]]) -> list[list[float]]:
    return [[math.log(max(p, 1e-12)) for p in row] for row in rows]


class TestEarCtcPrefixBeamSearch(unittest.TestCase):
    def test_merges_duplicate_paths_and_beats_greedy_on_split_tie(self) -> None:
        from shobdo_ear.frontend import ctc_greedy_decode, ctc_prefix_beam_decode

        # Pieces: 0=<blank>, 1=আ, 2=ম, 3=ক
        # Frame 0: P(আ)=0.45, P(ক)=0.55 -> greedy chooses ক
        # Frame 1: P(<blank>)=0.40, P(আ)=0.40, P(ক)=0.20
        #   - Path "আ" + <blank> + "ম" = 0.45 * 0.40 * 0.99 = 0.1782
        #   - Path "আ" + "আ" + "ম"     = 0.45 * 0.40 * 0.99 = 0.1782
        #   - Merged prefix "আম"       = 0.3564 > merged "কম" (0.55*(0.40+0.20)*0.99 = 0.3267)
        #   - Single best greedy path  = "ক" + <blank> + "ম" = 0.2178 -> greedy outputs "কম"
        pieces = ["<blank>", "\u2581আ", "ম", "\u2581ক"]
        lp = _probs_to_log_probs([
            [1e-6, 0.45, 1e-6, 0.55 - 2e-6],
            [0.40, 0.40, 1e-6, 0.20 - 1e-6],
            [0.01, 1e-6, 0.99 - 2e-6, 1e-6],
        ])
        greedy_ids = [max(range(len(r)), key=lambda i: r[i]) for r in lp]
        self.assertEqual(ctc_greedy_decode(greedy_ids, pieces), "কম")
        self.assertEqual(ctc_prefix_beam_decode(lp, pieces, beam_size=8), "আম")

    def test_blank_skip_preserves_repeat_separation_and_nfc_nukta(self) -> None:
        from shobdo_ear.frontend import ctc_greedy_decode, ctc_prefix_beam_decode

        # 0=<blank>, 1=আ, 2=▁বা, 3=ড + ় + ি (must compose to ড়ি = \u09dc\u09bf), 4=▁যাব
        pieces = ["<blank>", "আ", "\u2581বা", "ড\u09bcি", "\u2581যাব"]
        # Test repeat separation across a high-confidence blank-skip frame (exp(lp[0]) = 0.999 > 0.995)
        lp_repeat = _probs_to_log_probs([
            [0.01, 0.98, 0.003, 0.003, 0.004],
            [0.999, 0.00025, 0.00025, 0.00025, 0.00025],
            [0.01, 0.98, 0.003, 0.003, 0.004],
        ])
        self.assertEqual(ctc_prefix_beam_decode(lp_repeat, pieces, beam_size=8), "আআ")

        # Test Bengali nukta NFC composition matching ctc_greedy_decode
        lp_nukta = _probs_to_log_probs([
            [0.998, 0.0005, 0.0005, 0.0005, 0.0005],
            [0.05, 0.01, 0.92, 0.01, 0.01],
            [0.05, 0.01, 0.92, 0.01, 0.01],
            [0.997, 0.00075, 0.00075, 0.00075, 0.00075],
            [0.05, 0.01, 0.01, 0.92, 0.01],
            [0.05, 0.01, 0.01, 0.01, 0.92],
        ])
        greedy_ids = [max(range(len(r)), key=lambda i: r[i]) for r in lp_nukta]
        self.assertEqual(ctc_greedy_decode(greedy_ids, pieces), "বা\u09dcি যাব")
        self.assertEqual(ctc_prefix_beam_decode(lp_nukta, pieces, beam_size=8), "বা\u09dcি যাব")

    def test_edge_cases_empty_and_all_blank(self) -> None:
        from shobdo_ear.frontend import ctc_prefix_beam_decode

        pieces = ["<blank>", "আ", "ম"]
        self.assertEqual(ctc_prefix_beam_decode([], pieces, beam_size=8), "")
        self.assertEqual(ctc_prefix_beam_decode([[0.0, -5.0, -5.0]], pieces, beam_size=0), "")
        all_blank = _probs_to_log_probs([[0.999, 0.0005, 0.0005]] * 10)
        self.assertEqual(ctc_prefix_beam_decode(all_blank, pieces, beam_size=8), "")

    def test_py_js_exact_parity_via_node(self) -> None:
        from shobdo_ear.frontend import ctc_prefix_beam_decode

        cases = []
        # Case 1: Split-probability tie where beam merges "আ"+<blank>+"ম" and "আ"+"আ"+"ম"
        pieces_1 = ["<blank>", "\u2581আ", "ম", "\u2581ক"]
        lp_1 = _probs_to_log_probs([
            [1e-6, 0.45, 1e-6, 0.55 - 2e-6],
            [0.40, 0.40, 1e-6, 0.20 - 1e-6],
            [0.01, 1e-6, 0.99 - 2e-6, 1e-6],
        ])
        cases.append({"name": "split_tie", "pieces": pieces_1, "lp": lp_1, "beam": 8, "py": ctc_prefix_beam_decode(lp_1, pieces_1, 8)})

        # Case 2: Blank-skip repeat + Bengali nukta NFC composition
        pieces_2 = ["<blank>", "আ", "\u2581বা", "ড\u09bcি", "য\u09bc", "\u2581যাব"]
        lp_2 = _probs_to_log_probs([
            [0.999, 0.0002, 0.0002, 0.0002, 0.0002, 0.0002],
            [0.10, 0.05, 0.80, 0.02, 0.02, 0.01],
            [0.35, 0.02, 0.35, 0.25, 0.02, 0.01],
            [0.05, 0.02, 0.02, 0.85, 0.04, 0.02],
            [0.997, 0.0006, 0.0006, 0.0006, 0.0006, 0.0006],
            [0.05, 0.02, 0.02, 0.02, 0.85, 0.04],
            [0.05, 0.02, 0.02, 0.02, 0.04, 0.85],
        ])
        cases.append({"name": "nukta_and_skip", "pieces": pieces_2, "lp": lp_2, "beam": 8, "py": ctc_prefix_beam_decode(lp_2, pieces_2, 8)})

        # Case 3: Realistic V=1025, T=48 spiky CTC matrix with blank-skip frames (>0.995) and multi-peak frames
        rng = random.Random(20261207)
        base_toks = ["\u2581আমি", "\u2581আজ", "\u2581অফিসে", "\u2581যাব", "ড\u09bcি", "office", "meeting", "র", "ন", "ক"]
        pieces_3 = ["<blank>"] + [base_toks[i % len(base_toks)] for i in range(1024)]
        lp_3 = []
        for t in range(48):
            if t % 3 != 1:
                probs = [0.002 / 1024.0] * 1025
                probs[0] = 0.998
            else:
                probs = [1e-7] * 1025
                probs[0] = 0.22
                for _ in range(4):
                    probs[rng.randint(1, 1024)] += rng.uniform(0.10, 0.30)
                s = sum(probs)
                probs = [p / s for p in probs]
            # Round to float32 precision so JS Float32Array and Python float64 see identical bit values
            lp_3.append([round(math.log(p), 5) for p in probs])
        cases.append({"name": "v1025_spiky", "pieces": pieces_3, "lp": lp_3, "beam": 8, "py": ctc_prefix_beam_decode(lp_3, pieces_3, 8)})

        js = """
import fs from 'node:fs';
import { ctcPrefixBeamDecode } from './web/src/ear_frontend.js';
const cases = JSON.parse(fs.readFileSync(0, 'utf8'));
for (const c of cases) {
  const T = c.lp.length;
  const V = c.lp[0].length;
  const flat = new Float64Array(T * V);
  for (let t = 0; t < T; t++) for (let v = 0; v < V; v++) flat[t * V + v] = c.lp[t][v];
  const got = ctcPrefixBeamDecode(flat, T, V, c.pieces, c.beam, 0);
  if (got !== c.py) {
    console.error(`PARITY MISMATCH [${c.name}]: py=${JSON.stringify(c.py)} js=${JSON.stringify(got)}`);
    process.exit(1);
  }
}
console.log('CTC BEAM PY<->JS PARITY OK (' + cases.length + ' cases)');
"""
        res = subprocess.run(
            ["node", "--input-type=module", "-e", js],
            input=json.dumps(cases),
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"Py<->JS CTC beam parity failed:\n{res.stdout}\n{res.stderr}")


class TestEarAugmentationAndScaleContracts(unittest.TestCase):
    def test_train_augmentation_and_ema_signatures(self) -> None:
        from shobdo_ear import train

        sp_sig = inspect.signature(train.spec_augment)
        self.assertEqual(sp_sig.parameters["freq_masks"].default, 2)
        self.assertEqual(sp_sig.parameters["max_f"].default, 20)
        self.assertEqual(sp_sig.parameters["time_masks"].default, 4)
        self.assertAlmostEqual(sp_sig.parameters["max_t_ratio"].default, 0.10)

        snr_sig = inspect.signature(train.add_gaussian_snr_jitter)
        self.assertAlmostEqual(snr_sig.parameters["sigma_min"].default, 0.01)
        self.assertAlmostEqual(snr_sig.parameters["sigma_max"].default, 0.06)

        tr_sig = inspect.signature(train.train_ear_fc22)
        self.assertAlmostEqual(tr_sig.parameters["ema_decay"].default, 0.999)
        self.assertIsNone(tr_sig.parameters["init_from"].default)
        self.assertTrue(tr_sig.parameters["speed_perturb"].default)
        self.assertEqual(tr_sig.parameters["speed_range"].default, (0.90, 1.10))
        self.assertTrue(tr_sig.parameters["snr_jitter"].default)
        self.assertEqual(tr_sig.parameters["spec_aug_start_step"].default, 400)

        ev_sig = inspect.signature(train.evaluate_ear_samples)
        self.assertEqual(ev_sig.parameters["beam_size"].default, 1)

    def test_torch_aug_and_ema_if_available(self) -> None:
        try:
            import torch
        except ImportError:
            return
        from shobdo_ear.train import ModelEMA, add_gaussian_snr_jitter, spec_augment, speed_perturb_mel

        mel = torch.ones(100, 80)
        fast = speed_perturb_mel(mel, 0.90)
        slow = speed_perturb_mel(mel, 1.10)
        self.assertEqual(tuple(fast.shape), (90, 80))
        self.assertEqual(tuple(slow.shape), (110, 80))

        batch = torch.ones(2, 64, 80)
        batch[0, 48:, :] = 0.0
        rng = random.Random(7)
        noisy = add_gaussian_snr_jitter(batch, rng, valid_lens=[48, 64])
        self.assertEqual(float(noisy[0, 48:, :].abs().max().item()), 0.0)
        self.assertGreater(float((noisy[1] - batch[1]).abs().max().item()), 0.0)

        aug = spec_augment(batch, rng, valid_lens=[48, 64])
        self.assertEqual(tuple(aug.shape), (2, 64, 80))

        lin = torch.nn.Linear(4, 2)
        ema = ModelEMA(lin, decay=0.999)
        with torch.no_grad():
            lin.weight.add_(1.0)
        ema.update(lin)
        self.assertEqual(ema.updates, 1)
        ema_w = ema.shadow["weight"].clone()
        self.assertGreater(float((lin.weight - ema_w).abs().max().item()), 0.0)

    def test_scale_runner_verified_public_corpora_only(self) -> None:
        from scripts import autoresearch_ear_scale as ear_scale

        reg = json.loads((REPO_ROOT / "data" / "provenance_registry.json").read_text(encoding="utf-8"))
        reg_ids = {e["id"] for e in reg["entries"]}
        for cid in ear_scale.VERIFIED_PUBLIC_CORPORA:
            self.assertIn(cid, reg_ids)
        for gated in ("ai4bharat/Kathbath", "ARTPARK-IISc/Vaani", "psdn-ai/bangla-10k"):
            self.assertNotIn(gated, ear_scale.VERIFIED_PUBLIC_CORPORA)


class TestEarBudgetsAndProvenance(unittest.TestCase):
    def test_loc_budgets(self) -> None:
        py_files = sorted((REPO_ROOT / "shobdo_ear").glob("*.py"))
        js_files = sorted((REPO_ROOT / "web" / "src").glob("*ear*.js"))
        py_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in py_files)
        js_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in js_files)
        self.assertLessEqual(py_loc, 1500, f"shobdo_ear/*.py exceeded 1,500 LOC budget: {py_loc}")
        self.assertLessEqual(js_loc, 500, f"web/src/*ear*.js exceeded 500 LOC budget: {js_loc}")

    def test_verify_provenance_zero_violations(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast

        res = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(res["violations"], [], f"Provenance violations found: {res['violations']}")


if __name__ == "__main__":
    unittest.main()
