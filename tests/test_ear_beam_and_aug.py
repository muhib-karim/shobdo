"""Unit tests for Shobdo Ear CTC Prefix Beam Search (Py <-> JS 1:1 parity), acoustic augmentation/EMA, LOC budgets, and clean-room provenance."""
from __future__ import annotations

import inspect
import json
import math
import random
import subprocess
import unittest

from tests._helpers import REPO_ROOT, probs_to_logp


class TestEarCtcPrefixBeamSearch(unittest.TestCase):
    def test_merges_duplicate_paths_and_beats_greedy_on_split_tie(self) -> None:
        from shobdo_ear.frontend import ctc_greedy_decode, ctc_prefix_beam_decode
        pieces = ["<blank>", "\u2581আ", "ম", "\u2581ক"]
        lp = probs_to_logp([[1e-6, 0.45, 1e-6, 0.55 - 2e-6], [0.40, 0.40, 1e-6, 0.20 - 1e-6], [0.01, 1e-6, 0.99 - 2e-6, 1e-6]])
        greedy_ids = [max(range(len(r)), key=lambda i: r[i]) for r in lp]
        self.assertEqual((ctc_greedy_decode(greedy_ids, pieces), ctc_prefix_beam_decode(lp, pieces, beam_size=8)), ("কম", "আম"))

    def test_blank_skip_preserves_repeat_separation_and_nfc_nukta(self) -> None:
        from shobdo_ear.frontend import ctc_greedy_decode, ctc_prefix_beam_decode
        pieces = ["<blank>", "আ", "\u2581বা", "ড\u09bcি", "\u2581যাব"]
        lp_rep = probs_to_logp([[0.01, 0.98, 0.003, 0.003, 0.004], [0.999, 0.00025, 0.00025, 0.00025, 0.00025], [0.01, 0.98, 0.003, 0.003, 0.004]])
        self.assertEqual(ctc_prefix_beam_decode(lp_rep, pieces, beam_size=8), "আআ")
        lp_nuk = probs_to_logp([[0.998, 0.0005, 0.0005, 0.0005, 0.0005], [0.05, 0.01, 0.92, 0.01, 0.01], [0.05, 0.01, 0.92, 0.01, 0.01],
                                [0.997, 0.00075, 0.00075, 0.00075, 0.00075], [0.05, 0.01, 0.01, 0.92, 0.01], [0.05, 0.01, 0.01, 0.01, 0.92]])
        greedy_ids = [max(range(len(r)), key=lambda i: r[i]) for r in lp_nuk]
        self.assertEqual((ctc_greedy_decode(greedy_ids, pieces), ctc_prefix_beam_decode(lp_nuk, pieces, beam_size=8)), ("বা\u09dcি যাব", "বা\u09dcি যাব"))

    def test_edge_cases_empty_and_all_blank(self) -> None:
        from shobdo_ear.frontend import ctc_prefix_beam_decode
        pieces = ["<blank>", "আ", "ম"]
        self.assertEqual(ctc_prefix_beam_decode([], pieces, beam_size=8), "")
        self.assertEqual(ctc_prefix_beam_decode([[0.0, -5.0, -5.0]], pieces, beam_size=0), "")
        self.assertEqual(ctc_prefix_beam_decode(probs_to_logp([[0.999, 0.0005, 0.0005]] * 10), pieces, beam_size=8), "")

    def test_py_js_exact_parity_via_node(self) -> None:
        from shobdo_ear.frontend import ctc_prefix_beam_decode
        p1 = ["<blank>", "\u2581আ", "ম", "\u2581ক"]
        lp1 = probs_to_logp([[1e-6, 0.45, 1e-6, 0.55 - 2e-6], [0.40, 0.40, 1e-6, 0.20 - 1e-6], [0.01, 1e-6, 0.99 - 2e-6, 1e-6]])
        p2 = ["<blank>", "আ", "\u2581বা", "ড\u09bcি", "য\u09bc", "\u2581যাব"]
        lp2 = probs_to_logp([[0.999, 0.0002, 0.0002, 0.0002, 0.0002, 0.0002], [0.10, 0.05, 0.80, 0.02, 0.02, 0.01], [0.35, 0.02, 0.35, 0.25, 0.02, 0.01],
                             [0.05, 0.02, 0.02, 0.85, 0.04, 0.02], [0.997, 0.0006, 0.0006, 0.0006, 0.0006, 0.0006], [0.05, 0.02, 0.02, 0.02, 0.85, 0.04], [0.05, 0.02, 0.02, 0.02, 0.04, 0.85]])
        rng = random.Random(20261207)
        toks = ["\u2581আমি", "\u2581আজ", "\u2581অফিসে", "\u2581যাব", "ড\u09bcি", "office", "meeting", "র", "ন", "ক"]
        p3, lp3 = ["<blank>"] + [toks[i % len(toks)] for i in range(1024)], []
        for t in range(48):
            if t % 3 != 1:
                pr = [0.002 / 1024.0] * 1025
                pr[0] = 0.998
            else:
                pr = [1e-7] * 1025
                pr[0] = 0.22
                for _ in range(4):
                    pr[rng.randint(1, 1024)] += rng.uniform(0.10, 0.30)
                s = sum(pr)
                pr = [x / s for x in pr]
            lp3.append([round(math.log(x), 5) for x in pr])
        cases = [{"name": n, "pieces": ps, "lp": lp, "beam": 8, "py": ctc_prefix_beam_decode(lp, ps, 8)}
                 for n, ps, lp in (("split_tie", p1, lp1), ("nukta_and_skip", p2, lp2), ("v1025_spiky", p3, lp3))]
        js = """import fs from 'node:fs'; import { ctcPrefixBeamDecode } from './web/src/ear_frontend.js';
for (const c of JSON.parse(fs.readFileSync(0, 'utf8'))) {
  const T = c.lp.length, V = c.lp[0].length, flat = new Float64Array(T * V);
  for (let t = 0; t < T; t++) for (let v = 0; v < V; v++) flat[t * V + v] = c.lp[t][v];
  if (ctcPrefixBeamDecode(flat, T, V, c.pieces, c.beam, 0) !== c.py) process.exit(1);
}"""
        res = subprocess.run(["node", "--input-type=module", "-e", js], input=json.dumps(cases), cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)


class TestEarAugmentationAndScaleContracts(unittest.TestCase):
    def test_train_augmentation_and_ema_signatures(self) -> None:
        from shobdo_ear import train
        sp, snr, tr, ev = (inspect.signature(getattr(train, n)).parameters for n in ("spec_augment", "add_gaussian_snr_jitter", "train_ear_fc22", "evaluate_ear_samples"))
        self.assertEqual((sp["freq_masks"].default, sp["max_f"].default, sp["time_masks"].default), (2, 20, 4))
        self.assertAlmostEqual(sp["max_t_ratio"].default, 0.10)
        self.assertAlmostEqual(snr["sigma_min"].default, 0.01)
        self.assertAlmostEqual(snr["sigma_max"].default, 0.06)
        self.assertAlmostEqual(tr["ema_decay"].default, 0.999)
        self.assertEqual((tr["init_from"].default, tr["speed_perturb"].default, tr["speed_range"].default, tr["snr_jitter"].default, tr["spec_aug_start_step"].default, ev["beam_size"].default),
                         (None, True, (0.90, 1.10), True, 400, 1))

    def test_torch_aug_and_ema_if_available(self) -> None:
        try:
            import torch
        except ImportError:
            return
        from shobdo_ear.train import ModelEMA, add_gaussian_snr_jitter, spec_augment, speed_perturb_mel
        mel = torch.ones(100, 80)
        self.assertEqual((tuple(speed_perturb_mel(mel, 0.90).shape), tuple(speed_perturb_mel(mel, 1.10).shape)), ((90, 80), (110, 80)))
        batch = torch.ones(2, 64, 80)
        batch[0, 48:, :] = 0.0
        rng = random.Random(7)
        noisy = add_gaussian_snr_jitter(batch, rng, valid_lens=[48, 64])
        self.assertEqual(float(noisy[0, 48:, :].abs().max().item()), 0.0)
        self.assertGreater(float((noisy[1] - batch[1]).abs().max().item()), 0.0)
        self.assertEqual(tuple(spec_augment(batch, rng, valid_lens=[48, 64]).shape), (2, 64, 80))
        lin = torch.nn.Linear(4, 2)
        ema = ModelEMA(lin, decay=0.999)
        with torch.no_grad():
            lin.weight.add_(1.0)
        ema.update(lin)
        self.assertTrue(ema.updates == 1 and float((lin.weight - ema.shadow["weight"].clone()).abs().max().item()) > 0.0)

    def test_scale_runner_verified_public_corpora_only(self) -> None:
        from scripts import autoresearch_ear_scale as ear_scale
        reg_ids = {e["id"] for e in json.loads((REPO_ROOT / "data" / "provenance_registry.json").read_text(encoding="utf-8"))["entries"]}
        for cid in ear_scale.VERIFIED_PUBLIC_CORPORA:
            self.assertIn(cid, reg_ids)
        for gated in ("ai4bharat/Kathbath", "ARTPARK-IISc/Vaani", "psdn-ai/bangla-10k"):
            self.assertNotIn(gated, ear_scale.VERIFIED_PUBLIC_CORPORA)


class TestEarBudgetsAndProvenance(unittest.TestCase):
    def test_loc_budgets(self) -> None:
        self.assertLessEqual(sum(len(p.read_text(encoding="utf-8").splitlines()) for p in (REPO_ROOT / "shobdo_ear").glob("*.py")), 1500)
        ear_js = [p for p in (REPO_ROOT / "web" / "src").glob("*ear*.js") if p.name != "onnx_clear.js"]
        self.assertLessEqual(sum(len(p.read_text(encoding="utf-8").splitlines()) for p in ear_js), 500)

    def test_verify_provenance_zero_violations(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast
        self.assertEqual(verify_registry_and_ast(REPO_ROOT)["violations"], [])


if __name__ == "__main__":
    unittest.main()
