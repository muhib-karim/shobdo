"""Unit & integration tests for Top-K SAE mechanistic interpretability and EXP-INTERP-003."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tests._helpers import REPO_ROOT


class TestSAEAndCausalSteering(unittest.TestCase):
    def test_pure_python_topk_sae_fit_unit_norms_and_sparsity(self) -> None:
        from shobdo_interp.sae import BANGLA_DIALECTS, TopKSparseAutoencoder, score_monosemantic_features
        rng, d_in, protos = random.Random(123), 16, []
        for idx in range(5):
            v = [0.0] * d_in
            v[idx * 3], v[idx * 3 + 1] = 2.0, 1.2
            protos.append(v)
        x_rows = [[v + rng.gauss(0.0, 0.08) for v in protos[i % 5]] for i in range(100)]
        labels = [BANGLA_DIALECTS[i % 5] for i in range(100)]
        sae = TopKSparseAutoencoder(d_in=d_in, expansion=2, top_k=3, seed=42, backend="python")
        hist = sae.fit(x_rows, steps=60, batch_size=25, lr=0.05)
        self.assertTrue(hist["explained_variance"] > 0.65 and math.isfinite(hist["final_loss"]))
        for norm in sae.decoder_column_norms():
            self.assertAlmostEqual(norm, 1.0, places=4)
        ev = sae.evaluate(x_rows)
        self.assertTrue(ev["mean_l0"] <= 3.0 + 1e-6 and ev["explained_variance"] > 0.65 and math.isfinite(ev["mse"]))
        mono = score_monosemantic_features(sae.encode(x_rows, as_list=True), labels, target_classes=BANGLA_DIALECTS, top_k_features_per_class=2)
        self.assertGreater(mono["summary"]["macro_best_f1"], 0.65)

    def test_causal_steering_shift_and_semantic_preservation(self) -> None:
        from shobdo_interp.sae import BANGLA_DIALECTS, TopKSparseAutoencoder, evaluate_causal_steering
        d_in = 10
        sae = TopKSparseAutoencoder(d_in=d_in, expansion=2, top_k=2, seed=7, backend="python")
        sae.fit([[1.0 if j == i % 5 else 0.0 for j in range(d_in)] for i in range(40)], steps=40, batch_size=16, lr=0.04)

        def _fwd(h_steered, ex):
            vec = h_steered[0] if isinstance(h_steered[0], list) else h_steered
            return {"region_logits": {r: float(vec[i]) * 3.0 for i, r in enumerate(BANGLA_DIALECTS)},
                    "decoded_text": ex.get("standard_bangla", "আমি বাড়ি যাচ্ছি"), "semantic_embedding": vec}

        examples = [{"hidden": [1.0 if j == i else 0.0 for j in range(d_in)], "source_region": reg, "target_region": "Sylhet"}
                    for i, reg in ((0, "Barishal"), (1, "Chittagong"))]
        res = evaluate_causal_steering(sae, examples, {"Sylhet": [0, 1]}, _fwd, alphas=(0.0, 2.0))
        self.assertTrue("per_alpha" in res and len(res["per_alpha"]) == 2 and all(math.isfinite(v["mean_target_logit_shift"]) for v in res["per_alpha"].values()))

    def test_colab_exp_sae_interp_dry_run_in_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "colab_exp_sae_interp.py"), "--dry-run", "--backend", "python", "--steps", "40",
                                   "--out-dir", str(out_dir), "--work-dir", str(Path(tmp) / "work")], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads((out_dir / "sae_interp_v1.json").read_text(encoding="utf-8"))
            self.assertTrue(payload["dry_run"] and payload["experiment_id"] == "EXP-INTERP-003")
            json.dumps(payload, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
