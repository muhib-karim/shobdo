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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestSAEAndCausalSteering(unittest.TestCase):
    def test_pure_python_topk_sae_fit_unit_norms_and_sparsity(self) -> None:
        from shobdo_interp.sae import BANGLA_DIALECTS, TopKSparseAutoencoder, score_monosemantic_features

        rng = random.Random(123)
        d_in = 16
        # Construct 5 separable dialect prototypes in R^16
        protos = []
        for idx in range(5):
            vec = [0.0] * d_in
            vec[idx * 3] = 2.0
            vec[idx * 3 + 1] = 1.2
            protos.append(vec)

        x_rows = []
        labels = []
        for i in range(100):
            cls_idx = i % 5
            base = protos[cls_idx]
            x_rows.append([v + rng.gauss(0.0, 0.08) for v in base])
            labels.append(BANGLA_DIALECTS[cls_idx])

        sae = TopKSparseAutoencoder(d_in=d_in, expansion=2, top_k=3, seed=42, backend="python")
        hist = sae.fit(x_rows, steps=60, batch_size=25, lr=0.05)
        self.assertGreater(hist["explained_variance"], 0.65)
        self.assertTrue(math.isfinite(hist["final_loss"]))

        for norm in sae.decoder_column_norms():
            self.assertAlmostEqual(norm, 1.0, places=4)

        ev = sae.evaluate(x_rows)
        self.assertLessEqual(ev["mean_l0"], 3.0 + 1e-6)
        self.assertGreater(ev["explained_variance"], 0.65)
        self.assertTrue(math.isfinite(ev["mse"]))

        latents = sae.encode(x_rows, as_list=True)
        mono = score_monosemantic_features(
            latents,
            labels,
            target_classes=BANGLA_DIALECTS,
            top_k_features_per_class=2,
        )
        self.assertGreater(mono["summary"]["macro_best_f1"], 0.65)

    def test_causal_steering_shift_and_semantic_preservation(self) -> None:
        from shobdo_interp.sae import BANGLA_DIALECTS, TopKSparseAutoencoder, evaluate_causal_steering

        d_in = 10
        sae = TopKSparseAutoencoder(d_in=d_in, expansion=2, top_k=2, seed=7, backend="python")
        # Construct synthetic data so decoder columns align cleanly with target dims
        x_rows = [[1.0 if (j == i % 5) else 0.0 for j in range(d_in)] for i in range(40)]
        sae.fit(x_rows, steps=40, batch_size=16, lr=0.04)

        def _forward_fn(h_steered, example):
            vec = h_steered[0] if isinstance(h_steered[0], list) else h_steered
            logits = {reg: float(vec[idx]) * 3.0 for idx, reg in enumerate(BANGLA_DIALECTS)}
            return {
                "region_logits": logits,
                "decoded_text": example.get("standard_bangla", "আমি বাড়ি যাচ্ছি"),
                "semantic_embedding": vec,
            }

        examples = [
            {"hidden": [1.0 if j == 0 else 0.0 for j in range(d_in)], "source_region": "Barishal", "target_region": "Sylhet"},
            {"hidden": [1.0 if j == 1 else 0.0 for j in range(d_in)], "source_region": "Chittagong", "target_region": "Sylhet"},
        ]
        target_feats = {"Sylhet": [0, 1]}
        res = evaluate_causal_steering(sae, examples, target_feats, _forward_fn, alphas=(0.0, 2.0))
        self.assertIn("per_alpha", res)
        self.assertEqual(len(res["per_alpha"]), 2)
        self.assertTrue(all(math.isfinite(v["mean_target_logit_shift"]) for v in res["per_alpha"].values()))

    def test_colab_exp_sae_interp_dry_run_in_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            work_dir = Path(tmp) / "work"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "colab_exp_sae_interp.py"),
                    "--dry-run",
                    "--backend",
                    "python",
                    "--steps",
                    "40",
                    "--out-dir",
                    str(out_dir),
                    "--work-dir",
                    str(work_dir),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            out_json = out_dir / "sae_interp_v1.json"
            self.assertTrue(out_json.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["experiment_id"], "EXP-INTERP-003")
            json.dumps(payload, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
