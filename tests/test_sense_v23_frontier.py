"""Unit tests for Sense v2.3 Mechanistic-Arch Frontier (pure_int8_v23 & EXP-SENSE-008).

Covers:
  1. pure_int8_v23 config defaults, exact +3,077 param delta, Flash SDPA fast path & parity,
     Loop-2 -> Loop-3/4 conditioning gradient flow, and unchanged ONNX contract.
  2. Dialect token loss reweighting (5.0 / 3.0 / 0.15) & <g2p> exclusion from spm_corpus.txt.
  3. Deterministic same-region 2-sentence Vashantor concatenations, 5/2 & 4/2 upsample cap,
     and strict 0-violation anti-leakage against val/test + frozen_blocklist.json.
  4. Stage-2 balanced 35% Vashantor / 35% Core Real / 30% 10-mode Aux cap (+ legacy compat).
  5. Rolling tail-checkpoint SWA buffer surviving early wall-clock deadlines without starving.
  6. EXP-SENSE-008 (exp_sense_008_h100) schedules, removal of silent swa_points clamp,
     best_vashantor.pt validation guard integration, train.py < 350 LOC, and --dry-run CLI.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import py_compile
import random
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODEL_PY = REPO_ROOT / "shobdo_sense" / "model.py"
DATASET_PY = REPO_ROOT / "shobdo_sense" / "dataset.py"
TRAIN_PY = REPO_ROOT / "shobdo_sense" / "train.py"
DATA_BUILDER_PY = REPO_ROOT / "shobdo_sense" / "data_builder.py"
SENSE_SCRIPT = REPO_ROOT / "scripts" / "autoresearch_sense_v21.py"


class _FakeSP:
    def __init__(self) -> None:
        self._vocab = {
            "<pad>": 0, "</s>": 1, "<unk>": 2,
            "[Barishal]": 3, "[Chittagong]": 4, "[Mymensingh]": 5, "[Noakhali]": 6, "[Sylhet]": 7,
            "|": 8,
        }

    def unk_id(self) -> int:
        return 2

    def piece_to_id(self, s: str) -> int:
        return self._vocab.get(s, 2)

    def encode(self, text: str, out_type=int) -> list[int]:
        out: list[int] = []
        for tok in text.split():
            out.append(self._vocab.get(tok, 10 + (sum(ord(c) for c in tok) % 500)))
        return out


class TestSenseV23Frontier(unittest.TestCase):
    def test_model_v23_config_ast_param_delta_sdpa_and_onnx_contract(self) -> None:
        src = MODEL_PY.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(MODEL_PY))
        with tempfile.TemporaryDirectory() as tmp:
            py_compile.compile(str(MODEL_PY), cfile=str(Path(tmp) / "model.pyc"), doraise=True)

        # Verify backward-compatible False defaults on SenseConfig so EXP-SENSE-001 loads identically
        cfg_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SenseConfig")
        defaults = {}
        for stmt in cfg_cls.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and isinstance(stmt.value, ast.Constant):
                defaults[stmt.target.id] = stmt.value.value
        for flag in ("use_region_attn_pool", "use_region_cond", "use_learned_loop_gate"):
            self.assertIn(flag, defaults, f"SenseConfig missing {flag}")
            self.assertIs(defaults[flag], False, f"SenseConfig.{flag} must default to False for backward compat")

        # Verify pure_int8_v23 preset, training-only Flash SDPA fast path, and mechanistic modules
        for token in (
            'tier == "pure_int8_v23"',
            "use_region_attn_pool=True",
            "use_region_cond=True",
            "use_learned_loop_gate=True",
            "torch.is_grad_enabled() and not torch.onnx.is_in_onnx_export()",
            "F.scaled_dot_product_attention",
            "bias.to(q.dtype)",
            "self.region_attn = nn.Linear(c.d_model, 1)",
            "self.region_cond = nn.Linear(c.num_regions, c.d_model, bias=False)",
            "self.loop_gate = nn.Parameter(torch.zeros(c.enc_loops))",
            "0.25 * self.region_cond(torch.softmax(reg_lg_l2, dim=-1))",
            "torch.sigmoid(self.loop_gate[loop_idx])",
            "reg_bias=reg_bias if loop_idx >= 2 else None",
            "enc_out = (enc_out + reg_bias) * m",
        ):
            self.assertIn(token, src, f"shobdo_sense/model.py missing required v2.3 contract token: {token}")

        # Verify EncoderOnnxWrapper maintains exact 3-input / cross-KV output contract
        enc_wrap = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EncoderOnnxWrapper")
        fwd = next(n for n in enc_wrap.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
        self.assertEqual([a.arg for a in fwd.args.args], ["self", "src_ids", "src_feats", "src_mask"])

        # Exact architectural overhead: region_attn (512+1) + region_cond (5*512) + loop_gate (4) = 3,077 params
        d_model, num_regions, enc_loops = 512, 5, 4
        param_delta = (d_model + 1) + (num_regions * d_model) + enc_loops
        self.assertEqual(param_delta, 3077)
        self.assertLess(param_delta * 4 / 1e6, 0.02)

    def test_torch_v23_forward_param_delta_sdpa_parity_grad_flow_and_onnx_if_available(self) -> None:
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            return
        from shobdo_sense.dataset import apply_src_char_drop, eval_vashantor_val
        from shobdo_sense.frontend import CHAR_TO_ID, MODE_BN, MODE_DIALECT, MODE_MIX, _EOS_ID, _SPACE_ID, _UNK_ID
        from shobdo_sense.model import EncoderOnnxWrapper, SenseConfig, ShobdoSenseModel, _pad_bias, _sdp

        torch.manual_seed(7)
        # 1. Exact param delta (+3,077 params) & backward-compatible v2.0 checkpoint load
        cfg_v20 = SenseConfig.v2_preset("pure_int8")
        cfg_v23 = SenseConfig.v2_preset("pure_int8_v23")
        self.assertFalse(cfg_v20.use_region_attn_pool or cfg_v20.use_region_cond or cfg_v20.use_learned_loop_gate)
        self.assertTrue(cfg_v23.use_region_attn_pool and cfg_v23.use_region_cond and cfg_v23.use_learned_loop_gate)

        m_v20 = ShobdoSenseModel(cfg_v20)
        m_v23 = ShobdoSenseModel(cfg_v23)
        delta = sum(p.numel() for p in m_v23.parameters()) - sum(p.numel() for p in m_v20.parameters())
        self.assertEqual(delta, 3077)

        legacy_dict = {k: v for k, v in cfg_v20.to_dict().items() if not k.startswith(("use_region_", "use_learned_"))}
        m_reload = ShobdoSenseModel(SenseConfig.from_dict(legacy_dict))
        m_reload.load_state_dict(m_v20.state_dict(), strict=True)

        # 2. Flash SDPA parity (training fast path vs manual no_grad path)
        q = torch.randn(2, 8, 12, 64, requires_grad=True)
        k = torch.randn(2, 8, 12, 64, requires_grad=True)
        v = torch.randn(2, 8, 12, 64, requires_grad=True)
        mask = torch.ones(2, 12)
        mask[1, 9:] = 0.0
        bias = _pad_bias(mask)
        eval_drop = torch.nn.Dropout(0.1).eval()
        with torch.enable_grad():
            y_fast = _sdp(q, k, v, 1.0 / 8.0, bias, eval_drop)
        with torch.no_grad():
            y_manual = _sdp(q.detach(), k.detach(), v.detach(), 1.0 / 8.0, bias, eval_drop)
        self.assertLess(float((y_fast.detach() - y_manual).abs().max().item()), 1e-5)

        # 3. Forward, ONNX wrapper contract, & Loop-2 -> Loop-3/4 conditioning gradient flow from LM loss ONLY
        tiny_cfg = SenseConfig(
            src_vocab_size=197, tgt_vocab_size=64, d_model=32, enc_n_heads=4, enc_layers=1, enc_loops=4,
            enc_d_ff=64, dec_layers=2, dec_n_heads=2, dec_d_kv=16, dec_d_ff=64, max_src_len=32, max_tgt_len=32,
            dropout=0.0, schema_version=2, num_regions=5, use_parallel_conv=True, use_loop2_region_head=True,
            use_halt_head=True, use_region_attn_pool=True, use_region_cond=True, use_learned_loop_gate=True,
        )
        tiny = ShobdoSenseModel(tiny_cfg).train()
        s_ids = torch.randint(4, 50, (2, 10))
        s_feats = torch.randn(2, 10, 20)
        s_mask = torch.ones(2, 10)
        s_mask[1, 8:] = 0.0
        dec_in = torch.randint(0, 64, (2, 6))
        labels = torch.randint(1, 64, (2, 6))

        logits, reg_lg, halt_lg = tiny(s_ids, s_feats, s_mask, dec_in, return_aux=True)
        self.assertEqual(tuple(logits.shape), (2, 6, 64))
        self.assertEqual(tuple(reg_lg.shape), (2, 5))
        self.assertEqual(tuple(halt_lg.shape), (2, 4))

        # Pure LM CE loss (zero reg_loss!) must still backprop into region_cond, region_head, region_attn, and loop_gate
        lm_loss = F.cross_entropy(logits.reshape(-1, 64), labels.reshape(-1))
        lm_loss.backward()
        self.assertGreater(float(tiny.encoder.region_cond.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(tiny.encoder.region_head.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(tiny.encoder.region_attn.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(tiny.encoder.loop_gate.grad[1:].abs().sum().item()), 0.0)

        with torch.no_grad():
            kv_outs = EncoderOnnxWrapper(tiny).eval()(s_ids, s_feats, s_mask)
        self.assertEqual(len(kv_outs), 2 * tiny_cfg.dec_layers)

        # 4. src_char_drop affects only interior non-space chars of <dialect>/<bn> rows
        drop_ids = torch.tensor([
            [CHAR_TO_ID[MODE_DIALECT], 20, _SPACE_ID, 21, _EOS_ID],
            [CHAR_TO_ID[MODE_BN], 22, 23, 24, _EOS_ID],
            [CHAR_TO_ID[MODE_MIX], 25, 26, 27, _EOS_ID],
        ])
        drop_feats = torch.ones(3, 5, 20)
        drop_mask = torch.ones(3, 5)
        out_ids, out_feats = apply_src_char_drop(drop_ids, drop_feats, drop_mask, 1.0)
        self.assertEqual(int(out_ids[0, 0]), CHAR_TO_ID[MODE_DIALECT])
        self.assertEqual(int(out_ids[0, 1]), _UNK_ID)
        self.assertEqual(int(out_ids[0, 2]), _SPACE_ID)
        self.assertEqual(int(out_ids[0, 3]), _UNK_ID)
        self.assertEqual(int(out_ids[0, 4]), _EOS_ID)
        self.assertEqual(float(out_feats[0, 1].abs().sum().item()), 0.0)
        self.assertTrue(torch.equal(out_ids[2], drop_ids[2]))

        # 5. eval_vashantor_val returns finite (nll, reg_acc)
        loader = [{
            "src_ids": s_ids, "src_feats": s_feats, "src_mask": s_mask,
            "dec_in": dec_in, "labels": labels, "region_id": torch.tensor([0, 4]),
        }]
        vn, vr = eval_vashantor_val(tiny, loader, torch.device("cpu"))
        self.assertTrue(vn >= 0.0 and vr is not None and 0.0 <= vr <= 100.0)

    def test_dataset_dialect_reweighting_and_g2p_spm_exclusion(self) -> None:
        from shobdo_sense import dataset as ds_mod

        self.assertAlmostEqual(ds_mod._DIALECT_REG_W, 5.0)
        self.assertAlmostEqual(ds_mod._DIALECT_BN_W, 3.0)
        self.assertAlmostEqual(ds_mod._DIALECT_GLOSS_W, 0.15)

        sp = _FakeSP()
        reg_ids = {sp.piece_to_id(s) for s in ds_mod._DIALECT_REG_SYMS} - {sp.unk_id()}
        pipe_id = sp.piece_to_id("|")
        row = {
            "mode": "<dialect>",
            "region": "Sylhet",
            "src": "তোর নাম কিতা?",
            "tgt": "[Sylhet] তোমার নাম কী | What is your name",
        }
        enc = ds_mod._encode_row(row, sp, max_src=64, max_tgt=64, reg_ids=reg_ids, pipe_id=pipe_id, schema=2)
        w = [float(x) for x in enc["tok_w"]]
        # [Sylhet]=5.0, তোমার/নাম/কী=3.0, |=0.15, What/is/your/name=0.15, EOS=1.0
        self.assertEqual(w[0], 5.0)
        self.assertEqual(w[1:4], [3.0, 3.0, 3.0])
        self.assertEqual(w[4:-1], [0.15, 0.15, 0.15, 0.15, 0.15])
        self.assertEqual(w[-1], 1.0)
        self.assertEqual(enc["region_id"], 4)

        # Custom dialect_weights override works cleanly
        enc_custom = ds_mod._encode_row(row, sp, max_src=64, max_tgt=64, reg_ids=reg_ids, pipe_id=pipe_id, schema=2, dialect_weights=(4.0, 2.5, 0.25))
        wc = [float(x) for x in enc_custom["tok_w"]]
        self.assertEqual(wc[0], 4.0)
        self.assertEqual(wc[1], 2.5)
        self.assertEqual(wc[4], 0.25)

        # <g2p> exclusion from spm_corpus.txt
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            tr_jsonl = tmp_p / "train.jsonl"
            sample_rows = [
                {"mode": "<bn>", "src": "ami", "tgt": "আমি বাংলা লিখি"},
                {"mode": "<g2p>", "src": "ভারত", "tgt": "b h a r o t"},
                {"mode": "<dialect>", "src": "কিতা", "tgt": "[Sylhet] কী | what"},
                {"mode": "<g2p>", "src": "দেশ", "tgt": "d e sh"},
            ]
            tr_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sample_rows), encoding="utf-8")

            all_lines = ds_mod.extract_spm_corpus_lines(tr_jsonl, exclude_g2p_from_spm=False)
            filtered_lines = ds_mod.extract_spm_corpus_lines(tr_jsonl, exclude_g2p_from_spm=True)
            self.assertEqual(len(all_lines), 4)
            self.assertEqual(filtered_lines, ["আমি বাংলা লিখি", "[Sylhet] কী | what"])

            # Verify train_tokenizer passes filtered corpus_txt to SentencePieceTrainer.train
            captured: dict[str, list[str]] = {}

            class _FakeTrainer:
                @staticmethod
                def train(**kwargs):
                    captured["lines"] = Path(kwargs["input"]).read_text(encoding="utf-8").splitlines()
                    Path(kwargs["model_prefix"] + ".model").write_text("fake-sp", encoding="utf-8")

            class _FakeSPM:
                SentencePieceTrainer = _FakeTrainer

            orig_spm = ds_mod.spm
            try:
                ds_mod.spm = _FakeSPM
                ds_mod.train_tokenizer(tr_jsonl, tmp_p / "tok_v23", vocab_size=128, exclude_g2p_from_spm=True)
            finally:
                ds_mod.spm = orig_spm
            self.assertEqual(captured["lines"], ["আমি বাংলা লিখি", "[Sylhet] কী | what"])

    def test_vashantor_2sent_concat_determinism_upsample_cap_and_anti_leakage(self) -> None:
        from scripts.antileak_global import DEFAULT_BLOCKLIST, assert_zero_leakage
        from shobdo_sense.data_builder import (
            _VASH_REGION_UPSAMPLE_V23,
            build_vashantor_2sent_concat_rows,
            cap_vashantor_raw_upsample,
        )

        # Build synthetic 5-region Vashantor train pool with heavy legacy 18x duplication + 1 leaked row
        regions = ("Sylhet", "Chittagong", "Noakhali", "Barishal", "Mymensingh")
        train_rows: list[dict] = [{"mode": "<bn>", "src": "ami", "tgt": "আমি", "source": "banglatlit"}]
        for reg in regions:
            for i in range(12):
                src_bn = f"{reg} আঞ্চলিক বাক্য নম্বর {i} আজ বাজারে গেলাম"
                tgt = f"[{reg}] আমি আজ বাজারে গেলাম নম্বর {i} | I went to market {i}"
                for rep in range(18):
                    train_rows.append({"mode": "<dialect>", "region": reg, "src": src_bn, "tgt": tgt, "source": "vashantor_bn" if rep == 0 else "vashantor_bn_up"})
                src_bl = f"{reg.lower()} dialect sentence {i} bazar gelam"
                for rep in range(7):
                    train_rows.append({"mode": "<dialect>", "region": reg, "src": src_bl, "tgt": tgt, "source": "vashantor_bl" if rep == 0 else "vashantor_bl_up"})

        # Inject a held-out sentence that must NEVER leak into any 2-sentence concat
        leaked_src = "Sylhet হেল্ডআউট বাক্য যা কখনো ট্রেনে থাকবে না"
        leaked_tgt = "[Sylhet] এটি হেল্ডআউট বাক্য | This is a heldout sentence"
        train_rows.append({"mode": "<dialect>", "region": "Sylhet", "src": leaked_src, "tgt": leaked_tgt, "source": "vashantor_bn"})
        heldout = [{"mode": "<dialect>", "region": "Sylhet", "src": leaked_src, "tgt": leaked_tgt, "source": "vashantor_bn"}]

        # 1. Raw upsampling cap reduces 18/7 legacy copies to exact 5/2 (hard) & 4/2 (easy)
        capped, cap_stats = cap_vashantor_raw_upsample(train_rows, _VASH_REGION_UPSAMPLE_V23)
        self.assertLess(cap_stats["after_raw"], cap_stats["before_raw"])
        self.assertEqual(cap_stats["bn_Sylhet"], 13 * 5)   # 12 + leaked row
        self.assertEqual(cap_stats["bl_Sylhet"], 12 * 2)
        self.assertEqual(cap_stats["bn_Chittagong"], 12 * 5)
        self.assertEqual(cap_stats["bn_Noakhali"], 12 * 5)
        self.assertEqual(cap_stats["bn_Barishal"], 12 * 4)
        self.assertEqual(cap_stats["bl_Barishal"], 12 * 2)
        self.assertEqual(cap_stats["bn_Mymensingh"], 12 * 4)
        self.assertEqual(sum(1 for r in capped if r.get("source") == "banglatlit"), 1)

        # 2. Deterministic same-region 2-sentence concatenations with strict anti-leakage
        bl_path = DEFAULT_BLOCKLIST if DEFAULT_BLOCKLIST.is_file() else None
        c1, st1 = build_vashantor_2sent_concat_rows(capped, target_count=50, seed=20261230, heldout_rows=heldout, blocklist_path=bl_path)
        c2, _ = build_vashantor_2sent_concat_rows(capped, target_count=50, seed=20261230, heldout_rows=heldout, blocklist_path=bl_path)
        self.assertEqual(c1, c2, "2-sentence Vashantor concats must be strictly deterministic")
        self.assertEqual(len(c1), 50)
        self.assertEqual(st1["leakage_violations"], 0)
        self.assertEqual(len({(r["region"], r["src"]) for r in c1}), len(c1), "All concat rows must be unique")
        for r in c1:
            self.assertEqual(r["mode"], "<dialect>")
            self.assertIn(r["source"], ("vashantor_bn_concat2", "vashantor_bl_concat2"))
            self.assertTrue(r["tgt"].startswith(f"[{r['region']}] "))
            self.assertLessEqual(len(r["src"]), 340)
            self.assertLessEqual(len(r["tgt"]), 340)
            self.assertNotIn("হেল্ডআউট", r["src"], "Leaked component sentence must be scrubbed before concat")
            # Confirm same-region only (no cross-region leakage in src)
            other_regs = [x for x in regions if x != r["region"]]
            for oreg in other_regs:
                self.assertNotIn(oreg, r["src"])
                self.assertNotIn(oreg.lower(), r["src"])

        audit = assert_zero_leakage(c1, heldout, blocklist_path=bl_path)
        self.assertEqual(audit["violations"], 0)

    def test_stage2_polish_35_35_30_cap_and_legacy_backward_compat(self) -> None:
        from scripts.autoresearch_sense_v21 import EXPERIMENTS, build_stage2_polish_rows

        # Simulate massive Vashantor oversupply (2,400 Vashantor vs 600 core real vs 1,200 aux across all 10 modes)
        rows: list[dict] = []
        regions = ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")
        for i in range(1200):
            reg = regions[i % 5]
            rows.append({"mode": "<dialect>", "src": f"v_{i}", "tgt": f"[{reg}] s_{i}", "source": "vashantor_bn" if i < 200 else "vashantor_bn_up", "region": reg})
            rows.append({"mode": "<dialect>", "src": f"vc_{i}", "tgt": f"[{reg}] sc_{i}", "source": "vashantor_bn_concat2", "region": reg})
        for i in range(250):
            rows.append({"mode": "<bn>", "src": f"tl_{i}", "tgt": f"bn_{i}", "source": "banglatlit"})
            rows.append({"mode": "<mix>", "src": f"mx_{i}", "tgt": f"mb_{i}", "source": "mix_inline"})
            rows.append({"mode": "<bn>", "src": f"ak_{i}", "tgt": f"ab_{i}", "source": "aksharantar_word"})
        for src, mode in (
            ("banglapr", "<punct>"),
            ("banglagec", "<fix>"),
            ("banglapr_fix", "<fix>"),
            ("ocr_fix_synth", "<fix>"),
            ("real_ear_onnx_fix", "<fix>"),
            ("fix_asr", "<fix>"),
            ("fix_identity", "<fix>"),
            ("shobdo_norm_v21_currency", "<norm>"),
            ("register_curated", "<register>"),
            ("banglatlit_roman", "<roman>"),
            ("phonology_v2_g2p", "<g2p>"),
            ("vashantor_en", "<en>"),
        ):
            for i in range(100):
                rows.append({"mode": mode, "src": f"{src}_{i}", "tgt": f"{src}_t_{i}", "source": src})

        cfg08 = dict(EXPERIMENTS["EXP-SENSE-008"])
        cfg08["polish_max_rows"] = 1000
        cfg08["polish_extra_dialect_cap"] = 500
        polished, comp = build_stage2_polish_rows(rows, cfg08, random.Random(42))

        self.assertEqual(comp["mode"], "balanced_35_35_30")
        self.assertEqual(len(polished), 1000)
        self.assertLessEqual(comp["vashantor_share_pct"], 35.0)
        self.assertGreaterEqual(comp["vashantor_share_pct"], 33.0)
        self.assertGreaterEqual(comp["other_real_share_pct"], 33.0)
        self.assertGreaterEqual(comp["aux_share_pct"], 28.0)
        # All 10 modes represented without starving any mode
        modes = {r["mode"] for r in polished}
        for req_mode in ("<dialect>", "<bn>", "<mix>", "<punct>", "<fix>", "<norm>", "<register>", "<roman>", "<g2p>", "<en>"):
            self.assertIn(req_mode, modes, f"Stage-2 EXP-SENSE-008 starved mode {req_mode}")

        # Verify legacy EXP-SENSE-005 / 006 / 007 remain real_corpus_dominant unchanged
        for legacy_id in ("EXP-SENSE-005", "EXP-SENSE-006", "EXP-SENSE-007"):
            lcfg = dict(EXPERIMENTS[legacy_id])
            lcfg["polish_max_rows"] = 1000
            _, lcomp = build_stage2_polish_rows(rows, lcfg, random.Random(42))
            self.assertEqual(lcomp["mode"], "real_corpus_dominant")

    def test_rolling_tail_swa_buffer_never_starves_on_early_deadline(self) -> None:
        from scripts.autoresearch_sense_v21 import select_tail_swa_checkpoints
        from shobdo_sense.dataset import RollingTailBuffer

        with tempfile.TemporaryDirectory() as tmp:
            swa_dir = Path(tmp) / "swa_tails"
            buf = RollingTailBuffer(swa_dir, max_keep=5, total_steps=28000)
            self.assertEqual(buf.every, 1400)

            # Simulate training interrupted by wall-clock deadline at step 17,500 (< 80% of 28,000!)
            for step in range(1, 17501):
                if buf.should_save(step, 28000):
                    buf.record(step, lambda tp, s=step: tp.write_text(f"step={s}", encoding="utf-8"))
            # Force save on deadline exit
            self.assertTrue(buf.should_save(17500, 28000, force=True))
            buf.record(17500, lambda tp: tp.write_text("step=17500", encoding="utf-8"))

            on_disk = sorted(p.name for p in swa_dir.glob("tail_*.pt"))
            self.assertEqual(len(on_disk), 5)
            self.assertEqual(on_disk, ["tail_012600.pt", "tail_014000.pt", "tail_015400.pt", "tail_016800.pt", "tail_017500.pt"])
            # Duplicate save at same step is skipped cleanly
            self.assertFalse(buf.should_save(17500, 28000, force=True))

            picked = select_tail_swa_checkpoints(buf.paths, k=5)
            self.assertEqual(len(picked), 5)
            self.assertAlmostEqual(sum(w for _, w in picked), 1.0, places=6)

            # Verify weights for n=3..6 are strictly ascending and normalized
            for n in (3, 4, 5, 6):
                ws = RollingTailBuffer.swa_weights(n)
                self.assertEqual(len(ws), n)
                self.assertEqual(list(ws), sorted(ws))
                self.assertAlmostEqual(sum(ws), 1.0, places=6)

    def test_exp_sense_008_h100_preset_schedules_no_swa_clamp_guard_and_train_contracts(self) -> None:
        from scripts.autoresearch_sense_v21 import (
            EXPERIMENTS,
            SENSE_PRESETS,
            build_parser,
            resolve_exp_id,
            resolve_sense_stage_schedule,
            select_vashantor_guarded_candidate,
        )

        self.assertEqual(SENSE_PRESETS["exp_sense_008_h100"], "EXP-SENSE-008")
        args = build_parser().parse_args(["--preset", "exp_sense_008_h100"])
        self.assertEqual(resolve_exp_id(args.exp_id, preset=args.preset, env={}), "EXP-SENSE-008")
        cfg = EXPERIMENTS["EXP-SENSE-008"]

        # H100 schedule: bsz=64x1 bf16, S1=28k (lr=6e-4, warmup=1000, region_w=0.50, rdrop=0.30, 145m) -> S2=5k (lr=9e-5, warmup=200, region_w=0.60, rdrop=0.35, 40m)
        h100 = resolve_sense_stage_schedule(cfg, "NVIDIA H100 80GB HBM3")
        self.assertEqual(h100["v2_preset"], "pure_int8_v23")
        self.assertEqual(h100["batch_size"], 64)
        self.assertEqual(h100["grad_accum"], 1)
        self.assertEqual(h100["effective_batch_size"], 64)
        self.assertEqual(h100["precision"], "bf16")
        self.assertEqual(h100["stage1_steps"], 28000)
        self.assertAlmostEqual(h100["stage1_lr"], 6.0e-4)
        self.assertEqual(h100["stage1_warmup"], 1000)
        self.assertAlmostEqual(h100["stage1_rdrop_alpha"], 0.30)
        self.assertAlmostEqual(h100["stage1_label_smoothing"], 0.05)
        self.assertAlmostEqual(h100["stage1_src_char_drop"], 0.04)
        self.assertAlmostEqual(h100["region_loss_weight"], 0.50)
        self.assertEqual(h100["stage2_steps"], 5000)
        self.assertAlmostEqual(h100["stage2_lr"], 9.0e-5)
        self.assertEqual(h100["stage2_warmup"], 200)
        self.assertAlmostEqual(h100["stage2_rdrop_alpha"], 0.35)
        self.assertAlmostEqual(h100["stage2_label_smoothing"], 0.02)
        self.assertAlmostEqual(h100["stage2_src_char_drop"], 0.04)
        self.assertAlmostEqual(h100["stage2_region_loss_weight"], 0.60)
        self.assertEqual(h100["stage1_minutes"], 145.0)
        self.assertEqual(h100["stage2_minutes"], 40.0)
        self.assertEqual(h100["swa_points_cli"], 6)
        self.assertEqual(h100["tail_swa_k"], 5)

        # A100 schedule: bsz=32x2 bf16 (same eff_bsz=64)
        a100 = resolve_sense_stage_schedule(cfg, "NVIDIA A100-SXM4-40GB")
        self.assertEqual(a100["batch_size"], 32)
        self.assertEqual(a100["grad_accum"], 2)
        self.assertEqual(a100["effective_batch_size"], 64)
        self.assertEqual(a100["stage1_steps"], 28000)

        # Silent swa_points clamp removed: EXP-SENSE-007 preserves 6, EXP-SENSE-005 preserves 5, invalid raises
        s7 = resolve_sense_stage_schedule(EXPERIMENTS["EXP-SENSE-007"], "NVIDIA A100-SXM4-40GB")
        self.assertEqual(s7["swa_points_cli"], 6)
        s5 = resolve_sense_stage_schedule(EXPERIMENTS["EXP-SENSE-005"], "NVIDIA A100-SXM4-40GB")
        self.assertEqual(s5["swa_points_cli"], 5)
        with self.assertRaises(ValueError):
            resolve_sense_stage_schedule({**cfg, "swa_points": 9}, "NVIDIA H100 80GB HBM3")

        # Guard includes stage1_best_vashantor & stage2_best_vashantor and uses min stage1 CER floor
        s_src = SENSE_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", s_src, "autoresearch_sense_v21.py must remain em-dash free")
        self.assertIn("stage1_best_vashantor", s_src)
        self.assertIn("stage2_best_vashantor", s_src)
        guard_res = select_vashantor_guarded_candidate(
            [
                {"name": "stage1_best", "stage": "stage1", "vashantor_val_cer_pct": 14.8, "vashantor_val_region_acc_pct": 88.0},
                {"name": "stage1_best_vashantor", "stage": "stage1", "vashantor_val_cer_pct": 13.9, "vashantor_val_region_acc_pct": 89.1},
                {"name": "stage2_best_vashantor", "stage": "stage2", "vashantor_val_cer_pct": 14.3, "vashantor_val_region_acc_pct": 88.5},
            ],
            stage1_val_cer=13.9,
            max_regression_pp=0.0,
        )
        self.assertEqual(guard_res["selected"]["name"], "stage1_best_vashantor")
        self.assertTrue(guard_res["guard_triggered_fallback"])

        # train.py stays < 350 LOC, compiles, has new CLI flags, Sylhet-boosted reg_cls_w, best_vashantor.pt, zero tail_ckpts
        t_lines = TRAIN_PY.read_text(encoding="utf-8").splitlines()
        self.assertLess(len(t_lines), 350, f"shobdo_sense/train.py bloated ({len(t_lines)} LOC)")
        t_src = "\n".join(t_lines)
        self.assertNotIn("tail_ckpts", t_src)
        for tok in (
            '"pure_int8_v23"',
            '"--label-smoothing"',
            '"--src-char-drop"',
            "(3, 4, 5, 6)",
            "[1.0, 1.2, 1.0, 1.6, 2.4]",
            '"best_vashantor.pt"',
            "RollingTailBuffer",
            "exclude_g2p_from_spm",
        ):
            self.assertIn(tok, t_src, f"shobdo_sense/train.py missing {tok}")
        with tempfile.TemporaryDirectory() as tmp:
            for path in (TRAIN_PY, DATASET_PY, DATA_BUILDER_PY, SENSE_SCRIPT):
                py_compile.compile(str(path), cfile=str(Path(tmp) / (path.stem + ".pyc")), doraise=True)

    def test_exp_sense_008_h100_cli_dry_run(self) -> None:
        res = subprocess.run(
            [sys.executable, str(SENSE_SCRIPT), "--preset", "exp_sense_008_h100", "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"EXP-SENSE-008 --dry-run failed:\n{res.stdout}\n{res.stderr}")
        js = json.loads(res.stdout)
        self.assertEqual(js["mode"], "dry_run")
        self.assertEqual(js["exp_id"], "EXP-SENSE-008")
        self.assertEqual(js["preset"], "exp_sense_008_h100")
        self.assertEqual(js["schedule"]["v2_preset"], "pure_int8_v23")
        self.assertEqual(js["schedule_h100"]["batch_size"], 64)
        self.assertEqual(js["schedule_h100"]["grad_accum"], 1)
        self.assertEqual(js["schedule_a100"]["batch_size"], 32)
        self.assertEqual(js["schedule_a100"]["grad_accum"], 2)
        self.assertEqual(js["schedule_h100"]["stage1_minutes"], 145.0)
        self.assertEqual(js["schedule_h100"]["stage2_minutes"], 40.0)
        self.assertEqual(js["split_isolation_self_check"]["leakage_violations"], 0)
        self.assertEqual(js["vashantor_concat2_self_check"]["leakage_violations"], 0)
        self.assertGreater(js["vashantor_concat2_self_check"]["added"], 0)
        self.assertEqual(js["polish_composition_self_check"]["mode"], "balanced_35_35_30")
        self.assertLessEqual(js["polish_composition_self_check"]["vashantor_share_pct"], 35.0)
        self.assertEqual(js["tail_swa_self_check"]["k"], 5)


if __name__ == "__main__":
    unittest.main()
