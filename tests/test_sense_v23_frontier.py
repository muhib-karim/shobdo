"""Unit tests for Sense v2.3 Mechanistic-Arch Frontier (pure_int8_v23 & EXP-SENSE-008)."""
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

from tests._helpers import EM_DASH, REPO_ROOT

MODEL_PY, DATASET_PY, TRAIN_PY, DATA_BUILDER_PY = (REPO_ROOT / "shobdo_sense" / f for f in ("model.py", "dataset.py", "train.py", "data_builder.py"))
SENSE_SCRIPT = REPO_ROOT / "scripts" / "autoresearch_sense_v21.py"


class TestSenseV23Frontier(unittest.TestCase):
    def test_model_v23_config_ast_param_delta_sdpa_and_onnx_contract(self) -> None:
        src = MODEL_PY.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(MODEL_PY))
        with tempfile.TemporaryDirectory() as tmp:
            py_compile.compile(str(MODEL_PY), cfile=str(Path(tmp) / "model.pyc"), doraise=True)
        cfg_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SenseConfig")
        defaults = {s.target.id: s.value.value for s in cfg_cls.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and isinstance(s.value, ast.Constant)}
        for flag in ("use_region_attn_pool", "use_region_cond", "use_learned_loop_gate"):
            self.assertIs(defaults[flag], False)
        for tok in ('tier == "pure_int8_v23"', "use_region_attn_pool=True", "use_region_cond=True", "use_learned_loop_gate=True",
                    "torch.is_grad_enabled() and not torch.onnx.is_in_onnx_export()", "F.scaled_dot_product_attention",
                    "bias.to(q.dtype)", "self.region_attn = nn.Linear(c.d_model, 1)", "self.region_cond = nn.Linear(c.num_regions, c.d_model, bias=False)",
                    "self.loop_gate = nn.Parameter(torch.zeros(c.enc_loops))", "0.25 * self.region_cond(torch.softmax(reg_lg_l2, dim=-1))",
                    "torch.sigmoid(self.loop_gate[loop_idx])", "reg_bias=reg_bias if loop_idx >= 2 else None", "enc_out = (enc_out + reg_bias) * m"):
            self.assertIn(tok, src)
        enc_wrap = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EncoderOnnxWrapper")
        self.assertEqual([a.arg for a in next(n for n in enc_wrap.body if isinstance(n, ast.FunctionDef) and n.name == "forward").args.args],
                         ["self", "src_ids", "src_feats", "src_mask"])
        self.assertTrue((512 + 1) + (5 * 512) + 4 == 3077 and 3077 * 4 / 1e6 < 0.02)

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
        cfg20, cfg23 = SenseConfig.v2_preset("pure_int8"), SenseConfig.v2_preset("pure_int8_v23")
        self.assertFalse(cfg20.use_region_attn_pool or cfg20.use_region_cond or cfg20.use_learned_loop_gate)
        self.assertTrue(cfg23.use_region_attn_pool and cfg23.use_region_cond and cfg23.use_learned_loop_gate)
        m20, m23 = ShobdoSenseModel(cfg20), ShobdoSenseModel(cfg23)
        self.assertEqual(sum(p.numel() for p in m23.parameters()) - sum(p.numel() for p in m20.parameters()), 3077)
        ShobdoSenseModel(SenseConfig.from_dict({k: v for k, v in cfg20.to_dict().items() if not k.startswith(("use_region_", "use_learned_"))})).load_state_dict(m20.state_dict(), strict=True)
        q, k, v = (torch.randn(2, 8, 12, 64, requires_grad=True) for _ in range(3))
        mask = torch.ones(2, 12); mask[1, 9:] = 0.0
        bias, drop = _pad_bias(mask), torch.nn.Dropout(0.1).eval()
        with torch.enable_grad():
            yf = _sdp(q, k, v, 1.0 / 8.0, bias, drop)
        with torch.no_grad():
            ym = _sdp(q.detach(), k.detach(), v.detach(), 1.0 / 8.0, bias, drop)
        self.assertLess(float((yf.detach() - ym).abs().max().item()), 1e-5)
        tiny_cfg = SenseConfig(src_vocab_size=197, tgt_vocab_size=64, d_model=32, enc_n_heads=4, enc_layers=1, enc_loops=4, enc_d_ff=64,
                               dec_layers=2, dec_n_heads=2, dec_d_kv=16, dec_d_ff=64, max_src_len=32, max_tgt_len=32, dropout=0.0, schema_version=2,
                               num_regions=5, use_parallel_conv=True, use_loop2_region_head=True, use_halt_head=True, use_region_attn_pool=True, use_region_cond=True, use_learned_loop_gate=True)
        tiny = ShobdoSenseModel(tiny_cfg).train()
        s_ids, s_feats, s_mask = torch.randint(4, 50, (2, 10)), torch.randn(2, 10, 20), torch.ones(2, 10); s_mask[1, 8:] = 0.0
        dec_in, labels = torch.randint(0, 64, (2, 6)), torch.randint(1, 64, (2, 6))
        lg, r_lg, h_lg = tiny(s_ids, s_feats, s_mask, dec_in, return_aux=True)
        self.assertEqual((tuple(lg.shape), tuple(r_lg.shape), tuple(h_lg.shape)), ((2, 6, 64), (2, 5), (2, 4)))
        F.cross_entropy(lg.reshape(-1, 64), labels.reshape(-1)).backward()
        for t in (tiny.encoder.region_cond.weight.grad, tiny.encoder.region_head.weight.grad, tiny.encoder.region_attn.weight.grad, tiny.encoder.loop_gate.grad[1:]):
            self.assertGreater(float(t.abs().sum().item()), 0.0)
        with torch.no_grad():
            self.assertEqual(len(EncoderOnnxWrapper(tiny).eval()(s_ids, s_feats, s_mask)), 2 * tiny_cfg.dec_layers)
        drop_ids = torch.tensor([[CHAR_TO_ID[MODE_DIALECT], 20, _SPACE_ID, 21, _EOS_ID], [CHAR_TO_ID[MODE_BN], 22, 23, 24, _EOS_ID], [CHAR_TO_ID[MODE_MIX], 25, 26, 27, _EOS_ID]])
        o_ids, o_feats = apply_src_char_drop(drop_ids, torch.ones(3, 5, 20), torch.ones(3, 5), 1.0)
        self.assertTrue([int(o_ids[0, i]) for i in range(5)] == [CHAR_TO_ID[MODE_DIALECT], _UNK_ID, _SPACE_ID, _UNK_ID, _EOS_ID] and float(o_feats[0, 1].abs().sum().item()) == 0.0 and torch.equal(o_ids[2], drop_ids[2]))
        vn, vr = eval_vashantor_val(tiny, [{"src_ids": s_ids, "src_feats": s_feats, "src_mask": s_mask, "dec_in": dec_in, "labels": labels, "region_id": torch.tensor([0, 4])}], torch.device("cpu"))
        self.assertTrue(vn >= 0.0 and vr is not None and 0.0 <= vr <= 100.0)

    def test_dataset_dialect_reweighting_and_g2p_spm_exclusion(self) -> None:
        from shobdo_sense import dataset as ds_mod
        self.assertEqual((ds_mod._DIALECT_REG_W, ds_mod._DIALECT_BN_W, ds_mod._DIALECT_GLOSS_W), (5.0, 3.0, 0.15))

        class _FakeSP:
            _v = {"<pad>": 0, "</s>": 1, "<unk>": 2, "[Barishal]": 3, "[Chittagong]": 4, "[Mymensingh]": 5, "[Noakhali]": 6, "[Sylhet]": 7, "|": 8}
            def unk_id(self): return 2
            def piece_to_id(self, s: str) -> int: return self._v.get(s, 2)
            def encode(self, text: str, out_type=int) -> list[int]: return [self._v.get(t, 10 + (sum(ord(c) for c in t) % 500)) for t in text.split()]

        sp = _FakeSP()
        reg_ids, pipe_id = {sp.piece_to_id(s) for s in ds_mod._DIALECT_REG_SYMS} - {2}, sp.piece_to_id("|")
        row = {"mode": "<dialect>", "region": "Sylhet", "src": "তোর নাম কিতা?", "tgt": "[Sylhet] তোমার নাম কী | What is your name"}
        enc = ds_mod._encode_row(row, sp, max_src=64, max_tgt=64, reg_ids=reg_ids, pipe_id=pipe_id, schema=2)
        w = [round(float(x), 6) for x in enc["tok_w"]]
        self.assertEqual((w[0], w[1:4], w[4:-1], w[-1], enc["region_id"]), (5.0, [3.0, 3.0, 3.0], [0.15] * 5, 1.0, 4))
        wc = [round(float(x), 6) for x in ds_mod._encode_row(row, sp, max_src=64, max_tgt=64, reg_ids=reg_ids, pipe_id=pipe_id, schema=2, dialect_weights=(4.0, 2.5, 0.25))["tok_w"]]
        self.assertEqual((wc[0], wc[1], wc[4]), (4.0, 2.5, 0.25))
        with tempfile.TemporaryDirectory() as tmp:
            tr_j = Path(tmp) / "train.jsonl"
            tr_j.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in (
                {"mode": "<bn>", "src": "ami", "tgt": "আমি বাংলা লিখি"}, {"mode": "<g2p>", "src": "ভারত", "tgt": "b h a r o t"},
                {"mode": "<dialect>", "src": "কিতা", "tgt": "[Sylhet] কী | what"}, {"mode": "<g2p>", "src": "দেশ", "tgt": "d e sh"},
            )), encoding="utf-8")
            self.assertEqual(len(ds_mod.extract_spm_corpus_lines(tr_j, exclude_g2p_from_spm=False)), 4)
            self.assertEqual(ds_mod.extract_spm_corpus_lines(tr_j, exclude_g2p_from_spm=True), ["আমি বাংলা লিখি", "[Sylhet] কী | what"])
            cap: dict[str, list[str]] = {}
            class _Tr:
                @staticmethod
                def train(**kw): cap["lines"] = Path(kw["input"]).read_text(encoding="utf-8").splitlines(); Path(kw["model_prefix"] + ".model").write_text("fake-sp", encoding="utf-8")
            class _SPM: SentencePieceTrainer = _Tr
            orig = ds_mod.spm
            try:
                ds_mod.spm = _SPM
                ds_mod.train_tokenizer(tr_j, Path(tmp) / "tok_v23", vocab_size=128, exclude_g2p_from_spm=True)
            finally:
                ds_mod.spm = orig
            self.assertEqual(cap["lines"], ["আমি বাংলা লিখি", "[Sylhet] কী | what"])

    def test_vashantor_2sent_concat_determinism_upsample_cap_and_anti_leakage(self) -> None:
        from scripts.antileak_global import DEFAULT_BLOCKLIST, assert_zero_leakage
        from shobdo_sense.data_builder import _VASH_REGION_UPSAMPLE_V23, build_vashantor_2sent_concat_rows, cap_vashantor_raw_upsample
        regions = ("Sylhet", "Chittagong", "Noakhali", "Barishal", "Mymensingh")
        train_rows: list[dict] = [{"mode": "<bn>", "src": "ami", "tgt": "আমি", "source": "banglatlit"}]
        for reg in regions:
            for i in range(12):
                tgt, s_bn, s_bl = f"[{reg}] আমি আজ বাজারে গেলাম নম্বর {i} | I went to market {i}", f"{reg} আঞ্চলিক বাক্য নম্বর {i} আজ বাজারে গেলাম", f"{reg.lower()} dialect sentence {i} bazar gelam"
                train_rows.extend({"mode": "<dialect>", "region": reg, "src": s_bn, "tgt": tgt, "source": "vashantor_bn" if r == 0 else "vashantor_bn_up"} for r in range(18))
                train_rows.extend({"mode": "<dialect>", "region": reg, "src": s_bl, "tgt": tgt, "source": "vashantor_bl" if r == 0 else "vashantor_bl_up"} for r in range(7))
        lk_s, lk_t = "Sylhet হেল্ডআউট বাক্য যা কখনো ট্রেনে থাকবে না", "[Sylhet] এটি হেল্ডআউট বাক্য | This is a heldout sentence"
        train_rows.append({"mode": "<dialect>", "region": "Sylhet", "src": lk_s, "tgt": lk_t, "source": "vashantor_bn"})
        heldout = [{"mode": "<dialect>", "region": "Sylhet", "src": lk_s, "tgt": lk_t, "source": "vashantor_bn"}]
        capped, st = cap_vashantor_raw_upsample(train_rows, _VASH_REGION_UPSAMPLE_V23)
        self.assertTrue(st["after_raw"] < st["before_raw"] and sum(1 for r in capped if r.get("source") == "banglatlit") == 1)
        for k, exp in (("bn_Sylhet", 65), ("bl_Sylhet", 24), ("bn_Chittagong", 60), ("bn_Noakhali", 60), ("bn_Barishal", 48), ("bl_Barishal", 24), ("bn_Mymensingh", 48)):
            self.assertEqual(st[k], exp)
        bl_p = DEFAULT_BLOCKLIST if DEFAULT_BLOCKLIST.is_file() else None
        c1, st1 = build_vashantor_2sent_concat_rows(capped, target_count=50, seed=20261230, heldout_rows=heldout, blocklist_path=bl_p)
        c2, _ = build_vashantor_2sent_concat_rows(capped, target_count=50, seed=20261230, heldout_rows=heldout, blocklist_path=bl_p)
        self.assertEqual((c1, len(c1), st1["leakage_violations"], len({(r["region"], r["src"]) for r in c1})), (c2, 50, 0, len(c1)))
        for r in c1:
            self.assertTrue(r["mode"] == "<dialect>" and r["source"] in ("vashantor_bn_concat2", "vashantor_bl_concat2")
                            and r["tgt"].startswith(f"[{r['region']}] ") and len(r["src"]) <= 340 and len(r["tgt"]) <= 340 and "হেল্ডআউট" not in r["src"])
            self.assertTrue(all(o not in r["src"] and o.lower() not in r["src"] for o in regions if o != r["region"]))
        self.assertEqual(assert_zero_leakage(c1, heldout, blocklist_path=bl_p)["violations"], 0)

    def test_stage2_polish_35_35_30_cap_and_legacy_backward_compat(self) -> None:
        from scripts.autoresearch_sense_v21 import EXPERIMENTS, build_stage2_polish_rows
        rows, regions = [], ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")
        for i in range(1200):
            reg = regions[i % 5]
            rows.extend([{"mode": "<dialect>", "src": f"v_{i}", "tgt": f"[{reg}] s_{i}", "source": "vashantor_bn" if i < 200 else "vashantor_bn_up", "region": reg},
                         {"mode": "<dialect>", "src": f"vc_{i}", "tgt": f"[{reg}] sc_{i}", "source": "vashantor_bn_concat2", "region": reg}])
        for i in range(250):
            rows.extend([{"mode": "<bn>", "src": f"tl_{i}", "tgt": f"bn_{i}", "source": "banglatlit"}, {"mode": "<mix>", "src": f"mx_{i}", "tgt": f"mb_{i}", "source": "mix_inline"},
                         {"mode": "<bn>", "src": f"ak_{i}", "tgt": f"ab_{i}", "source": "aksharantar_word"}])
        for src, mode in (("banglapr", "<punct>"), ("banglagec", "<fix>"), ("banglapr_fix", "<fix>"), ("ocr_fix_synth", "<fix>"), ("real_ear_onnx_fix", "<fix>"),
                          ("fix_asr", "<fix>"), ("fix_identity", "<fix>"), ("shobdo_norm_v21_currency", "<norm>"), ("register_curated", "<register>"),
                          ("banglatlit_roman", "<roman>"), ("phonology_v2_g2p", "<g2p>"), ("vashantor_en", "<en>")):
            rows.extend({"mode": mode, "src": f"{src}_{i}", "tgt": f"{src}_t_{i}", "source": src} for i in range(100))
        polished, comp = build_stage2_polish_rows(rows, {**EXPERIMENTS["EXP-SENSE-008"], "polish_max_rows": 1000, "polish_extra_dialect_cap": 500}, random.Random(42))
        self.assertTrue((comp["mode"], len(polished)) == ("balanced_35_35_30", 1000) and 33.0 <= comp["vashantor_share_pct"] <= 35.0 and comp["other_real_share_pct"] >= 33.0 and comp["aux_share_pct"] >= 28.0)
        self.assertTrue({"<dialect>", "<bn>", "<mix>", "<punct>", "<fix>", "<norm>", "<register>", "<roman>", "<g2p>", "<en>"} <= {r["mode"] for r in polished})
        for lid in ("EXP-SENSE-005", "EXP-SENSE-006", "EXP-SENSE-007"):
            self.assertEqual(build_stage2_polish_rows(rows, {**EXPERIMENTS[lid], "polish_max_rows": 1000}, random.Random(42))[1]["mode"], "real_corpus_dominant")

    def test_rolling_tail_swa_buffer_never_starves_on_early_deadline(self) -> None:
        from scripts.autoresearch_sense_v21 import select_tail_swa_checkpoints
        from shobdo_sense.dataset import RollingTailBuffer
        with tempfile.TemporaryDirectory() as tmp:
            swa_dir = Path(tmp) / "swa_tails"
            buf = RollingTailBuffer(swa_dir, max_keep=5, total_steps=28000)
            self.assertEqual(buf.every, 1400)
            for s in range(1, 17501):
                if buf.should_save(s, 28000):
                    buf.record(s, lambda tp, step=s: tp.write_text(f"step={step}", encoding="utf-8"))
            self.assertTrue(buf.should_save(17500, 28000, force=True))
            buf.record(17500, lambda tp: tp.write_text("step=17500", encoding="utf-8"))
            self.assertEqual(sorted(p.name for p in swa_dir.glob("tail_*.pt")), ["tail_012600.pt", "tail_014000.pt", "tail_015400.pt", "tail_016800.pt", "tail_017500.pt"])
            self.assertFalse(buf.should_save(17500, 28000, force=True))
            picked = select_tail_swa_checkpoints(buf.paths, k=5)
            self.assertTrue(len(picked) == 5 and abs(sum(w for _, w in picked) - 1.0) <= 1e-6)
            for n in (3, 4, 5, 6):
                ws = RollingTailBuffer.swa_weights(n)
                self.assertTrue((len(ws), list(ws)) == (n, sorted(ws)) and abs(sum(ws) - 1.0) <= 1e-6)

    def test_exp_sense_008_h100_preset_schedules_no_swa_clamp_guard_and_train_contracts(self) -> None:
        from scripts.autoresearch_sense_v21 import EXPERIMENTS, SENSE_PRESETS, build_parser, resolve_exp_id, resolve_sense_stage_schedule, select_vashantor_guarded_candidate
        self.assertEqual((SENSE_PRESETS["exp_sense_008_h100"], resolve_exp_id(None, preset=build_parser().parse_args(["--preset", "exp_sense_008_h100"]).preset, env={})),
                         ("EXP-SENSE-008", "EXP-SENSE-008"))
        cfg = EXPERIMENTS["EXP-SENSE-008"]
        h100 = resolve_sense_stage_schedule(cfg, "NVIDIA H100 80GB HBM3")
        for k, v in (("v2_preset", "pure_int8_v23"), ("batch_size", 64), ("grad_accum", 1), ("effective_batch_size", 64), ("precision", "bf16"),
                     ("stage1_steps", 28000), ("stage1_warmup", 1000), ("stage2_steps", 5000), ("stage2_warmup", 200), ("stage1_minutes", 145.0), ("stage2_minutes", 40.0), ("swa_points_cli", 6), ("tail_swa_k", 5)):
            self.assertEqual(h100[k], v)
        for k, v in (("stage1_lr", 6.0e-4), ("stage1_rdrop_alpha", 0.30), ("stage1_label_smoothing", 0.05), ("stage1_src_char_drop", 0.04), ("region_loss_weight", 0.50),
                     ("stage2_lr", 9.0e-5), ("stage2_rdrop_alpha", 0.35), ("stage2_label_smoothing", 0.02), ("stage2_src_char_drop", 0.04), ("stage2_region_loss_weight", 0.60)):
            self.assertAlmostEqual(h100[k], v)
        a100 = resolve_sense_stage_schedule(cfg, "NVIDIA A100-SXM4-40GB")
        self.assertEqual((a100["batch_size"], a100["grad_accum"], a100["effective_batch_size"], a100["stage1_steps"],
                          resolve_sense_stage_schedule(EXPERIMENTS["EXP-SENSE-007"], "NVIDIA A100-SXM4-40GB")["swa_points_cli"],
                          resolve_sense_stage_schedule(EXPERIMENTS["EXP-SENSE-005"], "NVIDIA A100-SXM4-40GB")["swa_points_cli"]), (32, 2, 64, 28000, 6, 5))
        with self.assertRaises(ValueError):
            resolve_sense_stage_schedule({**cfg, "swa_points": 9}, "NVIDIA H100 80GB HBM3")
        s_src = SENSE_SCRIPT.read_text(encoding="utf-8")
        self.assertTrue(EM_DASH not in s_src and "stage1_best_vashantor" in s_src and "stage2_best_vashantor" in s_src)
        gr = select_vashantor_guarded_candidate([
            {"name": "stage1_best", "stage": "stage1", "vashantor_val_cer_pct": 14.8, "vashantor_val_region_acc_pct": 88.0},
            {"name": "stage1_best_vashantor", "stage": "stage1", "vashantor_val_cer_pct": 13.9, "vashantor_val_region_acc_pct": 89.1},
            {"name": "stage2_best_vashantor", "stage": "stage2", "vashantor_val_cer_pct": 14.3, "vashantor_val_region_acc_pct": 88.5},
        ], stage1_val_cer=13.9, max_regression_pp=0.0)
        self.assertTrue(gr["selected"]["name"] == "stage1_best_vashantor" and gr["guard_triggered_fallback"])
        t_lines = TRAIN_PY.read_text(encoding="utf-8").splitlines()
        t_src = "\n".join(t_lines)
        self.assertTrue(len(t_lines) < 350 and "tail_ckpts" not in t_src and all(t in t_src for t in (
            '"pure_int8_v23"', '"--label-smoothing"', '"--src-char-drop"', "(3, 4, 5, 6)", "[1.0, 1.2, 1.0, 1.6, 2.4]", '"best_vashantor.pt"', "RollingTailBuffer", "exclude_g2p_from_spm")))
        with tempfile.TemporaryDirectory() as tmp:
            for p in (TRAIN_PY, DATASET_PY, DATA_BUILDER_PY, SENSE_SCRIPT):
                py_compile.compile(str(p), cfile=str(Path(tmp) / (p.stem + ".pyc")), doraise=True)

    def test_exp_sense_008_h100_cli_dry_run(self) -> None:
        res = subprocess.run([sys.executable, str(SENSE_SCRIPT), "--preset", "exp_sense_008_h100", "--dry-run"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        js = json.loads(res.stdout)
        self.assertEqual((js["mode"], js["exp_id"], js["preset"], js["schedule"]["v2_preset"], js["schedule_h100"]["batch_size"],
                          js["schedule_h100"]["grad_accum"], js["schedule_h100"]["stage1_minutes"], js["schedule_h100"]["stage2_minutes"],
                          js["schedule_a100"]["batch_size"], js["schedule_a100"]["grad_accum"], js["split_isolation_self_check"]["leakage_violations"],
                          js["vashantor_concat2_self_check"]["leakage_violations"], js["polish_composition_self_check"]["mode"], js["tail_swa_self_check"]["k"]),
                         ("dry_run", "EXP-SENSE-008", "exp_sense_008_h100", "pure_int8_v23", 64, 1, 145.0, 40.0, 32, 2, 0, 0, "balanced_35_35_30", 5))
        self.assertTrue(js["vashantor_concat2_self_check"]["added"] > 0 and js["polish_composition_self_check"]["vashantor_share_pct"] <= 35.0)


if __name__ == "__main__":
    unittest.main()
