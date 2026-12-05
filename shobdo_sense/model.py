"""Shobdo Sense: 3x4 Looped Articulatory Encoder + 8-Layer KV-Cached Flan-T5-Small Decoder.

Architecture (~39M parameters -> ~38 MiB INT8 ONNX in browser WASM):
- Encoder (~8M params, ~10 MiB INT8):
    character embedding + 20-dim articulatory projection -> 3 transformer+depthwise-conv blocks
    looped 4 times (12 effective layers) with RoPE + step-conditioned loop embedding ->
    precomputed cross-attention K/V tensors for all 8 decoder layers!
- Decoder (~31M params, ~28 MiB INT8):
    8-layer T5 decoder warm-started from ``google/flan-t5-small`` (Apache-2.0) with a pruned
    8,192-token bilingual Bangla+English SentencePiece vocabulary.

Designed for 1:1 PyTorch-to-ONNX Runtime Web parity with explicit static-shape KV-cache export.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F

from .frontend import FEATURE_DIM, VOCAB_SIZE


@dataclass
class SenseConfig:
    src_vocab_size: int = VOCAB_SIZE
    feature_dim: int = FEATURE_DIM
    tgt_vocab_size: int = 8192
    d_model: int = 512
    enc_n_heads: int = 8
    enc_layers: int = 3
    enc_loops: int = 4
    enc_d_ff: int = 1536
    conv_kernel: int = 5
    dec_layers: int = 8
    dec_n_heads: int = 6
    dec_d_kv: int = 64
    dec_d_ff: int = 1024
    max_src_len: int = 256
    max_tgt_len: int = 256
    dropout: float = 0.1
    rms_eps: float = 1e-6
    pad_id: int = 0
    bos_id: int = 0
    eos_id: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.float32:
            var = x.pow(2).mean(-1, keepdim=True)
            return x * torch.rsqrt(var + self.eps) * self.weight
        xf = x.float()
        var = xf.pow(2).mean(-1, keepdim=True)
        return (xf * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


def build_rope_cache(max_len: int, head_dim: int, device: torch.device | None = None):
    inv = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D//2]
    c = cos[None, None, : x.shape[2], :]
    s = sin[None, None, : x.shape[2], :]
    if c.dtype != x.dtype:
        c = c.to(x.dtype)
        s = s.to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class LoopedEncoderBlock(nn.Module):
    def __init__(self, c: SenseConfig):
        super().__init__()
        self.n_heads = c.enc_n_heads
        self.head_dim = c.d_model // c.enc_n_heads
        self.norm1 = RMSNorm(c.d_model, c.rms_eps)
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
        self.o = nn.Linear(c.d_model, c.d_model, bias=False)
        self.norm2 = RMSNorm(c.d_model, c.rms_eps)
        self.dw_conv = nn.Conv1d(c.d_model, c.d_model, c.conv_kernel, padding=c.conv_kernel // 2, groups=c.d_model)
        self.ff_in = nn.Linear(c.d_model, c.enc_d_ff, bias=False)
        self.ff_out = nn.Linear(c.enc_d_ff, c.d_model, bias=False)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # src_mask: [B, S] float (1 valid, 0 pad)
        b, s, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, s, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = apply_rope(qkv[0], cos, sin), apply_rope(qkv[1], cos, sin), qkv[2]
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        pad_bias = (1.0 - src_mask[:, None, None, :]) * (-1e4)
        attn = torch.softmax(scores + pad_bias, dim=-1)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, s, d)
        x = (x + self.drop(self.o(ctx))) * src_mask[..., None]

        h2 = self.norm2(x) * src_mask[..., None]
        conv = self.dw_conv(h2.transpose(1, 2)).transpose(1, 2)
        ff = self.ff_out(self.drop(F.gelu(self.ff_in(conv))))
        return (x + self.drop(ff)) * src_mask[..., None]


class LoopedArticulatoryEncoder(nn.Module):
    def __init__(self, c: SenseConfig):
        super().__init__()
        self.config = c
        self.char_emb = nn.Embedding(c.src_vocab_size, c.d_model, padding_idx=0)
        self.feat_proj = nn.Linear(c.feature_dim, c.d_model, bias=False)
        self.loop_emb = nn.Embedding(c.enc_loops, c.d_model)
        self.blocks = nn.ModuleList([LoopedEncoderBlock(c) for _ in range(c.enc_layers)])
        self.final_norm = RMSNorm(c.d_model, c.rms_eps)
        self.drop = nn.Dropout(c.dropout)
        cos, sin = build_rope_cache(c.max_src_len, c.d_model // c.enc_n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, src_ids: torch.Tensor, src_feats: torch.Tensor, src_mask: torch.Tensor, n_loops: int | None = None) -> torch.Tensor:
        x = (self.char_emb(src_ids) + self.feat_proj(src_feats)) * src_mask[..., None]
        x = self.drop(x)
        inp = x
        loops = self.config.enc_loops if n_loops is None else max(1, min(int(n_loops), self.config.enc_loops))
        for loop_idx in range(loops):
            # Input-injection residual (Alpa-Sense / Looped Transformer stability trick)
            h = x if loop_idx == 0 else (0.5 * x + 0.5 * inp)
            h = h + self.loop_emb.weight[loop_idx][None, None, :]
            for blk in self.blocks:
                h = blk(h, src_mask, self.rope_cos, self.rope_sin)
            x = h
        return self.final_norm(x) * src_mask[..., None]


class T5DecoderBlock(nn.Module):
    """ONNX-clean T5-compatible decoder layer (GeGLU FFN + RoPE self-attn + cross-attn).

    Every linear weight shape matches ``google/flan-t5-small`` 1:1 so decoder weights warm-start
    directly from Flan-T5-small while avoiding custom T5 relative-bucket gather ops in WASM.
    """

    def __init__(self, c: SenseConfig):
        super().__init__()
        self.n_heads = c.dec_n_heads
        self.head_dim = c.dec_d_kv
        inner = c.dec_n_heads * c.dec_d_kv

        self.norm1 = RMSNorm(c.d_model, c.rms_eps)
        self.self_q = nn.Linear(c.d_model, inner, bias=False)
        self.self_k = nn.Linear(c.d_model, inner, bias=False)
        self.self_v = nn.Linear(c.d_model, inner, bias=False)
        self.self_o = nn.Linear(inner, c.d_model, bias=False)

        self.norm2 = RMSNorm(c.d_model, c.rms_eps)
        self.cross_q = nn.Linear(c.d_model, inner, bias=False)
        self.cross_k = nn.Linear(c.d_model, inner, bias=False)
        self.cross_v = nn.Linear(c.d_model, inner, bias=False)
        self.cross_o = nn.Linear(inner, c.d_model, bias=False)

        self.norm3 = RMSNorm(c.d_model, c.rms_eps)
        self.wi_0 = nn.Linear(c.d_model, c.dec_d_ff, bias=False)
        self.wi_1 = nn.Linear(c.d_model, c.dec_d_ff, bias=False)
        self.wo = nn.Linear(c.dec_d_ff, c.d_model, bias=False)
        self.drop = nn.Dropout(c.dropout)

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        b, n, _ = t.shape
        return t.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge(self, t: torch.Tensor) -> torch.Tensor:
        b, _, n, _ = t.shape
        return t.transpose(1, 2).reshape(b, n, self.n_heads * self.head_dim)

    def project_cross_kv(self, enc_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._split(self.cross_k(enc_out)), self._split(self.cross_v(enc_out))

    def forward_train(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor,
        src_mask: torch.Tensor,
        causal_bias: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # Self-attention (causal)
        h = self.norm1(x)
        q = apply_rope(self._split(self.self_q(h)), cos, sin)
        k = apply_rope(self._split(self.self_k(h)), cos, sin)
        v = self._split(self.self_v(h))
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale + causal_bias
        attn = self.drop(torch.softmax(scores, dim=-1))
        x = x + self.drop(self.self_o(self._merge(torch.matmul(attn, v))))

        # Cross-attention
        h2 = self.norm2(x)
        cq = self._split(self.cross_q(h2))
        ck, cv = self.project_cross_kv(enc_out)
        cscores = torch.matmul(cq, ck.transpose(-2, -1)) * scale + (1.0 - src_mask[:, None, None, :]) * (-1e4)
        cattn = self.drop(torch.softmax(cscores, dim=-1))
        x = x + self.drop(self.cross_o(self._merge(torch.matmul(cattn, cv))))

        # GeGLU FFN (exact Flan-T5 formula; compute in float32 under AMP to prevent float16 GeGLU overflow on T4)
        h3 = self.norm3(x)
        with torch.amp.autocast("cuda", enabled=False):
            h3_f = h3.float()
            ff = F.linear(
                self.drop(F.gelu(F.linear(h3_f, self.wi_0.weight.float()), approximate="tanh") * F.linear(h3_f, self.wi_1.weight.float())),
                self.wo.weight.float(),
            ).to(x.dtype)
        return x + self.drop(ff)

    def forward_step(
        self,
        x: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
        src_mask: torch.Tensor,
        cos_pos: torch.Tensor,
        sin_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [1, 1, D], past_k/v: [1, H, T_past, Dh], cos_pos/sin_pos: [1, Dh//2]
        h = self.norm1(x)
        q = apply_rope(self._split(self.self_q(h)), cos_pos, sin_pos)
        k_new = apply_rope(self._split(self.self_k(h)), cos_pos, sin_pos)
        v_new = self._split(self.self_v(h))
        k_all = torch.cat((past_k, k_new), dim=2)
        v_all = torch.cat((past_v, v_new), dim=2)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k_all.transpose(-2, -1)) * scale
        attn = torch.softmax(scores, dim=-1)
        x = x + self.self_o(self._merge(torch.matmul(attn, v_all)))

        h2 = self.norm2(x)
        cq = self._split(self.cross_q(h2))
        cscores = torch.matmul(cq, cross_k.transpose(-2, -1)) * scale + (1.0 - src_mask[:, None, None, :]) * (-1e4)
        cattn = torch.softmax(cscores, dim=-1)
        x = x + self.cross_o(self._merge(torch.matmul(cattn, cross_v)))

        h3 = self.norm3(x)
        ff = self.wo(F.gelu(self.wi_0(h3), approximate="tanh") * self.wi_1(h3))
        return x + ff, k_all, v_all


class ShobdoSenseModel(nn.Module):
    def __init__(self, config: SenseConfig = SenseConfig()):
        super().__init__()
        self.config = config
        self.encoder = LoopedArticulatoryEncoder(config)
        self.tgt_emb = nn.Embedding(config.tgt_vocab_size, config.d_model, padding_idx=config.pad_id)
        self.decoder_blocks = nn.ModuleList([T5DecoderBlock(config) for _ in range(config.dec_layers)])
        self.dec_final_norm = RMSNorm(config.d_model, config.rms_eps)
        self.lm_head = nn.Linear(config.d_model, config.tgt_vocab_size, bias=False)
        self.lm_head.weight = self.tgt_emb.weight  # weight tying keeps browser bundle ~38 MiB!
        self.drop = nn.Dropout(config.dropout)
        cos, sin = build_rope_cache(config.max_tgt_len, config.dec_d_kv)
        self.register_buffer("dec_rope_cos", cos, persistent=False)
        self.register_buffer("dec_rope_sin", sin, persistent=False)

    def warm_start_from_flan_t5_small(self, sp_model, flan_dir_or_name: str = "google/flan-t5-small") -> dict:
        """Load all 8 decoder layers from google/flan-t5-small and map overlapping English vocab embeddings."""
        from transformers import AutoTokenizer, T5ForConditionalGeneration

        t5 = T5ForConditionalGeneration.from_pretrained(flan_dir_or_name)
        t5_tok = AutoTokenizer.from_pretrained(flan_dir_or_name)
        copied_layers = 0
        for i, blk in enumerate(self.decoder_blocks):
            src_blk = t5.decoder.block[i]
            blk.norm1.weight.data.copy_(src_blk.layer[0].layer_norm.weight.data)
            blk.self_q.weight.data.copy_(src_blk.layer[0].SelfAttention.q.weight.data)
            blk.self_k.weight.data.copy_(src_blk.layer[0].SelfAttention.k.weight.data)
            blk.self_v.weight.data.copy_(src_blk.layer[0].SelfAttention.v.weight.data)
            blk.self_o.weight.data.copy_(src_blk.layer[0].SelfAttention.o.weight.data)

            blk.norm2.weight.data.copy_(src_blk.layer[1].layer_norm.weight.data)
            blk.cross_q.weight.data.copy_(src_blk.layer[1].EncDecAttention.q.weight.data)
            blk.cross_k.weight.data.copy_(src_blk.layer[1].EncDecAttention.k.weight.data)
            blk.cross_v.weight.data.copy_(src_blk.layer[1].EncDecAttention.v.weight.data)
            blk.cross_o.weight.data.copy_(src_blk.layer[1].EncDecAttention.o.weight.data)

            blk.norm3.weight.data.copy_(src_blk.layer[2].layer_norm.weight.data)
            blk.wi_0.weight.data.copy_(src_blk.layer[2].DenseReluDense.wi_0.weight.data)
            blk.wi_1.weight.data.copy_(src_blk.layer[2].DenseReluDense.wi_1.weight.data)
            blk.wo.weight.data.copy_(src_blk.layer[2].DenseReluDense.wo.weight.data)
            copied_layers += 1

        self.dec_final_norm.weight.data.copy_(t5.decoder.final_layer_norm.weight.data)

        # Initialize target embeddings with direction-preserving scaled flan-t5 rows (flan-t5 shared.weight has std ~10;
        # scaling to unit-variance logit scale ~0.04 prevents logit explosion & float16 overflow under tied lm_head).
        t5_emb = t5.shared.weight.data.float()
        target_std = 1.0 / math.sqrt(self.config.d_model)
        cur_std = float(t5_emb.std().clamp_min(1e-6))
        t5_scaled = t5_emb * (target_std / cur_std)
        mean = t5_scaled.mean(dim=0)
        std = t5_scaled.std(dim=0)
        t5_vocab = t5_tok.get_vocab()
        matched = 0
        with torch.no_grad():
            for tid in range(self.config.tgt_vocab_size):
                piece = sp_model.id_to_piece(tid)
                if piece in t5_vocab:
                    self.tgt_emb.weight.data[tid].copy_(t5_scaled[t5_vocab[piece]])
                    matched += 1
                else:
                    self.tgt_emb.weight.data[tid].copy_(mean + 0.5 * std * torch.randn_like(mean))
            self.tgt_emb.weight.data[self.config.pad_id].zero_()
        return {"copied_decoder_layers": copied_layers, "matched_vocab_embeddings": matched}

    def forward(
        self,
        src_ids: torch.Tensor,
        src_feats: torch.Tensor,
        src_mask: torch.Tensor,
        dec_in_ids: torch.Tensor,
    ) -> torch.Tensor:
        enc_out = self.encoder(src_ids, src_feats, src_mask)
        t = dec_in_ids.shape[1]
        x = self.drop(self.tgt_emb(dec_in_ids))
        causal = torch.triu(torch.full((t, t), -1e4, device=x.device, dtype=x.dtype), diagonal=1)[None, None]
        for blk in self.decoder_blocks:
            x = blk.forward_train(x, enc_out, src_mask, causal, self.dec_rope_cos, self.dec_rope_sin)
        return self.lm_head(self.dec_final_norm(x))

    @torch.inference_mode()
    def generate_greedy(
        self,
        src_ids: torch.Tensor,
        src_feats: torch.Tensor,
        src_mask: torch.Tensor,
        max_new_tokens: int = 160,
        n_loops: int | None = None,
    ) -> list[int]:
        """Fast single-item greedy decoding with KV cache (matches browser ONNX exact behavior)."""
        enc_out = self.encoder(src_ids, src_feats, src_mask, n_loops=n_loops)
        cross_kvs = [blk.project_cross_kv(enc_out) for blk in self.decoder_blocks]
        past_kvs = [
            (
                torch.zeros(1, self.config.dec_n_heads, 0, self.config.dec_d_kv, device=src_ids.device, dtype=enc_out.dtype),
                torch.zeros(1, self.config.dec_n_heads, 0, self.config.dec_d_kv, device=src_ids.device, dtype=enc_out.dtype),
            )
            for _ in self.decoder_blocks
        ]
        cur = torch.tensor([[self.config.bos_id]], dtype=torch.long, device=src_ids.device)
        out_ids: list[int] = []
        for step in range(min(max_new_tokens, self.config.max_tgt_len - 1)):
            x = self.tgt_emb(cur)
            cos_p = self.dec_rope_cos[step : step + 1]
            sin_p = self.dec_rope_sin[step : step + 1]
            new_past = []
            for li, blk in enumerate(self.decoder_blocks):
                x, nk, nv = blk.forward_step(x, past_kvs[li][0], past_kvs[li][1], cross_kvs[li][0], cross_kvs[li][1], src_mask, cos_p, sin_p)
                new_past.append((nk, nv))
            past_kvs = new_past
            logits = self.lm_head(self.dec_final_norm(x))[:, 0, :]
            nxt = int(logits.argmax(dim=-1).item())
            if nxt == self.config.eos_id:
                break
            out_ids.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device=src_ids.device)
        return out_ids

    @torch.inference_mode()
    def generate_beam(
        self,
        src_ids: torch.Tensor,
        src_feats: torch.Tensor,
        src_mask: torch.Tensor,
        beam_size: int = 4,
        length_penalty: float = 0.7,
        max_new_tokens: int = 160,
    ) -> list[int]:
        """KV-cached length-penalized beam search for single-item decoding."""
        enc_out = self.encoder(src_ids, src_feats, src_mask)
        cross_kvs = [blk.project_cross_kv(enc_out) for blk in self.decoder_blocks]
        empty_past = [
            (
                torch.zeros(1, self.config.dec_n_heads, 0, self.config.dec_d_kv, device=src_ids.device, dtype=enc_out.dtype),
                torch.zeros(1, self.config.dec_n_heads, 0, self.config.dec_d_kv, device=src_ids.device, dtype=enc_out.dtype),
            )
            for _ in self.decoder_blocks
        ]
        # Beam entry: (log_prob, tokens, last_tok, past_kvs)
        beams = [(0.0, [], self.config.bos_id, empty_past)]
        finished: list[tuple[float, list[int]]] = []

        for step in range(min(max_new_tokens, self.config.max_tgt_len - 1)):
            if not beams:
                break
            cos_p = self.dec_rope_cos[step : step + 1]
            sin_p = self.dec_rope_sin[step : step + 1]
            candidates = []
            for score, seq, cur_id, past_kvs in beams:
                x = self.tgt_emb(torch.tensor([[cur_id]], dtype=torch.long, device=src_ids.device))
                new_past = []
                for li, blk in enumerate(self.decoder_blocks):
                    x, nk, nv = blk.forward_step(x, past_kvs[li][0], past_kvs[li][1], cross_kvs[li][0], cross_kvs[li][1], src_mask, cos_p, sin_p)
                    new_past.append((nk, nv))
                log_probs = F.log_softmax(self.lm_head(self.dec_final_norm(x))[0, 0].float(), dim=-1)
                top_lp, top_idx = torch.topk(log_probs, beam_size)
                for lp, tid in zip(top_lp.tolist(), top_idx.tolist()):
                    new_score = score + lp
                    if tid == self.config.eos_id:
                        norm_score = new_score / (((5.0 + max(len(seq), 1)) / 6.0) ** length_penalty)
                        finished.append((norm_score, seq))
                    else:
                        candidates.append((new_score, seq + [tid], tid, new_past))
            if not candidates:
                break
            candidates.sort(key=lambda item: item[0], reverse=True)
            beams = candidates[:beam_size]
            if len(finished) >= beam_size:
                best_fin = max(s for s, _ in finished)
                best_open = beams[0][0] / (((5.0 + step + 2) / 6.0) ** length_penalty)
                if best_fin >= best_open:
                    break

        if finished:
            finished.sort(key=lambda item: item[0], reverse=True)
            return finished[0][1]
        return beams[0][1] if beams else []


class EncoderOnnxWrapper(nn.Module):
    """Exports the 3x4 looped encoder + precomputed decoder cross-attention K/V for all 8 layers."""

    def __init__(self, model: ShobdoSenseModel):
        super().__init__()
        self.model = model

    def forward(self, src_ids: torch.Tensor, src_feats: torch.Tensor, src_mask: torch.Tensor):
        enc_out = self.model.encoder(src_ids, src_feats, src_mask)
        outputs = []
        for blk in self.model.decoder_blocks:
            ck, cv = blk.project_cross_kv(enc_out)
            outputs.append(ck)
            outputs.append(cv)
        return tuple(outputs)


class DecoderStepOnnxWrapper(nn.Module):
    """Exports 1 KV-cached decoder step: (token_id, step_pos, src_mask, 16 cross K/V, 16 past self K/V)."""

    def __init__(self, model: ShobdoSenseModel):
        super().__init__()
        self.model = model

    def forward(self, token_id: torch.Tensor, step_pos: torch.Tensor, src_mask: torch.Tensor, *kv_tensors):
        n = self.model.config.dec_layers
        cross_kvs = [(kv_tensors[2 * i], kv_tensors[2 * i + 1]) for i in range(n)]
        past_kvs = [(kv_tensors[2 * n + 2 * i], kv_tensors[2 * n + 2 * i + 1]) for i in range(n)]
        x = self.model.tgt_emb(token_id)
        cos_p = self.model.dec_rope_cos.index_select(0, step_pos)
        sin_p = self.model.dec_rope_sin.index_select(0, step_pos)
        next_kvs = []
        for i, blk in enumerate(self.model.decoder_blocks):
            x, nk, nv = blk.forward_step(
                x, past_kvs[i][0], past_kvs[i][1], cross_kvs[i][0], cross_kvs[i][1], src_mask, cos_p, sin_p
            )
            next_kvs.append(nk)
            next_kvs.append(nv)
        logits = self.model.lm_head(self.model.dec_final_norm(x))[:, 0, :]
        return (logits, *next_kvs)
