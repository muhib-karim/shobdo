"""Shobdo Sense: Looped Articulatory Encoder + 8-Layer KV-Cached Flan-T5-Small Decoder."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
from operator import attrgetter
import torch
from torch import nn
import torch.nn.functional as F
from .frontend import FEATURE_DIM, VOCAB_SIZE, VOCAB_SIZE_V2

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
    # Sense v2.0 architectural controls (backward-compatible v1 defaults)
    schema_version: int = 1
    num_regions: int = 5
    use_parallel_conv: bool = False
    use_loop2_region_head: bool = False
    use_halt_head: bool = False
    # Sense v2.3 mechanistic controls (default False so shipped EXP-SENSE-001 checkpoints load identically)
    use_region_attn_pool: bool = False
    use_region_cond: bool = False
    use_learned_loop_gate: bool = False

    def to_dict(self) -> dict: return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> SenseConfig:
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})

    @classmethod
    def v2_preset(cls, tier: str = "pure_int8") -> SenseConfig:
        if tier == "pure_int8_v23":
            return cls(
                src_vocab_size=VOCAB_SIZE_V2, enc_layers=6, enc_loops=4, enc_d_ff=1536,
                max_src_len=384, max_tgt_len=384, schema_version=2, num_regions=5,
                use_parallel_conv=True, use_loop2_region_head=True, use_halt_head=True,
                use_region_attn_pool=True, use_region_cond=True, use_learned_loop_gate=True,
            )
        enc_layers = 8 if tier == "q4" else 6
        return cls(
            src_vocab_size=VOCAB_SIZE_V2, enc_layers=enc_layers, enc_loops=4, enc_d_ff=1536,
            max_src_len=384, max_tgt_len=384, schema_version=2, num_regions=5,
            use_parallel_conv=True, use_loop2_region_head=True, use_halt_head=True,
        )

def _lin(i: int, o: int) -> nn.Linear: return nn.Linear(i, o, bias=False)
def _pad_bias(mask: torch.Tensor) -> torch.Tensor: return (1.0 - mask[:, None, None, :]) * (-1e4)

def _sdp(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, bias: torch.Tensor | None = None, drop: nn.Module | None = None, *, is_causal: bool = False) -> torch.Tensor:
    if torch.is_grad_enabled() and not torch.onnx.is_in_onnx_export():
        attn_mask = None if (bias is None or is_causal) else (bias if bias.dtype == q.dtype else bias.to(q.dtype))
        dp = float(getattr(drop, "p", 0.0)) if (drop is not None and getattr(drop, "training", False)) else 0.0
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp, is_causal=bool(is_causal and attn_mask is None), scale=scale)
    s = torch.matmul(q, k.transpose(-2, -1)) * scale
    if is_causal and bias is None:
        t_len = q.shape[-2]
        bias = torch.triu(torch.full((t_len, t_len), -1e4, device=s.device, dtype=s.dtype), diagonal=1)[None, None]
    a = torch.softmax(s if bias is None else s + bias, dim=-1)
    return torch.matmul(drop(a) if drop is not None else a, v)

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__(); self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.float32:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight

def build_rope_cache(max_len: int, head_dim: int, device: torch.device | None = None):
    inv = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    freqs = torch.outer(torch.arange(max_len, dtype=torch.float32, device=device), inv)
    return freqs.cos(), freqs.sin()

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    c, s = cos[None, None, : x.shape[2], :], sin[None, None, : x.shape[2], :]
    if c.dtype != x.dtype: c, s = c.to(x.dtype), s.to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class LoopedEncoderBlock(nn.Module):
    def __init__(self, c: SenseConfig):
        super().__init__()
        self.n_heads, self.head_dim = c.enc_n_heads, c.d_model // c.enc_n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1, self.qkv, self.o = RMSNorm(c.d_model, c.rms_eps), _lin(c.d_model, 3 * c.d_model), _lin(c.d_model, c.d_model)
        self.norm2 = RMSNorm(c.d_model, c.rms_eps)
        self.dw_conv = nn.Conv1d(c.d_model, c.d_model, c.conv_kernel, padding=c.conv_kernel // 2, groups=c.d_model)
        self.dw_conv_k3 = nn.Conv1d(c.d_model, c.d_model, 3, padding=1, groups=c.d_model) if c.use_parallel_conv else None
        self.ff_in, self.ff_out, self.drop = _lin(c.d_model, c.enc_d_ff), _lin(c.enc_d_ff, c.d_model), nn.Dropout(c.dropout)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape; m = src_mask[..., None]
        qkv = self.qkv(self.norm1(x)).view(b, s, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        ctx = _sdp(apply_rope(qkv[0], cos, sin), apply_rope(qkv[1], cos, sin), qkv[2], self.scale, _pad_bias(src_mask), self.drop).transpose(1, 2).reshape(b, s, d)
        x = (x + self.drop(self.o(ctx))) * m
        h_in = (self.norm2(x) * m).transpose(1, 2)
        conv = (self.dw_conv(h_in) + self.dw_conv_k3(h_in) if self.dw_conv_k3 is not None else self.dw_conv(h_in)).transpose(1, 2)
        return (x + self.drop(self.ff_out(self.drop(F.gelu(self.ff_in(conv)))))) * m


class LoopedArticulatoryEncoder(nn.Module):
    def __init__(self, c: SenseConfig):
        super().__init__()
        self.config, self.char_emb = c, nn.Embedding(c.src_vocab_size, c.d_model, padding_idx=0)
        self.feat_proj, self.loop_emb = _lin(c.feature_dim, c.d_model), nn.Embedding(c.enc_loops, c.d_model)
        self.blocks = nn.ModuleList([LoopedEncoderBlock(c) for _ in range(c.enc_layers)])
        self.final_norm, self.drop = RMSNorm(c.d_model, c.rms_eps), nn.Dropout(c.dropout)
        # Sense v2.0: Loop-2 region classifier (taps h_2 fused with h_last) + Matryoshka early-exit halt head
        self.region_head = nn.Linear(2 * c.d_model, c.num_regions) if c.use_loop2_region_head else None
        self.halt_head = nn.Linear(c.d_model, 1) if c.use_halt_head else None
        # Sense v2.3: Attention-pooled Loop-2 region head + Loop-2 -> Loop-3/4 conditioning + learned loop gate
        self.region_attn = nn.Linear(c.d_model, 1) if (c.use_loop2_region_head and c.use_region_attn_pool) else None
        self.region_cond = nn.Linear(c.num_regions, c.d_model, bias=False) if (c.use_loop2_region_head and c.use_region_cond) else None
        self.loop_gate = nn.Parameter(torch.zeros(c.enc_loops)) if c.use_learned_loop_gate else None
        if self.region_cond is not None:
            nn.init.normal_(self.region_cond.weight, std=0.02)
        cos, sin = build_rope_cache(max(c.max_src_len, 2048 if c.schema_version >= 2 else c.max_src_len), c.d_model // c.enc_n_heads)
        self.register_buffer("rope_cos", cos, persistent=False); self.register_buffer("rope_sin", sin, persistent=False)

    def _get_rope(self, seq_len: int, device: torch.device):
        if seq_len <= self.rope_cos.shape[0]:
            return self.rope_cos, self.rope_sin
        return build_rope_cache(seq_len, self.config.d_model // self.config.enc_n_heads, device=device)

    def encode_embed(self, src_ids: torch.Tensor, src_feats: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        return self.drop((self.char_emb(src_ids) + self.feat_proj(src_feats)) * src_mask[..., None])

    def _pool_region(self, h: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        m = src_mask[..., None]
        if self.region_attn is None:
            return (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        scores = self.region_attn(h).squeeze(-1) + (1.0 - src_mask) * (-1e4)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1).to(h.dtype)
        return (h * w).sum(dim=1)

    def _compute_loop2_region(self, h2: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        m = src_mask[..., None]
        p2_attn = self._pool_region(h2, src_mask)
        p2_mean = (h2 * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        return self.region_head(torch.cat((p2_attn, p2_mean), dim=-1))

    def run_loop_step(
        self,
        x: torch.Tensor,
        inp: torch.Tensor,
        src_mask: torch.Tensor,
        loop_idx: int,
        reg_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cos, sin = self._get_rope(x.shape[1], x.device)
        if loop_idx == 0:
            mix = x
        elif self.loop_gate is not None:
            g = torch.sigmoid(self.loop_gate[loop_idx])
            mix = g * x + (1.0 - g) * inp
        else:
            mix = 0.5 * x + 0.5 * inp
        h = mix + self.loop_emb.weight[loop_idx][None, None, :]
        if reg_bias is not None:
            h = h + reg_bias
        for blk in self.blocks:
            h = blk(h, src_mask, cos, sin)
        return h

    def forward(self, src_ids: torch.Tensor, src_feats: torch.Tensor, src_mask: torch.Tensor, n_loops: int | None = None, return_aux: bool = False):
        m = src_mask[..., None]
        x = inp = self.encode_embed(src_ids, src_feats, src_mask)
        loops = self.config.enc_loops if n_loops is None else max(1, min(int(n_loops), self.config.enc_loops))
        h_loop2 = None
        reg_lg_l2 = None
        reg_bias = None
        halt_list = []
        for loop_idx in range(loops):
            x = self.run_loop_step(x, inp, src_mask, loop_idx, reg_bias=reg_bias if loop_idx >= 2 else None)
            if loop_idx == 1:
                h_loop2 = x
                if self.region_cond is not None and self.region_head is not None:
                    reg_lg_l2 = self._compute_loop2_region(h_loop2, src_mask)
                    reg_bias = (0.25 * self.region_cond(torch.softmax(reg_lg_l2, dim=-1)))[:, None, :]
            if return_aux and self.halt_head is not None:
                pooled = (x * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
                halt_list.append(self.halt_head(pooled))
        enc_out = self.final_norm(x) * m
        if reg_bias is not None:
            enc_out = (enc_out + reg_bias) * m
        if not return_aux:
            return enc_out
        region_logits = reg_lg_l2
        if region_logits is None and self.region_head is not None:
            h2 = h_loop2 if h_loop2 is not None else x
            if self.region_cond is not None:
                region_logits = self._compute_loop2_region(h2, src_mask)
            else:
                p2 = self._pool_region(h2, src_mask)
                pl = self._pool_region(enc_out, src_mask)
                region_logits = self.region_head(torch.cat((p2, pl), dim=-1))
        halt_logits = torch.cat(halt_list, dim=-1) if halt_list else None
        return enc_out, region_logits, halt_logits


class T5DecoderBlock(nn.Module):
    """ONNX-clean T5-compatible decoder layer (GeGLU FFN + RoPE self-attn + cross-attn)."""

    def __init__(self, c: SenseConfig):
        super().__init__()
        self.n_heads, self.head_dim, inner = c.dec_n_heads, c.dec_d_kv, c.dec_n_heads * c.dec_d_kv
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = RMSNorm(c.d_model, c.rms_eps)
        self.self_q, self.self_k, self.self_v, self.self_o = _lin(c.d_model, inner), _lin(c.d_model, inner), _lin(c.d_model, inner), _lin(inner, c.d_model)
        self.norm2 = RMSNorm(c.d_model, c.rms_eps)
        self.cross_q, self.cross_k, self.cross_v, self.cross_o = _lin(c.d_model, inner), _lin(c.d_model, inner), _lin(c.d_model, inner), _lin(inner, c.d_model)
        self.norm3 = RMSNorm(c.d_model, c.rms_eps)
        self.wi_0, self.wi_1, self.wo = _lin(c.d_model, c.dec_d_ff), _lin(c.d_model, c.dec_d_ff), _lin(c.dec_d_ff, c.d_model)
        self.drop = nn.Dropout(c.dropout)

    def _split(self, t: torch.Tensor) -> torch.Tensor: return t.view(t.shape[0], t.shape[1], self.n_heads, self.head_dim).transpose(1, 2)
    def _merge(self, t: torch.Tensor) -> torch.Tensor: return t.transpose(1, 2).reshape(t.shape[0], t.shape[2], self.n_heads * self.head_dim)
    def project_cross_kv(self, enc_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: return self._split(self.cross_k(enc_out)), self._split(self.cross_v(enc_out))

    def _cross(self, x: torch.Tensor, ck: torch.Tensor, cv: torch.Tensor, src_mask: torch.Tensor, drop: nn.Module | None = None) -> torch.Tensor:
        out = self.cross_o(self._merge(_sdp(self._split(self.cross_q(self.norm2(x))), ck, cv, self.scale, _pad_bias(src_mask), drop)))
        return x + (drop(out) if drop is not None else out)

    def forward_train(self, x: torch.Tensor, enc_out: torch.Tensor, src_mask: torch.Tensor, causal_bias: torch.Tensor | None, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = apply_rope(self._split(self.self_q(h)), cos, sin), apply_rope(self._split(self.self_k(h)), cos, sin), self._split(self.self_v(h))
        x = x + self.drop(self.self_o(self._merge(_sdp(q, k, v, self.scale, causal_bias, self.drop, is_causal=(causal_bias is None)))))
        x = self._cross(x, *self.project_cross_kv(enc_out), src_mask, self.drop)
        h3 = self.norm3(x)
        # Compute GeGLU in float32 under AMP to prevent float16 overflow on sm_75 (T4)
        with torch.amp.autocast("cuda", enabled=False):
            h3f = h3.float()
            ff = F.linear(self.drop(F.gelu(F.linear(h3f, self.wi_0.weight.float()), approximate="tanh") * F.linear(h3f, self.wi_1.weight.float())), self.wo.weight.float()).to(x.dtype)
        return x + self.drop(ff)

    def forward_step(self, x: torch.Tensor, past_k: torch.Tensor, past_v: torch.Tensor, cross_k: torch.Tensor, cross_v: torch.Tensor, src_mask: torch.Tensor, cos_pos: torch.Tensor, sin_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.norm1(x)
        q = apply_rope(self._split(self.self_q(h)), cos_pos, sin_pos)
        k_all = torch.cat((past_k, apply_rope(self._split(self.self_k(h)), cos_pos, sin_pos)), dim=2)
        v_all = torch.cat((past_v, self._split(self.self_v(h))), dim=2)
        x = self._cross(x + self.self_o(self._merge(_sdp(q, k_all, v_all, self.scale))), cross_k, cross_v, src_mask)
        h3 = self.norm3(x)
        return x + self.wo(F.gelu(self.wi_0(h3), approximate="tanh") * self.wi_1(h3)), k_all, v_all


_T5_DECODER_MAP = tuple((d, int(i), s) for p in (
    "norm1:0:layer_norm self_q:0:SelfAttention.q self_k:0:SelfAttention.k self_v:0:SelfAttention.v self_o:0:SelfAttention.o "
    "norm2:1:layer_norm cross_q:1:EncDecAttention.q cross_k:1:EncDecAttention.k cross_v:1:EncDecAttention.v cross_o:1:EncDecAttention.o "
    "norm3:2:layer_norm wi_0:2:DenseReluDense.wi_0 wi_1:2:DenseReluDense.wi_1 wo:2:DenseReluDense.wo"
).split() for d, i, s in (p.split(":"),))


class ShobdoSenseModel(nn.Module):
    def __init__(self, config: SenseConfig = SenseConfig()):
        super().__init__()
        self.config, self.encoder = config, LoopedArticulatoryEncoder(config)
        self.tgt_emb = nn.Embedding(config.tgt_vocab_size, config.d_model, padding_idx=config.pad_id)
        self.decoder_blocks = nn.ModuleList([T5DecoderBlock(config) for _ in range(config.dec_layers)])
        self.dec_final_norm, self.lm_head = RMSNorm(config.d_model, config.rms_eps), _lin(config.d_model, config.tgt_vocab_size)
        self.lm_head.weight = self.tgt_emb.weight  # weight tying keeps browser bundle ~38 MiB
        self.drop = nn.Dropout(config.dropout)
        cos, sin = build_rope_cache(config.max_tgt_len, config.dec_d_kv)
        self.register_buffer("dec_rope_cos", cos, persistent=False); self.register_buffer("dec_rope_sin", sin, persistent=False)

    def warm_start_from_flan_t5_small(self, sp_model, flan_dir_or_name: str = "google/flan-t5-small") -> dict:
        from transformers import AutoTokenizer, T5ForConditionalGeneration
        t5 = T5ForConditionalGeneration.from_pretrained(flan_dir_or_name)
        t5_vocab = AutoTokenizer.from_pretrained(flan_dir_or_name).get_vocab()
        for blk, sb in zip(self.decoder_blocks, t5.decoder.block):
            for dst_name, li, src_path in _T5_DECODER_MAP:
                getattr(blk, dst_name).weight.data.copy_(attrgetter(src_path)(sb.layer[li]).weight.data)
        self.dec_final_norm.weight.data.copy_(t5.decoder.final_layer_norm.weight.data)
        # Scale Flan-T5 embeddings to 1/sqrt(d_model) std to prevent tied-lm_head logit/fp16 overflow
        t5_emb = t5.shared.weight.data.float()
        t5_scaled = t5_emb * ((1.0 / math.sqrt(self.config.d_model)) / float(t5_emb.std().clamp_min(1e-6)))
        mean, std, matched = t5_scaled.mean(dim=0), t5_scaled.std(dim=0), 0
        with torch.no_grad():
            for tid in range(self.config.tgt_vocab_size):
                piece = sp_model.id_to_piece(tid)
                if piece in t5_vocab: self.tgt_emb.weight.data[tid].copy_(t5_scaled[t5_vocab[piece]]); matched += 1
                else: self.tgt_emb.weight.data[tid].copy_(mean + 0.5 * std * torch.randn_like(mean))
            self.tgt_emb.weight.data[self.config.pad_id].zero_()
        return {"copied_decoder_layers": len(self.decoder_blocks), "matched_vocab_embeddings": matched}

    def forward(self, src_ids: torch.Tensor, src_feats: torch.Tensor, src_mask: torch.Tensor, dec_in_ids: torch.Tensor, *, return_aux: bool = False):
        if return_aux:
            enc_out, reg_logits, halt_logits = self.encoder(src_ids, src_feats, src_mask, return_aux=True)
        else:
            enc_out, reg_logits, halt_logits = self.encoder(src_ids, src_feats, src_mask), None, None
        x, t = self.drop(self.tgt_emb(dec_in_ids)), dec_in_ids.shape[1]
        causal = None if (torch.is_grad_enabled() and not torch.onnx.is_in_onnx_export()) else torch.triu(torch.full((t, t), -1e4, device=x.device, dtype=x.dtype), diagonal=1)[None, None]
        for blk in self.decoder_blocks: x = blk.forward_train(x, enc_out, src_mask, causal, self.dec_rope_cos, self.dec_rope_sin)
        logits = self.lm_head(self.dec_final_norm(x))
        return (logits, reg_logits, halt_logits) if return_aux else logits

    def _init_decode(self, src_ids: torch.Tensor, src_feats: torch.Tensor, src_mask: torch.Tensor, n_loops: int | None = None):
        enc_out = self.encoder(src_ids, src_feats, src_mask, n_loops=n_loops)
        bsz = src_ids.shape[0]
        z = torch.zeros(bsz, self.config.dec_n_heads, 0, self.config.dec_d_kv, device=src_ids.device, dtype=enc_out.dtype)
        return [blk.project_cross_kv(enc_out) for blk in self.decoder_blocks], [(z, z) for _ in self.decoder_blocks]

    def _decode_step(self, tok_id: torch.Tensor, cos_p: torch.Tensor, sin_p: torch.Tensor, src_mask: torch.Tensor, cross_kvs, past_kvs):
        x, next_kvs = self.tgt_emb(tok_id), []
        for blk, (pk, pv), (ck, cv) in zip(self.decoder_blocks, past_kvs, cross_kvs):
            x, nk, nv = blk.forward_step(x, pk, pv, ck, cv, src_mask, cos_p, sin_p); next_kvs.append((nk, nv))
        return self.lm_head(self.dec_final_norm(x))[:, 0, :], next_kvs

    @torch.inference_mode()
    def generate_greedy(self, src_ids: torch.Tensor, src_feats: torch.Tensor, src_mask: torch.Tensor, max_new_tokens: int = 160, n_loops: int | None = None, logit_bias: torch.Tensor | None = None) -> list[int]:
        cross_kvs, past_kvs = self._init_decode(src_ids, src_feats, src_mask, n_loops=n_loops)
        cur, out_ids = torch.tensor([[self.config.bos_id]], dtype=torch.long, device=src_ids.device), []
        eos_id, pad_id = self.config.eos_id, self.config.pad_id
        for step in range(min(max_new_tokens, self.config.max_tgt_len - 1)):
            logits, past_kvs = self._decode_step(cur, self.dec_rope_cos[step : step + 1], self.dec_rope_sin[step : step + 1], src_mask, cross_kvs, past_kvs)
            lg = logits.float()
            if logit_bias is not None: lg = lg + logit_bias
            lg[:, pad_id] = -1e9
            if step == 0: lg[:, eos_id] = -1e9
            nxt = int(lg.argmax(dim=-1).item())
            if nxt == eos_id: break
            out_ids.append(nxt); cur.fill_(nxt)
        return out_ids

    @torch.inference_mode()
    def generate_beam(self, src_ids: torch.Tensor, src_feats: torch.Tensor, src_mask: torch.Tensor, beam_size: int = 4, length_penalty: float = 1.0, max_new_tokens: int = 160, n_loops: int | None = None, logit_bias: torch.Tensor | None = None) -> list[int]:
        cross_kvs, past_kvs = self._init_decode(src_ids, src_feats, src_mask, n_loops=n_loops)
        dev, eos_id, pad_id = src_ids.device, self.config.eos_id, self.config.pad_id
        tok_ids = torch.full((1, 1), self.config.bos_id, dtype=torch.long, device=dev)
        scores, seqs, finished = [0.0], [[]], []
        lp_norm = lambda n: ((5.0 + n) / 6.0) ** length_penalty
        for step in range(min(max_new_tokens, self.config.max_tgt_len - 1)):
            if not scores: break
            logits, new_past = self._decode_step(tok_ids, self.dec_rope_cos[step : step + 1], self.dec_rope_sin[step : step + 1], src_mask, cross_kvs, past_kvs)
            lg = logits.float()
            if logit_bias is not None: lg = lg + logit_bias
            lg[:, pad_id] = -1e9
            if step == 0: lg[:, eos_id] = -1e9
            log_p = F.log_softmax(lg, dim=-1)
            k = min(max(beam_size * 2, beam_size + 1), log_p.shape[-1])
            top_lp, top_idx = torch.topk(log_p, k, dim=-1)
            cands = []
            for bi, (sc, seq) in enumerate(zip(scores, seqs)):
                for lp, tid in zip(top_lp[bi].tolist(), top_idx[bi].tolist()):
                    ns = sc + lp
                    if tid == eos_id: finished.append((ns / lp_norm(max(len(seq), 1)), seq))
                    else: cands.append((ns, bi, seq + [tid], tid))
            if not cands: break
            cands.sort(key=lambda item: item[0], reverse=True)
            top_c = cands[:beam_size]
            if len(finished) >= beam_size and max(s for s, _ in finished) >= top_c[0][0] / lp_norm(step + 2): break
            p_idx = torch.tensor([c[1] for c in top_c], dtype=torch.long, device=dev)
            past_kvs = [(pk.index_select(0, p_idx), pv.index_select(0, p_idx)) for pk, pv in new_past]
            scores, seqs = [c[0] for c in top_c], [c[2] for c in top_c]
            tok_ids = torch.tensor([[c[3]] for c in top_c], dtype=torch.long, device=dev)
        return max(finished, key=lambda item: item[0])[1] if finished else (seqs[0] if seqs else [])


class _OnnxWrap(nn.Module):
    def __init__(self, model: ShobdoSenseModel): super().__init__(); self.model = model

class EncoderOnnxWrapper(_OnnxWrap):
    def forward(self, src_ids: torch.Tensor, src_feats: torch.Tensor, src_mask: torch.Tensor):
        enc_out = self.model.encoder(src_ids, src_feats, src_mask)
        return tuple(t for blk in self.model.decoder_blocks for t in blk.project_cross_kv(enc_out))

class EncoderIOOnnxWrapper(_OnnxWrap):
    """Split-loop Sense v2 IO wrapper: embeds source tokens/features and projects final cross-KV."""
    def forward(self, src_ids: torch.Tensor, src_feats: torch.Tensor, src_mask: torch.Tensor):
        return self.model.encoder.encode_embed(src_ids, src_feats, src_mask)

class EncoderStepOnnxWrapper(_OnnxWrap):
    """Split-loop Sense v2 single-iteration block wrapper (keeps every ONNX file <28 MB)."""
    def forward(self, x: torch.Tensor, inp: torch.Tensor, src_mask: torch.Tensor, loop_idx: torch.Tensor):
        cos, sin = self.model.encoder._get_rope(x.shape[1], x.device)
        if self.model.encoder.loop_gate is not None:
            g = torch.sigmoid(self.model.encoder.loop_gate.index_select(0, loop_idx))[:, None, None]
            mix = g * x + (1.0 - g) * inp
        else:
            mix = (x + inp) * 0.5
        h = mix + self.model.encoder.loop_emb(loop_idx)[:, None, :]
        for blk in self.model.encoder.blocks:
            h = blk(h, src_mask, cos, sin)
        return h

class DecoderStepOnnxWrapper(_OnnxWrap):
    def forward(self, token_id: torch.Tensor, step_pos: torch.Tensor, src_mask: torch.Tensor, *kv_tensors):
        n = self.model.config.dec_layers
        cross_kvs = [(kv_tensors[2 * i], kv_tensors[2 * i + 1]) for i in range(n)]
        past_kvs = [(kv_tensors[2 * n + 2 * i], kv_tensors[2 * n + 2 * i + 1]) for i in range(n)]
        logits, next_kvs = self.model._decode_step(token_id, self.model.dec_rope_cos.index_select(0, step_pos), self.model.dec_rope_sin.index_select(0, step_pos), src_mask, cross_kvs, past_kvs)
        return (logits, *(t for kv in next_kvs for t in kv))
