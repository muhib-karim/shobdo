# Adapted from tiny-voca (Apache-2.0) and Alpa (Apache-2.0) for Shobdo Voice (Bengali source-filter TTS).
"""Shobdo Voice: feed-forward transformer with a pitch-driven source-filter head and zero-retrain Polish."""
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

from .config import Config
from .text import NASAL_VOWELS, PHONE_IDS, PHONE_IDS_V2, SYMBOL_TO_ID, SYMBOL_TO_ID_V2, VOWELS, VOWELS_V2

def length_mask(lengths, size=None):
    return torch.arange(int(lengths.max()) if size is None else size, device=lengths.device)[None, :] < lengths[:, None]

def rotary_table(size, width, device):
    inv = 1.0 / (10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width))
    angle = torch.arange(size, device=device, dtype=torch.float32)[:, None] * inv[None]
    return angle.cos(), angle.sin()

def rotate(x, table):
    cos, sin = table[0].to(x.dtype), table[1].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)

class Attention(nn.Module):
    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv, self.out = nn.Linear(channels, 3 * channels), nn.Linear(channels, channels)

    def forward(self, x, mask, table):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rotate(q, table), rotate(k, table), v, attn_mask=mask[:, None, None, :],
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(b, t, c))

class Block(nn.Module):
    def __init__(self, c, use_attention: bool = True, dilation: int = 1):
        super().__init__()
        self.use_attention = use_attention
        self.norm1 = nn.LayerNorm(c.channels) if use_attention else None
        self.attention = Attention(c.channels, c.heads, c.dropout) if use_attention else None
        self.norm2 = nn.LayerNorm(c.channels)
        self.depthwise = nn.Conv1d(c.channels, c.channels, c.kernel, padding=c.kernel // 2, groups=c.channels)
        if not use_attention and dilation > 1:
            self.depthwise_wide = nn.Conv1d(c.channels, c.channels, c.kernel, padding=(c.kernel // 2) * dilation, dilation=dilation, groups=c.channels)
            nn.init.zeros_(self.depthwise_wide.weight); nn.init.zeros_(self.depthwise_wide.bias)
        else:
            self.depthwise_wide = None
        if not use_attention:
            mid = c.channels // 4
            self.se = nn.Sequential(nn.Linear(c.channels, mid), nn.GELU(), nn.Linear(mid, 2 * c.channels))
            nn.init.zeros_(self.se[-1].weight); nn.init.zeros_(self.se[-1].bias)
        else:
            self.se = None
        self.expand, self.project = nn.Linear(c.channels, c.feedforward), nn.Linear(c.feedforward, c.channels)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, mask, table):
        keep = mask[..., None]
        if self.use_attention and self.attention is not None and self.norm1 is not None:
            x = (x + self.dropout(self.attention(self.norm1(x), mask, table))) * keep
        h_in = self.norm2(x) * keep
        h = h_in.transpose(1, 2)
        y = (self.depthwise(h) + self.depthwise_wide(h) if self.depthwise_wide is not None else self.depthwise(h)).transpose(1, 2)
        if self.se is not None:
            kf = keep.to(h_in.dtype)
            ctx = h_in.sum(dim=1, keepdim=True) / kf.sum(dim=1, keepdim=True).clamp_min(1.0)
            scale, shift = self.se(ctx).chunk(2, dim=-1)
            y = y * (1.0 + scale.tanh()) + shift
        return (x + self.dropout(self.project(self.dropout(F.gelu(self.expand(y)))))) * keep

class Stack(nn.Module):
    def __init__(self, c, layers, use_attention: bool = True):
        super().__init__()
        dilations = (2, 4, 8, 4, 2) if (not use_attention and layers == 5) else ((2,) * layers if not use_attention else (1,) * layers)
        self.blocks = nn.ModuleList(Block(c, use_attention=use_attention, dilation=d) for d in dilations)
        self.norm, self.width, self.use_attention = nn.LayerNorm(c.channels), c.channels // c.heads, use_attention
        if use_attention:
            self.register_buffer("_inv_freq", 1.0 / (10000 ** (torch.arange(0, self.width, 2, dtype=torch.float32) / self.width)), persistent=False)

    def forward(self, x, mask):
        table = None
        if self.use_attention:
            angle = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)[:, None] * self._inv_freq[None]
            table = (angle.cos(), angle.sin())
        for block in self.blocks: x = block(x, mask, table)
        return self.norm(x) * mask[..., None]

class Predictor(nn.Module):
    def __init__(self, c, outputs):
        super().__init__()
        p = c.predictor_channels
        self.conv1, self.conv2 = nn.Conv1d(c.channels, p, 3, padding=1), nn.Conv1d(p, p, 3, padding=1)
        self.norm1, self.norm2, self.drop, self.out = nn.LayerNorm(p), nn.LayerNorm(p), nn.Dropout(c.dropout), nn.Linear(p, outputs)

    def forward(self, x, mask):
        m = mask[..., None]
        x = self.drop(self.norm1(F.gelu(self.conv1((x * m).transpose(1, 2)).transpose(1, 2)))) * m
        return self.out(self.drop(self.norm2(F.gelu(self.conv2(x.transpose(1, 2)).transpose(1, 2))))) * m

def dirichlet_pulses(theta, freq, sample_rate, limit, eps=1e-7):
    harm = (limit * sample_rate / freq).clamp_min(1.0)
    whole, denom = torch.floor(harm), 2 * torch.sin(theta / 2)
    tiny = denom.abs() < eps
    core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denom), denom) - 0.5)
    return (core + (harm - whole) * torch.cos((whole + 1) * theta)) * torch.sqrt(2.0 / harm)

def pulse_train(f0, sample_rate, hop, limit=0.47, phase=None):
    knots = torch.log(f0.double().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    pos = torch.arange(f0.shape[1] * hop, device=f0.device, dtype=torch.float64) / hop
    low = pos.floor().long(); w = pos - low
    freq = torch.exp(knots[:, low] * (1 - w) + knots[:, low + 1] * w)
    theta = 2 * math.pi * torch.cumsum(freq / sample_rate, dim=1)
    if phase is not None: theta = theta + phase.double()[:, None]
    return dirichlet_pulses(torch.remainder(theta, 2 * math.pi), freq, sample_rate, limit, 1e-7).float()

def filtered(source, response, fft, hop, window):
    spec = torch.stft(source, fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
    if spec.shape[-1] != response.shape[1]: raise ValueError("filter frames do not match the source")
    return torch.istft(spec * response.transpose(1, 2), fft, hop, window=window, center=True, length=source.shape[-1])

def cepstrum_response(causal, anticausal, fft):
    buf = causal.new_zeros(*causal.shape[:-1], fft)
    buf[..., :causal.shape[-1]] = causal
    if anticausal is not None: buf[..., fft - anticausal.shape[-1]:] = anticausal.flip(-1)
    spec = torch.fft.rfft(buf, dim=-1)
    return torch.polar(torch.exp(spec.real.clamp(-14, 6)), spec.imag)

OPEN, STOPS, HISS = VOWELS + tuple("Nnmylr"), tuple("kgjwqtdpb"), tuple("cSs")
FLAPS = ("R",)
NASALS_ALL = NASAL_VOWELS + ("oi~", "ou~")
NO_PULSES, ALL_PULSES = -1e5, 1e6

@dataclass(frozen=True)
class Polish:
    pitch_smooth: int = 3
    consonant_limit: float = 1000.0
    open_limit: float = 4500.0
    sharpen: float = 1.6
    sharpen_from: int = 8
    sharpen_to: int = 40
    noise_cap: float = -15.0
    nasal_noise_cap: float = -9.0
    treble: float = 4.0
    f0_adaptive_knee_hz: float = 180.0

class Shaping(NamedTuple):
    polish: Polish
    limits: torch.Tensor
    open: torch.Tensor
    vowel: torch.Tensor
    breath: torch.Tensor
    nasal: torch.Tensor | None = None
    flap: torch.Tensor | None = None

def polish_limits(kind, voiced, p, ref):
    fill = lambda v: torch.full_like(ref, v)
    lim = torch.where((kind == 1) | (kind == 6), fill(p.open_limit), fill(ALL_PULSES))
    lim = torch.where(kind == 2, fill(p.consonant_limit), lim)
    lim = torch.where(kind == 3, fill(NO_PULSES), lim)
    lim = torch.where(kind == 4, torch.where(voiced, fill(p.consonant_limit), fill(NO_PULSES)), lim)
    # kind == 5: retroflex flap R bypasses aggressive smoothing; keep pulses when voiced
    return torch.where((kind == 5) & ~voiced, fill(NO_PULSES), lim)

def sharpen_masks(c, p, device=None):
    chosen, mirror = torch.zeros(c.cep_causal, device=device), torch.zeros(c.cep_anti, device=device)
    chosen[p.sharpen_from:p.sharpen_to] = 1
    mirror[max(p.sharpen_from - 1, 0):max(p.sharpen_to - 1, 0)] = 1
    return chosen, mirror

def pitch_smooth_kernel(reach, dtype=torch.float32, device=None):
    k = torch.cat((torch.arange(1, reach + 2, device=device), torch.arange(reach, 0, -1, device=device))).to(dtype)
    return (k / k.sum())[None, None]

def mix_keep(limit, freq):
    width = torch.where(limit > 2000, torch.full_like(limit, 350.0), torch.full_like(limit, 120.0))
    return F.avg_pool1d(F.pad(torch.sigmoid((limit[:, None] - freq[None, :, None]) / width[:, None]), (1, 1), mode="replicate"), 3, 1)

def frame_pos_features(frame, ends, durations, index, dtype):
    owned = durations.gather(1, index).clamp_min(1)
    rel = ((frame - (ends.gather(1, index) - durations.gather(1, index))).to(dtype) + 0.5) / owned
    return torch.stack((rel, 1 - rel, torch.log1p(owned.to(dtype)) / 4), dim=-1)

@lru_cache(maxsize=16)
def treble_kernel(gain_db, sample_rate, taps=129):
    freq = torch.fft.rfftfreq(1024, 1 / sample_rate).clamp_min(1.0)
    rise = (torch.log2(freq / 2000.0) / math.log2(2.5)).clamp(0, 1)
    return torch.fft.irfft(10 ** (gain_db * rise / 20), n=1024).roll(taps // 2)[:taps] * torch.hann_window(taps, periodic=False)

def _seeded_noise(frame_lengths, hop, seed):
    return nn.utils.rnn.pad_sequence([torch.randn(int(n) * hop, generator=torch.Generator().manual_seed(seed + i)) for i, n in enumerate(frame_lengths)], batch_first=True)

class ExcitationResNet(nn.Module):
    """Pro-A SF+ residual excitation enhancer + 8-band aperiodicity predictor (<=25 MB INT8)."""

    def __init__(self, channels: int = 192, n_bands: int = 8):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 5, padding=2, groups=channels)
        self.pw1 = nn.Linear(channels, channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1, groups=channels)
        self.pw2 = nn.Linear(channels, channels)
        self.ap_head = nn.Linear(channels, n_bands)
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.gelu(self.pw1(self.conv1(hidden.transpose(1, 2)).transpose(1, 2)))
        delta = self.pw2(self.conv2(h.transpose(1, 2)).transpose(1, 2))
        out = hidden + delta
        aperiodicity = torch.sigmoid(self.ap_head(out))
        return out, aperiodicity


class SourceFilter(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config, self.harmonic_steps, self.noise_steps = c, c.hop // c.synth_hop, c.hop // c.noise_hop
        self.harmonic = nn.Linear(c.channels, c.cep_causal + c.cep_anti + self.harmonic_steps)
        self.noise = nn.Linear(c.channels, c.noise_cep + self.noise_steps)
        # Schema v2 learned subframe flap gate (attenuates ballistic R closure without smearing)
        self.flap_gate = nn.Linear(c.channels, self.harmonic_steps) if c.schema_version >= 2 else None
        self.excitation_net = ExcitationResNet(c.channels, n_bands=8) if c.pro_mode == "sf_plus" else None
        if self.flap_gate is not None:
            nn.init.zeros_(self.flap_gate.weight)
            nn.init.constant_(self.flap_gate.bias, 2.5)
        for head, level in ((self.harmonic, -1.5), (self.noise, -2.5)):
            nn.init.zeros_(head.weight); nn.init.zeros_(head.bias); head.bias.data[0] = level
        lifter = lambda n, first: torch.cat((torch.tensor([2.0]), 1.0 / (1.0 + torch.arange(1, n, dtype=torch.float32) / 4))) if first == 0 else 1.0 / (1.0 + torch.arange(first, first + n, dtype=torch.float32) / 4)
        cl, al = lifter(c.cep_causal, 0), lifter(c.cep_anti, 1)
        freq = torch.arange(c.synth_fft // 2 + 1) * (c.sample_rate / c.synth_fft)
        edges, centres = (0.0, 1000.0, 2500.0, 5000.0, float("inf")), torch.tensor([500.0, 1750.0, 3750.0, 8500.0])
        inside = freq.clamp(float(centres[0]), float(centres[-1]))
        upper = torch.bucketize(inside, centres).clamp(1, len(centres) - 1)
        share = (inside - centres[upper - 1]) / (centres[upper] - centres[upper - 1])
        weight, idx = torch.zeros(len(centres), len(freq)), torch.arange(len(freq))
        weight[upper - 1, idx] = 1 - share; weight[upper, idx] += share
        for name, buf in (
            ("causal_lifter", cl), ("anti_lifter", al), ("_harmonic_lifter", torch.cat((cl, al))),
            ("noise_lifter", lifter(c.noise_cep, 0)), ("synth_window", torch.hann_window(c.synth_fft)),
            ("noise_window", torch.hann_window(c.noise_fft)), ("band_weight", weight), ("synth_frequency", freq),
            ("band_mask", torch.stack([((freq >= lo) & (freq < hi)).float() for lo, hi in zip(edges, edges[1:])])),
            ("_rumble_cut", torch.sigmoid((freq - 90.0) / 12.0)[:, None]),
        ):
            self.register_buffer(name, buf, persistent=False)

    @staticmethod
    def _take(values, index): return values.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))

    def _subframes(self, frames, lengths, steps):
        sub = torch.arange(steps * frames + 3, device=lengths.device)[None].expand(len(lengths), -1)
        return torch.minimum(sub, (steps * lengths - 1).clamp_min(0)[:, None])

    @staticmethod
    def _shape(source, response, fft, hop, window):
        return filtered(F.pad(source, (0, fft // 2)), response, fft, hop, window)[:, :source.shape[-1]]

    def forward(self, hidden, f0, lengths, noise=None, phase=None, shaping=None):
        c, frames = self.config, hidden.shape[1]
        samples = frames * c.hop
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            if self.excitation_net is not None:
                hidden, _ = self.excitation_net(hidden)
            audible, last = length_mask(lengths * c.hop, samples), (lengths - 1).clamp_min(0)[:, None]
            h, split = self.harmonic(hidden), c.cep_causal + c.cep_anti
            sub = self._subframes(frames, lengths, self.harmonic_steps)
            here, nxt = sub // self.harmonic_steps, torch.minimum((sub + 1) // self.harmonic_steps, last)
            env = 0.5 * (self._take(h[..., :split], here) + self._take(h[..., :split], nxt)) * self._harmonic_lifter
            causal, anti = env[..., :c.cep_causal], env[..., c.cep_causal:]
            gain_sub = h[..., split:].flatten(1).gather(1, sub)
            if self.flap_gate is not None:
                fg = torch.sigmoid(self.flap_gate(hidden)).flatten(1).gather(1, sub).clamp_min(0.05).log()
                if shaping is not None and shaping.flap is not None:
                    is_flap = shaping.flap.float().gather(1, here)
                    gain_sub = gain_sub + is_flap * fg
            causal = torch.cat((causal[..., :1] + gain_sub[..., None], causal[..., 1:]), dim=-1)
            h_resp = cepstrum_response(causal, anti, c.synth_fft)
            n, sub_n = self.noise(hidden), self._subframes(frames, lengths, self.noise_steps)
            shape = self._take(n[..., :c.noise_cep], sub_n // self.noise_steps) * self.noise_lifter
            shape = torch.cat((shape[..., :1] + n[..., c.noise_cep:].flatten(1).gather(1, sub_n)[..., None], shape[..., 1:]), dim=-1)
            n_resp = cepstrum_response(shape, None, c.noise_fft)
            f0 = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
            pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, phase) * audible
            if noise is None: noise = torch.randn(hidden.shape[0], samples, device=hidden.device)
            if shaping is not None:
                return self._polished(shaping, causal, anti, h_resp, here, pulses, noise * audible, n_resp, last, audible, f0=f0)
            return (self._shape(pulses, h_resp, c.synth_fft, c.synth_hop, self.synth_window)
                    + self._shape(noise * audible, n_resp, c.noise_fft, c.noise_hop, self.noise_window)) * audible

    def _polished(self, shaping, causal, anti, response, here, pulses, noise, noise_response, last, audible, f0=None):
        c, p, frames = self.config, shaping.polish, shaping.limits.shape[1]
        samples = frames * c.hop
        if p.sharpen != 1.0:
            # v2: nasal vowels (kind=6) keep beta=1.0; high-F0 (>180 Hz) smoothly attenuates sharpening
            open_mask = shaping.open.float()
            if shaping.nasal is not None:
                open_mask = open_mask * (1.0 - shaping.nasal.float())
            eff_sharpen = p.sharpen
            if f0 is not None and c.schema_version >= 2:
                f0_scale = (1.0 - ((f0 - p.f0_adaptive_knee_hz).clamp_min(0.0) / 180.0).clamp(max=0.6))
                beta = (1.0 + (eff_sharpen - 1.0) * open_mask * f0_scale).gather(1, here)[..., None]
            else:
                beta = (1.0 + (eff_sharpen - 1.0) * open_mask).gather(1, here)[..., None]
            chosen, mirror = sharpen_masks(c, p, causal.device)
            sharp = cepstrum_response(causal * (1 + chosen * (beta - 1)), anti * (1 + mirror * (beta - 1)), c.synth_fft)
            power = lambda r: r.abs().pow(2) @ self.band_mask.T + 1e-20
            response = sharp * torch.exp(0.5 * torch.log(power(response) / power(sharp)) @ self.band_weight)
        keep = mix_keep(shaping.limits.gather(1, here), self.synth_frequency)
        fft, hop, win = c.synth_fft, c.synth_hop, self.synth_window
        spec = lambda s: torch.stft(F.pad(s, (0, fft // 2)), fft, hop, window=win, center=True, pad_mode="constant", return_complex=True)
        mixed = spec(pulses) * keep + spec(shaping.breath * audible * math.sqrt(0.5 / c.harmonic_limit)) * self._rumble_cut * torch.sqrt((1 - keep ** 2).clamp_min(0))
        harmonic = torch.istft(mixed * response.transpose(1, 2), fft, hop, window=win, center=True, length=samples + fft // 2)[:, :samples]
        hiss = self._shape(noise, noise_response, c.noise_fft, c.noise_hop, self.noise_window)
        if p.noise_cap is not None:
            level = lambda w: w.unflatten(1, (frames, c.hop)).pow(2).mean(-1)
            cap_db = torch.full_like(shaping.limits, p.noise_cap)
            if shaping.nasal is not None:
                cap_db = torch.where(shaping.nasal, torch.full_like(cap_db, p.nasal_noise_cap), cap_db)
            g = torch.where(shaping.vowel, (level(harmonic) * (10.0 ** (cap_db / 10.0)) / level(hiss).clamp_min(1e-20)).clamp(max=1.0).sqrt(), torch.ones_like(shaping.limits))
            g = F.avg_pool1d(F.pad(g.gather(1, torch.minimum(torch.arange(frames, device=g.device)[None], last))[:, None], (1, 1), mode="replicate"), 3, 1)
            hiss = hiss * F.interpolate(g, size=samples, mode="linear", align_corners=False)[:, 0]
        wave = (harmonic + hiss) * audible
        if p.treble:
            k = treble_kernel(p.treble, c.sample_rate).to(wave.device)
            wave = F.conv1d(wave[:, None], k[None, None], padding=len(k) // 2)[:, 0] * audible
        return wave

class ShobdoVoice(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = c = config
        self.tokens, self.syllable_weight = nn.Embedding(c.vocab_size, c.channels, padding_idx=0), nn.Embedding(3, c.channels)
        self.voices, self.encoder, self.duration = nn.Embedding(len(c.speakers), c.channels), Stack(c, c.encoder_layers), Predictor(c, 2)
        self.frame_voices, self.frame_position = nn.Embedding(len(c.speakers), c.channels), nn.Linear(3, c.channels)
        self.prosody_stack, self.prosody_head, self.prosody_projection = Stack(c, c.prosody_layers), nn.Linear(c.channels, 3), nn.Linear(3, c.channels)
        self.acoustic_stack, self.vocoder = Stack(c, c.acoustic_layers, use_attention=c.acoustic_attention), SourceFilter(c)
        if c.schema_version >= 2:
            self.lang_emb = nn.Embedding(max(1, c.num_languages), c.channels)
            self.locale_emb = nn.Embedding(max(1, len(c.locales)), c.channels)
            fdim = max(16, c.speaker_film_dim)
            self.speaker_film = nn.Sequential(nn.Embedding(len(c.speakers), fdim), nn.Linear(fdim, 2 * c.channels))
            nn.init.zeros_(self.speaker_film[1].weight)
            nn.init.zeros_(self.speaker_film[1].bias)
        else:
            self.lang_emb = self.locale_emb = self.speaker_film = None

        s2i = SYMBOL_TO_ID_V2 if c.schema_version >= 2 else SYMBOL_TO_ID
        pids = PHONE_IDS_V2 if c.schema_version >= 2 else PHONE_IDS
        vlist = VOWELS_V2 if c.schema_version >= 2 else VOWELS
        phones, vowels, kinds = torch.zeros(c.vocab_size, dtype=torch.bool), torch.zeros(c.vocab_size, dtype=torch.bool), torch.zeros(c.vocab_size, dtype=torch.long)
        phones[sorted(i for i in pids if i < c.vocab_size)] = True
        vowels[[s2i[v] for v in vlist if v in s2i and s2i[v] < c.vocab_size]] = True
        open_s = tuple(v for v in vlist if v not in NASALS_ALL) + tuple("Nnmylr") + (("r\\", "W", "L") if c.schema_version >= 2 else ())
        hiss_s = HISS + (("f", "v", "T", "D", "z", "Z") if c.schema_version >= 2 else ())
        nasal_s = tuple(n for n in NASALS_ALL if n in s2i and s2i[n] < c.vocab_size)
        for kind, syms in enumerate((open_s, STOPS, hiss_s, ("h",), FLAPS, nasal_s), start=1):
            ids_k = [s2i[s] for s in syms if s in s2i and s2i[s] < c.vocab_size]
            if ids_k:
                kinds[ids_k] = kind
        for name, buf in (("phone_tokens", phones), ("vowel_tokens", vowels), ("sound_kind", kinds)):
            self.register_buffer(name, buf, persistent=False)

    def encode(self, tokens, weight, lengths, speakers, lang=None, locale=None):
        if tokens.ndim != 2 or weight.shape != tokens.shape or lengths.shape != (tokens.shape[0],) or speakers.shape != lengths.shape:
            raise ValueError("expected tokens[B,N], weight[B,N], lengths[B], speakers[B]")
        if tokens.shape[1] > self.config.max_tokens or bool((lengths < 1).any()) or bool((lengths > tokens.shape[1]).any()):
            raise ValueError("invalid token length")
        mask = length_mask(lengths, tokens.shape[1])
        x = self.tokens(tokens) + self.syllable_weight(weight) + self.voices(speakers)[:, None]
        if self.lang_emb is not None and lang is not None:
            x = x + self.lang_emb(lang)
        if self.locale_emb is not None and locale is not None:
            x = x + self.locale_emb(locale)[:, None]
        if self.speaker_film is not None:
            sc, sh = self.speaker_film(speakers).chunk(2, dim=-1)
            x = x * (1.0 + sc.tanh()[:, None]) + sh[:, None]
        return self.encoder(x * mask[..., None], mask), mask

    def expand(self, hidden, durations, token_mask, speakers):
        if durations.shape != token_mask.shape or bool((durations < 0).any()) or bool((durations[~token_mask] != 0).any()):
            raise ValueError("invalid durations")
        lengths = durations.sum(1)
        if bool((lengths < 1).any()) or bool((lengths > self.config.max_frames).any()):
            raise ValueError("utterance has no frames or exceeds max_frames; split the input")
        size, ends = int(lengths.max()), durations.cumsum(1)
        frame = torch.arange(size, device=hidden.device)[None].expand(hidden.shape[0], size).contiguous()
        index = torch.searchsorted(ends, frame, right=True).clamp(max=durations.shape[1] - 1)
        mask = frame < lengths[:, None]
        exp = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1])) + self.frame_position(frame_pos_features(frame, ends, durations, index, hidden.dtype)) + self.frame_voices(speakers)[:, None]
        return exp * mask[..., None], mask, lengths

    def predict_prosody(self, frames, frame_mask):
        h = self.prosody_stack(frames, frame_mask)
        return h, self.prosody_head(h) * frame_mask[..., None]

    @staticmethod
    def hard_prosody(prediction):
        return torch.stack((prediction[..., 0].clamp(-2.0, 1.5), (prediction[..., 1] > 0).to(prediction.dtype), prediction[..., 2].clamp(-4.5, 3.0)), dim=-1)

    def decode(self, prosody_hidden, condition, frame_mask):
        return self.acoustic_stack((prosody_hidden + self.prosody_projection(condition)) * frame_mask[..., None], frame_mask)

    def frequency(self, log_f0):
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(c.f0_min, c.f0_max)

    def predict_durations(self, hidden, mask, tokens, speed=1.0):
        out = self.duration(hidden, mask).float()
        frames = torch.round(torch.expm1(out[..., 0].clamp(0, math.log1p(400))) / speed).long().clamp_min(1)
        return torch.where(self.phone_tokens[tokens] | (out[..., 1] > 0), frames, torch.zeros_like(frames)) * mask

    @staticmethod
    def widen_pitch(prosody, frame_mask, pitch_range):
        if pitch_range == 1.0: return prosody
        voiced = ((prosody[..., 1] > 0) & frame_mask).to(prosody.dtype)
        mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        return torch.cat(((mean + (prosody[..., 0] - mean) * pitch_range)[..., None], prosody[..., 1:]), dim=-1) * frame_mask[..., None]

    @staticmethod
    def pitch_wobble(shape, semitones, seed, device):
        gen = torch.Generator().manual_seed(seed + 7919)
        fast, slow = torch.randn(shape, generator=gen), F.avg_pool1d(torch.randn(shape[0], 1, shape[1] + 16, generator=gen), 17, stride=1)[:, 0]
        return ((2 * slow / slow.std().clamp_min(1e-6) + fast) / 5 ** 0.5 * semitones * math.log(2) / 12).to(device)

    @staticmethod
    def frame_owner(durations, size):
        frame = torch.arange(size, device=durations.device)[None].expand(durations.shape[0], -1).contiguous()
        return torch.searchsorted(durations.cumsum(1), frame, right=True).clamp(max=durations.shape[1] - 1)

    @staticmethod
    def steady_pitch(prosody, frame_lengths, frame_mask, reach):
        last = (frame_lengths - 1).clamp_min(0)[:, None]
        pitch = prosody[..., 0].gather(1, torch.minimum(torch.arange(prosody.shape[1], device=prosody.device)[None], last))
        pitch = F.conv1d(F.pad(pitch[:, None], (reach, reach), mode="replicate"), pitch_smooth_kernel(reach, pitch.dtype, pitch.device))[:, 0]
        return torch.cat((pitch[..., None], prosody[..., 1:]), dim=-1) * frame_mask[..., None]

    def shaping(self, polish, tokens, durations, voiced, frame_lengths, seed):
        owner = self.frame_owner(durations, voiced.shape[1])
        kind = self.sound_kind[tokens].gather(1, owner)
        limits = polish_limits(kind, voiced, polish, torch.empty(kind.shape, dtype=torch.float32, device=kind.device))
        return Shaping(
            polish, limits, (kind == 1) | (kind == 6), self.vowel_tokens[tokens].gather(1, owner),
            _seeded_noise(frame_lengths, self.config.hop, seed + 7919).to(limits.device),
            nasal=(kind == 6), flap=(kind == 5),
        )

    @torch.inference_mode()
    def synthesize(self, tokens, weight, lengths, speakers, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, pitch_jitter=0.0, voiced_vowels=True, polish=None):
        if not math.isfinite(speed) or not 0.25 <= speed <= 4 or not math.isfinite(pitch_shift) or not 0 <= pitch_range <= 3:
            raise ValueError("speed must be between 0.25 and 4, pitch_shift finite and pitch_range between 0 and 3")
        hidden, mask = self.encode(tokens, weight, lengths, speakers)
        durations = self.predict_durations(hidden, mask, tokens, speed)
        frames, frame_mask, frame_lengths = self.expand(hidden, durations, mask, speakers)
        prosody_hidden, prosody = self.predict_prosody(frames, frame_mask)
        if polish is not None and polish.pitch_smooth: prosody = self.steady_pitch(prosody, frame_lengths, frame_mask, polish.pitch_smooth)
        if voiced_vowels:
            vowel = self.vowel_tokens[tokens].gather(1, self.frame_owner(durations, frames.shape[1])) & frame_mask
            prosody = torch.cat((prosody[..., :1], torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])[..., None], prosody[..., 2:]), dim=-1)
        prosody = self.widen_pitch(prosody, frame_mask, pitch_range)
        acoustic = self.decode(prosody_hidden, self.hard_prosody(prosody), frame_mask)
        pitch = prosody[..., 0] + pitch_shift + (self.pitch_wobble(prosody.shape[:2], pitch_jitter, seed, prosody.device) if pitch_jitter > 0 else 0)
        shaping = None if polish is None else self.shaping(polish, tokens, durations, (prosody[..., 1] > 0) & frame_mask, frame_lengths, seed)
        wave = self.vocoder(acoustic, self.frequency(pitch), frame_lengths, noise=_seeded_noise(frame_lengths, self.config.hop, seed).to(hidden.device), shaping=shaping)
        return wave, frame_lengths * self.config.hop, {"durations": durations, "prosody": prosody, "frame_mask": frame_mask}
