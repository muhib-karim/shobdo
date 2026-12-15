# Adapted from tiny-voca (Apache-2.0) and Alpa (Apache-2.0). ONNX export of single-utterance synthesis.
"""ONNX export of free-running synthesis: python -m shobdo_voice.export --checkpoint inference.pt --output model.onnx"""
import argparse, dataclasses, json, math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

from .infer import load_model
from .journal import add_args
from .model import (ALL_PULSES, NO_PULSES, Polish, dirichlet_pulses, frame_pos_features,
                    mix_keep, pitch_smooth_kernel, polish_limits, sharpen_masks, treble_kernel)
from .quantize import deduplicate_onnx_constants, find_dsp_nodes, quantize_safe_int8, verify_int8_parity
from .text import SYMBOLS, SYMBOLS_V2, frontend_fingerprint

INPUTS = ("tokens", "weight", "voice", "speed", "pitch_shift", "pitch_range")
OUTPUTS = ("audio", "durations")
INPUTS_V2 = ("tokens", "weight", "lang", "voice", "speed", "pitch_shift", "energy_shift", "pitch_range", "pause_frames", "prev_prosody", "init_phase")
OUTPUTS_V2 = ("audio", "durations", "next_prosody", "final_phase")

def _cepstrum_matrices(positions, fft):
    buf = torch.zeros(len(positions), fft, dtype=torch.float64)
    buf[torch.arange(len(positions)), torch.tensor(positions)] = 1
    spec = torch.fft.rfft(buf, dim=-1)
    return spec.real.float(), spec.imag.float()

def _analysis_kernels(window):
    spec = torch.fft.rfft(torch.eye(len(window), dtype=torch.float64) * window.double(), dim=-1)
    return spec.real.T[:, None].float().contiguous(), spec.imag.T[:, None].float().contiguous()

def _synthesis_kernel(window):
    fft = len(window)
    unit = torch.eye(fft // 2 + 1, dtype=torch.complex128)
    return (torch.cat((torch.fft.irfft(unit, n=fft, dim=-1), torch.fft.irfft(unit * 1j, n=fft, dim=-1))) * window.double())[:, None].float().contiguous()

class Exportable(nn.Module):
    def __init__(self, model, external_noise=False, polish=Polish()):
        super().__init__()
        self.model, self.external_noise, self.polish, self.phase_steps = model, external_noise, polish, 1 << 24
        c, v = model.config, model.vocoder
        anti = [c.synth_fft - 1 - i for i in range(c.cep_anti)]
        for name, (re, im) in (("harmonic", _cepstrum_matrices(list(range(c.cep_causal)) + anti, c.synth_fft)),
                               ("noise", _cepstrum_matrices(list(range(c.noise_cep)), c.noise_fft))):
            self.register_buffer(f"{name}_real", re, persistent=False)
            self.register_buffer(f"{name}_imaginary", im, persistent=False)
        for name, win in (("synth", v.synth_window), ("noise", v.noise_window)):
            re, im = _analysis_kernels(win)
            for k, b in ((f"{name}_analysis_real", re), (f"{name}_analysis_imaginary", im),
                         (f"{name}_synthesis", _synthesis_kernel(win)), (f"{name}_envelope", (win.double() ** 2).float()[None, None].contiguous())):
                self.register_buffer(k, b, persistent=False)
        self.register_buffer("ramp", torch.arange(c.hop, dtype=torch.float32) / c.hop, persistent=False)
        if polish is not None:
            for k, b in (("stretched", torch.cat(sharpen_masks(c, polish))), ("pitch_kernel", pitch_smooth_kernel(polish.pitch_smooth)),
                         ("rumble_cut", v._rumble_cut[None]), ("treble", treble_kernel(polish.treble, c.sample_rate)[None, None])):
                self.register_buffer(k, b, persistent=False)

    def _analysis(self, source, name, fft, hop, real_k=None, imag_k=None):
        padded = F.pad(source[:, None], (fft // 2, fft))
        re = getattr(self, f"{name}_analysis_real") if real_k is None else real_k
        im = getattr(self, f"{name}_analysis_imaginary") if imag_k is None else imag_k
        return F.conv1d(padded, re, stride=hop), F.conv1d(padded, im, stride=hop)

    def _synthesis(self, sr, si, re, im, name, fft, hop, samples):
        re, im = re.transpose(1, 2), im.transpose(1, 2)
        wave = F.conv_transpose1d(torch.cat((sr * re - si * im, sr * im + si * re), dim=1), getattr(self, f"{name}_synthesis"), stride=hop)
        env = F.conv_transpose1d(torch.ones_like(sr[:, :1]), getattr(self, f"{name}_envelope"), stride=hop)
        return (wave / env)[:, 0, fft // 2:fft // 2 + samples]

    def _filter(self, source, re, im, name, fft, hop):
        return self._synthesis(*self._analysis(source, name, fft, hop), re, im, name, fft, hop, source.shape[1])

    @staticmethod
    def _response(cep, re, im):
        mag, ang = torch.exp((cep @ re).clamp(-14, 6)), cep @ im
        return mag * torch.cos(ang), mag * torch.sin(ang)

    def _pulses(self, f0):
        c = self.model.config
        knots = torch.log(f0.clamp_min(1.0)); knots = torch.cat((knots, knots[:, -1:]), dim=1)
        freq = torch.exp(knots[:, :-1, None] * (1 - self.ramp) + knots[:, 1:, None] * self.ramp)
        within = torch.cumsum(freq / c.sample_rate, dim=2)
        wf = within[:, :, -1]
        steps = torch.round((wf - torch.floor(wf)) * self.phase_steps).long()
        cycles = within + (torch.remainder(torch.cumsum(steps, dim=1) - steps, self.phase_steps).to(within.dtype) / self.phase_steps)[:, :, None]
        return dirichlet_pulses((2 * math.pi * (cycles - torch.floor(cycles))).reshape(1, -1), freq.reshape(1, -1), c.sample_rate, c.harmonic_limit, 1e-6)

    def _vocoder(self, hidden, f0, total, noise, breath=None, limits=None, open_=None, vowel=None, nasal=None, flap=None):
        c, v, p, last = self.model.config, self.model.vocoder, self.polish, total - 1
        if v.excitation_net is not None:
            hidden, _ = v.excitation_net(hidden)
        h, split, hsteps = v.harmonic(hidden), c.cep_causal + c.cep_anti, v.harmonic_steps
        sub = torch.minimum(torch.arange(hsteps * total + 3, device=hidden.device), hsteps * total - 1)
        here, nxt = torch.div(sub, hsteps, rounding_mode="floor"), torch.minimum(torch.div(sub + 1, hsteps, rounding_mode="floor"), last)
        env = 0.5 * (h[..., :split].index_select(1, here) + h[..., :split].index_select(1, nxt)) * v._harmonic_lifter
        gain_sub = h[..., split:].flatten(1).index_select(1, sub)
        if v.flap_gate is not None and flap is not None:
            fg = torch.sigmoid(v.flap_gate(hidden)).flatten(1).index_select(1, sub).clamp_min(0.05).log()
            gain_sub = gain_sub + flap.to(env.dtype).index_select(1, here) * fg
        env = torch.cat((env[..., :1] + gain_sub[..., None], env[..., 1:]), dim=-1)
        if p is not None and p.sharpen != 1.0:
            open_f = open_.to(env.dtype)
            if nasal is not None:
                open_f = open_f * (1.0 - nasal.to(env.dtype))
            if c.schema_version >= 2:
                f0_scale = 1.0 - ((f0 - p.f0_adaptive_knee_hz).clamp_min(0.0) / 180.0).clamp(max=0.6)
                beta = (1.0 + (p.sharpen - 1.0) * open_f * f0_scale).index_select(1, here)[..., None]
            else:
                beta = (1.0 + (p.sharpen - 1.0) * open_f).index_select(1, here)[..., None]
            sharp = env * (1 + self.stretched * (beta - 1))
            h_real = self.harmonic_real
            fl, sl = (env @ h_real).clamp(-14, 6), (sharp @ h_real).clamp(-14, 6)
            power = lambda lv: torch.exp(2 * lv) @ v.band_mask.T + 1e-20
            mag, ang = torch.exp(sl + (0.5 * torch.log(power(fl) / power(sl))) @ v.band_weight), sharp @ self.harmonic_imaginary
            h_re, h_im = mag * torch.cos(ang), mag * torch.sin(ang)
        else:
            h_re, h_im = self._response(env, self.harmonic_real, self.harmonic_imaginary)
        n, nsteps = v.noise(hidden), v.noise_steps
        sub_n = torch.minimum(torch.arange(nsteps * total + 3, device=hidden.device), nsteps * total - 1)
        shape = n[..., :c.noise_cep].index_select(1, torch.div(sub_n, nsteps, rounding_mode="floor")) * v.noise_lifter
        shape = torch.cat((shape[..., :1] + n[..., c.noise_cep:].flatten(1).index_select(1, sub_n)[..., None], shape[..., 1:]), dim=-1)
        n_re, n_im = self._response(shape, self.noise_real, self.noise_imaginary)
        pulses, size = self._pulses(f0), torch.arange(c.hop * total, device=hidden.device)
        hiss = self._filter(torch.randn_like(pulses) if noise is None else noise.index_select(1, size), n_re, n_im, "noise", c.noise_fft, c.noise_hop)
        if p is None: return self._filter(pulses, h_re, h_im, "synth", c.synth_fft, c.synth_hop) + hiss
        breath = torch.randn_like(pulses) if breath is None else breath.index_select(1, size)
        keep = mix_keep(limits.index_select(1, here), v.synth_frequency)
        other = torch.sqrt((1 - keep ** 2).clamp_min(0)) * self.rumble_cut
        s_re, s_im = self.synth_analysis_real, self.synth_analysis_imaginary
        pr, pi = self._analysis(pulses, "synth", c.synth_fft, c.synth_hop, s_re, s_im)
        br, bi = self._analysis(breath * math.sqrt(0.5 / c.harmonic_limit), "synth", c.synth_fft, c.synth_hop, s_re, s_im)
        harmonic = self._synthesis(pr * keep + br * other, pi * keep + bi * other, h_re, h_im, "synth", c.synth_fft, c.synth_hop, pulses.shape[1])
        if p.noise_cap is not None:
            level = lambda w: w.reshape(1, -1, c.hop).pow(2).mean(-1)
            cap_db = torch.full_like(limits, p.noise_cap)
            if nasal is not None and c.schema_version >= 2:
                cap_db = torch.where(nasal, torch.full_like(cap_db, p.nasal_noise_cap), cap_db)
            q = F.avg_pool1d(F.pad(torch.where(vowel, (level(harmonic) * (10.0 ** (cap_db / 10.0)) / level(hiss).clamp_min(1e-20)).clamp(max=1.0).sqrt(), torch.ones_like(limits))[:, None], (1, 1), mode="replicate"), 3, 1)
            hiss = hiss * F.interpolate(q, scale_factor=float(c.hop), mode="linear", align_corners=False)[:, 0]
        wave = harmonic + hiss
        return F.conv1d(wave[:, None], self.treble, padding=self.treble.shape[-1] // 2)[:, 0] if p.treble else wave

    def forward(self, tokens, weight, voice, speed, pitch_shift, pitch_range, noise=None, breath=None):
        m, c, p = self.model, self.model.config, self.polish
        tmask = torch.ones_like(tokens, dtype=torch.bool)
        x = m.tokens(tokens) + m.syllable_weight(weight) + m.voices(voice)[:, None]
        if m.speaker_film is not None:
            sc, sh = m.speaker_film(voice).chunk(2, dim=-1)
            x = x * (1.0 + sc.tanh()[:, None]) + sh[:, None]
        hidden = m.encoder(x, tmask)
        out = m.duration(hidden, tmask)
        frames = torch.round((torch.exp(out[..., 0].clamp(0, math.log1p(400))) - 1) / speed).long().clamp_min(1)
        durations = torch.where(m.phone_tokens[tokens] | (out[..., 1] > 0), frames, torch.zeros_like(frames))
        ends = durations.cumsum(1); total = ends[0, -1]
        frame = torch.arange(total, device=tokens.device)[None]
        index = (ends[:, None, :] <= frame[:, :, None]).sum(-1)
        exp = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1])) + m.frame_position(frame_pos_features(frame, ends, durations, index, hidden.dtype)) + m.frame_voices(voice)[:, None]
        fmask = torch.ones_like(frame, dtype=torch.bool)
        ph = m.prosody_stack(exp, fmask)
        prosody = m.prosody_head(ph); pred = prosody[..., 0]
        if p is not None and p.pitch_smooth:
            pred = F.conv1d(F.pad(pred[:, None], (p.pitch_smooth, p.pitch_smooth), mode="replicate"), self.pitch_kernel)[:, 0]
        vowel = m.vowel_tokens[tokens].gather(1, index)
        voicing = torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])
        voiced = (voicing > 0).to(prosody.dtype)
        mean = (pred * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        pitch = mean + (pred - mean) * pitch_range
        acoustic = m.acoustic_stack(ph + m.prosody_projection(torch.stack((pitch.clamp(-2.0, 1.5), voiced, prosody[..., 2].clamp(-4.5, 3.0)), dim=-1)), fmask)
        f0 = m.frequency(pitch + pitch_shift)
        if p is None: return self._vocoder(acoustic, f0, total, noise), durations
        kind = m.sound_kind[tokens].gather(1, index)
        return self._vocoder(acoustic, f0, total, noise, breath, polish_limits(kind, voicing > 0, p, pitch), (kind == 1) | (kind == 6), vowel, nasal=(kind == 6), flap=(kind == 5)), durations

def example_inputs(length=24, vocab_size=None):
    v = int(vocab_size or len(SYMBOLS))
    tokens, one = torch.randint(5, v, (1, length)), lambda v: torch.tensor([v], dtype=torch.float32)
    return tokens, torch.zeros_like(tokens), torch.tensor([0]), one(1.0), one(0.0), one(1.0)

def export(model, path, external_noise=False, opset=17, polish=Polish()):
    wrapper, inputs, names = Exportable(model, external_noise, polish).eval(), example_inputs(vocab_size=model.config.vocab_size), list(INPUTS)
    axes = {"tokens": {1: "tokens"}, "weight": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}}
    if external_noise:
        for name in ("noise",) if polish is None else ("noise", "breath"):
            inputs = (*inputs, torch.randn(1, model.config.hop * model.config.max_frames))
            names.append(name); axes[name] = {1: f"{name}_samples"}
    with torch.no_grad():
        torch.onnx.export(wrapper, inputs, str(path), input_names=names, output_names=list(OUTPUTS),
                          dynamic_axes=axes, opset_version=opset, do_constant_folding=True, dynamo=False)
    deduplicate_onnx_constants(Path(path))
    return path

def metadata(model, checkpoint, polish=Polish()):
    c, state = model.config, torch.load(checkpoint, map_location="cpu", weights_only=True)
    syms = list(SYMBOLS_V2 if c.schema_version >= 2 else SYMBOLS)
    return {"sample_rate": c.sample_rate, "hop": c.hop, "voices": list(c.speakers), "symbols": syms,
            "symbol_schema": c.schema_version, "locales": list(c.locales), "max_tokens": c.max_tokens,
            "max_frames": c.max_frames, "step": state.get("step"),
            "frontend_fingerprint": frontend_fingerprint(c.schema_version), "inputs": list(INPUTS), "outputs": list(OUTPUTS),
            "polish": None if polish is None else dataclasses.asdict(polish)}

def main():
    a = add_args(argparse.ArgumentParser(description="Export a Shobdo Voice inference checkpoint to ONNX"), (
        ("--checkpoint", dict(type=Path, required=True)), ("--output", dict(type=Path, required=True)),
        ("--plain", dict(action="store_true")), ("--external-noise", dict(action="store_true")),
        ("--opset", dict(type=int, default=17)), ("--safe-int8", dict(type=Path, default=None)),
    )).parse_args()
    model, polish = load_model(a.checkpoint, "cpu"), None if a.plain else Polish()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    export(model, a.output, a.external_noise, a.opset, polish)
    meta = metadata(model, a.checkpoint, polish)
    a.output.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if a.safe_int8 is not None:
        qinfo = quantize_safe_int8(a.output, a.safe_int8)
        a.safe_int8.with_suffix(".json").write_text(json.dumps({**meta, "quantization": "safe_int8", **qinfo}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"wrote Safe-INT8 {a.safe_int8} ({qinfo['size_bytes'] / 1e6:.2f} MB, excluded {qinfo['excluded_dsp_nodes']} DSP nodes)")
    print(f"wrote {a.output} ({a.output.stat().st_size / 1e6:.1f} MB) and {a.output.with_suffix('.json').name}")

if __name__ == "__main__": main()
