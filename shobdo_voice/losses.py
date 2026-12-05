# Adapted from tiny-voca (Apache-2.0). Spectral losses and training-only waveform critics.
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

def masked_mean(value, mask): return (value * mask).sum() / mask.sum().clamp_min(1)

def magnitude(wave, fft, hop, window):
    return torch.view_as_real(torch.stft(wave.float(), fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)).square().sum(-1).add(1e-9).sqrt()

def mel_filterbank(sample_rate, fft, n_mels):
    step, knee, slope = 200.0 / 3, 1000.0, math.log(6.4) / 27
    top = knee / step + math.log(sample_rate / 2 / knee) / slope if sample_rate / 2 > knee else sample_rate / 2 / step
    mel = torch.linspace(0, top, n_mels + 2, dtype=torch.float64)
    pts = torch.where(mel < knee / step, mel * step, knee * torch.exp((mel - knee / step) * slope))
    bins = torch.linspace(0, sample_rate / 2, fft // 2 + 1, dtype=torch.float64)
    rising, falling = (bins[None] - pts[:-2, None]) / (pts[1:-1] - pts[:-2])[:, None], (pts[2:, None] - bins[None]) / (pts[2:] - pts[1:-1])[:, None]
    return (torch.minimum(rising, falling).clamp_min(0) * (2.0 / (pts[2:] - pts[:-2]))[:, None]).float()

class SpectralLoss(nn.Module):
    def __init__(self, sample_rate, resolutions=((512, 128), (1024, 256), (2048, 512)), mel=(1024, 256, 80)):
        super().__init__()
        self.resolutions, self.mel = tuple(resolutions), tuple(mel)
        for fft in {f for f, _ in self.resolutions} | {self.mel[0]}: self.register_buffer(f"window_{fft}", torch.hann_window(fft), persistent=False)
        self.register_buffer("filters", mel_filterbank(sample_rate, self.mel[0], self.mel[2]), persistent=False)

    def log_mel(self, wave):
        fft, hop, _ = self.mel
        return torch.log((self.filters @ magnitude(wave, fft, hop, getattr(self, f"window_{fft}"))).clamp_min(1e-5))

    def forward(self, predicted, target, lengths):
        total, cached = predicted.new_zeros((), dtype=torch.float32), None
        for fft, hop in self.resolutions:
            win = getattr(self, f"window_{fft}")
            p, t = magnitude(predicted, fft, hop, win), magnitude(target, fft, hop, win)
            mask = (torch.arange(p.shape[-1], device=p.device)[None] * hop < lengths[:, None]).float()[:, None]
            if (fft, hop) == self.mel[:2]: cached = (p, t, mask)
            log_l1 = ((p.clamp_min(1e-5).log() - t.clamp_min(1e-5).log()).abs() * mask).sum() / (mask.sum() * p.shape[1]).clamp_min(1)
            conv = (((p - t).square() * mask).sum((1, 2)) + 1e-9).sqrt() / (t.square() * mask).sum((1, 2)).sqrt().clamp_min(1.0)
            total = total + log_l1 + conv.mean()
        if cached is not None:
            mp, mt, mask = cached
            p, t = torch.log((self.filters @ mp).clamp_min(1e-5)), torch.log((self.filters @ mt).clamp_min(1e-5))
        else:
            p, t = self.log_mel(predicted), self.log_mel(target)
            mask = (torch.arange(p.shape[-1], device=p.device)[None] * self.mel[1] < lengths[:, None]).float()[:, None]
        return total / len(self.resolutions), ((p - t).abs() * mask).sum() / (mask.sum() * p.shape[1]).clamp_min(1)

def _run_critic(layers, output, x):
    feats = []
    for layer in layers: x = F.leaky_relu(layer(x), 0.1); feats.append(x)
    return output(x), feats

class PeriodDiscriminator(nn.Module):
    def __init__(self, period, channels=(1, 32, 96, 192, 384)):
        super().__init__()
        self.period = period
        self.layers = nn.ModuleList(weight_norm(nn.Conv2d(a, b, (5, 1), (3, 1), (2, 0))) for a, b in zip(channels[:-1], channels[1:]))
        self.output = weight_norm(nn.Conv2d(channels[-1], 1, (3, 1), padding=(1, 0)))
    def forward(self, wave):
        w = F.pad(wave, (0, (-wave.shape[-1]) % self.period))
        return _run_critic(self.layers, self.output, w.reshape(w.shape[0], 1, -1, self.period))

class SpectrogramDiscriminator(nn.Module):
    def __init__(self, fft, hop, channels=32):
        super().__init__()
        self.fft, self.hop = fft, hop
        self.register_buffer("window", torch.hann_window(fft), persistent=False)
        specs = ((1, channels, (3, 9), 1, (1, 4)), *[(channels, channels, (3, 9), (1, 2), (1, 4))] * 3, (channels, channels, (3, 3), 1, (1, 1)))
        self.layers = nn.ModuleList(weight_norm(nn.Conv2d(a, b, k, s, p)) for a, b, k, s, p in specs)
        self.output = weight_norm(nn.Conv2d(channels, 1, (3, 3), padding=(1, 1)))
    def forward(self, wave): return _run_critic(self.layers, self.output, magnitude(wave, self.fft, self.hop, self.window).transpose(1, 2)[:, None])

class Discriminators(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11), resolutions=((512, 128), (1024, 256), (2048, 512))):
        super().__init__()
        self.networks = nn.ModuleList([PeriodDiscriminator(p) for p in periods] + [SpectrogramDiscriminator(f, h) for f, h in resolutions])
    def forward(self, wave): return [net(wave) for net in self.networks]

def discriminator_loss(real, fake): return sum((r - 1).square().mean() + f.square().mean() for (r, _), (f, _) in zip(real, fake)) / len(real)

def generator_gan_loss(real, fake):
    return (sum((f - 1).square().mean() for f, _ in fake) / len(fake),
            sum(F.l1_loss(f, r.detach()) for (_, rs), (_, fs) in zip(real, fake) for r, f in zip(rs, fs)) / sum(len(fs) for _, fs in fake))
