# Adapted from tiny-voca (Apache-2.0) and Alpa (Apache-2.0). Spectral + adversarial GAN trainer.
"""Training on validated shobdo_voice.annotate durations (multi-res STFT/mel + waveform GAN critics)."""
import argparse, json, math, os, signal, time
from collections import defaultdict
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from .config import CHECKPOINT_FORMAT, Config
from .data import AnnotatedDataset, BucketSampler, SpeakerBalancedBucketSampler, collate
from .journal import add_args
from .losses import ArticulatoryMarginLoss, Discriminators, FlapTransientLoss, NasalBandLoss, SpectralLoss, discriminator_loss, generator_gan_loss, masked_mean
from .model import ShobdoVoice
from .text import SYMBOL_TO_ID, SYMBOL_TO_ID_V2, frontend_fingerprint, frontend_identity

WEIGHTS = {"duration": 1.0, "pause": 1.0, "pitch": 2.0, "pitch_spread": 2.0, "voicing": 1.0, "energy": 1.0, "mel_head": 2.0, "stft": 2.0, "mel": 10.0}
SEMITONES = 12 / math.log(2)
_RECIPE_KEYS = ("batch_frames", "max_batch", "learning_rate", "warmup", "lr_half_life", "grad_clip", "gan_start", "gan_ratio",
                "gan_ramp", "feature_matching", "gan_scale_max", "crop_samples", "crops", "teacher_hold", "teacher_ramp",
                "teacher_final", "subset", "validation_size", "seed")
_VAL_KEYS = ("duration", "pause_accuracy", "pause_length_ratio", "pitch_error_semitones", "pitch_spread_ratio",
             "voicing_accuracy", "duration_length_ratio", "duration_length_error")

def masked_std(value, mask):
    count = mask.sum(1).clamp_min(1)
    return (((value - ((value * mask).sum(1) / count)[:, None]).square() * mask).sum(1) / count + 1e-8).sqrt()

class TrainingSystem(nn.Module):
    def __init__(self, config, use_v2_losses: bool = False):
        super().__init__()
        self.model, self.mel_head, self.spectral = ShobdoVoice(config), nn.Linear(config.channels, config.n_mels), SpectralLoss(config.sample_rate)
        self.use_v2_losses = bool(use_v2_losses or config.schema_version == 2)
        if self.use_v2_losses:
            self.nasal_loss = NasalBandLoss(sample_rate=config.sample_rate, fft=2048, hop=config.hop)
            self.flap_loss = FlapTransientLoss(sample_rate=config.sample_rate, fft=256, hop=64)
            sym_map = SYMBOL_TO_ID_V2 if config.schema_version == 2 else SYMBOL_TO_ID
            self.margin_loss = ArticulatoryMarginLoss(sym_map, margin=7.5)
        else:
            self.nasal_loss = self.flap_loss = self.margin_loss = None

    def objective(self, batch, teacher_probability, weights=WEIGHTS, random_phase=True):
        m, c = self.model, self.model.config
        hidden, tmask = m.encode(batch["tokens"], batch["weight"], batch["token_lengths"], batch["speakers"])
        out, present = m.duration(hidden, tmask).float(), batch["durations"] > 0
        pausable = tmask & ~m.phone_tokens[batch["tokens"]]
        frames, fmask, lengths = m.expand(hidden, batch["durations"], tmask, batch["speakers"])
        if not torch.equal(lengths, batch["frame_lengths"]): raise ValueError("durations do not sum to the acoustic frame count")
        ph, pred = m.predict_prosody(frames, fmask)
        pred, target, trusted = pred.float(), batch["prosody"], batch["pitch_trusted"]
        sung = fmask * target[..., 1] * trusted
        enough, p_std, r_std = (sung.sum(1) >= 10).float(), masked_std(pred[..., 0], sung), masked_std(target[..., 0], sung)
        teacher = torch.rand(len(lengths), device=lengths.device) < teacher_probability
        acoustic = m.decode(ph, torch.where(teacher[:, None, None], target, m.hard_prosody(pred.detach())).to(ph.dtype), fmask)
        phase = 2 * math.pi * torch.rand(len(lengths), device=lengths.device) if random_phase else None
        wave = m.vocoder(acoustic, m.frequency(target[..., 0]), lengths, phase=phase)
        stft, mel = self.spectral(wave, batch["wave"], lengths * c.hop)
        terms = {
            "duration": masked_mean((out[..., 0] - torch.log1p(batch["durations"].float())).square(), tmask & present),
            "pause": masked_mean(F.binary_cross_entropy_with_logits(out[..., 1], present.float(), reduction="none"), pausable),
            "pitch": masked_mean((pred[..., 0] - target[..., 0]).abs(), fmask * (trusted + 0.1 * (1 - trusted))),
            "pitch_spread": masked_mean((p_std - r_std).abs(), enough),
            "voicing": masked_mean(F.binary_cross_entropy_with_logits(pred[..., 1], target[..., 1], reduction="none"), fmask),
            "energy": masked_mean((pred[..., 2] - target[..., 2]).abs(), fmask),
            "mel_head": masked_mean((self.mel_head(acoustic).float() - (batch["mel"] - c.mel_mean) / c.mel_scale).abs().mean(-1), fmask),
            "stft": stft, "mel": mel,
        }
        loss = sum(weights[k] * v for k, v in terms.items())
        if self.use_v2_losses and self.nasal_loss is not None:
            owner = m.frame_owner(batch["durations"], int(lengths.max()))
            kind = m.sound_kind[batch["tokens"]].gather(1, owner)
            n_l = self.nasal_loss(wave, batch["wave"], (kind == 6) & fmask)
            f_l = self.flap_loss(wave, batch["wave"], (kind == 5) & fmask)
            m_l = self.margin_loss(m.tokens.weight)
            terms.update(nasal=n_l, flap=f_l, margin=m_l)
            loss = loss + 0.6 * n_l + 0.6 * f_l + 0.04 * m_l
        with torch.no_grad():
            pdur = m.predict_durations(hidden, tmask, batch["tokens"]); pframes = pdur.sum(1)
            terms.update(
                base_loss=loss.detach(), teacher_fraction=teacher.float().mean(),
                pitch_error_semitones=SEMITONES * masked_mean((pred[..., 0] - target[..., 0]).abs(), sung),
                pitch_spread_ratio=masked_mean(p_std / r_std.clamp_min(1e-3), enough),
                voicing_accuracy=masked_mean(((pred[..., 1] > 0) == target[..., 1].bool()).float(), fmask),
                pause_accuracy=masked_mean(((out[..., 1] > 0) == present).float(), pausable),
                pause_length_ratio=(pdur * pausable).sum() / (batch["durations"] * pausable).sum().clamp_min(1),
                duration_length_ratio=(pframes / lengths).mean(), duration_length_error=((pframes - lengths).abs() / lengths).mean(),
            )
        return loss, terms, {"wave": wave, "reconstruction": weights["stft"] * stft + weights["mel"] * mel}

def crops(fake, real, lengths, size, count):
    size = min(size, int(lengths.min()))
    start = (torch.rand(len(lengths), count, device=fake.device) * (lengths[:, None] - size + 1)).long()
    index = (start[..., None] + torch.arange(size, device=fake.device)).flatten(1)
    return fake.gather(1, index).view(-1, size), real.gather(1, index).view(-1, size), index

def learning_rate(step, base, warmup, half_life, start=0):
    return base * min(1.0, (step - start + 1) / max(warmup, 1)) * 0.5 ** (step / half_life)

def teacher_probability(step, hold, ramp, final):
    return 1.0 if step < hold else max(final, 1.0 - (1.0 - final) * (step - hold) / max(ramp, 1))

def optimize_step(system, critics, optimizer, critic_optimizer, batch, step, recipe):
    start = (recipe.get("branched_from") or {}).get("step", 0)
    for g in optimizer.param_groups: g["lr"] = learning_rate(step, recipe["learning_rate"], recipe["warmup"], recipe["lr_half_life"], start)
    for g in critic_optimizer.param_groups: g["lr"] = learning_rate(step, recipe["learning_rate"], 1, recipe["lr_half_life"], start)
    optimizer.zero_grad(set_to_none=True)
    loss, metrics, aux = system.objective(batch, teacher_probability(step, recipe["teacher_hold"], recipe["teacher_ramp"], recipe["teacher_final"]), recipe["weights"])
    if step >= recipe["gan_start"]:
        wave = aux["wave"]
        fake, real, index = crops(wave, batch["wave"], batch["frame_lengths"] * system.model.config.hop, recipe["crop_samples"], recipe["crops"])
        critic_optimizer.zero_grad(set_to_none=True)
        d_loss = discriminator_loss(critics(real), critics(fake.detach()))
        d_loss.backward(); nn.utils.clip_grad_norm_(critics.parameters(), 10, error_if_nonfinite=True); critic_optimizer.step()
        critics.requires_grad_(False)
        try:
            with torch.no_grad(): real_f = critics(real)
            adv, match = generator_gan_loss(real_f, critics(fake))
            gan = adv + recipe["feature_matching"] * match
            rec_g = torch.autograd.grad(aux["reconstruction"], wave, retain_graph=True)[0].gather(1, index)
            gan_g = torch.autograd.grad(gan, wave, retain_graph=True)[0].gather(1, index)
            ramp = min(1.0, (step - recipe["gan_start"] + 1) / max(recipe["gan_ramp"], 1))
            scale = (recipe["gan_ratio"] * ramp * rec_g.norm() / gan_g.norm().clamp_min(1e-12)).clamp(max=recipe["gan_scale_max"]).detach()
            loss = loss + scale * gan
            metrics.update(discriminator=d_loss, adversarial=adv, feature_matching=match, gan_scale=scale)
            loss.backward()
        finally:
            critics.requires_grad_(True)
    else:
        loss.backward()
    grad = nn.utils.clip_grad_norm_(system.parameters(), recipe["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    return {**{k: float(v.detach()) for k, v in metrics.items()}, "loss": float(loss.detach()), "grad_norm": float(grad),
            "frames": int(batch["frame_lengths"].sum()), "utterances": len(batch["frame_lengths"])}

def atomic_save(value, path):
    path, tmp = Path(path), Path(path).with_suffix(Path(path).suffix + ".tmp")
    torch.save(value, tmp); os.replace(tmp, path)

def export_model(model, path, step, annotation=None):
    sv = model.config.schema_version
    atomic_save({"format_version": CHECKPOINT_FORMAT, "config": model.config.to_dict(), "step": step,
                 "frontend": {**frontend_identity(sv), "fingerprint": frontend_fingerprint(sv)}, "annotation": annotation,
                 "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, path)

def load_compatible(module, state):
    cur = module.state_dict()
    report = {"grown": [], "new": [], "dropped": sorted(set(state) - set(cur))}
    for name, tensor in cur.items():
        if name not in state: report["new"].append(name)
        elif state[name].shape == tensor.shape: cur[name] = state[name]
        elif state[name].ndim == tensor.ndim and all(a <= b for a, b in zip(state[name].shape, tensor.shape)):
            merged = tensor.clone(); merged[tuple(slice(0, s) for s in state[name].shape)] = state[name]
            cur[name] = merged; report["grown"].append(name)
        else: raise ValueError(f"cannot branch: {name} changed shape from {tuple(state[name].shape)} to {tuple(tensor.shape)}")
    module.load_state_dict(cur)
    return report

def balanced_indices(dataset, limit):
    groups = defaultdict(list)
    for i, r in enumerate(dataset.rows): groups[r["speaker"]].append(i)
    limit, out = min(max(limit, len(groups)), len(dataset.rows)), []
    for off in range(limit):
        for v in sorted(groups):
            if off < len(groups[v]):
                out.append(groups[v][off])
                if len(out) == limit: return out
    return out

def check_leakage(train, validation):
    ids, texts, cols = {r["id"] for r in train.rows}, defaultdict(list), []
    for r in train.rows: texts[r["text_hash"]].append(r["id"])
    for r in validation.rows:
        if r["id"] in ids or r["text_hash"] in texts:
            cols.append({"validation_id": r["id"], "train_ids": texts.get(r["text_hash"], [])[:3], "text": r.get("text", "")[:160]})
            if len(cols) == 5: break
    if cols: raise ValueError("train/validation leakage; split by sentence/text_id across BOTH voices. Examples: " + json.dumps(cols, ensure_ascii=False))

@torch.no_grad()
def validate(system, dataset, indices, device, weights=WEIGHTS, batch_size=8):
    system.eval()
    order, totals, weight = sorted(indices, key=dataset.lengths.__getitem__), defaultdict(float), 0
    for start in range(0, len(order), batch_size):
        batch = collate([dataset[i] for i in order[start:start + batch_size]], device)
        sz = len(batch["frame_lengths"])
        for name, prob in (("teacher_forced", 1.0), ("predicted", 0.0)):
            _, m, _ = system.objective(batch, prob, weights, random_phase=False)
            totals[f"validation_{name}_mel"] += float(m["mel"]) * sz
            totals[f"validation_{name}_stft"] += float(m["stft"]) * sz
        for k in _VAL_KEYS: totals[f"validation_{k}"] += float(m[k]) * sz
        weight += sz
    system.train()
    return {k: v / weight for k, v in totals.items()}

def _build_parser():
    return add_args(argparse.ArgumentParser(description=__doc__), (
        ("--train", dict(type=Path, required=True)), ("--validation", dict(type=Path, required=True)), ("--output", dict(type=Path, required=True)),
        ("--config", dict(type=Path)), ("--device", dict(default="cuda")), ("--steps", dict(type=int, default=100000)),
        ("--batch-frames", dict(type=int, default=9000)), ("--max-batch", dict(type=int, default=32)), ("--learning-rate", dict(type=float, default=3e-4)),
        ("--warmup", dict(type=int, default=1000)), ("--lr-half-life", dict(type=float, default=100000)), ("--grad-clip", dict(type=float, default=10.0)),
        ("--weights", dict(type=json.loads, default={})), ("--gan-start", dict(type=int, default=8000)), ("--gan-ratio", dict(type=float, default=0.7)),
        ("--gan-ramp", dict(type=int, default=3000)), ("--feature-matching", dict(type=float, default=30.0)), ("--gan-scale-max", dict(type=float, default=2000.0)),
        ("--crop-samples", dict(type=int, default=8192)), ("--crops", dict(type=int, default=2)), ("--teacher-hold", dict(type=int, default=3000)),
        ("--teacher-ramp", dict(type=int, default=7000)), ("--teacher-final", dict(type=float, default=0.0)), ("--subset", dict(type=int)),
        ("--validation-size", dict(type=int, default=32)), ("--save-every", dict(type=int, default=1000)), ("--keep-every", dict(type=int, default=10000)),
        ("--log-every", dict(type=int, default=10)), ("--seed", dict(type=int, default=20261113)), ("--max-seconds", dict(type=float, default=3600)), ("--max-minutes", dict(type=float, default=0.0)),
        ("--deadline-file", dict(type=Path)), ("--deadline-margin", dict(type=float, default=300)), ("--resume", dict(type=Path)),
        ("--init-from", dict(type=Path)), ("--new-data", dict(action="store_true")), ("--stop-file", dict(type=Path)),
        ("--recorded-voicing", dict(action="store_true")), ("--no-preload", dict(action="store_true")), ("--no-cache", dict(action="store_true")), ("--max-parameters", dict(type=int, default=5_000_000)),
        ("--v2-losses", dict(action="store_true")), ("--speaker-balanced", dict(action="store_true")),
    ))

def main():
    p = _build_parser(); a = p.parse_args()
    for bad, msg in (
        (min(a.steps, a.batch_frames, a.max_batch, a.save_every, a.keep_every, a.log_every, a.crops, a.gan_ramp) < 1, "steps, batch limits and intervals must be positive"),
        (a.max_seconds <= 0 or a.learning_rate <= 0 or a.lr_half_life <= 0 or not 0 <= a.teacher_final <= 1, "time cap, learning rate and half life must be positive; teacher_final in [0, 1]"),
        (bool(set(a.weights) - set(WEIGHTS)) or min(a.gan_ratio, a.feature_matching, a.gan_scale_max) < 0, f"--weights may only override {sorted(WEIGHTS)}; GAN settings must be non-negative"),
        (bool(a.resume and a.init_from), "--init-from starts a new run; --resume continues one"),
    ):
        if bad: p.error(msg)
    if a.max_minutes and a.max_minutes > 0:
        a.max_seconds = a.max_minutes * 60.0
    sigterm_received = {"flag": False}

    def _on_sigterm(_sig, _frame):
        sigterm_received["flag"] = True

    signal.signal(signal.SIGTERM, _on_sigterm)
    budget = {"deadline": float(json.loads(a.deadline_file.read_text())["deadline"]) - a.deadline_margin if a.deadline_file else math.inf, "checked": time.time()}
    def deadline():
        if a.deadline_file and time.time() - budget["checked"] > 30:
            budget["checked"] = time.time()
            try: budget["deadline"] = float(json.loads(a.deadline_file.read_text())["deadline"]) - a.deadline_margin
            except (OSError, ValueError, KeyError): pass
        return budget["deadline"]
    if time.time() >= deadline(): raise SystemExit("the cloud budget deadline has passed (or is too close); not starting")
    c = Config.load(a.config)
    torch.manual_seed(a.seed); torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    train, validation = AnnotatedDataset(a.train, c, cache=not a.no_cache, voiced_vowels=not a.recorded_voicing), AnnotatedDataset(a.validation, c, cache=True, voiced_vowels=not a.recorded_voicing)
    check_leakage(train, validation)
    if train.annotation != validation.annotation: raise ValueError("train and validation manifests come from different annotation runs")
    if a.output.exists() and any(a.output.iterdir()) and not a.resume: raise FileExistsError("output directory is not empty; use --resume or a new directory")
    pool, val_idx = (balanced_indices(train, a.subset) if a.subset else list(range(len(train)))), balanced_indices(validation, a.validation_size)
    if not a.no_preload and not a.no_cache: train.preload(pool)
    if not a.no_preload: validation.preload(val_idx)
    system, critics = TrainingSystem(c, use_v2_losses=a.v2_losses).to(a.device), Discriminators().to(a.device)
    count = sum(x.numel() for x in system.model.parameters())
    if count > a.max_parameters: raise ValueError(f"inference parameter budget exceeded: {count:,} > {a.max_parameters:,}")
    optimizer = torch.optim.AdamW(system.parameters(), lr=a.learning_rate, betas=(0.8, 0.99), weight_decay=0.01)
    critic_opt = torch.optim.AdamW(critics.parameters(), lr=a.learning_rate, betas=(0.8, 0.99), weight_decay=0.0)
    sampler = (
        SpeakerBalancedBucketSampler([train.lengths[i] for i in pool], [c.speakers.index(train.rows[i]["speaker"]) for i in pool], a.batch_frames, a.max_batch, a.seed)
        if a.speaker_balanced
        else BucketSampler([train.lengths[i] for i in pool], a.batch_frames, a.max_batch, a.seed)
    )
    fps = [train.fingerprint, validation.fingerprint]
    recipe = {**{k: getattr(a, k) for k in _RECIPE_KEYS}, "voiced_vowel_targets": not a.recorded_voicing,
              "weights": {**WEIGHTS, **{k: float(v) for k, v in a.weights.items()}}, "branched_from": None}
    step, is_cuda = 0, str(a.device).startswith("cuda")

    def compatible(st, what, same_data=True):
        if st.get("format_version") != CHECKPOINT_FORMAT: raise ValueError(f"unsupported checkpoint format; it cannot be {what}")
        if same_data and (st["frontend"] != frontend_fingerprint(c.schema_version) or st["annotation"] != train.annotation):
            raise ValueError("checkpoint was trained with a different front end or annotation run (branch with --init-from and --new-data to fine-tune on new annotations)")
        if st["config"] != c.to_dict(): raise ValueError("checkpoint was trained with a different model configuration")

    if a.resume:
        st = torch.load(a.resume, map_location=a.device, weights_only=True); compatible(st, "resumed")
        recipe["branched_from"] = st["recipe"].get("branched_from")
        if st["datasets"] != fps or st["recipe"] != recipe: raise ValueError("resume recipe or dataset mismatch (use --init-from to branch a new run with a changed recipe)")
        system.load_state_dict(st["system"]); critics.load_state_dict(st["critics"])
        optimizer.load_state_dict(st["optimizer"]); critic_opt.load_state_dict(st["critic_optimizer"])
        sampler.load_state(st["sampler"]); torch.set_rng_state(st["torch_rng"].cpu())
        if is_cuda and st["cuda_rng"] is not None: torch.cuda.set_rng_state_all([x.cpu() for x in st["cuda_rng"]])
        step = st["step"]
    elif a.init_from:
        st = torch.load(a.init_from, map_location=a.device, weights_only=True); compatible(st, "branched", same_data=not a.new_data)
        step, loaded = st["step"], load_compatible(system, st["system"])
        loaded["critics"] = step > st["recipe"]["gan_start"]
        if loaded["critics"]: critics.load_state_dict(st["critics"]); critic_opt.load_state_dict(st["critic_optimizer"])
        loaded["optimizer"] = not loaded["grown"] and not loaded["new"] and not loaded["dropped"]
        if loaded["optimizer"]: optimizer.load_state_dict(st["optimizer"])
        recipe["branched_from"] = {"step": step, "recipe": st["recipe"], "datasets": st["datasets"], "loaded": loaded}
        if a.new_data: recipe["branched_from"].update(frontend=st["frontend"], annotation=st["annotation"])
    if step >= a.steps: raise ValueError("checkpoint already reached requested total steps")
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "config.json").write_text(json.dumps(c.to_dict(), indent=2) + "\n")
    (a.output / "recipe.json").write_text(json.dumps({**recipe, "annotation": train.annotation, "frontend": frontend_fingerprint(c.schema_version), "train_utterances": len(pool), "datasets": fps}, indent=2) + "\n")
    print(json.dumps({"inference_parameters": count, "training_only_parameters": sum(x.numel() for x in system.mel_head.parameters()) + sum(x.numel() for x in critics.parameters()),
                      "train_utterances": len(pool), "start_step": step, "branched": bool(a.init_from), "resumed": bool(a.resume)}), flush=True)
    start, _ = time.monotonic(), system.train()
    snapshot = lambda: {"format_version": CHECKPOINT_FORMAT, "config": c.to_dict(), "frontend": frontend_fingerprint(c.schema_version), "annotation": train.annotation,
                        "step": step, "datasets": fps, "recipe": recipe, "system": system.state_dict(), "critics": critics.state_dict(),
                        "optimizer": optimizer.state_dict(), "critic_optimizer": critic_opt.state_dict(), "sampler": sampler.state(),
                        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if is_cuda else None}
    if step == a.gan_start and not a.resume: atomic_save(snapshot(), a.output / f"step-{step:08d}.pt")
    win, wsteps, wstart = defaultdict(float), 0, time.monotonic()
    while step < a.steps:
        metrics = optimize_step(system, critics, optimizer, critic_opt, collate([train[pool[i]] for i in sampler.next()], a.device), step, recipe)
        if not math.isfinite(metrics["loss"]):
            raise RuntimeError(f"Non-finite loss at step {step}: {metrics['loss']}")
        step += 1; wsteps += 1
        for k, v in metrics.items(): win[k] += v
        elapsed = time.monotonic() - start
        stop = elapsed >= a.max_seconds or step == a.steps or time.time() >= deadline() or sigterm_received["flag"] or (a.stop_file is not None and a.stop_file.exists())
        retain = step == a.gan_start or step % a.keep_every == 0
        save = step % a.save_every == 0 or stop or retain
        if step % a.log_every == 0 or save:
            if is_cuda: torch.cuda.synchronize()
            secs = max(time.monotonic() - wstart, 1e-9)
            rec = {k: (v if k in ("frames", "utterances") else v / wsteps) for k, v in win.items()}
            rec.update(step=step, elapsed_seconds=elapsed, steps_per_second=wsteps / secs,
                       audio_seconds_per_second=win["frames"] * c.hop / c.sample_rate / secs, learning_rate=optimizer.param_groups[0]["lr"])
            if save:
                rec.update(validate(system, validation, val_idx, a.device, recipe["weights"]))
                state = snapshot(); atomic_save(state, a.output / "last.pt")
                export_model(system.model, a.output / "inference.pt", step, train.annotation)
                if retain: atomic_save(state, a.output / f"step-{step:08d}.pt")
            with (a.output / "metrics.jsonl").open("a") as stream: stream.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            win, wsteps, wstart = defaultdict(float), 0, time.monotonic()
        if stop: break

if __name__ == "__main__": main()
