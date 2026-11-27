"""Clean-room Apple Silicon MPS/CPU trainer for `DrumRoformer6` (`MelBandRoformer`, `safetensors`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import librosa
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from drum_trainer.dataset import StemGMD6Dataset
from groove_analyzer.drum_separator import (
    DRUM_STEMS_6,
    DrumRoformer6,
    DrumSeparatorConfig,
    save_model_safetensors,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _stft_ri_and_mag(
    wav: torch.Tensor, n_fft: int, hop: int, window: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # wav: (*, 2, samples) -> flatten batch*ch cleanly with Parseval-normalized STFT
    flat = wav.reshape(-1, wav.shape[-1])
    spec = torch.stft(
        flat,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=window,
        center=True,
        normalized=True,
        return_complex=True,
    )
    spec_re = spec.real
    spec_im = spec.imag
    mag = torch.sqrt(spec_re.pow(2) + spec_im.pow(2) + 1e-12)
    out_shape = (*wav.shape[:-1], mag.shape[-2], mag.shape[-1])
    return spec_re.reshape(out_shape), spec_im.reshape(out_shape), mag.reshape(out_shape)


def _compute_balanced_roformer_loss(
    model: DrumRoformer6,
    mix: torch.Tensor,
    targets: torch.Tensor,
    windows_mr: list[tuple[int, int, torch.Tensor]],
    mel_fb: torch.Tensor | None = None,
) -> torch.Tensor:
    """Equal-per-stem scale-normalized Log-SDR + Mel-magnitude + multi-res complex STFT loss."""
    est_wavs = model(mix)  # (B, 6, 2, N)

    tgt_mse = targets.pow(2).mean(dim=(-2, -1))  # (B, 6)
    tgt_rms = (tgt_mse + 1e-12).sqrt()
    active_mask = tgt_rms > 2.0e-3  # (B, 6)
    silent_mask = ~active_mask

    # Per-(b, s) scale normalization puts kick (0.07 RMS) and hihat/ride (0.008 RMS) on equal footing
    scale = tgt_rms.detach().clamp_min(4.0e-3)  # (B, 6)
    scale_4d = scale.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # (B, 6, 1, 1, 1)

    # 1. Scale-normalized waveform L1 + bounded log-MSE (direct differentiable SDR surrogate)
    wav_rel = (est_wavs - targets).abs().mean(dim=(-2, -1)) / scale  # (B, 6)
    err_mse = (est_wavs - targets).pow(2).mean(dim=(-2, -1))  # (B, 6)
    sdr_surr = 0.5 * torch.log10(((err_mse + 1.5e-5) / (tgt_mse + 1.5e-5)).clamp_min(1e-6))

    # 2. Scale-normalized Multi-Resolution Complex STFT + 64-band Mel log-magnitude loss
    # (Mel bands balance narrow low-band toms/kick against wideband high-freq cymbals!)
    mr_rel = est_wavs.new_zeros(tgt_rms.shape)
    mel_loss = est_wavs.new_zeros(tgt_rms.shape)
    for n_f, h_l, w in windows_mr:
        er, ei, em = _stft_ri_and_mag(est_wavs, n_f, h_l, w)
        tr, ti, tm = _stft_ri_and_mag(targets, n_f, h_l, w)
        if mel_fb is not None and n_f == 2048:
            mel_e = torch.einsum("mf,...ft->...mt", mel_fb, em)
            mel_t = torch.einsum("mf,...ft->...mt", mel_fb, tm)
            mel_loss = (
                torch.log1p(mel_e / scale_4d * 4.0) - torch.log1p(mel_t / scale_4d * 4.0)
            ).abs().mean(dim=(-3, -2, -1))
        ri_d = ((er - tr).abs() + (ei - ti).abs()).mean(dim=(-3, -2, -1)) / scale
        res_scale = math.sqrt(float(n_f)) * 0.40
        mr_rel = mr_rel + res_scale * ri_d
    mr_rel = mr_rel / max(1, len(windows_mr))

    active_entry_loss = 0.50 * wav_rel + 0.50 * mr_rel + 1.20 * mel_loss + 0.60 * sdr_surr

    # Equal weight per active stem so 20%-present ride/crash/toms match 100%-present kick/snare
    stem_terms: list[torch.Tensor] = []
    for si in range(len(DRUM_STEMS_6)):
        m = active_mask[:, si]
        if bool(m.any()):
            stem_terms.append(active_entry_loss[m, si].mean())
    active_loss = torch.stack(stem_terms).mean() if stem_terms else est_wavs.new_tensor(0.0)

    # Smooth quadratic bleed suppression on silent stems (no sqrt gradient spike near zero!)
    mix_mse = mix.pow(2).mean(dim=(-2, -1)).detach().clamp_min(1e-4).unsqueeze(1)  # (B, 1)
    mix_rms = mix_mse.sqrt()
    silent_loss = est_wavs.new_tensor(0.0)
    if bool(silent_mask.any()):
        sil_rel_mse = (est_wavs - targets).pow(2).mean(dim=(-2, -1)) / mix_mse
        silent_loss = sil_rel_mse[silent_mask].mean()

    # Mixture sum consistency normalized to mixture RMS
    mix_loss = F.l1_loss(est_wavs.sum(dim=1), mix) / mix_rms.mean().clamp_min(1e-2)
    return active_loss + 0.50 * silent_loss + 0.15 * mix_loss


@torch.no_grad()
def evaluate_validation_sdr(
    model: DrumRoformer6,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    model.eval()
    sdr_sums = {s: 0.0 for s in DRUM_STEMS_6}
    sdr_counts = {s: 0 for s in DRUM_STEMS_6}

    for mix, targets in val_loader:
        mix = mix.to(device)
        targets = targets.to(device)
        est_wavs = model(mix)

        b = mix.size(0)
        for bi in range(b):
            for si, name in enumerate(DRUM_STEMS_6):
                ref = targets[bi, si]
                ref_rms = float(ref.pow(2).mean().sqrt().item())
                if ref_rms < 0.005:
                    continue
                ref_energy = float(ref.pow(2).sum().item())
                err = float((ref - est_wavs[bi, si]).pow(2).sum().item())
                sdr = 10.0 * math.log10((ref_energy + 1e-8) / (err + 1e-8))
                sdr_sums[name] += max(-20.0, min(40.0, sdr))
                sdr_counts[name] += 1

    per_stem = {
        name: round(sdr_sums[name] / max(1, sdr_counts[name]), 2)
        for name in DRUM_STEMS_6
    }
    active = [v for k, v in per_stem.items() if sdr_counts[k] > 0]
    mean_sdr = sum(active) / max(1, len(active))
    return round(mean_sdr, 2), per_stem


def train_model(
    stemgmd_root: Path,
    out_ckpt: Path,
    *,
    epochs: int = 18,
    batch_size: int = 4,
    train_samples: int = 640,
    val_samples: int = 120,
    segment_sec: float = 2.0,
    lr: float = 3.0e-4,
    dim: int = 112,
    depth: int = 6,
    num_bands: int = 36,
    heads: int = 4,
    dim_head: int = 28,
    seed: int = 42,
    init_ckpt: Path | None = None,
    session_ratio: float = 0.75,
) -> dict:
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    train_ds = StemGMD6Dataset(
        stemgmd_root,
        split="train",
        segment_sec=segment_sec,
        samples_per_epoch=train_samples,
        seed=seed,
        session_ratio=session_ratio,
    )
    val_ds = StemGMD6Dataset(
        stemgmd_root,
        split="val",
        segment_sec=segment_sec,
        samples_per_epoch=val_samples,
        seed=seed + 999,
        session_ratio=session_ratio,
    )
    print(
        f"[trainer] device={device} stemgmd={stemgmd_root} train_sessions={len(train_ds.sessions)} "
        f"val_sessions={len(val_ds.sessions)} train_hit_kits={len(train_ds.single_hits)} val_hit_kits={len(val_ds.single_hits)}",
        flush=True,
    )

    # AGENTS.md: strictly num_workers=0 and pin_memory=False on macOS Apple Silicon unified memory
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    cfg = DrumSeparatorConfig(
        dim=dim,
        depth=depth,
        num_bands=num_bands,
        heads=heads,
        dim_head=dim_head,
        chunk_samples=max(44100, int(round(segment_sec * 44100))),
        chunk_overlap_samples=max(22050, int(round(segment_sec * 44100)) // 2),
        conserve_energy=False,
    )
    if init_ckpt is not None and init_ckpt.is_file():
        cfg_file = init_ckpt.with_suffix(".json")
        if cfg_file.is_file():
            cfg = DrumSeparatorConfig.from_json(cfg_file.read_text(encoding="utf-8"))
        cfg = DrumSeparatorConfig(**{**cfg.__dict__, "conserve_energy": False})
        model = DrumRoformer6(cfg).to(device)
        model.load_state_dict(load_file(str(init_ckpt), device="cpu"))
        print(f"[trainer] Warm-started weights from {init_ckpt}", flush=True)
    else:
        model = DrumRoformer6(cfg).to(device)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = min(steps_per_epoch, max(4, total_steps // 10))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=1e-3)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.05 + 0.95 * (step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    windows_mr = [
        (2048, 512, torch.hann_window(2048, periodic=True, device=device)),
        (1024, 256, torch.hann_window(1024, periodic=True, device=device)),
        (512, 128, torch.hann_window(512, periodic=True, device=device)),
    ]
    mel_fb = torch.from_numpy(
        librosa.filters.mel(sr=cfg.sample_rate, n_fft=2048, n_mels=64)
    ).to(device=device, dtype=torch.float32)

    best_sdr = -999.0
    best_per_stem: dict[str, float] = {}
    if init_ckpt is not None and init_ckpt.is_file():
        base_sdr, base_per_stem = evaluate_validation_sdr(model, val_loader, device)
        print(
            f"[epoch 00/{epochs}] baseline val_mean_sdr={base_sdr:.2f}dB per_stem={base_per_stem}",
            flush=True,
        )
        best_sdr = base_sdr
        best_per_stem = base_per_stem
        save_model_safetensors(model, out_ckpt)
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        n_batches = 0

        for mix, targets in train_loader:
            mix = mix.to(device)
            targets = targets.to(device)
            opt.zero_grad(set_to_none=True)
            loss = _compute_balanced_roformer_loss(
                model, mix, targets, windows_mr, mel_fb
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total_loss += float(loss.item())
            n_batches += 1

        mean_sdr, per_stem = evaluate_validation_sdr(model, val_loader, device)
        avg_loss = total_loss / max(1, n_batches)
        cur_lr = opt.param_groups[0]["lr"]
        print(
            f"[epoch {epoch:02d}/{epochs}] lr={cur_lr:.2e} loss={avg_loss:.4f} val_mean_sdr={mean_sdr:.2f}dB per_stem={per_stem}",
            flush=True,
        )

        if mean_sdr > best_sdr:
            best_sdr = mean_sdr
            best_per_stem = per_stem
            save_model_safetensors(model, out_ckpt)

        if device.type == "mps":
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    ckpt_sha = _sha256(out_ckpt)
    cfg_path = out_ckpt.with_suffix(".json")
    report = {
        "checkpoint": str(out_ckpt),
        "sha256": ckpt_sha,
        "config": str(cfg_path),
        "best_val_sdr_db": best_sdr,
        "per_stem_sdr_db": best_per_stem,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    print(f"[trainer] Complete: {json.dumps(report)}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train clean-room 6-stem DrumRoformer6 on StemGMD.")
    parser.add_argument("--stemgmd-dir", type=Path, default=Path("/Volumes/Backup/paskovich/StemGMD"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path.home() / "Library/Application Support/Paskovich/models/drum_separator/drum_separator_6s.safetensors",
    )
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--train-samples", type=int, default=640)
    parser.add_argument("--val-samples", type=int, default=120)
    parser.add_argument("--segment-sec", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--dim", type=int, default=112)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--num-bands", type=int, default=36)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dim-head", type=int, default=28)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--session-ratio", type=float, default=0.75)
    args = parser.parse_args(argv)

    train_model(
        args.stemgmd_dir,
        args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        segment_sec=args.segment_sec,
        lr=args.lr,
        dim=args.dim,
        depth=args.depth,
        num_bands=args.num_bands,
        heads=args.heads,
        dim_head=args.dim_head,
        seed=args.seed,
        init_ckpt=args.init_ckpt,
        session_ratio=args.session_ratio,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
