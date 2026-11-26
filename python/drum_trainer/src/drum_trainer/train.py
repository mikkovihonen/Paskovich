"""Clean-room Apple Silicon MPS/CPU trainer for DrumMaskNet6 (`safetensors`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from drum_trainer.dataset import StemGMD6Dataset
from groove_analyzer.drum_separator import (
    DRUM_STEMS_6,
    DrumMaskNet6,
    DrumSeparatorConfig,
    save_model_safetensors,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _stft_mag_phase(
    wav: torch.Tensor, n_fft: int, hop: int, window: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # wav: (..., 2, N) -> mag, phase: (..., 2, F, T)
    lead = wav.shape[:-2]
    flat = wav.reshape(-1, wav.shape[-1])
    spec = torch.stft(
        flat,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=window,
        center=True,
        return_complex=True,
    )
    mag = spec.abs().reshape(*lead, 2, spec.shape[-2], spec.shape[-1])
    phase = spec.angle().reshape(*lead, 2, spec.shape[-2], spec.shape[-1])
    return mag, phase


def _compute_loss(
    model: DrumMaskNet6,
    mix: torch.Tensor,
    targets: torch.Tensor,
    window_main: torch.Tensor,
    windows_mr: list[tuple[int, int, torch.Tensor]],
) -> torch.Tensor:
    cfg = model.config
    # Compute mix STFT & target stem STFTs directly on target device
    mix_mag, mix_phase = _stft_mag_phase(mix, cfg.n_fft, cfg.hop_length, window_main)
    est_mag, masks = model(mix_mag)  # (B, 6, 2, F, T)

    tgt_flat = targets.reshape(-1, 2, targets.shape[-1])
    tgt_mag, _ = _stft_mag_phase(tgt_flat, cfg.n_fft, cfg.hop_length, window_main)
    tgt_mag = tgt_mag.reshape_as(est_mag)

    # 1. Log-magnitude STFT loss captures quiet tails + crisp transients accurately
    stft_loss = F.l1_loss(torch.log1p(est_mag), torch.log1p(tgt_mag)) + 0.5 * F.l1_loss(
        est_mag, tgt_mag
    )

    # 2. Bleed suppression on silent target stems (crucial for hihat vs ride vs crash)
    stem_rms = targets.pow(2).mean(dim=(-2, -1)).sqrt()  # (B, 6)
    silent_mask = (stem_rms < 1e-4).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    bleed_loss = (est_mag * silent_mask).mean() * 2.0

    # 3. Reconstruct waveform loss with multi-resolution STFT loss
    b, s, _, freq_b, frames_t = est_mag.shape
    phase_exp = mix_phase.unsqueeze(1).expand_as(est_mag).reshape(b * s * 2, freq_b, frames_t)
    est_spec = torch.polar(est_mag.reshape(b * s * 2, freq_b, frames_t), phase_exp)
    est_wav = torch.istft(
        est_spec,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.n_fft,
        window=window_main,
        center=True,
        length=targets.shape[-1],
    ).reshape(b * s, 2, targets.shape[-1])
    tgt_wav = targets.reshape(b * s, 2, targets.shape[-1])

    wav_loss = F.l1_loss(est_wav, tgt_wav)
    mr_loss = est_wav.new_tensor(0.0)
    for n_f, h_l, w in windows_mr:
        em, _ = _stft_mag_phase(est_wav, n_f, h_l, w)
        tm, _ = _stft_mag_phase(tgt_wav, n_f, h_l, w)
        mr_loss = mr_loss + F.l1_loss(torch.log1p(em), torch.log1p(tm))
    mr_loss = mr_loss / max(1, len(windows_mr))

    return stft_loss + bleed_loss + 1.5 * wav_loss + 0.5 * mr_loss


@torch.no_grad()
def evaluate_validation_sdr(
    model: DrumMaskNet6,
    val_loader: DataLoader,
    device: torch.device,
    window_main: torch.Tensor,
) -> tuple[float, dict[str, float]]:
    model.eval()
    cfg = model.config
    sdr_sums = {s: 0.0 for s in DRUM_STEMS_6}
    sdr_counts = {s: 0 for s in DRUM_STEMS_6}

    for mix, targets in val_loader:
        mix = mix.to(device)
        targets = targets.to(device)
        mix_mag, mix_phase = _stft_mag_phase(mix, cfg.n_fft, cfg.hop_length, window_main)
        est_mag, _ = model(mix_mag)
        b, s, _, freq_b, frames_t = est_mag.shape
        phase_exp = mix_phase.unsqueeze(1).expand_as(est_mag).reshape(b * s * 2, freq_b, frames_t)
        est_spec = torch.polar(est_mag.reshape(b * s * 2, freq_b, frames_t), phase_exp)
        est_wav = torch.istft(
            est_spec,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.n_fft,
            window=window_main,
            center=True,
            length=targets.shape[-1],
        ).reshape(b, s, 2, targets.shape[-1])

        for bi in range(b):
            for si, name in enumerate(DRUM_STEMS_6):
                ref = targets[bi, si]
                ref_energy = float(ref.pow(2).sum().item())
                if ref_energy < 1e-4:
                    continue
                err = float((ref - est_wav[bi, si]).pow(2).sum().item())
                sdr = 10.0 * math.log10((ref_energy + 1e-8) / (err + 1e-8))
                sdr_sums[name] += max(-20.0, min(40.0, sdr))
                sdr_counts[name] += 1

    per_stem = {
        name: round(sdr_sums[name] / max(1, sdr_counts[name]), 2)
        for name in DRUM_STEMS_6
    }
    mean_sdr = sum(per_stem.values()) / len(DRUM_STEMS_6)
    return round(mean_sdr, 2), per_stem


def train_model(
    stemgmd_root: Path,
    out_ckpt: Path,
    *,
    epochs: int = 12,
    batch_size: int = 4,
    train_samples: int = 640,
    val_samples: int = 96,
    segment_sec: float = 2.5,
    lr: float = 8e-4,
    base_channels: int = 32,
    seed: int = 42,
    init_ckpt: Path | None = None,
    session_ratio: float = 0.80,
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

    cfg = DrumSeparatorConfig(base_channels=base_channels)
    if init_ckpt is not None and init_ckpt.is_file():
        cfg_file = init_ckpt.with_suffix(".json")
        if cfg_file.is_file():
            cfg = DrumSeparatorConfig.from_json(cfg_file.read_text(encoding="utf-8"))
        model = DrumMaskNet6(cfg).to(device)
        model.load_state_dict(load_file(str(init_ckpt), device="cpu"))
        print(f"[trainer] Warm-started weights from {init_ckpt}", flush=True)
    else:
        model = DrumMaskNet6(cfg).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    window_main = torch.hann_window(cfg.n_fft, periodic=True, device=device)
    windows_mr = [
        (1024, 256, torch.hann_window(1024, periodic=True, device=device)),
        (512, 128, torch.hann_window(512, periodic=True, device=device)),
    ]

    best_sdr = -999.0
    best_per_stem: dict[str, float] = {}
    if init_ckpt is not None and init_ckpt.is_file():
        base_sdr, base_per_stem = evaluate_validation_sdr(model, val_loader, device, window_main)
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
            loss = _compute_loss(model, mix, targets, window_main, windows_mr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1

        sched.step()
        mean_sdr, per_stem = evaluate_validation_sdr(model, val_loader, device, window_main)
        avg_loss = total_loss / max(1, n_batches)
        print(
            f"[epoch {epoch:02d}/{epochs}] loss={avg_loss:.4f} val_mean_sdr={mean_sdr:.2f}dB per_stem={per_stem}",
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
    parser = argparse.ArgumentParser(description="Train clean-room 6-stem drum separator on StemGMD.")
    parser.add_argument("--stemgmd-dir", type=Path, default=Path("/Volumes/Backup/paskovich/StemGMD"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path.home() / "Library/Application Support/Paskovich/models/drum_separator/drum_separator_6s.safetensors",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--train-samples", type=int, default=640)
    parser.add_argument("--val-samples", type=int, default=96)
    parser.add_argument("--segment-sec", type=float, default=2.5)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--session-ratio", type=float, default=0.80)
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
        base_channels=args.base_channels,
        seed=args.seed,
        init_ckpt=args.init_ckpt,
        session_ratio=args.session_ratio,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
