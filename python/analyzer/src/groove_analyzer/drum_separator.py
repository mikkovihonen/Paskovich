"""Clean-room MPL-2.0 6-stem neural drum separator for Apple Silicon MPS & CPU.

Separates 44.1 kHz stereo drum mixtures cleanly into:
  - kick
  - snare
  - toms
  - hihat   (closed + open hi-hat isolated away from ride/crash)
  - ride
  - crash

Serialized strictly with `safetensors` + JSON config (no pickle checkpoints),
using zero multiprocessing (`num_workers=0`, `pin_memory=False` during training).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import Tensor

DRUM_STEMS_6: tuple[str, ...] = ("kick", "snare", "toms", "hihat", "ride", "crash")


@dataclass(frozen=True)
class DrumSeparatorConfig:
    """Hyperparameters persisted alongside `drum_separator_6s.safetensors`."""

    sample_rate: int = 44100
    n_fft: int = 2048
    hop_length: int = 512
    base_channels: int = 32
    chunk_frames: int = 256
    chunk_overlap_frames: int = 128
    wiener_exponent: float = 1.0
    stems: tuple[str, ...] = DRUM_STEMS_6

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "DrumSeparatorConfig":
        data = json.loads(raw)
        data["stems"] = tuple(data.get("stems", DRUM_STEMS_6))
        return cls(**data)


def _group_count(channels: int) -> int:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class _ResConvBlock(nn.Module):
    """Residual 2D conv block with GroupNorm + SiLU (deterministic shapes)."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.norm1 = nn.GroupNorm(_group_count(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_group_count(out_ch), out_ch)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv2d(in_ch, out_ch, kernel_size=1)
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class _DownStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = _ResConvBlock(in_ch, out_ch)
        self.down = nn.Conv2d(
            out_ch, out_ch, kernel_size=3, stride=2, padding=1
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        feat = self.block(x)
        return self.down(feat), feat


class _UpStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = _ResConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        up = F.interpolate(
            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.block(torch.cat([up, skip], dim=1))


class DrumMaskNet6(nn.Module):
    """Frequency-aware shared U-Net predicting 6 conserved STFT soft masks.

    Input: stereo STFT magnitude `(B, 2, F, T)` where `F = n_fft // 2 + 1`.
    Prepends log-compression + normalized frequency coordinate map so conv layers
    distinguish sub-bass kick/tom fundamentals, snare body, ride bell peaks,
    and high-frequency hi-hat/crash spectra cleanly.
    """

    def __init__(self, config: DrumSeparatorConfig | None = None) -> None:
        super().__init__()
        self.config = config or DrumSeparatorConfig()
        c = self.config.base_channels
        n_stems = len(self.config.stems)

        # Channels in: 2 stereo log-mag + 1 mid/side difference ratio + 1 freq coord = 4
        self.stem_in = nn.Conv2d(4, c, kernel_size=3, padding=1)

        self.down1 = _DownStage(c, c)
        self.down2 = _DownStage(c, c * 2)
        self.down3 = _DownStage(c * 2, c * 4)
        self.down4 = _DownStage(c * 4, c * 6)

        # Multi-dilation bottleneck captures long cymbal decays alongside crisp transients
        self.bottleneck = nn.Sequential(
            _ResConvBlock(c * 6, c * 6, dilation=1),
            _ResConvBlock(c * 6, c * 6, dilation=2),
            _ResConvBlock(c * 6, c * 6, dilation=4),
        )

        self.up4 = _UpStage(c * 6, c * 6, c * 4)
        self.up3 = _UpStage(c * 4, c * 4, c * 2)
        self.up2 = _UpStage(c * 2, c * 2, c)
        self.up1 = _UpStage(c, c, c)

        # Per-stem stereo mask heads: output shape `(B, n_stems, 2, F, T)`
        self.out_proj = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, n_stems * 2, kernel_size=1),
        )

    def _build_features(self, mag: Tensor) -> Tensor:
        # mag: (B, 2, F, T)
        b, _, freq_bins, frames = mag.shape
        log_mag = torch.log1p(mag.clamp_min(0.0))
        side = (log_mag[:, 0:1] - log_mag[:, 1:2]).abs()
        freq_coord = torch.linspace(
            0.0, 1.0, steps=freq_bins, device=mag.device, dtype=mag.dtype
        ).view(1, 1, freq_bins, 1).expand(b, 1, freq_bins, frames)
        return torch.cat([log_mag, side, freq_coord], dim=1)

    def predict_masks(self, mag: Tensor) -> Tensor:
        """Predict soft energy-conserving masks `(B, n_stems, 2, F, T)`."""
        b, _, freq_bins, frames = mag.shape
        # Pad spatial dims to multiple of 16 for 4 downsample stages
        pad_f = (16 - (freq_bins % 16)) % 16
        pad_t = (16 - (frames % 16)) % 16

        x = self._build_features(mag)
        if pad_f or pad_t:
            x = F.pad(x, (0, pad_t, 0, pad_f))

        h = self.stem_in(x)
        h, s1 = self.down1(h)
        h, s2 = self.down2(h)
        h, s3 = self.down3(h)
        h, s4 = self.down4(h)

        h = self.bottleneck(h)

        h = self.up4(h, s4)
        h = self.up3(h, s3)
        h = self.up2(h, s2)
        h = self.up1(h, s1)

        logits = self.out_proj(h)[..., :freq_bins, :frames]
        logits = logits.view(b, len(self.config.stems), 2, freq_bins, frames)
        # Positive soft masks normalized with power exponent for clean conservation
        raw_masks = torch.sigmoid(logits) ** self.config.wiener_exponent
        return raw_masks / (raw_masks.sum(dim=1, keepdim=True) + 1e-7)

    def forward(self, mag: Tensor) -> tuple[Tensor, Tensor]:
        """Apply predicted masks to stereo magnitude `(B, 2, F, T)`."""
        masks = self.predict_masks(mag)
        est_mag = masks * mag.unsqueeze(1)
        return est_mag, masks


class DrumSeparator6:
    """High-level inference & safetensors wrapper for `DrumMaskNet6`."""

    def __init__(
        self,
        checkpoint_path: Path,
        config_path: Optional[Path] = None,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        ckpt = Path(checkpoint_path)
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing drum separator weights: {ckpt}")

        cfg = DrumSeparatorConfig()
        cfg_file = Path(config_path) if config_path is not None else ckpt.with_suffix(".json")
        if cfg_file.is_file():
            cfg = DrumSeparatorConfig.from_json(cfg_file.read_text(encoding="utf-8"))

        if device is None:
            self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.config = cfg
        self.model = DrumMaskNet6(cfg)
        state_dict = load_file(str(ckpt), device="cpu")
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        self._window = torch.hann_window(cfg.n_fft, periodic=True)

    def save(self, checkpoint_path: Path, config_path: Optional[Path] = None) -> None:
        save_model_safetensors(self.model, checkpoint_path, config_path)

    def _stft(self, stereo_wav: Tensor) -> tuple[Tensor, Tensor, int]:
        # stereo_wav: (2, samples) on CPU float32
        trim_len = stereo_wav.size(-1)
        hop = self.config.hop_length
        n_fft = self.config.n_fft
        # Ensure at least n_fft samples cleanly
        if trim_len < n_fft:
            padded = F.pad(stereo_wav, (0, n_fft - trim_len))
        else:
            rem = (-(trim_len - n_fft) % hop) % hop
            padded = F.pad(stereo_wav, (0, rem)) if rem else stereo_wav
        win = self._window.to(padded.device)
        spec = torch.stft(
            padded,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=win,
            center=True,
            return_complex=True,
        )
        return spec.abs(), spec.angle(), trim_len

    def _istft(self, mag: Tensor, phase: Tensor, trim_len: int) -> Tensor:
        # mag, phase: (2, F, T)
        win = self._window.to(mag.device)
        spec = torch.polar(mag, phase)
        wav = torch.istft(
            spec,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.n_fft,
            window=win,
            center=True,
            length=trim_len,
        )
        return wav

    def separate(self, waveform_stereo_44k: Tensor) -> Dict[str, Tensor]:
        """Separate `(2, samples)` or `(samples,)` float32 audio into 6 stem CPU tensors."""
        x = waveform_stereo_44k.detach().to(dtype=torch.float32, device="cpu")
        if x.dim() == 1:
            x = x.unsqueeze(0).repeat(2, 1)
        elif x.dim() == 2 and x.size(0) != 2 and x.size(1) == 2:
            x = x.T
        if x.dim() != 2 or x.size(0) != 2:
            raise ValueError(f"Expected stereo `(2, N)` waveform, got shape {tuple(x.shape)}")

        peak = float(x.abs().max())
        if peak < 1e-8:
            zeros = torch.zeros_like(x)
            return {stem: zeros.clone() for stem in self.config.stems}

        mag_cpu, phase_cpu, trim_len = self._stft(x)
        total_frames = mag_cpu.size(-1)
        chunk = self.config.chunk_frames
        overlap = min(self.config.chunk_overlap_frames, max(0, chunk // 2))
        step = max(1, chunk - overlap)

        if total_frames <= chunk:
            with torch.no_grad():
                masks_dev = self.model.predict_masks(mag_cpu.unsqueeze(0).to(self.device))
                masks = masks_dev.squeeze(0).cpu()
        else:
            n_stems = len(self.config.stems)
            accum = torch.zeros(
                (n_stems, 2, mag_cpu.size(-2), total_frames), dtype=torch.float32
            )
            weight_sum = torch.zeros((1, 1, 1, total_frames), dtype=torch.float32)

            starts = list(range(0, max(1, total_frames - chunk + 1), step))
            if starts[-1] + chunk < total_frames:
                starts.append(total_frames - chunk)

            with torch.no_grad():
                for start in starts:
                    end = min(total_frames, start + chunk)
                    sub = mag_cpu[:, :, start:end]
                    sub_len = end - start
                    if sub_len < chunk:
                        sub = F.pad(sub, (0, chunk - sub_len))
                    sub_masks = (
                        self.model.predict_masks(sub.unsqueeze(0).to(self.device))
                        .squeeze(0)
                        .cpu()[..., :sub_len]
                    )
                    win_t = torch.hann_window(sub_len + 2, periodic=False)[1:-1].view(
                        1, 1, 1, sub_len
                    )
                    accum[..., start:end] += sub_masks * win_t
                    weight_sum[..., start:end] += win_t

            masks = accum / weight_sum.clamp_min(1e-7)
            masks = masks / (masks.sum(dim=0, keepdim=True) + 1e-7)

        out: Dict[str, Tensor] = {}
        for idx, stem in enumerate(self.config.stems):
            stem_mag = mag_cpu * masks[idx]
            out[stem] = self._istft(stem_mag, phase_cpu, trim_len).detach().cpu()
        return out


def save_model_safetensors(
    model: DrumMaskNet6,
    checkpoint_path: Path,
    config_path: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Save clean `safetensors` weights + JSON config cleanly on disk."""
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    cfg = Path(config_path) if config_path is not None else ckpt.with_suffix(".json")
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(ckpt))
    cfg.write_text(model.config.to_json(), encoding="utf-8")
    return ckpt, cfg
