"""Clean-room MPL-2.0 Energy-Conserving Complex Ratio Masking (EC-CRM) 6-stem drum separator.

Separates 44.1 kHz stereo drum mixtures cleanly into:
  - kick
  - snare
  - toms
  - hihat   (closed + open hi-hat isolated away from ride/crash)
  - ride
  - crash

Uses pure float32 real arithmetic across Apple Silicon MPS/CPU layers for speed
and stability while enforcing exact complex mask sum = 1 + 0j at every TF bin.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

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
    hop_length: int = 256
    base_channels: int = 40
    chunk_frames: int = 384
    chunk_overlap_frames: int = 192
    complex_residual_scale: float = 0.65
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


class _FreqSEBlock(nn.Module):
    """Frequency-and-channel Squeeze-and-Excitation gating for percussive spectral bands."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(4, channels // 4)
        self.proj = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        # Pool along time only so attention stays frequency-bin selective
        attn = x.mean(dim=-1, keepdim=True)
        return x * self.proj(attn)


class _ResConvBlock(nn.Module):
    """Residual 2D conv block with GroupNorm, SiLU, and frequency-aware SE gating."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1, use_se: bool = False) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.norm1 = nn.GroupNorm(_group_count(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_group_count(out_ch), out_ch)
        self.se = _FreqSEBlock(out_ch) if use_se else nn.Identity()
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv2d(in_ch, out_ch, kernel_size=1)
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.se(self.norm2(self.conv2(h)))
        return self.act(h + self.skip(x))


class _DownStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_se: bool = False) -> None:
        super().__init__()
        self.block = _ResConvBlock(in_ch, out_ch, use_se=use_se)
        self.down = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        feat = self.block(x)
        return self.down(feat), feat


class _UpStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, use_se: bool = True) -> None:
        super().__init__()
        self.block = _ResConvBlock(in_ch + skip_ch, out_ch, use_se=use_se)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([up, skip], dim=1))


class DrumMaskNet6(nn.Module):
    """Frequency-aware U-Net predicting 6 energy-conserving Complex Ratio Masks (EC-CRM).

    Masks guarantee exact sum_s M_s == 1 + 0j everywhere via:
      base_real_s = softmax_s(logits_mag_s)
      delta_re_s = scale * tanh(logits_re_s) - mean_s(...)
      delta_im_s = scale * tanh(logits_im_s) - mean_s(...)
      M_s = (base_real_s + delta_re_s) + j * delta_im_s
    """

    def __init__(self, config: DrumSeparatorConfig | None = None) -> None:
        super().__init__()
        self.config = config or DrumSeparatorConfig()
        c = self.config.base_channels
        n_stems = len(self.config.stems)

        # Input features (8 channels):
        # 2 stereo log-mag, 1 signed M/S log diff, 1 freq coord, 2 unit real cos, 2 unit imag sin
        self.stem_in = nn.Conv2d(8, c, kernel_size=3, padding=1)

        self.down1 = _DownStage(c, c, use_se=False)
        self.down2 = _DownStage(c, c * 2, use_se=True)
        self.down3 = _DownStage(c * 2, c * 4, use_se=True)
        self.down4 = _DownStage(c * 4, c * 6, use_se=True)

        self.bottleneck = nn.Sequential(
            _ResConvBlock(c * 6, c * 6, dilation=1, use_se=True),
            _ResConvBlock(c * 6, c * 6, dilation=2, use_se=False),
            _ResConvBlock(c * 6, c * 6, dilation=4, use_se=True),
        )

        self.up4 = _UpStage(c * 6, c * 6, c * 4, use_se=True)
        self.up3 = _UpStage(c * 4, c * 4, c * 2, use_se=True)
        self.up2 = _UpStage(c * 2, c * 2, c, use_se=True)
        self.up1 = _UpStage(c, c, c, use_se=False)

        # 3 mask parameters per (stem, stereo_ch): [mag_logit, delta_re_logit, delta_im_logit]
        self.out_proj = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, n_stems * 2 * 3, kernel_size=1),
        )

    def _build_features(self, spec_re: Tensor, spec_im: Tensor) -> Tensor:
        # spec_re, spec_im: (B, 2, F, T)
        b, _, freq_bins, frames = spec_re.shape
        mag = torch.sqrt(spec_re.pow(2) + spec_im.pow(2) + 1e-12)
        log_mag = torch.log1p(mag)
        mid_side = log_mag[:, 0:1] - log_mag[:, 1:2]
        freq_coord = (
            torch.linspace(0.0, 1.0, steps=freq_bins, device=spec_re.device, dtype=spec_re.dtype)
            .view(1, 1, freq_bins, 1)
            .expand(b, 1, freq_bins, frames)
        )
        inv_mag = 1.0 / (mag + 1e-4)
        cos_phase = spec_re * inv_mag
        sin_phase = spec_im * inv_mag
        return torch.cat([log_mag, mid_side, freq_coord, cos_phase, sin_phase], dim=1)

    def predict_complex_masks(self, spec_re: Tensor, spec_im: Tensor) -> tuple[Tensor, Tensor]:
        """Predict energy-conserving CRM parts `(mask_re, mask_im)` of shape `(B, S, 2, F, T)`."""
        b, _, freq_bins, frames = spec_re.shape
        pad_f = (16 - (freq_bins % 16)) % 16
        pad_t = (16 - (frames % 16)) % 16

        x = self._build_features(spec_re, spec_im)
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

        raw = self.out_proj(h)[..., :freq_bins, :frames]
        n_stems = len(self.config.stems)
        raw = raw.view(b, n_stems, 2, 3, freq_bins, frames)

        mag_logits = raw[:, :, :, 0]
        base_re = torch.softmax(mag_logits, dim=1)

        scale = float(self.config.complex_residual_scale)
        raw_dre = torch.tanh(raw[:, :, :, 1]) * scale
        raw_dim = torch.tanh(raw[:, :, :, 2]) * scale
        dre = raw_dre - raw_dre.mean(dim=1, keepdim=True)
        dim = raw_dim - raw_dim.mean(dim=1, keepdim=True)

        mask_re = base_re + dre
        mask_im = dim
        return mask_re, mask_im

    def apply_masks(self, spec_re: Tensor, spec_im: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Multiply stereo complex STFT `(B, 2, F, T)` by EC-CRM masks -> `(est_re, est_im, mask_re, mask_im)`."""
        mask_re, mask_im = self.predict_complex_masks(spec_re, spec_im)
        sr = spec_re.unsqueeze(1)
        si = spec_im.unsqueeze(1)
        est_re = mask_re * sr - mask_im * si
        est_im = mask_re * si + mask_im * sr
        return est_re, est_im, mask_re, mask_im

    def forward(self, spec_re: Tensor, spec_im: Tensor) -> tuple[Tensor, Tensor]:
        """Forward alias returning `(est_re, est_im)` of shape `(B, S, 2, F, T)`."""
        est_re, est_im, _, _ = self.apply_masks(spec_re, spec_im)
        return est_re, est_im


def compute_stft_ri(
    stereo_wav: Tensor,
    n_fft: int,
    hop_length: int,
    window: Tensor,
) -> tuple[Tensor, Tensor, int]:
    """Compute real/imag STFT parts for `(*, 2, samples)` waveform."""
    lead = stereo_wav.shape[:-2]
    trim_len = stereo_wav.size(-1)
    if trim_len < n_fft:
        padded = F.pad(stereo_wav, (0, n_fft - trim_len))
    else:
        rem = (-(trim_len - n_fft) % hop_length) % hop_length
        padded = F.pad(stereo_wav, (0, rem)) if rem else stereo_wav
    flat = padded.reshape(-1, padded.shape[-1])
    spec = torch.stft(
        flat,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        return_complex=True,
    )
    ri = torch.view_as_real(spec)  # (N, F, T, 2)
    shape = (*lead, 2, ri.shape[-3], ri.shape[-2])
    return ri[..., 0].reshape(shape), ri[..., 1].reshape(shape), trim_len


def compute_istft_ri(
    spec_re: Tensor,
    spec_im: Tensor,
    n_fft: int,
    hop_length: int,
    window: Tensor,
    trim_len: int,
) -> Tensor:
    """Invert real/imag STFT `(..., 2, F, T)` back to `(..., 2, trim_len)` waveform."""
    lead = spec_re.shape[:-3]
    freq_b, frames_t = spec_re.shape[-2], spec_re.shape[-1]
    ri = torch.stack([spec_re, spec_im], dim=-1).reshape(-1, freq_b, frames_t, 2).contiguous()
    c_spec = torch.view_as_complex(ri)
    wav = torch.istft(
        c_spec,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        length=trim_len,
    )
    return wav.reshape(*lead, 2, trim_len)


class DrumSeparator6:
    """High-level inference & safetensors wrapper for `DrumMaskNet6` (EC-CRM)."""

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

    def separate(self, waveform_stereo_44k: Tensor) -> Dict[str, Tensor]:
        """Separate `(2, samples)` or `(samples,)` float32 audio into 6 conserved CPU stem tensors."""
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

        spec_re, spec_im, trim_len = compute_stft_ri(
            x, self.config.n_fft, self.config.hop_length, self._window
        )
        total_frames = spec_re.size(-1)
        chunk = self.config.chunk_frames
        overlap = min(self.config.chunk_overlap_frames, max(0, chunk // 2))
        step = max(1, chunk - overlap)

        if total_frames <= chunk:
            with torch.no_grad():
                m_re, m_im = self.model.predict_complex_masks(
                    spec_re.unsqueeze(0).to(self.device),
                    spec_im.unsqueeze(0).to(self.device),
                )
                mask_re = m_re.squeeze(0).cpu()
                mask_im = m_im.squeeze(0).cpu()
        else:
            n_stems = len(self.config.stems)
            acc_re = torch.zeros((n_stems, 2, spec_re.size(-2), total_frames), dtype=torch.float32)
            acc_im = torch.zeros_like(acc_re)
            weight_sum = torch.zeros((1, 1, 1, total_frames), dtype=torch.float32)

            starts = list(range(0, max(1, total_frames - chunk + 1), step))
            if starts[-1] + chunk < total_frames:
                starts.append(total_frames - chunk)

            with torch.no_grad():
                for start in starts:
                    end = min(total_frames, start + chunk)
                    sub_re = spec_re[:, :, start:end]
                    sub_im = spec_im[:, :, start:end]
                    sub_len = end - start
                    if sub_len < chunk:
                        sub_re = F.pad(sub_re, (0, chunk - sub_len))
                        sub_im = F.pad(sub_im, (0, chunk - sub_len))
                    s_re, s_im = self.model.predict_complex_masks(
                        sub_re.unsqueeze(0).to(self.device),
                        sub_im.unsqueeze(0).to(self.device),
                    )
                    win_t = torch.hann_window(sub_len + 2, periodic=False)[1:-1].view(
                        1, 1, 1, sub_len
                    )
                    acc_re[..., start:end] += s_re.squeeze(0).cpu()[..., :sub_len] * win_t
                    acc_im[..., start:end] += s_im.squeeze(0).cpu()[..., :sub_len] * win_t
                    weight_sum[..., start:end] += win_t

            inv_w = 1.0 / weight_sum.clamp_min(1e-7)
            mask_re = acc_re * inv_w
            mask_im = acc_im * inv_w
            # Enforce exact sum_s M_s = 1 + 0j after overlap-add blending
            re_err = (mask_re.sum(dim=0, keepdim=True) - 1.0) / n_stems
            im_err = mask_im.sum(dim=0, keepdim=True) / n_stems
            mask_re = mask_re - re_err
            mask_im = mask_im - im_err

        out: Dict[str, Tensor] = {}
        for idx, stem in enumerate(self.config.stems):
            st_re = mask_re[idx] * spec_re - mask_im[idx] * spec_im
            st_im = mask_re[idx] * spec_im + mask_im[idx] * spec_re
            out[stem] = compute_istft_ri(
                st_re, st_im, self.config.n_fft, self.config.hop_length, self._window, trim_len
            ).detach().cpu()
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
