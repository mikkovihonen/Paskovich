"""Clean-room MIT/MPL-2.0 Mel-Band RoFormer 6-stem drum separator (`DrumRoformer6`).

Separates 44.1 kHz stereo drum bus mixtures cleanly into:
  - kick
  - snare
  - toms
  - hihat   (closed + open hi-hat isolated away from ride/crash)
  - ride
  - crash

Built atop `bs_roformer.MelBandRoformer` (`MIT`) with optional energy-proportional
waveform conservation (`sum_s est_s == mix` weighted cleanly by localized stem RMS
so silent stems never receive residual bleed) and `safetensors` persistence.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from bs_roformer import MelBandRoformer
from safetensors.torch import load_file, save_file
from torch import Tensor

DRUM_STEMS_6: tuple[str, ...] = ("kick", "snare", "toms", "hihat", "ride", "crash")


@dataclass(frozen=True)
class DrumSeparatorConfig:
    """Hyperparameters persisted alongside `drum_separator_6s.safetensors`."""

    arch: str = "mel_band_roformer"
    sample_rate: int = 44100
    stft_n_fft: int = 2048
    stft_hop_length: int = 512
    stft_win_length: int = 2048
    dim: int = 112
    depth: int = 6
    num_bands: int = 36
    heads: int = 4
    dim_head: int = 28
    time_transformer_depth: int = 1
    freq_transformer_depth: int = 1
    mask_estimator_depth: int = 1
    chunk_samples: int = 88200
    chunk_overlap_samples: int = 44100
    conserve_energy: bool = True
    stems: tuple[str, ...] = DRUM_STEMS_6

    def to_json(self) -> str:
        data = asdict(self)
        data["stems"] = list(self.stems)
        return json.dumps(data, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "DrumSeparatorConfig":
        data = json.loads(raw)
        data["stems"] = tuple(data.get("stems", DRUM_STEMS_6))
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def conserve_mix_energy(est_wavs: Tensor, mix_wav: Tensor) -> Tensor:
    """Enforce exact `sum_s est_wavs[:, s] == mix_wav` weighted by local active stem energy.

    Weighting the residual across stems proportionally to short-window squared RMS
    prevents inactive/silent stems (such as crash or toms between fills) from
    absorbing residual transient bleed from kick or snare.
    """
    residual = mix_wav - est_wavs.sum(dim=1)  # (B, 2, N)
    # 25 ms smoothed local power (~1105 samples -> pad 512 / avg_pool 1025)
    b, s, ch, n = est_wavs.shape
    sq = est_wavs.pow(2).reshape(b * s, ch, n)
    if n >= 1025:
        local_e = F.avg_pool1d(sq, kernel_size=1025, stride=1, padding=512)[..., :n]
    else:
        local_e = sq.mean(dim=-1, keepdim=True).expand_as(sq)
    local_e = local_e.reshape(b, s, ch, n) + 1e-8
    weights = local_e / local_e.sum(dim=1, keepdim=True)
    return est_wavs + residual.unsqueeze(1) * weights


class DrumRoformer6(nn.Module):
    """6-stem Mel-Band RoFormer drum separator operating directly on `(B, 2, N)` audio."""

    def __init__(self, config: Optional[DrumSeparatorConfig] = None) -> None:
        super().__init__()
        self.config = config or DrumSeparatorConfig()
        c = self.config
        self.roformer = MelBandRoformer(
            dim=c.dim,
            depth=c.depth,
            stereo=True,
            num_stems=len(c.stems),
            time_transformer_depth=c.time_transformer_depth,
            freq_transformer_depth=c.freq_transformer_depth,
            linear_transformer_depth=0,
            num_bands=c.num_bands,
            dim_head=c.dim_head,
            heads=c.heads,
            attn_dropout=0.05,
            ff_dropout=0.05,
            flash_attn=False,
            linear_flash_attn=False,
            sample_rate=c.sample_rate,
            stft_n_fft=c.stft_n_fft,
            stft_hop_length=c.stft_hop_length,
            stft_win_length=c.stft_win_length,
            stft_window_fn=torch.hann_window,
            multi_stft_window_fn=torch.hann_window,
            multi_stft_resolutions_window_sizes=(2048, 1024, 512),
            multi_stft_hop_size=256,
            mask_estimator_depth=c.mask_estimator_depth,
            match_input_audio_length=True,
            num_residual_streams=1,
            add_value_residual=False,
        )

    def forward(self, stereo_mix: Tensor) -> Tensor:
        """Separate `(B, 2, N)` stereo mixture into `(B, S, 2, N)` waveforms."""
        est = self.roformer(stereo_mix)
        if est.size(-1) != stereo_mix.size(-1):
            est = est[..., : stereo_mix.size(-1)]
            if est.size(-1) < stereo_mix.size(-1):
                est = F.pad(est, (0, stereo_mix.size(-1) - est.size(-1)))
        if self.config.conserve_energy and not self.training:
            est = conserve_mix_energy(est, stereo_mix)
        return est


class DrumSeparator6:
    """High-level inference & safetensors wrapper for `DrumRoformer6` (`MelBandRoformer`)."""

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
        self.model = DrumRoformer6(cfg)
        state_dict = load_file(str(ckpt), device="cpu")
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def save(self, checkpoint_path: Path, config_path: Optional[Path] = None) -> None:
        save_model_safetensors(self.model, checkpoint_path, config_path)

    @torch.no_grad()
    def separate(self, waveform_stereo_44k: Tensor) -> Dict[str, Tensor]:
        """Separate `(2, samples)` or `(samples,)` float32 audio into 6 conserved CPU stem tensors."""
        x = waveform_stereo_44k.detach().to(dtype=torch.float32, device="cpu")
        if x.dim() == 1:
            x = x.unsqueeze(0).repeat(2, 1)
        elif x.dim() == 2 and x.size(0) != 2 and x.size(1) == 2:
            x = x.T
        if x.dim() != 2 or x.size(0) != 2:
            raise ValueError(f"Expected stereo `(2, N)` waveform, got shape {tuple(x.shape)}")

        n_samples = x.size(1)
        peak = float(x.abs().max())
        if peak < 1e-8 or n_samples < 512:
            zeros = torch.zeros_like(x)
            return {stem: zeros.clone() for stem in self.config.stems}

        chunk = max(self.config.stft_n_fft * 2, self.config.chunk_samples)
        overlap = min(self.config.chunk_overlap_samples, max(0, chunk // 2))
        step = max(1, chunk - overlap)
        n_stems = len(self.config.stems)

        if n_samples <= chunk:
            est = self.model(x.unsqueeze(0).to(self.device)).squeeze(0).cpu()
        else:
            acc = torch.zeros((n_stems, 2, n_samples), dtype=torch.float32)
            w_sum = torch.zeros((1, 1, n_samples), dtype=torch.float32)

            starts = list(range(0, max(1, n_samples - chunk + 1), step))
            if starts[-1] + chunk < n_samples:
                starts.append(n_samples - chunk)

            for start in starts:
                end = min(n_samples, start + chunk)
                sub = x[:, start:end]
                sub_len = end - start
                if sub_len < chunk:
                    sub = F.pad(sub, (0, chunk - sub_len))
                out_sub = self.model(sub.unsqueeze(0).to(self.device)).squeeze(0).cpu()[..., :sub_len]
                win_t = torch.hann_window(sub_len + 2, periodic=False)[1:-1].view(1, 1, sub_len)
                acc[..., start:end] += out_sub * win_t
                w_sum[..., start:end] += win_t

            est = acc / w_sum.clamp_min(1e-7)
            if self.config.conserve_energy:
                est = conserve_mix_energy(est.unsqueeze(0), x.unsqueeze(0)).squeeze(0)

        return {stem: est[idx].detach().cpu() for idx, stem in enumerate(self.config.stems)}


def save_model_safetensors(
    model: DrumRoformer6,
    checkpoint_path: Path,
    config_path: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Save clean `safetensors` weights + JSON config cleanly on disk."""
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    cfg = Path(config_path) if config_path is not None else ckpt.with_suffix(".json")
    # Clone tensors so shared non-trainable RoPE frequency buffers serialize cleanly into safetensors
    tensors = {k: v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(ckpt))
    cfg.write_text(model.config.to_json(), encoding="utf-8")
    return ckpt, cfg
