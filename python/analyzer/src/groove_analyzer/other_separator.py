"""Clean-room MIT/MPL-2.0 Mel-Band RoFormer 5-stem secondary instrument separator (`OtherRoformer5`).

Physically separates overlapping non-drum/non-bass/non-vocal instrumentation in `other.wav` into:
  - strings_pad   (sustained strings, pads, choirs)
  - brass_winds   (horns, saxophones, reeds, flutes)
  - synth_lead    (monophonic & melodic synth leads)
  - keys_organ    (organs, electric pianos, clavs, acoustic keys)
  - other         (plucks, arps, ethnic, percussive tonal layers)

Built atop `bs_roformer.MelBandRoformer` (`MIT`) with `safetensors` persistence, flat-edge
overlap-add windowing, and Apple Silicon MPS memory cleanup.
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

from groove_analyzer.models import StemRole

OTHER_STEMS_5: tuple[str, ...] = (
    "strings_pad",
    "brass_winds",
    "synth_lead",
    "keys_organ",
    "other",
)

# Canonical Paskovich Stem ID, StemRole, default `instrument_tag`, fallback register, and Basic Pitch params.
OTHER_STEM_ROLE_MAP: dict[str, tuple[str, StemRole, str, tuple[int, int], dict]] = {
    "strings_pad": (
        "pad_1",
        StemRole.HARMONY_PAD,
        "Strings_Pad",
        (48, 84),
        {"onset": 0.45, "frame": 0.28, "min_ms": 65.0, "min_hz": 65.0, "max_hz": 2400.0},
    ),
    "brass_winds": (
        "brass_1",
        StemRole.LEAD_MELODY,
        "Brass_Winds",
        (48, 84),
        {"onset": 0.45, "frame": 0.28, "min_ms": 55.0, "min_hz": 75.0, "max_hz": 2400.0},
    ),
    "synth_lead": (
        "lead_1",
        StemRole.LEAD_MELODY,
        "Synth_Lead",
        (52, 88),
        {"onset": 0.45, "frame": 0.28, "min_ms": 50.0, "min_hz": 80.0, "max_hz": 3200.0},
    ),
    "keys_organ": (
        "keys_organ_1",
        StemRole.HARMONY_KEYS,
        "Keys_Organ",
        (45, 80),
        {"onset": 0.45, "frame": 0.28, "min_ms": 55.0, "min_hz": 55.0, "max_hz": 2100.0},
    ),
    "other": (
        "other_1",
        StemRole.OTHER,
        "Other",
        (48, 80),
        {"onset": 0.45, "frame": 0.28, "min_ms": 55.0, "min_hz": 55.0, "max_hz": 2100.0},
    ),
}


@dataclass(frozen=True)
class OtherSeparatorConfig:
    """Hyperparameters persisted alongside `other_separator_5s.safetensors`."""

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
    stems: tuple[str, ...] = OTHER_STEMS_5

    def to_json(self) -> str:
        data = asdict(self)
        data["stems"] = list(self.stems)
        return json.dumps(data, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "OtherSeparatorConfig":
        data = json.loads(raw)
        data["stems"] = tuple(data.get("stems", OTHER_STEMS_5))
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class OtherRoformer5(nn.Module):
    """5-stem Mel-Band RoFormer secondary instrument separator operating on `(B, 2, N)` audio."""

    def __init__(self, config: Optional[OtherSeparatorConfig] = None) -> None:
        super().__init__()
        self.config = config or OtherSeparatorConfig()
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
        target_len = stereo_mix.size(-1)
        if est.size(-1) > target_len:
            est = est[..., :target_len]
        elif est.size(-1) < target_len:
            est = F.pad(est, (0, target_len - est.size(-1)))
        return est


class OtherSeparator5:
    """High-level offline inference & safetensors wrapper for `OtherRoformer5`."""

    def __init__(
        self,
        checkpoint_path: Path,
        config_path: Optional[Path] = None,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        ckpt = Path(checkpoint_path)
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing other_separator weights: {ckpt}")

        cfg = OtherSeparatorConfig()
        cfg_file = Path(config_path) if config_path is not None else ckpt.with_suffix(".json")
        if cfg_file.is_file():
            cfg = OtherSeparatorConfig.from_json(cfg_file.read_text(encoding="utf-8"))

        if device is None:
            self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.config = cfg
        self.model = OtherRoformer5(cfg)
        state_dict = load_file(str(ckpt), device="cpu")
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def close(self) -> None:
        """Release unified memory / MPS caches explicitly."""
        if hasattr(self, "model"):
            self.model.to("cpu")
        if self.device.type == "mps":
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    def save(self, checkpoint_path: Path, config_path: Optional[Path] = None) -> None:
        save_model_safetensors(self.model, checkpoint_path, config_path)

    @torch.inference_mode()
    def separate(self, waveform_stereo_44k: Tensor) -> Dict[str, Tensor]:
        """Separate `(2, samples)` or `(samples,)` float32 audio into 5 isolated CPU stems."""
        x = waveform_stereo_44k.detach().to(dtype=torch.float32, device="cpu")
        if x.dim() == 1:
            x = x.unsqueeze(0).repeat(2, 1)
        elif x.dim() == 2 and x.size(0) != 2 and x.size(1) == 2:
            x = x.T
        if x.dim() != 2 or x.size(0) != 2:
            raise ValueError(f"Expected stereo `(2, N)` waveform, got shape {tuple(x.shape)}")

        n_samples = x.size(1)
        peak = float(x.abs().max())
        if peak < 1e-8 or n_samples < 2048:
            zeros = torch.zeros_like(x)
            return {stem: zeros.clone() for stem in self.config.stems}

        chunk = max(self.config.stft_n_fft * 2, self.config.chunk_samples)
        overlap = min(self.config.chunk_overlap_samples, max(0, chunk // 2))
        step = max(1, min(chunk - overlap, chunk // 2))
        n_stems = len(self.config.stems)

        try:
            if n_samples <= chunk:
                sub = x if n_samples == chunk else F.pad(x, (0, chunk - n_samples))
                est = self.model(sub.unsqueeze(0).to(self.device)).squeeze(0).cpu()[..., :n_samples]
            else:
                acc = torch.zeros((n_stems, 2, n_samples), dtype=torch.float32)
                w_sum = torch.zeros((1, 1, n_samples), dtype=torch.float32)

                starts = list(range(0, max(1, n_samples - chunk + 1), step))
                if starts[-1] + chunk < n_samples:
                    starts.append(n_samples - chunk)

                for idx, start in enumerate(starts):
                    end = min(n_samples, start + chunk)
                    sub = x[:, start:end]
                    sub_len = end - start
                    if sub_len < chunk:
                        sub = F.pad(sub, (0, chunk - sub_len))
                    out_sub = self.model(sub.unsqueeze(0).to(self.device)).squeeze(0).cpu()[..., :sub_len]
                    win = torch.hann_window(sub_len + 2, periodic=False)[1:-1]
                    # Flat-edge windowing avoids attenuating track boundaries
                    half = sub_len // 2
                    if idx == 0 and half > 0:
                        win[:half] = 1.0
                    if idx == len(starts) - 1 and half > 0:
                        win[sub_len - half :] = 1.0
                    win_t = win.view(1, 1, sub_len)
                    acc[..., start:end] += out_sub * win_t
                    w_sum[..., start:end] += win_t

                est = acc / w_sum.clamp_min(1e-7)
        finally:
            if self.device.type == "mps":
                try:
                    torch.mps.empty_cache()
                except Exception:
                    pass

        return {stem: est[idx].detach().cpu() for idx, stem in enumerate(self.config.stems)}


def save_model_safetensors(
    model: OtherRoformer5,
    checkpoint_path: Path,
    config_path: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Save clean `safetensors` weights + JSON config atomically on disk."""
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    cfg = Path(config_path) if config_path is not None else ckpt.with_suffix(".json")
    tensors = {k: v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items()}
    tmp_ckpt = ckpt.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp_ckpt))
    tmp_ckpt.replace(ckpt)
    tmp_cfg = cfg.with_suffix(".json.tmp")
    tmp_cfg.write_text(model.config.to_json(), encoding="utf-8")
    tmp_cfg.replace(cfg)
    return ckpt, cfg
