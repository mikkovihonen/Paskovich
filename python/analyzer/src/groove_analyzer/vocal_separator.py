"""MIT MelBandRoformer vocal separator for two-stage vocal-first stem isolation."""

from __future__ import annotations

import random
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from bs_roformer import MelBandRoformer
from safetensors.torch import load_file


# Configuration matching `ai-toolkit/melbandroformer` (`melbandroformer_vocals_kj.safetensors`, MIT).
_VOCALS_ROFORMER_CFG: dict[str, object] = {
    "dim": 384,
    "depth": 6,
    "stereo": True,
    "num_stems": 1,
    "time_transformer_depth": 1,
    "freq_transformer_depth": 1,
    "linear_transformer_depth": 0,
    "num_bands": 60,
    "dim_head": 64,
    "heads": 8,
    "attn_dropout": 0.0,
    "ff_dropout": 0.0,
    "flash_attn": False,
    "sample_rate": 44100,
    "stft_n_fft": 2048,
    "stft_hop_length": 441,
    "stft_win_length": 2048,
    "stft_normalized": False,
    "mask_estimator_depth": 2,
    "num_residual_streams": 1,
    "add_value_residual": False,
    "match_input_audio_length": True,
}


def _remap_legacy_roformer_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remap pre-hyper-connections MelBandRoformer layer indices cleanly into bs_roformer >= 1.4.1."""
    if any(".branch." in k for k in raw_sd):
        return dict(raw_sd)
    remapped: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        parts = k.split(".")
        if len(parts) >= 4 and parts[0] == "layers":
            # In bs_roformer >= 1.4.1 with linear_transformer_depth=0, index 0 is None; shift 0->1 (time), 1->2 (freq)
            tf_slot = str(int(parts[2]) + 1)
            if len(parts) >= 7 and parts[3] == "layers":
                nk = ".".join([parts[0], parts[1], tf_slot, parts[3], parts[4], parts[5], "branch", *parts[6:]])
            else:
                nk = ".".join([parts[0], parts[1], tf_slot, *parts[3:]])
            remapped[nk] = v
        else:
            remapped[k] = v
    return remapped


def _ola_edge_window(seg_len: int, is_first: bool, is_last: bool) -> torch.Tensor:
    if is_first and is_last:
        return torch.ones(seg_len, dtype=torch.float32)
    win = torch.hann_window(seg_len + 2, periodic=False)[1:-1]
    half = seg_len // 2
    if is_first and half > 0:
        win[:half] = 1.0
    if is_last and half > 0:
        win[seg_len - half :] = 1.0
    return win


class VocalSeparator:
    """High-resolution MIT MelBandRoformer vocal isolator with complementary instrumental residual."""

    chunk_samples: int = 352800
    chunk_overlap_samples: int = 176400

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        ckpt = Path(checkpoint_path)
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing MelBandRoformer vocal weights: {ckpt}")

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"A window was not provided.*", category=UserWarning)
            self.model = MelBandRoformer(
                **_VOCALS_ROFORMER_CFG,
                stft_window_fn=torch.hann_window,
                multi_stft_window_fn=torch.hann_window,
            )

        raw_sd = load_file(str(ckpt), device="cpu")
        self.model.load_state_dict(_remap_legacy_roformer_state_dict(raw_sd), strict=True)
        self.device = (
            torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def separate(self, waveform_stereo_44k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Separate `(2, N)` float32 audio into `(vocals, instrumental)` `(2, N)` CPU tensors."""
        x = waveform_stereo_44k.detach().to(dtype=torch.float32, device="cpu")
        if x.dim() == 1:
            x = x.unsqueeze(0).repeat(2, 1)
        elif x.dim() == 2 and x.size(0) != 2 and x.size(1) == 2:
            x = x.T
        if x.dim() != 2 or x.size(0) != 2:
            raise ValueError(f"Expected stereo `(2, N)` waveform, got shape {tuple(x.shape)}")

        n_samples = x.size(1)
        if float(x.abs().max()) < 1e-8 or n_samples < 2048:
            return torch.zeros_like(x), x.clone()

        chunk = self.chunk_samples
        step = max(1, min(chunk - self.chunk_overlap_samples, chunk // 2))

        if n_samples <= chunk:
            est = self.model(x.unsqueeze(0).to(self.device)).squeeze(0).cpu()[..., :n_samples]
            if est.size(-1) < n_samples:
                est = F.pad(est, (0, n_samples - est.size(-1)))
        else:
            acc = torch.zeros((2, n_samples), dtype=torch.float32)
            w_sum = torch.zeros((1, n_samples), dtype=torch.float32)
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
                win_t = _ola_edge_window(sub_len, idx == 0, idx == len(starts) - 1).view(1, sub_len)
                acc[:, start:end] += out_sub * win_t
                w_sum[:, start:end] += win_t

            est = acc / w_sum.clamp_min(1e-7)

        est = torch.nan_to_num(est, nan=0.0, posinf=0.0, neginf=0.0)
        instrumental = x - est
        return est, instrumental


def separate_vocals_and_instrumental(
    norm_wav_path: Path,
    vocals_out_path: Path,
    instrumental_out_path: Path,
    checkpoint_path: Path,
) -> tuple[Path, Path]:
    """Run MelBandRoformer on 44.1 kHz WAV and write crisp vocals + complementary instrumental stems."""
    audio, sr = sf.read(norm_wav_path, dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    if sr != 44100:
        raise ValueError(f"Expected 44100 Hz normalized audio, got {sr}")

    wav_t = torch.from_numpy(audio.T.copy())
    sep = VocalSeparator(checkpoint_path)
    try:
        vocals_t, inst_t = sep.separate(wav_t)
    finally:
        del sep
        if torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    vocals_out_path.parent.mkdir(parents=True, exist_ok=True)
    instrumental_out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(vocals_out_path, vocals_t.numpy().T, 44100, subtype="FLOAT")
    sf.write(instrumental_out_path, inst_t.numpy().T, 44100, subtype="FLOAT")
    return vocals_out_path, instrumental_out_path
