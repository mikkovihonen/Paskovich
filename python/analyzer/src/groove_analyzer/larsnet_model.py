"""Local PyTorch implementation of LarsNet (polimi-ispl/larsnet) 5-stem drum separator.

Runs on Apple Silicon MPS (with CPU fallback for complex STFT ops if required)
and strictly enforces zero DataLoader multiprocessing (num_workers=0, pin_memory=False).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

LARSNET_STEM_CONFIGS: dict[str, tuple[int, int, str]] = {
    "kick": (2048, 512, "pretrained_kick_unet.pth"),
    "snare": (2048, 512, "pretrained_snare_unet.pth"),
    "toms": (2048, 512, "pretrained_toms_unet.pth"),
    "hihat": (2048, 512, "pretrained_hihat_unet.pth"),
    "cymbals": (2048, 512, "pretrained_cymbals_unet.pth"),
}


class UNetUtils:
    """STFT / folding utility matching LarsNet checkpoints (n_fft=4096, sr=44100)."""

    def __init__(
        self,
        F: int = 2048,
        T: int = 512,
        n_fft: int = 4096,
        win_length: Optional[int] = None,
        hop_length: Optional[int] = None,
        center: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        self.n_fft = n_fft
        self.win_length = n_fft if win_length is None else win_length
        self.hop_length = self.win_length // 4 if hop_length is None else hop_length
        self.device = torch.device(device)
        # Keep STFT/iSTFT window on CPU when MPS complex STFT fallback is active, or on target device.
        self.stft_device = torch.device("cpu")
        self.hann_window = torch.hann_window(self.win_length, periodic=True).to(self.stft_device)
        self.center = center
        self.F = F
        self.T = T

    def fold_unet_inputs(self, x: Tensor) -> Tensor:
        time_dim = x.size(-1)
        pad_len = math.ceil(time_dim / self.T) * self.T - time_dim
        padded = F.pad(x, (0, pad_len))
        if time_dim < self.T:
            return padded
        return torch.cat(torch.split(padded, self.T, dim=-1), dim=0)

    def unfold_unet_outputs(self, x: Tensor, input_size: torch.Size) -> Tensor:
        batch_size, n_frames = input_size[0], input_size[-1]
        if x.size(0) == batch_size:
            return x[..., :n_frames]
        x = torch.cat(torch.split(x, batch_size, dim=0), dim=-1)
        return x[..., :n_frames]

    def trim_freq_dim(self, x: Tensor) -> Tensor:
        return x[..., : self.F, :]

    def pad_freq_dim(self, x: Tensor) -> Tensor:
        padding = (self.n_fft // 2 + 1) - x.size(-2)
        return F.pad(x, (0, 0, 0, padding))

    def pad_stft_input(self, x: Tensor) -> Tensor:
        pad_len = (-(x.size(-1) - self.win_length) % self.hop_length) % self.win_length
        return F.pad(x, (0, pad_len))

    def batch_stft(self, x: Tensor, pad: bool = True) -> Tuple[Tensor, Tensor]:
        orig_device = x.device
        x_cpu = x.detach().to(self.stft_device, dtype=torch.float32)
        x_shape = x_cpu.size()
        x_flat = x_cpu.reshape(-1, x_shape[-1])
        if pad:
            x_flat = self.pad_stft_input(x_flat)
        spec = torch.stft(
            input=x_flat,
            n_fft=self.n_fft,
            window=self.hann_window,
            win_length=self.win_length,
            hop_length=self.hop_length,
            center=self.center,
            return_complex=True,
        )
        spec = spec.reshape(x_shape[:-1] + spec.shape[-2:])
        return spec.abs().to(orig_device), spec.angle().to(self.stft_device)

    def batch_istft(
        self, magnitude: Tensor, phase_cpu: Tensor, trim_length: Optional[int] = None
    ) -> Tensor:
        mag_cpu = magnitude.detach().to(self.stft_device, dtype=torch.float32)
        spec = torch.polar(mag_cpu, phase_cpu)
        s_shape = spec.size()
        spec_flat = spec.reshape(-1, s_shape[-2], s_shape[-1])
        wav = torch.istft(
            input=spec_flat,
            n_fft=self.n_fft,
            window=self.hann_window,
            win_length=self.win_length,
            hop_length=self.hop_length,
            center=self.center,
            length=trim_length,
        )
        return wav.reshape(s_shape[:-2] + wav.shape[-1:])


class UNetEncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int] = (5, 5),
        stride: tuple[int, int] = (2, 2),
        padding: tuple[int, int] = (2, 2),
        relu_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding
        )
        self.bn = nn.BatchNorm2d(num_features=out_channels)
        self.relu_slope = relu_slope
        self.activ = nn.LeakyReLU(self.relu_slope)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        c = self.conv(x)
        y = self.activ(self.bn(c))
        return y, c


class UNetDecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int] = (5, 5),
        stride: tuple[int, int] = (2, 2),
        padding: tuple[int, int] = (2, 2),
        output_padding: tuple[int, int] = (1, 1),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv_trans = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
        )
        self.bn = nn.BatchNorm2d(num_features=out_channels)
        self.dropout = nn.Dropout(dropout)
        self.activ = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_trans(x)
        x = self.bn(self.activ(x))
        return self.dropout(x)


class UNet(nn.Module):
    def __init__(
        self,
        input_size: Tuple[int, int, int] = (2, 2048, 512),
        power: float = 1.0,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.power = power
        audio_channels, f_size, t_size = input_size
        self.utils = UNetUtils(F=f_size, T=t_size, device=device)

        self.input_norm = nn.BatchNorm2d(f_size)
        self.enc1 = UNetEncoderBlock(audio_channels, 16)
        self.enc2 = UNetEncoderBlock(16, 32)
        self.enc3 = UNetEncoderBlock(32, 64)
        self.enc4 = UNetEncoderBlock(64, 128)
        self.enc5 = UNetEncoderBlock(128, 256)
        self.enc6 = UNetEncoderBlock(256, 512)

        self.dec1 = UNetDecoderBlock(512, 256, dropout=0.5)
        self.dec2 = UNetDecoderBlock(512, 128, dropout=0.5)
        self.dec3 = UNetDecoderBlock(256, 64, dropout=0.5)
        self.dec4 = UNetDecoderBlock(128, 32)
        self.dec5 = UNetDecoderBlock(64, 16)
        self.dec6 = UNetDecoderBlock(32, audio_channels)

        self.mask_layer = nn.Sequential(
            nn.Conv2d(
                audio_channels,
                audio_channels,
                kernel_size=(4, 4),
                dilation=(2, 2),
                padding=3,
            ),
            nn.Sigmoid(),
        )

    def produce_mask(self, x: Tensor) -> Tensor:
        x = x.transpose(1, 2)
        x = self.input_norm(x)
        x = x.transpose(1, 2)

        d, c1 = self.enc1(x)
        d, c2 = self.enc2(d)
        d, c3 = self.enc3(d)
        d, c4 = self.enc4(d)
        d, c5 = self.enc5(d)
        _, c6 = self.enc6(d)

        u = self.dec1(c6)
        u = self.dec2(torch.cat([c5, u], dim=1))
        u = self.dec3(torch.cat([c4, u], dim=1))
        u = self.dec4(torch.cat([c3, u], dim=1))
        u = self.dec5(torch.cat([c2, u], dim=1))
        u = self.dec6(torch.cat([c1, u], dim=1))

        mask = self.mask_layer(u)
        return mask**self.power

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        input_size = x.size()
        x_folded = self.utils.fold_unet_inputs(x)
        trimmed = self.utils.trim_freq_dim(x_folded)
        mask = self.produce_mask(trimmed)
        mask = self.utils.pad_freq_dim(mask)
        x_hat = self.utils.unfold_unet_outputs(x_folded * mask, input_size)
        mask_out = self.utils.unfold_unet_outputs(mask, input_size)
        return x_hat, mask_out


class LarsNetSeparator:
    """Separates stereo 44.1 kHz drum audio into kick, snare, toms, hihat, cymbals."""

    def __init__(
        self,
        larsnet_dir: Path,
        *,
        wiener_filter: bool = True,
        wiener_exponent: float = 1.0,
        device: str | torch.device | None = None,
    ) -> None:
        if device is None:
            self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.sr = 44100
        self.wiener_filter = wiener_filter
        self.wiener_exponent = wiener_exponent
        self.utils = UNetUtils(device=self.device)
        self.models: Dict[str, UNet] = {}

        for stem, (freq_bins, frames, ckpt_name) in LARSNET_STEM_CONFIGS.items():
            ckpt_path = self._find_checkpoint(larsnet_dir, stem, ckpt_name)
            model = UNet(input_size=(2, freq_bins, frames), device=self.device)
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            self.models[stem] = model

    @staticmethod
    def _find_checkpoint(larsnet_dir: Path, stem: str, ckpt_name: str) -> Path:
        candidates = [
            larsnet_dir / stem / ckpt_name,
            larsnet_dir / ckpt_name,
            larsnet_dir / "pretrained_larsnet_models" / stem / ckpt_name,
        ]
        for cand in candidates:
            if cand.is_file():
                return cand
        # Fallback glob for extracted archive subdirs
        matches = list(larsnet_dir.rglob(f"*{stem}*.pth"))
        if matches:
            return matches[0]
        raise FileNotFoundError(
            f"Missing LarsNet checkpoint for '{stem}' under {larsnet_dir}"
        )

    def separate(self, waveform_stereo_44k: Tensor) -> Dict[str, Tensor]:
        """Separate `(2, samples)` or `(samples,)` float32 tensor into 5 CPU stem tensors `(2, samples)`."""
        x = waveform_stereo_44k
        if x.dim() == 1:
            x = x.unsqueeze(0).repeat(2, 1)
        elif x.dim() == 2 and x.size(0) != 2 and x.size(1) == 2:
            x = x.T
        if x.dim() == 2:
            x = x.unsqueeze(0)

        trim_len = x.size(-1)
        mag, phase_cpu = self.utils.batch_stft(x)
        mag_dev = mag.to(self.device)

        out: Dict[str, Tensor] = {}
        with torch.no_grad():
            if self.wiener_filter:
                preds = []
                stems = list(self.models.keys())
                for stem in stems:
                    _, mask = self.models[stem](mag_dev)
                    preds.append(((mask * mag_dev) ** self.wiener_exponent).cpu())
                pred_sum = sum(preds) + 1e-7
                mag_cpu = mag_dev.cpu()
                for stem, pred in zip(stems, preds):
                    w_mask = pred / pred_sum
                    y = self.utils.batch_istft(mag_cpu * w_mask, phase_cpu, trim_length=trim_len)
                    out[stem] = y.squeeze(0).detach().cpu()
            else:
                for stem, model in self.models.items():
                    mag_hat, _ = model(mag_dev)
                    y = self.utils.batch_istft(mag_hat.cpu(), phase_cpu, trim_length=trim_len)
                    out[stem] = y.squeeze(0).detach().cpu()

        return out
