"""Clean-room MPL-2.0 multi-task CRNN drum transcriber (`DrumTranscriberNet`).

Directly predicts 10 canonical Paskovich drum roles from 44.1 kHz stereo isolated
drum bus audio at 2.90 ms (`hop=128`) resolution:
  - onset probabilities (for parabolic sub-frame peak picking)
  - continuous hit velocities [0..1] -> MIDI 1..127
  - open sustain probabilities (open hi-hat / crash / ride decay)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import Tensor

DRUM_TRANSCRIBER_ROLES: tuple[str, ...] = (
    "drum_kick",
    "drum_snare",
    "drum_clap",
    "drum_closed_hh",
    "drum_open_hh",
    "drum_tom_low",
    "drum_tom_mid",
    "drum_tom_hi",
    "drum_crash",
    "drum_ride",
)

DEFAULT_ROLE_THRESHOLDS: dict[str, float] = {
    role: 0.42 for role in DRUM_TRANSCRIBER_ROLES
}

_MIN_SEP_MS_BY_ROLE: dict[str, float] = {
    "drum_kick": 45.0,
    "drum_snare": 38.0,
    "drum_clap": 42.0,
    "drum_closed_hh": 28.0,
    "drum_open_hh": 48.0,
    "drum_tom_low": 48.0,
    "drum_tom_mid": 45.0,
    "drum_tom_hi": 42.0,
    "drum_crash": 80.0,
    "drum_ride": 45.0,
}


@dataclass(frozen=True)
class PredictedDrumHit:
    """Single neural drum event detected by `DrumTranscriber`."""

    role: str
    time_sec: float
    velocity: int
    duration_sec: float
    confidence: float
    sustain_prob: float


@dataclass(frozen=True)
class DrumTranscriberConfig:
    """Hyperparameters and calibrated peak thresholds persisted alongside `.safetensors`."""

    sample_rate: int = 44100
    hop_length: int = 128
    n_fft_long: int = 2048
    n_fft_short: int = 512
    n_mels: int = 96
    f_min: float = 28.0
    f_max: float = 18000.0
    conv_channels: int = 32
    d_model: int = 256
    n_heads: int = 8
    conformer_layers: int = 4
    chunk_frames: int = 1720
    chunk_overlap_frames: int = 344
    roles: tuple[str, ...] = DRUM_TRANSCRIBER_ROLES
    thresholds: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_ROLE_THRESHOLDS)
    )

    def to_json(self) -> str:
        data = asdict(self)
        data["roles"] = list(self.roles)
        return json.dumps(data, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "DrumTranscriberConfig":
        data = json.loads(raw)
        data["roles"] = tuple(data.get("roles", DRUM_TRANSCRIBER_ROLES))
        thresh = dict(DEFAULT_ROLE_THRESHOLDS)
        thresh.update(
            {
                k: float(v)
                for k, v in data.get("thresholds", {}).items()
                if k in DRUM_TRANSCRIBER_ROLES
            }
        )
        data["thresholds"] = thresh
        return cls(**data)


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
) -> np.ndarray:
    """Construct area-normalized triangular HTK mel filterbank `(n_mels, n_fft // 2 + 1)`."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    mel_pts = np.linspace(
        _hz_to_mel(np.array([f_min]))[0],
        _hz_to_mel(np.array([min(f_max, sr * 0.495)]))[0],
        n_mels + 2,
        dtype=np.float64,
    )
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_lo, f_ctr, f_hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        # Ensure narrow low-frequency mel bands span at least one FFT bin cleanly
        if f_hi - f_lo < (sr / n_fft) * 1.1:
            half = 0.55 * (sr / n_fft)
            f_lo = max(0.0, f_ctr - half)
            f_hi = min(sr / 2.0, f_ctr + half)
        up = (fft_freqs - f_lo) / max(f_ctr - f_lo, 1e-6)
        down = (f_hi - fft_freqs) / max(f_hi - f_ctr, 1e-6)
        weights = np.maximum(0.0, np.minimum(up, down))
        if np.max(weights) <= 0.0:
            nearest = int(np.argmin(np.abs(fft_freqs - f_ctr)))
            weights[nearest] = 1.0
        else:
            weights /= max(float(np.sum(weights)), 1e-8)
        fb[m] = weights.astype(np.float32)
    return fb


def _group_count(channels: int) -> int:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class _ResConv2dBlock(nn.Module):
    """Residual 2D Conv block preserving exact temporal frame alignment."""

    def __init__(self, in_ch: int, out_ch: int, dilation_f: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=3,
            padding=(dilation_f, 1),
            dilation=(dilation_f, 1),
        )
        self.norm1 = nn.GroupNorm(_group_count(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_group_count(out_ch), out_ch)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary position embeddings on `(B, H, T, D)` tensor."""
    d_half = x.size(-1) // 2
    x1 = x[..., :d_half]
    x2 = x[..., d_half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class _ConformerBlock(nn.Module):
    """Metal-fast RoPE Self-Attention + Depthwise Conv1D (k=15) + FFN block."""

    def __init__(self, d_model: int, n_heads: int, conv_kernel: int = 15, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm_attn = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop_attn = nn.Dropout(dropout)

        self.norm_conv = nn.LayerNorm(d_model)
        self.conv_pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.conv_dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2,
            groups=d_model,
        )
        self.conv_norm = nn.GroupNorm(_group_count(d_model), d_model)
        self.conv_pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop_conv = nn.Dropout(dropout)

        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def _rope_tables(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        half = self.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(1, half)))
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        ang = torch.outer(pos, inv_freq)
        return ang.cos().to(dtype).view(1, 1, seq_len, half), ang.sin().to(dtype).view(1, 1, seq_len, half)

    def forward(self, x: Tensor) -> Tensor:
        b, t, d = x.shape
        h = self.norm_attn(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        cos, sin = self._rope_tables(t, x.device, x.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        attn_out = attn_out.transpose(1, 2).reshape(b, t, d)
        x = x + self.drop_attn(self.proj(attn_out))

        # Depthwise temporal convolution branch models multi-ms attack/decay shapes cleanly
        c_in = self.norm_conv(x).transpose(1, 2)
        u, g = self.conv_pw1(c_in).chunk(2, dim=1)
        c_mid = F.silu(self.conv_norm(self.conv_dw(u * torch.sigmoid(g))))
        x = x + self.drop_conv(self.conv_pw2(c_mid).transpose(1, 2))

        x = x + 0.5 * self.ffn(self.norm_ffn(x))
        return x


class DrumTranscriberNet(nn.Module):
    """Clean-room dual-resolution log-Mel Conv+Conformer predicting 10-role onset, velocity, and sustain."""

    def __init__(self, config: Optional[DrumTranscriberConfig] = None) -> None:
        super().__init__()
        self.config = config or DrumTranscriberConfig()
        c = self.config.conv_channels
        n_roles = len(self.config.roles)

        self.register_buffer(
            "_win_long",
            torch.hann_window(self.config.n_fft_long),
            persistent=False,
        )
        self.register_buffer(
            "_win_short",
            torch.hann_window(self.config.n_fft_short),
            persistent=False,
        )
        self.register_buffer(
            "_fb_long",
            torch.from_numpy(
                build_mel_filterbank(
                    self.config.sample_rate,
                    self.config.n_fft_long,
                    self.config.n_mels,
                    self.config.f_min,
                    self.config.f_max,
                )
            ),
            persistent=False,
        )
        self.register_buffer(
            "_fb_short",
            torch.from_numpy(
                build_mel_filterbank(
                    self.config.sample_rate,
                    self.config.n_fft_short,
                    self.config.n_mels,
                    self.config.f_min,
                    self.config.f_max,
                )
            ),
            persistent=False,
        )

        # 2D spectral front-end: stride strictly along frequency so hop=128 (2.90 ms) stays exact
        self.stem = nn.Sequential(
            nn.Conv2d(6, c, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(c), c),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            _ResConv2dBlock(c, c),
            nn.AvgPool2d(kernel_size=(2, 1)),  # 96 -> 48
        )
        self.stage2 = nn.Sequential(
            _ResConv2dBlock(c, 2 * c),
            nn.AvgPool2d(kernel_size=(2, 1)),  # 48 -> 24
        )
        self.stage3 = nn.Sequential(
            _ResConv2dBlock(2 * c, 3 * c, dilation_f=2),
            nn.AvgPool2d(kernel_size=(2, 1)),  # 24 -> 12
        )
        self.stage4 = nn.Sequential(
            _ResConv2dBlock(3 * c, 4 * c),
            nn.AvgPool2d(kernel_size=(3, 1)),  # 12 -> 4
        )

        freq_out = max(1, self.config.n_mels // 24)
        proj_dim = self.config.d_model
        self.freq_proj = nn.Sequential(
            nn.Linear(4 * c * freq_out, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(0.10),
        )
        self.conformers = nn.ModuleList(
            [
                _ConformerBlock(proj_dim, self.config.n_heads, conv_kernel=15, dropout=0.10)
                for _ in range(self.config.conformer_layers)
            ]
        )
        self.post_norm = nn.LayerNorm(proj_dim)

        self.onset_head = nn.Sequential(
            nn.Conv1d(proj_dim, 128, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv1d(128, n_roles, kernel_size=1),
        )
        self.vel_head = nn.Sequential(
            nn.Conv1d(proj_dim, 96, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv1d(96, n_roles, kernel_size=1),
        )
        self.sustain_head = nn.Sequential(
            nn.Conv1d(proj_dim, 64, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, n_roles, kernel_size=1),
        )

    def extract_features(self, stereo_wave: Tensor) -> Tensor:
        """Compute `(B, 6, n_mels, T)` dual-resolution L/R/M/S + temporal flux tensor."""
        # Always compute STFT on float32 with fixed hann windows at hop_length=128
        b, ch, _ = stereo_wave.shape
        if ch != 2:
            raise ValueError(f"Expected (B, 2, N) stereo audio, got {tuple(stereo_wave.shape)}")

        l_sig = stereo_wave[:, 0]
        r_sig = stereo_wave[:, 1]
        m_sig = 0.5 * (l_sig + r_sig)
        s_sig = 0.5 * (l_sig - r_sig)

        hop = self.config.hop_length
        # Stack L/R for single batched n_fft_long STFT
        lr_cat = torch.cat([l_sig, r_sig], dim=0)
        stft_long = torch.stft(
            lr_cat,
            n_fft=self.config.n_fft_long,
            hop_length=hop,
            window=self._win_long,
            center=True,
            return_complex=True,
        )
        mag_long = torch.sqrt(stft_long.real.pow(2) + stft_long.imag.pow(2) + 1e-9)
        mel_long = torch.einsum("mf,bft->bmt", self._fb_long, mag_long)
        log_long = torch.log1p(1000.0 * mel_long) * 0.14
        ch_l, ch_r = log_long[:b], log_long[b:]

        # Stack M/S for fast 512-pt transient resolution STFT
        ms_cat = torch.cat([m_sig, s_sig], dim=0)
        stft_short = torch.stft(
            ms_cat,
            n_fft=self.config.n_fft_short,
            hop_length=hop,
            window=self._win_short,
            center=True,
            return_complex=True,
        )
        mag_short = torch.sqrt(stft_short.real.pow(2) + stft_short.imag.pow(2) + 1e-9)
        mel_short = torch.einsum("mf,bft->bmt", self._fb_short, mag_short)
        log_short = torch.log1p(1000.0 * mel_short) * 0.14
        ch_m, ch_s = log_short[:b], log_short[b:]

        mid_long = 0.5 * (ch_l + ch_r)
        flux_fast = F.pad(F.relu(ch_m[:, :, 1:] - ch_m[:, :, :-1]), (1, 0))
        flux_long = F.pad(F.relu(mid_long[:, :, 1:] - mid_long[:, :, :-1]), (1, 0))

        return torch.stack([ch_l, ch_r, ch_m, ch_s, flux_fast, flux_long], dim=1)

    def forward_features(self, feat: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Run 2D-ResNet + Conformer + heads on precomputed `(B, 6, 96, T)` features."""
        h = self.stem(feat)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)  # (B, 4*c, 4, T)

        b, _, _, t = h.shape
        h_seq = self.freq_proj(h.permute(0, 3, 1, 2).reshape(b, t, -1))
        for block in self.conformers:
            h_seq = block(h_seq)
        fused = self.post_norm(h_seq).transpose(1, 2)  # (B, D, T)

        onset_logits = self.onset_head(fused)
        vel_pred = torch.sigmoid(self.vel_head(fused))
        sustain_logits = self.sustain_head(fused)
        return onset_logits, vel_pred, sustain_logits

    def forward(self, stereo_wave: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Forward pass from `(B, 2, N)` float32 waveform to `(onset_logits, vel_pred, sustain_logits)`."""
        feat = self.extract_features(stereo_wave)
        return self.forward_features(feat)


def save_transcriber_safetensors(
    model: DrumTranscriberNet,
    checkpoint_path: Path,
    config_path: Optional[Path] = None,
) -> tuple[Path, Path]:
    """Save clean `safetensors` weights + JSON config safely on disk."""
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    cfg = Path(config_path) if config_path is not None else ckpt.with_suffix(".json")
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(ckpt))
    cfg.write_text(model.config.to_json(), encoding="utf-8")
    return ckpt, cfg


def pick_drum_hits_from_probs(
    onset_probs: np.ndarray,
    vel_preds: np.ndarray,
    sustain_probs: np.ndarray,
    config: DrumTranscriberConfig,
) -> dict[str, list[PredictedDrumHit]]:
    """Parabolic sub-frame peak picking, hi-hat open/closed arbitration, and choke duration assignment."""
    n_roles, n_frames = onset_probs.shape
    hop_sec = float(config.hop_length) / float(config.sample_rate)

    raw_by_role: dict[str, list[PredictedDrumHit]] = {}
    for r_idx, role in enumerate(config.roles):
        if r_idx >= n_roles or n_frames == 0:
            continue
        probs = np.asarray(onset_probs[r_idx], dtype=np.float64)
        vels = np.asarray(vel_preds[r_idx], dtype=np.float64)
        sust = np.asarray(sustain_probs[r_idx], dtype=np.float64)

        thresh = float(config.thresholds.get(role, 0.42))
        sep_frames = max(4, int(round((_MIN_SEP_MS_BY_ROLE.get(role, 40.0) / 1000.0) / hop_sec)))

        # Candidate local peaks (including frame 0 so downbeat hits at t=0.0 trigger cleanly)
        cands: list[tuple[int, float]] = []
        if n_frames == 1 and probs[0] >= thresh:
            cands.append((0, float(probs[0])))
        else:
            if probs[0] >= thresh and probs[0] >= probs[1]:
                cands.append((0, float(probs[0])))
            interior = np.where(
                (probs[1:-1] >= thresh)
                & (probs[1:-1] >= probs[:-2])
                & (probs[1:-1] > probs[2:])
            )[0] + 1
            for t in interior:
                cands.append((int(t), float(probs[int(t)])))
            if n_frames >= 2 and probs[-1] >= thresh and probs[-1] > probs[-2]:
                cands.append((n_frames - 1, float(probs[-1])))

        if not cands:
            continue

        # Greedy highest-probability NMS inside separation window
        cands.sort(key=lambda kv: (-kv[1], kv[0]))
        kept: list[int] = []
        occupied = np.zeros(n_frames, dtype=bool)
        for frame_i, _ in cands:
            lo = max(0, frame_i - sep_frames + 1)
            hi = min(n_frames, frame_i + sep_frames)
            if not np.any(occupied[lo:hi]):
                kept.append(frame_i)
                occupied[frame_i] = True
        kept.sort()

        role_hits: list[PredictedDrumHit] = []
        eps = 1e-6
        log_probs = np.log(np.clip(probs, eps, 1.0 - eps))
        for hit_idx, frame_i in enumerate(kept):
            delta = 0.0
            if 0 < frame_i < n_frames - 1:
                y0 = float(log_probs[frame_i - 1])
                y1 = float(log_probs[frame_i])
                y2 = float(log_probs[frame_i + 1])
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-8 and denom < 0.0:
                    delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            # If frame 0 itself peaked softly slightly before frame 0's left half, keep >= 0.0
            t_sec = max(0.0, (float(frame_i) + delta) * hop_sec)

            # Pool peak predicted velocity smoothly across +-1 neighbor frame directly matching MIDI [1..127]
            v_lo = max(0, frame_i - 1)
            v_hi = min(n_frames, frame_i + 2)
            v_norm = float(np.clip(np.max(vels[v_lo:v_hi]), 0.01, 1.0))
            midi_vel = int(np.clip(round(v_norm * 127.0), 1, 127))

            s_lo = min(n_frames - 1, frame_i + 8)
            s_hi = min(n_frames, max(s_lo + 1, frame_i + 30))  # 23..87 ms sustain decay window
            s_val = float(np.mean(sust[s_lo:s_hi]))

            is_ringing_role = role in ("drum_crash", "drum_open_hh", "drum_ride")
            min_dur = 0.14 if is_ringing_role else 0.08
            max_dur = 1.80 if is_ringing_role else 0.55
            if hit_idx + 1 < len(kept):
                gap_cap = max(0.05, (kept[hit_idx + 1] - frame_i) * hop_sec - 0.005)
                max_dur = min(max_dur, gap_cap)
                min_dur = min(min_dur, max_dur)
            max_frames = min(n_frames, frame_i + max(1, int(round(max_dur / hop_sec))))
            scan_start = min(n_frames, frame_i + 4)
            last_active = scan_start
            low_streak = 0
            for sf_i in range(scan_start, max_frames):
                if float(sust[sf_i]) >= 0.32:
                    last_active = sf_i
                    low_streak = 0
                else:
                    low_streak += 1
                    if low_streak > 3:
                        break
            raw_dur = (last_active - frame_i + 1) * hop_sec if last_active > scan_start else min_dur
            dur = round(float(np.clip(raw_dur, min_dur, max_dur)), 4)

            role_hits.append(
                PredictedDrumHit(
                    role=role,
                    time_sec=round(t_sec, 6),
                    velocity=midi_vel,
                    duration_sec=dur,
                    confidence=round(float(probs[frame_i]), 4),
                    sustain_prob=round(s_val, 4),
                )
            )
        if role_hits:
            raw_by_role[role] = role_hits

    # Resolve simultaneous open vs closed hi-hat collisions within 22 ms using onset & sustain confidence
    if "drum_closed_hh" in raw_by_role and "drum_open_hh" in raw_by_role:
        closed_list = list(raw_by_role["drum_closed_hh"])
        open_list = list(raw_by_role["drum_open_hh"])
        drop_closed: set[int] = set()
        drop_open: set[int] = set()
        for oi, oh in enumerate(open_list):
            if oi in drop_open:
                continue
            for ci, ch in enumerate(closed_list):
                if ci in drop_closed or oi in drop_open:
                    continue
                if abs(oh.time_sec - ch.time_sec) <= 0.022:
                    open_score = oh.confidence + 0.25 * oh.sustain_prob
                    closed_score = ch.confidence + 0.25 * (1.0 - max(oh.sustain_prob, ch.sustain_prob))
                    if open_score >= closed_score and oh.sustain_prob >= 0.42:
                        drop_closed.add(ci)
                    else:
                        drop_open.add(oi)
        if drop_closed:
            filtered = [h for i, h in enumerate(closed_list) if i not in drop_closed]
            if filtered:
                raw_by_role["drum_closed_hh"] = filtered
            else:
                raw_by_role.pop("drum_closed_hh", None)
        if drop_open:
            filtered = [h for i, h in enumerate(open_list) if i not in drop_open]
            if filtered:
                raw_by_role["drum_open_hh"] = filtered
            else:
                raw_by_role.pop("drum_open_hh", None)

    # Resolve snare vs clap simultaneous collisions unless confidence gap strongly supports both
    if "drum_snare" in raw_by_role and "drum_clap" in raw_by_role:
        snares = list(raw_by_role["drum_snare"])
        claps = list(raw_by_role["drum_clap"])
        drop_s: set[int] = set()
        drop_c: set[int] = set()
        for si, sh in enumerate(snares):
            if si in drop_s:
                continue
            for ci, ch in enumerate(claps):
                if ci in drop_c or si in drop_s:
                    continue
                if abs(sh.time_sec - ch.time_sec) <= 0.020:
                    if sh.confidence < 0.72 and ch.confidence >= sh.confidence + 0.12:
                        drop_s.add(si)
                    elif ch.confidence < 0.72 and sh.confidence >= ch.confidence + 0.12:
                        drop_c.add(ci)
        if drop_s:
            rem = [h for i, h in enumerate(snares) if i not in drop_s]
            if rem:
                raw_by_role["drum_snare"] = rem
            else:
                raw_by_role.pop("drum_snare", None)
        if drop_c:
            rem = [h for i, h in enumerate(claps) if i not in drop_c]
            if rem:
                raw_by_role["drum_clap"] = rem
            else:
                raw_by_role.pop("drum_clap", None)

    # Suppress cross-tom double-triggers on a single tom hit within 18 ms
    tom_roles = ("drum_tom_low", "drum_tom_mid", "drum_tom_hi")
    active_toms = [r for r in tom_roles if r in raw_by_role]
    if len(active_toms) >= 2:
        tom_events = [(r, i, h) for r in active_toms for i, h in enumerate(raw_by_role[r])]
        tom_events.sort(key=lambda item: -item[2].confidence)
        kept_toms: list[tuple[str, PredictedDrumHit]] = []
        for r, _, h in tom_events:
            clash = any(
                abs(h.time_sec - kh.time_sec) <= 0.018 and h.confidence < 0.75 * kh.confidence
                for _, kh in kept_toms
            )
            if not clash:
                kept_toms.append((r, h))
        for r in active_toms:
            filt = sorted((h for kr, h in kept_toms if kr == r), key=lambda x: x.time_sec)
            if filt:
                raw_by_role[r] = filt
            else:
                raw_by_role.pop(r, None)

    # Apply natural hi-hat choke durations onto open hi-hat hits preceding closed hi-hat hits
    if "drum_open_hh" in raw_by_role and "drum_closed_hh" in raw_by_role:
        closed_ts = [h.time_sec for h in raw_by_role["drum_closed_hh"]]
        updated_open: list[PredictedDrumHit] = []
        for oh in raw_by_role["drum_open_hh"]:
            dur = oh.duration_sec
            for ct in closed_ts:
                if ct > oh.time_sec + 0.015:
                    dur = min(dur, max(0.04, ct - oh.time_sec - 0.005))
                    break
            updated_open.append(
                PredictedDrumHit(
                    role=oh.role,
                    time_sec=oh.time_sec,
                    velocity=oh.velocity,
                    duration_sec=round(dur, 4),
                    confidence=oh.confidence,
                    sustain_prob=oh.sustain_prob,
                )
            )
        raw_by_role["drum_open_hh"] = updated_open

    return raw_by_role


@torch.no_grad()
def predict_frame_maps_for_model(
    model: DrumTranscriberNet,
    waveform_stereo_44k: Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Shared RMS normalization + overlap-add inference used by both runtime & trainer evaluation."""
    config = model.config
    x = waveform_stereo_44k.detach().to(dtype=torch.float32, device="cpu")
    if x.dim() == 1:
        x = x.unsqueeze(0).repeat(2, 1)
    elif x.dim() == 2 and x.size(0) != 2 and x.size(1) == 2:
        x = x.T
    if x.dim() != 2 or x.size(0) != 2:
        raise ValueError(f"Expected stereo `(2, N)` waveform, got {tuple(x.shape)}")

    peak = float(x.abs().max())
    n_roles = len(config.roles)
    if peak < 1e-6 or x.size(1) < config.hop_length:
        zeros = np.zeros((n_roles, 1), dtype=np.float32)
        return zeros, zeros.copy(), zeros.copy(), 1.0
    if x.size(1) < model.config.n_fft_long:
        x = F.pad(x, (0, model.config.n_fft_long - x.size(1)))

    # Active-window RMS normalization matching training dynamic headroom (~0.14 RMS on hits)
    n_samples = x.size(1)
    win_n = 2048
    if n_samples >= win_n:
        n_w = n_samples // win_n
        frame_rms = (
            x[:, : n_w * win_n]
            .reshape(2, n_w, win_n)
            .pow(2)
            .mean(dim=(0, 2))
            .sqrt()
        )
        nz = frame_rms[frame_rms > 1e-4]
        ref_rms = float(torch.quantile(nz, 0.90)) if nz.numel() > 0 else float(frame_rms.max())
    else:
        ref_rms = float(x.pow(2).mean().sqrt())
    gain_comp = float(np.clip(0.14 / max(ref_rms, 1e-3), 0.25, 4.5))
    if peak * gain_comp > 0.98:
        gain_comp = 0.98 / peak
    x_norm = x * gain_comp

    was_training = model.training
    model.eval()
    try:
        feat = model.extract_features(x_norm.unsqueeze(0).to(device)).cpu().squeeze(0)
        total_frames = feat.size(-1)
        chunk = config.chunk_frames
        overlap = min(config.chunk_overlap_frames, max(0, chunk // 2))
        step = max(1, chunk - overlap)

        if total_frames <= chunk:
            o_log, v_pr, s_log = model.forward_features(feat.unsqueeze(0).to(device))
            return (
                torch.sigmoid(o_log).squeeze(0).cpu().numpy(),
                v_pr.squeeze(0).cpu().numpy(),
                torch.sigmoid(s_log).squeeze(0).cpu().numpy(),
                gain_comp,
            )

        acc_o = torch.zeros((n_roles, total_frames), dtype=torch.float32)
        acc_v = torch.zeros_like(acc_o)
        acc_s = torch.zeros_like(acc_o)
        w_sum = torch.zeros((1, total_frames), dtype=torch.float32)

        starts = list(range(0, max(1, total_frames - chunk + 1), step))
        if starts[-1] + chunk < total_frames:
            starts.append(total_frames - chunk)

        for start in starts:
            end = min(total_frames, start + chunk)
            sub = feat[:, :, start:end]
            sub_len = end - start
            if sub_len < chunk:
                sub = F.pad(sub, (0, chunk - sub_len))
            o_log, v_pr, s_log = model.forward_features(sub.unsqueeze(0).to(device))
            o_p = torch.sigmoid(o_log).squeeze(0).cpu()[:, :sub_len]
            v_p = v_pr.squeeze(0).cpu()[:, :sub_len]
            s_p = torch.sigmoid(s_log).squeeze(0).cpu()[:, :sub_len]

            win_t = torch.hann_window(sub_len + 2, periodic=False)[1:-1].view(1, sub_len)
            acc_o[:, start:end] += o_p * win_t
            acc_v[:, start:end] += v_p * win_t
            acc_s[:, start:end] += s_p * win_t
            w_sum[:, start:end] += win_t

        inv_w = 1.0 / w_sum.clamp_min(1e-7)
        return (
            (acc_o * inv_w).numpy(),
            (acc_v * inv_w).numpy(),
            (acc_s * inv_w).numpy(),
            gain_comp,
        )
    finally:
        if was_training:
            model.train()


class DrumTranscriber:
    """Offline inference wrapper running overlap-add neural drum transcription on Apple Silicon / CPU."""

    def __init__(
        self,
        checkpoint_path: Path,
        config_path: Optional[Path] = None,
        device: Optional[str] = None,
    ) -> None:
        ckpt = Path(checkpoint_path)
        cfg_p = Path(config_path) if config_path is not None else ckpt.with_suffix(".json")
        if cfg_p.is_file():
            self.config = DrumTranscriberConfig.from_json(cfg_p.read_text(encoding="utf-8"))
        else:
            self.config = DrumTranscriberConfig()

        if device is not None:
            self.device = torch.device(device)
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.model = DrumTranscriberNet(self.config)
        state = load_file(str(ckpt), device="cpu")
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_frame_maps(
        self, waveform_stereo_44k: Tensor
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return `(onset_probs, vel_preds, sustain_probs, gain_comp)` over all frames `(10, T)`."""
        return predict_frame_maps_for_model(self.model, waveform_stereo_44k, self.device)

    def transcribe(self, waveform_stereo_44k: Tensor) -> dict[str, list[PredictedDrumHit]]:
        """Transcribe stereo 44.1 kHz drum audio into role-keyed `PredictedDrumHit` lists."""
        onset_probs, vel_preds, sustain_probs, _gain_comp = self.predict_frame_maps(waveform_stereo_44k)
        return pick_drum_hits_from_probs(
            onset_probs,
            vel_preds,
            sustain_probs,
            self.config,
        )
