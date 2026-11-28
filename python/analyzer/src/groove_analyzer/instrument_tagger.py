"""Offline multi-instrument audio tagging via Apache-2.0 PaSST (OpenMIC-2018).

Uses ``kkoutini/PaSST`` OpenMIC-2018 weights stored locally as ``.safetensors``
plus JSON metadata, executing 100% offline on Apple Silicon MPS or CPU with
deterministic eval-mode inference and zero audio-thread allocations.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchaudio
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from scipy.signal import resample_poly

OPENMIC_20_CLASSES: tuple[str, ...] = (
    "accordion",
    "banjo",
    "bass",
    "cello",
    "clarinet",
    "cymbals",
    "drums",
    "flute",
    "guitar",
    "mallet_percussion",
    "mandolin",
    "organ",
    "piano",
    "saxophone",
    "synthesizer",
    "trombone",
    "trumpet",
    "ukulele",
    "violin",
    "voice",
)

# Canonical semantic tags (validated against `^[A-Za-z0-9_]{1,32}$`).
MONOPHONIC_SOLO_TAGS: frozenset[str] = frozenset(
    {
        "Saxophone",
        "Trumpet",
        "Trombone",
        "Brass",
        "Flute",
        "Clarinet",
        "Synth_Lead",
        "Violin",
        "Cello",
    }
)

_STATIC_OPENMIC_TAG_MAP: dict[str, str | None] = {
    "accordion": "Accordion",
    "banjo": "Banjo",
    "bass": None,  # Handled by dedicated bass role; ignore low-end bleed on other stems
    "cello": "Cello",
    "clarinet": "Clarinet",
    "cymbals": None,  # Non-tonal bleed
    "drums": None,  # Non-tonal bleed
    "flute": "Flute",
    "guitar": "Guitar",
    "mallet_percussion": "Mallet_Perc",
    "mandolin": "Mandolin",
    "organ": "Organ",
    "piano": "Piano",
    "saxophone": "Saxophone",
    "synthesizer": "Synth_Pad",
    "trombone": "Trombone",
    "trumpet": "Trumpet",
    "ukulele": "Ukulele",
    "violin": "Violin",
    "voice": None,  # Vocal stem is already isolated; suppress residual vocal bleed tags
}


def map_openmic_class_to_tag(
    openmic_class: str,
    *,
    stem_role: str | None = None,
    is_polyphonic: bool = True,
) -> str | None:
    """Map an OpenMIC-2018 class name to a canonical Paskovich `instrument_tag`."""
    if openmic_class == "synthesizer":
        if stem_role == "lead_melody":
            return "Synth_Lead"
        if stem_role == "other" and not is_polyphonic:
            return "Synth_Lead"
        return "Synth_Pad"
    return _STATIC_OPENMIC_TAG_MAP.get(openmic_class)


@dataclass(frozen=True)
class InstrumentTaggerConfig:
    """Inference and preprocessing parameters for `InstrumentTagger`."""

    sample_rate: int = 32000
    clip_seconds: float = 10.0
    hop_seconds: float = 5.0
    min_confidence: float = 0.55
    min_rms: float = 1e-4
    max_clips_per_stem: int = 8
    n_mels: int = 128
    n_fft: int = 1024
    win_length: int = 800
    hop_length: int = 320
    fmin: float = 0.0
    fmax: float = 15000.0
    preemphasis: float = 0.97


class _PatchEmbed(nn.Module):
    def __init__(self, embed_dim: int = 768) -> None:
        super().__init__()
        self.proj = nn.Conv2d(1, embed_dim, kernel_size=16, stride=10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _Attention(nn.Module):
    def __init__(self, dim: int = 768, num_heads: int = 12) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = (
            self.qkv(x)
            .reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.proj(x)


class _Mlp(nn.Module):
    def __init__(self, dim: int = 768, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim=dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Mlp(dim=dim, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class PaSSTOpenMIC(nn.Module):
    """Self-contained Apache-2.0 PaSST Vision Transformer for OpenMIC-2018.

    Matches the exact parameter names and inference math of
    ``openmic-passt-s-f128-10sec-p16-s10-ap.85.pt`` from ``kkoutini/PaSST``
    without runtime dependency on ``hear21passt`` or network hubs.
    """

    def __init__(
        self,
        *,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        num_classes: int = 20,
        f_bins: int = 12,
        t_max_frames: int = 99,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.num_classes = num_classes
        self.f_bins = f_bins
        self.t_max_frames = t_max_frames

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.new_pos_embed = nn.Parameter(torch.zeros(1, 2, embed_dim))
        self.freq_new_pos_embed = nn.Parameter(torch.zeros(1, embed_dim, f_bins, 1))
        self.time_new_pos_embed = nn.Parameter(torch.zeros(1, embed_dim, 1, t_max_frames))

        self.patch_embed = _PatchEmbed(embed_dim=embed_dim)
        self.blocks = nn.ModuleList(
            [_Block(dim=embed_dim, num_heads=num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim, eps=1e-6),
            nn.Linear(embed_dim, num_classes, bias=True),
        )
        # Retained so upstream DeiT/PaSST state_dicts load cleanly with strict=True.
        self.head_dist = nn.Linear(embed_dim, num_classes, bias=True)

    def model_config_dict(self) -> dict[str, Any]:
        return {
            "architecture": "PaSSTOpenMIC",
            "license": "Apache-2.0",
            "source": "kkoutini/PaSST",
            "embed_dim": self.embed_dim,
            "depth": self.depth,
            "num_heads": self.num_heads,
            "num_classes": self.num_classes,
            "f_bins": self.f_bins,
            "t_max_frames": self.t_max_frames,
            "classes": list(OPENMIC_20_CLASSES),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw logits `(B, num_classes)` from `(B, 1, 128, T)` mel input."""
        x = self.patch_embed(x)
        t_patches = x.shape[3]
        if t_patches > self.time_new_pos_embed.shape[3]:
            raise ValueError(
                f"Mel patch width {t_patches} exceeds max supported frames {self.time_new_pos_embed.shape[3]}"
            )
        f_patches = x.shape[2]
        if f_patches != self.freq_new_pos_embed.shape[2]:
            raise ValueError(
                f"Mel patch height {f_patches} != expected {self.freq_new_pos_embed.shape[2]}"
            )
        x = x + self.time_new_pos_embed[:, :, :, :t_patches] + self.freq_new_pos_embed
        x = x.flatten(2).transpose(1, 2)

        bsz = x.shape[0]
        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        dist_tokens = self.dist_token.expand(bsz, -1, -1)
        head_tokens = torch.cat((cls_tokens, dist_tokens), dim=1) + self.new_pos_embed
        x = torch.cat((head_tokens, x), dim=1)

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        features = (x[:, 0] + x[:, 1]) * 0.5
        return self.head(features)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def convert_passt_checkpoint_to_safetensors(
    pt_path: Path,
    safetensors_path: Path,
    config_path: Path | None = None,
) -> dict[str, str]:
    """Validate and convert an upstream PaSST ``.pt`` checkpoint to ``.safetensors`` + JSON.

    Loads the checkpoint strictly onto CPU with ``weights_only=True``, verifies all
    tensor keys and shapes against `PaSSTOpenMIC`, writes `.safetensors`, and emits
    a sidecar JSON config file.
    """
    raw = torch.load(pt_path, map_location="cpu", weights_only=True)
    state_dict = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    if not isinstance(state_dict, dict):
        raise TypeError(f"Expected dict state_dict in {pt_path}, got {type(state_dict).__name__}")

    model = PaSSTOpenMIC()
    # Ensure exact deterministic strict match before saving.
    model.load_state_dict(state_dict, strict=True)
    clean_tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}

    safetensors_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_st = safetensors_path.with_suffix(".safetensors.tmp")
    save_safetensors(clean_tensors, str(tmp_st))
    os.replace(tmp_st, safetensors_path)

    resolved_cfg = (
        config_path if config_path is not None else safetensors_path.with_suffix(".json")
    )
    cfg_payload = model.model_config_dict()
    tmp_cfg = resolved_cfg.with_suffix(".json.tmp")
    tmp_cfg.write_text(json.dumps(cfg_payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_cfg, resolved_cfg)

    return {
        "safetensors_sha256": sha256_file(safetensors_path),
        "config_sha256": sha256_file(resolved_cfg),
    }


def _select_device(device: str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _mps_cleanup(device: torch.device) -> None:
    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


class InstrumentTagger:
    """Offline instrument classifier backed by local PaSST OpenMIC `.safetensors`."""

    def __init__(
        self,
        weights_path: Path | str,
        config_path: Path | str | None = None,
        *,
        config: InstrumentTaggerConfig | None = None,
        device: str | None = None,
    ) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Instrument tagger weights not found: {self.weights_path}")

        resolved_cfg_path = (
            Path(config_path)
            if config_path is not None
            else self.weights_path.with_suffix(".json")
        )
        model_kwargs: dict[str, Any] = {}
        classes = OPENMIC_20_CLASSES
        if resolved_cfg_path.exists():
            meta = json.loads(resolved_cfg_path.read_text(encoding="utf-8"))
            for key in ("embed_dim", "depth", "num_heads", "num_classes", "f_bins", "t_max_frames"):
                if key in meta:
                    model_kwargs[key] = int(meta[key])
            if "classes" in meta and isinstance(meta["classes"], list):
                classes = tuple(str(c) for c in meta["classes"])

        self.classes: tuple[str, ...] = classes
        self.config = config if config is not None else InstrumentTaggerConfig()
        self.device = _select_device(device)

        self.model = PaSSTOpenMIC(**model_kwargs)
        tensors = load_safetensors(str(self.weights_path), device="cpu")
        self.model.load_state_dict(tensors, strict=True)
        self.model.to(self.device)
        self.model.eval()

        # Precompute Kaldi mel filterbank padded at Nyquist (exact match to PaSST).
        mel_bins, _ = torchaudio.compliance.kaldi.get_mel_banks(
            num_bins=self.config.n_mels,
            window_length_padded=self.config.n_fft,
            sample_freq=float(self.config.sample_rate),
            low_freq=self.config.fmin,
            high_freq=self.config.fmax,
            vtln_low=100.0,
            vtln_high=-500.0,
            vtln_warp_factor=1.0,
        )
        mel_bins = torch.nn.functional.pad(mel_bins, (0, 1), mode="constant", value=0.0)
        self._mel_fb = mel_bins.T.contiguous().to(self.device)  # (n_fft // 2 + 1, n_mels)
        self._window = torch.hann_window(
            self.config.win_length, periodic=False, dtype=torch.float32
        ).to(self.device)
        self._preemphasis_kernel = torch.tensor(
            [[[-self.config.preemphasis, 1.0]]], dtype=torch.float32, device=self.device
        )

    def close(self) -> None:
        """Release model memory (especially unified MPS caches)."""
        if hasattr(self, "model"):
            self.model.to("cpu")
        _mps_cleanup(self.device)

    def _preprocess_clips(self, clips: list[np.ndarray]) -> torch.Tensor:
        """Convert 1-D mono target-SR numpy clips to `(B, 1, 128, T)` mel tensors."""
        max_samples = int(round(self.config.clip_seconds * self.config.sample_rate))
        # Minimum samples needed for patch_embed (kernel=16, stride=10): at least 16 frames.
        min_samples = self.config.hop_length * 16 + self.config.win_length
        padded: list[np.ndarray] = []
        for clip in clips:
            c = np.asarray(clip, dtype=np.float32).reshape(-1)
            if c.size > max_samples:
                c = c[:max_samples]
            elif c.size < min_samples:
                c = np.pad(c, (0, min_samples - c.size), mode="constant")
            padded.append(c)

        # Pad batch clips to uniform length so forward executes cleanly in one batch.
        target_len = max(c.size for c in padded)
        batch_np = np.stack(
            [np.pad(c, (0, target_len - c.size), mode="constant") for c in padded], axis=0
        )
        wave = torch.from_numpy(batch_np).to(self.device)
        # Preemphasis filter matching AugmentMelSTFT.
        x = torch.nn.functional.conv1d(wave.unsqueeze(1), self._preemphasis_kernel).squeeze(1)

        spec_complex = torch.stft(
            x,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            window=self._window,
            center=True,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        power = spec_complex.real.pow(2) + spec_complex.imag.pow(2)  # (B, F, T)
        mel = (power.transpose(1, 2) @ self._mel_fb).transpose(1, 2)  # (B, 128, T)
        mel = ((mel + 1e-5).log() + 4.5) / 5.0

        # Ensure T >= 16 and fits time_new_pos_embed width.
        max_frames = (self.model.t_max_frames - 1) * 10 + 16
        if mel.shape[2] > max_frames:
            mel = mel[:, :, :max_frames]
        return mel.unsqueeze(1)

    def _resample_to_model_sr(self, audio_mono: np.ndarray, sr: int) -> np.ndarray:
        mono = np.asarray(audio_mono, dtype=np.float32).reshape(-1)
        if mono.size == 0 or sr == self.config.sample_rate:
            return mono
        g = math.gcd(int(sr), int(self.config.sample_rate))
        up = int(self.config.sample_rate) // g
        down = int(sr) // g
        return resample_poly(mono, up, down).astype(np.float32, copy=False)

    @torch.inference_mode()
    def predict_clip_batch_probs(self, clips_model_sr: list[np.ndarray]) -> list[dict[str, float]]:
        """Predict OpenMIC-2018 probabilities for pre-resampled 32 kHz mono clips."""
        if not clips_model_sr:
            return []
        mel_batch = self._preprocess_clips(clips_model_sr)
        logits = self.model(mel_batch)
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        out: list[dict[str, float]] = []
        for row in probs:
            # Deterministic key insertion following OPENMIC_20_CLASSES order.
            out.append({cls_name: float(row[idx]) for idx, cls_name in enumerate(self.classes)})
        _mps_cleanup(self.device)
        return out

    def predict_clip_probs(self, audio_mono: np.ndarray, sr: int) -> dict[str, float]:
        """Predict OpenMIC-2018 probabilities for a single clip at any sample rate."""
        resampled = self._resample_to_model_sr(audio_mono, sr)
        if resampled.size == 0:
            return {cls_name: 0.0 for cls_name in self.classes}
        return self.predict_clip_batch_probs([resampled])[0]

    def _extract_candidate_clips(
        self,
        mono_32k: np.ndarray,
        section_spans_sec: list[tuple[float, float]] | None,
    ) -> list[list[np.ndarray]]:
        """Group active audio chunks by section (or single whole-track group)."""
        sr = self.config.sample_rate
        clip_len = max(1, int(round(self.config.clip_seconds * sr)))
        hop_len = max(1, int(round(self.config.hop_seconds * sr)))
        total = mono_32k.size
        if total == 0:
            return []

        spans: list[tuple[float, float]]
        if section_spans_sec:
            spans = [(max(0.0, s), min(total / sr, e)) for s, e in section_spans_sec if e > s]
        else:
            spans = [(0.0, total / sr)]

        section_clip_groups: list[list[np.ndarray]] = []
        total_budget = max(1, self.config.max_clips_per_stem)
        candidates: list[tuple[float, int, np.ndarray]] = []

        for sec_idx, (s_sec, e_sec) in enumerate(spans):
            i0 = max(0, min(total, int(round(s_sec * sr))))
            i1 = max(i0, min(total, int(round(e_sec * sr))))
            seg = mono_32k[i0:i1]
            if seg.size < int(0.4 * sr):
                continue

            if seg.size <= clip_len:
                rms = float(np.sqrt(np.mean(np.square(seg), dtype=np.float64)))
                if rms >= self.config.min_rms:
                    candidates.append((rms, sec_idx, seg))
                continue

            pos = 0
            while pos < seg.size:
                chunk = seg[pos : pos + clip_len]
                if chunk.size >= int(0.4 * sr):
                    rms = float(np.sqrt(np.mean(np.square(chunk), dtype=np.float64)))
                    if rms >= self.config.min_rms:
                        candidates.append((rms, sec_idx, chunk))
                if pos + clip_len >= seg.size:
                    break
                pos += hop_len

        if not candidates:
            return []

        # Deterministic selection: highest-RMS active clips, tie-broken by section index.
        # Guarantee at least one clip per active section up to budget.
        by_sec: dict[int, list[tuple[float, np.ndarray]]] = {}
        for rms, sec_idx, chunk in candidates:
            by_sec.setdefault(sec_idx, []).append((rms, chunk))

        selected_by_sec: dict[int, list[np.ndarray]] = {}
        remaining: list[tuple[float, int, np.ndarray]] = []
        for sec_idx in sorted(by_sec):
            sec_list = sorted(by_sec[sec_idx], key=lambda item: -item[0])
            selected_by_sec.setdefault(sec_idx, []).append(sec_list[0][1])
            for rms, chunk in sec_list[1:]:
                remaining.append((rms, sec_idx, chunk))

        used = sum(len(v) for v in selected_by_sec.values())
        if used < total_budget and remaining:
            remaining.sort(key=lambda item: (-item[0], item[1]))
            for _rms, sec_idx, chunk in remaining[: max(0, total_budget - used)]:
                selected_by_sec.setdefault(sec_idx, []).append(chunk)
        elif used > total_budget:
            # Trim to top-RMS sections deterministically.
            top_secs = sorted(
                ((by_sec[idx][0][0], idx) for idx in sorted(by_sec)),
                key=lambda item: (-item[0], item[1]),
            )[:total_budget]
            keep_secs = {idx for _, idx in top_secs}
            selected_by_sec = {idx: selected_by_sec[idx][:1] for idx in sorted(keep_secs)}

        for sec_idx in sorted(selected_by_sec):
            section_clip_groups.append(selected_by_sec[sec_idx])
        return section_clip_groups

    def tag_stem_audio(
        self,
        audio_mono: np.ndarray,
        sr: int,
        *,
        section_spans_sec: list[tuple[float, float]] | None = None,
        stem_role: str | None = None,
        is_polyphonic: bool = True,
    ) -> tuple[str | None, float, dict[str, float]]:
        """Tag a tonal stem using section-aware active audio clips.

        Aggregates clip probabilities within each active section (mean), then takes the
        max per instrument class across active sections so section-only solos (e.g., a
        brass solo during Chorus 2) are preserved without silent sections diluting them.

        Returns `(semantic_tag_or_none, confidence, class_probabilities)`.
        """
        mono_32k = self._resample_to_model_sr(audio_mono, sr)
        groups = self._extract_candidate_clips(mono_32k, section_spans_sec)
        if not groups:
            return None, 0.0, {c: 0.0 for c in self.classes}

        flat_clips: list[np.ndarray] = []
        group_ranges: list[tuple[int, int]] = []
        for grp in groups:
            start = len(flat_clips)
            flat_clips.extend(grp)
            group_ranges.append((start, len(flat_clips)))

        clip_probs = self.predict_clip_batch_probs(flat_clips)

        # Mean within each section, then max across active sections.
        agg_probs: dict[str, float] = {c: 0.0 for c in self.classes}
        for s_idx, e_idx in group_ranges:
            count = float(max(1, e_idx - s_idx))
            for cls_name in self.classes:
                sec_mean = sum(clip_probs[k][cls_name] for k in range(s_idx, e_idx)) / count
                if sec_mean > agg_probs[cls_name]:
                    agg_probs[cls_name] = sec_mean

        # Rank OpenMIC classes deterministically by (-prob, class_name).
        ranked = sorted(agg_probs.items(), key=lambda kv: (-kv[1], kv[0]))
        for cls_name, conf in ranked:
            if conf < self.config.min_confidence:
                break
            mapped = map_openmic_class_to_tag(
                cls_name, stem_role=stem_role, is_polyphonic=is_polyphonic
            )
            if mapped is not None:
                return mapped, float(conf), agg_probs

        top_conf = float(ranked[0][1]) if ranked else 0.0
        return None, top_conf, agg_probs
