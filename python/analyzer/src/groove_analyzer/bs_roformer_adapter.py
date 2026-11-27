"""Optional clean-room `lucidrains/BS-RoFormer` (`MIT`) inference adapter.

Supports user-supplied multi-stem BS-RoFormer checkpoints (`.safetensors` or
trusted `.ckpt` + YAML/JSON model configuration) without any third-party
remote model registry or unlicensed weights.
"""

from __future__ import annotations

import json
import math
import random
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import soundfile as sf
import torch
import yaml
from safetensors.torch import load_file


def _build_bs_roformer_from_config(cfg: Mapping[str, Any]) -> torch.nn.Module:
    from bs_roformer import BSRoformer

    model_cfg = dict(cfg.get("model", cfg))
    allowed_keys = {
        "dim",
        "depth",
        "stereo",
        "num_stems",
        "time_transformer_depth",
        "freq_transformer_depth",
        "freqs_per_bands",
        "freq_range",
        "dim_head",
        "heads",
        "attn_dropout",
        "ff_dropout",
        "flash_attn",
        "num_residual_streams",
        "num_residual_fracs",
        "mc_hyper_conn_sinkhorn_iters",
        "dim_freqs_in",
        "stft_n_fft",
        "stft_hop_length",
        "stft_win_length",
        "stft_normalized",
        "zero_dc",
        "mask_estimator_depth",
        "use_pope",
        "use_gated_xsa",
    }
    kwargs = {k: v for k, v in model_cfg.items() if k in allowed_keys}
    if "freqs_per_bands" in kwargs and isinstance(kwargs["freqs_per_bands"], list):
        kwargs["freqs_per_bands"] = tuple(int(x) for x in kwargs["freqs_per_bands"])
    if "freq_range" in kwargs and isinstance(kwargs["freq_range"], list):
        kwargs["freq_range"] = tuple(int(x) for x in kwargs["freq_range"])
    kwargs.setdefault("stereo", True)
    kwargs.setdefault("flash_attn", False)
    # Upstream BSRoformer.__init__ probes frequency count with torch.stft(..., window=None).
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"A window was not provided.*",
            category=UserWarning,
        )
        return BSRoformer(**kwargs)


def load_bs_roformer_model(
    checkpoint_path: Path,
    config_path: Path,
    *,
    device: str | torch.device | None = None,
) -> tuple[torch.nn.Module, list[str], int, int]:
    """Load `lucidrains/BS-RoFormer` weights from `.safetensors` or `.ckpt` + YAML/JSON config."""
    cfg_raw = Path(config_path).read_text(encoding="utf-8")
    cfg = (
        json.loads(cfg_raw)
        if Path(config_path).suffix.lower() == ".json"
        else yaml.safe_load(cfg_raw)
    )
    stems = list(cfg.get("stems") or cfg.get("training", {}).get("instruments") or [])
    if not stems:
        stems = ["vocals", "drums", "bass", "guitar", "piano", "other"]

    chunk_size = int(cfg.get("audio", {}).get("chunk_size", 352800))
    hop_size = int(cfg.get("audio", {}).get("hop_size", max(chunk_size // 2, 44100)))

    model = _build_bs_roformer_from_config(cfg)
    ckpt = Path(checkpoint_path)
    if ckpt.suffix.lower() == ".safetensors":
        state = load_file(str(ckpt), device="cpu")
    else:
        raw = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        state = raw.get("state_dict", raw.get("model_state_dict", raw))
    incompat = model.load_state_dict(state, strict=False)
    if incompat.missing_keys or incompat.unexpected_keys:
        raise RuntimeError(
            f"BS-RoFormer checkpoint mismatch (missing={len(incompat.missing_keys)}, "
            f"unexpected={len(incompat.unexpected_keys)})"
        )

    if device is None:
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = torch.device(device)
    model.to(dev)
    model.eval()
    return model, stems, chunk_size, hop_size


def separate_stems_bs_roformer(
    norm_wav_path: Path,
    stems_out_dir: Path,
    checkpoint_path: Path,
    config_path: Path,
) -> dict[str, Path]:
    """Run chunked overlap-add separation with a user-supplied BS-RoFormer checkpoint."""
    stems_out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.backends.mps.is_available():
        try:
            torch.mps.manual_seed(42)
        except Exception:
            pass
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, stem_names, chunk_size, hop_size = load_bs_roformer_model(
        checkpoint_path, config_path, device=device
    )

    audio, sr = sf.read(norm_wav_path, dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    if sr != 44100:
        raise ValueError(f"Expected 44100 Hz WAV, got {sr}")

    wav = torch.from_numpy(audio.T.copy())  # (2, N)
    total_len = wav.shape[-1]
    n_stems = len(stem_names)
    accum = torch.zeros((n_stems, 2, total_len), dtype=torch.float32)
    weight_sum = torch.zeros((1, 1, total_len), dtype=torch.float32)

    chunk_size = max(44100, min(chunk_size, total_len))
    step = max(1, min(hop_size, max(1, chunk_size // 2)))
    starts = list(range(0, max(1, total_len - chunk_size + 1), step))
    if starts[-1] + chunk_size < total_len:
        starts.append(total_len - chunk_size)

    hop_align = max(1, int(getattr(model, "stft_kwargs", {}).get("hop_length", 512)))
    try:
        with torch.no_grad():
            for idx, start in enumerate(starts):
                end = min(total_len, start + chunk_size)
                seg = wav[:, start:end]
                seg_len = seg.shape[-1]
                target_len = max(chunk_size, int(math.ceil(seg_len / hop_align) * hop_align))
                if seg_len < target_len:
                    seg = torch.nn.functional.pad(seg, (0, target_len - seg_len))
                pred = model(seg.unsqueeze(0).to(device))
                if pred.dim() == 4:
                    # (1, n_stems, 2, T) -> CPU
                    pred_cpu = pred.squeeze(0).detach().cpu()
                else:
                    raise RuntimeError(f"Unexpected BSRoformer output shape: {tuple(pred.shape)}")
                if pred_cpu.shape[:2] != (n_stems, 2):
                    raise RuntimeError(
                        f"BSRoformer stem/channel mismatch: expected ({n_stems}, 2, T), got {tuple(pred_cpu.shape)}"
                    )
                if pred_cpu.shape[-1] < seg_len:
                    pred_cpu = torch.nn.functional.pad(pred_cpu, (0, seg_len - pred_cpu.shape[-1]))
                else:
                    pred_cpu = pred_cpu[..., :seg_len]
                if len(starts) == 1:
                    accum[..., start:end] += pred_cpu
                    weight_sum[..., start:end] += 1.0
                else:
                    win = torch.hann_window(seg_len + 2, periodic=False)[1:-1]
                    half = seg_len // 2
                    if idx == 0 and half > 0:
                        win[:half] = 1.0
                    if idx == len(starts) - 1 and half > 0:
                        win[seg_len - half :] = 1.0
                    win_v = win.view(1, 1, seg_len)
                    accum[..., start:end] += pred_cpu * win_v
                    weight_sum[..., start:end] += win_v
    finally:
        del model
        if device.type == "mps":
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    stems_tensor = accum / weight_sum.clamp_min(1e-7)
    out_paths: dict[str, Path] = {}
    for idx, stem_name in enumerate(stem_names):
        key = stem_name.lower()
        dest = stems_out_dir / f"{key}.wav"
        sf.write(dest, stems_tensor[idx].numpy().T, 44100, subtype="FLOAT")
        out_paths[key] = dest

    if "drums" not in out_paths:
        raise RuntimeError("BS-RoFormer checkpoint did not produce 'drums' stem")
    return out_paths
