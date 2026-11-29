"""End-to-end 100% offline Apple Silicon ML pipeline producing SongBlueprint JSON."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import uuid
from importlib import resources
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch

from groove_analyzer.drum_separator import DrumSeparator6
from groove_analyzer.drum_transcriber import DrumTranscriber, PredictedDrumHit
from groove_analyzer.vocal_separator import separate_vocals_and_instrumental
from groove_analyzer.features import (
    build_beat_grid,
    extract_drum_stems,
    extract_drum_stems_neural,
    extract_harmonic_grid,
    extract_tonal_stems,
    finalize_sections_and_stems,
    snap_sections_to_downbeats,
)
from groove_analyzer.model_manager import DEFAULT_MODELS_DIR, verify_local_models
from groove_analyzer.models import (
    DisciplineMode,
    DrumLayout,
    GenerationRecipe,
    PrngAlgo,
    SongBlueprint,
    SourceMeta,
    TempoMode,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ProgressEmitter = Callable[[str, float, str], None]

CANONICAL_6_STEMS = ("vocals", "drums", "bass", "guitar", "piano", "other")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _mps_cleanup() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def resolve_bundled_ffmpeg() -> Path:
    """Resolve the bundled LGPL arm64 ffmpeg binary strictly without using host PATH."""
    env_ff = os.environ.get("PASKOVICH_FFMPEG")
    if env_ff:
        cand = Path(env_ff).expanduser()
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
        raise FileNotFoundError(
            f"PASKOVICH_FFMPEG does not point to an executable ffmpeg binary: {cand}"
        )

    candidates = [Path(sys.executable).resolve().parent / "ffmpeg"]
    resolved_file = Path(__file__).resolve()
    if len(resolved_file.parents) > 4:
        candidates.append(
            resolved_file.parents[4]
            / "target"
            / "dist"
            / "ffmpeg-stage"
            / "bin"
            / "ffmpeg"
        )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Bundled arm64 ffmpeg binary missing; run `scripts/build_ffmpeg_macos.sh` "
        "or set PASKOVICH_FFMPEG."
    )


def _ingest_and_normalize(
    input_audio: Path,
    norm_wav_path: Path,
) -> tuple[str, float, float | None]:
    """Decode input audio via bundled ffmpeg to 44.1 kHz stereo float32 WAV and compute SHA-256 + LUFS."""
    source_sha = _sha256_file(input_audio)
    norm_wav_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = resolve_bundled_ffmpeg()
    cmd = [
        str(ffmpeg_bin),
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_audio),
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_f32le",
        str(norm_wav_path),
    ]
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not norm_wav_path.is_file():
        raise RuntimeError(
            f"ffmpeg ingest failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )

    audio, sr = sf.read(norm_wav_path, dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    duration_sec = float(len(audio) / sr)
    if duration_sec <= 0.0:
        raise RuntimeError("SILENT_AUDIO: decoded audio has zero duration")
    if float(np.max(np.abs(audio))) < 1e-5:
        raise RuntimeError("SILENT_AUDIO: decoded audio contains no audible signal")

    lufs: float | None = None
    if duration_sec >= 0.45:
        try:
            meter = pyln.Meter(sr)
            measured = float(meter.integrated_loudness(audio))
            if math.isfinite(measured) and measured > -120.0:
                lufs = round(measured, 2)
        except Exception:
            lufs = None

    return source_sha, duration_sec, lufs


def _separate_6_stems_bs_roformer(
    norm_wav_path: Path,
    stems_out_dir: Path,
    manifest: dict[str, dict[str, str]],
) -> dict[str, Path]:
    from groove_analyzer.bs_roformer_adapter import separate_stems_bs_roformer

    bs_info = manifest["bs_roformer"]
    ckpt_path = Path(bs_info["ckpt"])
    cfg_path = Path(bs_info["config"])
    return separate_stems_bs_roformer(norm_wav_path, stems_out_dir, ckpt_path, cfg_path)


def _seed_all(seed: int = 42) -> None:
    """Deterministically seed stdlib random, NumPy, and PyTorch CPU/MPS generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        try:
            torch.mps.manual_seed(seed)
        except Exception:
            pass


def _run_demucs_model(
    norm_wav_path: Path,
    model_name: str,
) -> tuple[list[str], torch.Tensor]:
    from demucs.apply import apply_model
    from demucs.pretrained import get_model as demucs_get_model

    _seed_all(42)
    model = demucs_get_model(model_name)
    model.eval()
    source_names = list(getattr(model, "sources", ["drums", "bass", "other", "vocals"]))
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    audio, _sr = sf.read(norm_wav_path, dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    wav_tensor = torch.from_numpy(audio.T.copy()).unsqueeze(0)  # (1, 2, T)

    ref = wav_tensor.mean(0)
    mean = ref.mean()
    std = ref.std().clamp_min(1e-8)
    norm_tensor = (wav_tensor - mean) / std

    try:
        model.to(device)
        with torch.no_grad():
            sources = apply_model(
                model,
                norm_tensor.to(device),
                shifts=1,
                split=True,
                overlap=0.25,
                progress=False,
                num_workers=0,
                device=device,
            )
    finally:
        del model
        _mps_cleanup()

    sources = (sources[0] * std).cpu()
    return source_names, sources


def _project_guitar_piano_residual(
    other_ft: torch.Tensor,
    other_6s: torch.Tensor,
    guitar_6s: torch.Tensor,
    piano_6s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project `htdemucs_6s` guitar/piano inside `htdemucs_ft` `other` with transient-safe soft Wiener weights."""
    n_fft = 1024
    hop = 256
    trim_len = other_ft.shape[-1]
    win = torch.hann_window(n_fft, periodic=True)

    def _stft_2ch(wav: torch.Tensor, nf: int = n_fft, hp: int = hop, w: torch.Tensor = win) -> torch.Tensor:
        wd = wav[..., :trim_len]
        if wd.shape[-1] < trim_len:
            wd = torch.nn.functional.pad(wd, (0, trim_len - wd.shape[-1]))
        return torch.stft(
            wd,
            n_fft=nf,
            hop_length=hp,
            win_length=nf,
            window=w,
            center=True,
            return_complex=True,
        )

    s_ft = _stft_2ch(other_ft)
    # Soft exponent (pow 1.25) avoids hollowing 0..20ms attacks split between 6s heads
    p_o = _stft_2ch(other_6s).abs().pow(1.25)
    p_g = _stft_2ch(guitar_6s).abs().pow(1.25)
    p_p = _stft_2ch(piano_6s).abs().pow(1.25)
    denom = (p_g + p_p + p_o).clamp_min(1e-8)

    w_o = p_o / denom
    w_g = p_g / denom
    w_p = p_p / denom

    # Stabilize onset transient frames with sustained forward-look body weights so 0..20ms attacks
    # cannot trigger early cross-stem spikes in the wrong head while leaving sustain hollowed out.
    n_t = s_ft.shape[-1]
    if n_t >= 6:
        # Short-window spectral flux across other_ft to locate sharp attack frames (~5.8 ms resolution)
        log_mag = torch.log1p(s_ft.abs().mean(dim=0))  # (freq, T)
        diff_flux = torch.clamp(log_mag[:, 1:] - log_mag[:, :-1], min=0.0).sum(dim=0)  # (T-1,)
        flux = torch.cat([diff_flux[:1], diff_flux], dim=0)
        med_flux = torch.median(flux).clamp_min(1e-6)
        tr_gate = torch.clamp((flux / med_flux - 1.6) / 2.0, min=0.0, max=0.35).view(1, 1, n_t)

        # Look slightly ahead [+1..+5 frames ~ 6..29 ms] to anchor transient partition on each source's true body
        look_k = torch.nn.functional.avg_pool1d(
            torch.nn.functional.pad(
                torch.stack([p_g, p_p, p_o], dim=0).mean(dim=1), (0, 5), mode="replicate"
            ),
            kernel_size=5,
            stride=1,
        )[..., 1 : 1 + n_t]
        look_den = look_k.sum(dim=0, keepdim=True).clamp_min(1e-8)
        s_g = (look_k[0] / look_den[0]).unsqueeze(0).expand_as(w_g)
        s_p = (look_k[1] / look_den[0]).unsqueeze(0).expand_as(w_p)
        s_o = (look_k[2] / look_den[0]).unsqueeze(0).expand_as(w_o)

        w_g = (1.0 - tr_gate) * w_g + tr_gate * s_g
        w_p = (1.0 - tr_gate) * w_p + tr_gate * s_p
        w_o = (1.0 - tr_gate) * w_o + tr_gate * s_o
        w_tot = (w_g + w_p + w_o).clamp_min(1e-8)
        w_g = w_g / w_tot
        w_p = w_p / w_tot
        w_o = w_o / w_tot

    def _istft_2ch(spec: torch.Tensor) -> torch.Tensor:
        return torch.istft(
            spec,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=win,
            center=True,
            length=trim_len,
        )

    guitar_out = _istft_2ch(s_ft * w_g)
    piano_out = _istft_2ch(s_ft * w_p)
    other_out = _istft_2ch(s_ft * w_o)
    return guitar_out, piano_out, other_out


def _separate_6_stems_vocal_first(
    norm_wav_path: Path,
    stems_6_dir: Path,
    stems_4_dir: Path,
    instrumental_wav_path: Path,
    manifest: dict[str, dict[str, str]],
) -> dict[str, Path]:
    """Two-stage MIT pipeline: MelBandRoformer vocals -> instrumental htdemucs_ft + Wiener guitar/piano projection."""
    stems_6_dir.mkdir(parents=True, exist_ok=True)
    stems_4_dir.mkdir(parents=True, exist_ok=True)

    vocals_ckpt = Path(manifest["vocals_roformer"]["ckpt"])
    vocals_wav_p = stems_6_dir / "vocals.wav"
    separate_vocals_and_instrumental(
        norm_wav_path, vocals_wav_p, instrumental_wav_path, vocals_ckpt
    )

    names_ft, src_ft = _run_demucs_model(instrumental_wav_path, "htdemucs_ft")
    ft_map = {name: src_ft[idx] for idx, name in enumerate(names_ft) if idx < src_ft.shape[0]}
    for req in ("drums", "bass", "other"):
        if req not in ft_map:
            raise RuntimeError(f"htdemucs_ft separation did not produce required '{req}' stem")
        sf.write(stems_4_dir / f"{req}.wav", ft_map[req].numpy().T, 44100, subtype="FLOAT")
    shutil.copy2(vocals_wav_p, stems_4_dir / "vocals.wav")

    names_6s, src_6s = _run_demucs_model(instrumental_wav_path, "htdemucs_6s")
    s6_map = {name: src_6s[idx] for idx, name in enumerate(names_6s) if idx < src_6s.shape[0]}
    guitar_t, piano_t, other_t = _project_guitar_piano_residual(
        ft_map["other"],
        s6_map.get("other", ft_map["other"]),
        s6_map.get("guitar", torch.zeros_like(ft_map["other"])),
        s6_map.get("piano", torch.zeros_like(ft_map["other"])),
    )

    stem_paths: dict[str, Path] = {"vocals": vocals_wav_p}
    for name, tensor in (
        ("drums", ft_map["drums"]),
        ("bass", ft_map["bass"]),
        ("guitar", guitar_t),
        ("piano", piano_t),
        ("other", other_t),
    ):
        dest = stems_6_dir / f"{name}.wav"
        sf.write(dest, tensor.numpy().T, 44100, subtype="FLOAT")
        stem_paths[name] = dest
    return stem_paths


def _separate_6_stems_fast_demucs(
    norm_wav_path: Path,
    stems_out_dir: Path,
) -> dict[str, Path]:
    stems_out_dir.mkdir(parents=True, exist_ok=True)
    names_6s, sources = _run_demucs_model(norm_wav_path, "htdemucs_6s")

    stem_paths: dict[str, Path] = {}
    for idx, name in enumerate(names_6s):
        if idx < sources.shape[0]:
            dest = stems_out_dir / f"{name}.wav"
            sf.write(dest, sources[idx].numpy().T, 44100, subtype="FLOAT")
            stem_paths[name] = dest

    if "drums" not in stem_paths:
        raise RuntimeError("htdemucs_6s separation did not produce drums stem")
    return stem_paths


def _separate_drums_6s(
    drums_wav: Path,
    drum_out_dir: Path,
    manifest: dict[str, dict[str, str]],
) -> dict[str, Path]:
    drum_out_dir.mkdir(parents=True, exist_ok=True)
    ds_info = manifest["drum_separator"]
    ckpt_path = Path(ds_info["ckpt"])
    cfg_path = Path(ds_info["config"]) if ds_info.get("config") else None

    audio, _sr = sf.read(drums_wav, dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    tensor = torch.from_numpy(audio.T.copy())

    separator = DrumSeparator6(ckpt_path, cfg_path)
    try:
        stems = separator.separate(tensor)
    finally:
        del separator
        _mps_cleanup()

    out_paths: dict[str, Path] = {}
    for sub_name, wav_tensor in stems.items():
        dest = drum_out_dir / f"{sub_name}.wav"
        sf.write(dest, wav_tensor.numpy().T, 44100, subtype="FLOAT")
        out_paths[sub_name] = dest
    return out_paths


def _transcribe_drums_neural(
    drums_wav: Path,
    manifest: dict[str, dict[str, str]],
) -> dict[str, list[PredictedDrumHit]] | None:
    dt_info = manifest.get("drum_transcriber")
    if not isinstance(dt_info, dict) or not dt_info.get("ckpt"):
        return None
    ckpt_path = Path(dt_info["ckpt"])
    cfg_path = Path(dt_info["config"]) if dt_info.get("config") else None
    if not ckpt_path.is_file():
        return None

    audio, sr = sf.read(drums_wav, dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    tensor = torch.from_numpy(audio.T.copy())
    if sr != 44100:
        import librosa

        mono_or_stereo = np.stack(
            [
                librosa.resample(audio[:, 0], orig_sr=sr, target_sr=44100),
                librosa.resample(audio[:, 1], orig_sr=sr, target_sr=44100),
            ],
            axis=0,
        ).astype(np.float32)
        tensor = torch.from_numpy(mono_or_stereo)

    transcriber = DrumTranscriber(ckpt_path, cfg_path)
    try:
        return transcriber.transcribe(tensor)
    finally:
        del transcriber
        _mps_cleanup()


def _predict_beat_this_overlap_add(
    tracker: object,
    signal: np.ndarray,
    sr: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run border-padded 50% Hann overlap-add Beat This! inference across full song length."""
    import torch.nn.functional as F

    spect = tracker.signal2spect(signal, sr)  # (nf, n_mels)
    nf = int(spect.shape[0])
    if nf <= 1:
        z = np.zeros(max(1, nf), dtype=np.float64)
        return z, z.copy()

    chunk_size = 1500
    border = 6
    eff_inner = chunk_size - 2 * border
    pad_mode = "reflect" if nf > border else "replicate"
    sp_pad = F.pad(
        spect.transpose(0, 1).unsqueeze(0),
        (border, border),
        mode=pad_mode,
    )[0].transpose(0, 1)

    acc_b = np.zeros(nf, dtype=np.float64)
    acc_db = np.zeros(nf, dtype=np.float64)
    acc_w = np.zeros(nf, dtype=np.float64)
    win_full = np.hanning(eff_inner + 2)[1:-1]

    step = eff_inner // 2
    starts = list(range(0, max(1, nf - eff_inner + 1), step))
    if starts[-1] + eff_inner < nf and nf > eff_inner:
        starts.append(nf - eff_inner)

    for s in starts:
        c_end = s + chunk_size
        if c_end > sp_pad.shape[0]:
            ch = F.pad(sp_pad[s:], (0, 0, 0, c_end - sp_pad.shape[0]))
        else:
            ch = sp_pad[s:c_end]
        with torch.inference_mode():
            pred = tracker.model(ch.unsqueeze(0).to(tracker.device))
        take = min(eff_inner, nf - s)
        if take <= 0:
            continue
        bl = pred["beat"][0, border : border + take].detach().cpu().numpy().astype(np.float64)
        dbl = pred["downbeat"][0, border : border + take].detach().cpu().numpy().astype(np.float64)
        # Single-chunk files use flat weights inside the reflected borders so ends are unweighted-biased cleanly
        w = np.ones(take, dtype=np.float64) if nf <= eff_inner else win_full[:take]
        acc_b[s : s + take] += bl * w
        acc_db[s : s + take] += dbl * w
        acc_w[s : s + take] += w

    inv_w = np.maximum(acc_w, 1e-8)
    return acc_b / inv_w, acc_db / inv_w


def _extract_drum_transient_peaks(
    drums_wav_path: Path,
    *,
    lo_hz: float = 40.0,
    hi_hz: float = 8000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute zero-padded, zero-phase onset-backtracked 1.45ms-refined peaks from a drum WAV."""
    import librosa
    from scipy.signal import butter, sosfiltfilt

    wav, sr = sf.read(drums_wav_path, dtype="float32")
    mono = np.mean(wav, axis=1) if wav.ndim > 1 else wav
    if sr != 44100:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=44100)
        sr = 44100
    if len(mono) < 64:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    # Front zero-pad so a kick at t=0.0 produces an unattenuated spectral-flux step rather than zeros in oenv[0..8].
    pad_front = 4096
    pad_back = 1024
    mono_f32 = mono.astype(np.float32, copy=False)
    padded = np.concatenate(
        [
            np.zeros(pad_front, dtype=np.float32),
            mono_f32,
            np.zeros(pad_back, dtype=np.float32),
        ]
    )

    hop = 128
    oenv = librosa.onset.onset_strength(
        y=padded,
        sr=sr,
        hop_length=hop,
        fmin=lo_hz,
        fmax=hi_hz,
    ).astype(np.float64)
    if len(oenv) < 3 or float(np.max(oenv)) <= 1e-6:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    nyq = 0.5 * sr
    bp_lo = max(25.0, min(lo_hz, nyq * 0.4)) / nyq
    bp_hi = min(nyq * 0.94, max(hi_hz, lo_hz + 80.0)) / nyq
    if bp_hi > bp_lo and len(padded) > 32:
        sos = butter(2, [bp_lo, bp_hi], btype="bandpass", output="sos")
        band_padded = sosfiltfilt(sos, padded).astype(np.float64, copy=False)
    else:
        band_padded = padded.astype(np.float64, copy=False)

    pos_env = oenv[oenv > 0]
    peaks_idx = librosa.onset.onset_detect(
        onset_envelope=oenv,
        sr=sr,
        hop_length=hop,
        backtrack=False,
        units="frames",
        delta=0.10 * float(np.percentile(pos_env, 85)) if len(pos_env) > 0 else 0.04,
        wait=max(1, int(round(0.055 * sr / hop))),
    )

    ref_win = 128
    ref_hop = 64  # ~1.45 ms precision
    search_pre = 0.016
    search_post = 0.014
    peak_times: list[float] = []
    peak_strengths: list[float] = []
    for k in peaks_idx:
        idx = int(k)
        raw_t = ((idx * hop) - pad_front) / float(sr)
        if raw_t < -0.025 or raw_t > (len(mono) / float(sr)) + 0.015:
            continue

        # Locate transient rise onset via zero-phase bandpass RMS envelope on padded signal
        c_sample = int(round(max(0.0, raw_t) * sr)) + pad_front
        s0 = max(pad_front - int(0.008 * sr), c_sample - int(search_pre * sr))
        s1 = min(len(band_padded), c_sample + int((search_post + 0.008) * sr))
        seg = band_padded[s0:s1]
        t_refined = raw_t
        if len(seg) >= ref_win + ref_hop:
            seg_pad = np.pad(seg, (ref_win, 0))
            sq = np.cumsum(seg_pad * seg_pad)
            env = np.sqrt(np.maximum(0.0, sq[ref_win::ref_hop] - sq[:-ref_win:ref_hop]) / float(ref_win))
            if len(env) >= 3:
                pk_i = int(np.argmax(env))
                pk_v = float(env[pk_i])
                if pk_v > 1e-6:
                    pre_floor = float(np.min(env[: max(1, pk_i)]))
                    thr = pre_floor + 0.24 * (pk_v - pre_floor)
                    onset_i = pk_i
                    back_lim = max(0, pk_i - int(round(0.014 * sr / ref_hop)))
                    for ei in range(pk_i, back_lim - 1, -1):
                        if env[ei] >= thr:
                            onset_i = ei
                        else:
                            break
                    t_cand = ((s0 + onset_i * ref_hop) - pad_front) / float(sr)
                    t_refined = 0.0 if -0.014 <= t_cand < 0.008 else t_cand
        if t_refined < 0.0:
            if t_refined < -0.012:
                continue
            t_refined = 0.0
        peak_times.append(float(t_refined))
        peak_strengths.append(float(oenv[idx]))
    if not peak_times:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    order = np.argsort(peak_times)
    t_arr = np.asarray(peak_times, dtype=np.float64)[order]
    w_arr = np.asarray(peak_strengths, dtype=np.float64)[order]
    return t_arr, w_arr


def _collect_verified_drum_anchors(
    drums_wav_path: Path | None,
    *,
    drum_sub_paths: dict[str, Path] | None = None,
    neural_drum_hits: dict[str, Sequence[object]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sorted, deduplicated `(times_sec, role_weights)` preferring neural kick/snare/clap hits."""
    raw_cands: list[tuple[float, float]] = []
    if neural_drum_hits:
        role_weights = {
            "drum_kick": 1.0,
            "drum_snare": 0.85,
            "drum_clap": 0.80,
        }
        for role_name, base_w in role_weights.items():
            for hit in neural_drum_hits.get(role_name, ()):
                t_val = float(getattr(hit, "time_sec", -1.0))
                conf = float(getattr(hit, "confidence", 0.5))
                if math.isfinite(t_val) and t_val >= 0.0:
                    raw_cands.append((t_val, base_w * float(np.clip(conf, 0.35, 1.0))))

    # Recover a strong kick transient at t~0.0s if neural detection missed an edge/mix-masked downbeat
    if raw_cands and not any(t <= 0.045 for t, _ in raw_cands):
        early_src = (
            drum_sub_paths.get("kick")
            if drum_sub_paths and drum_sub_paths.get("kick") and drum_sub_paths["kick"].is_file()
            else drums_wav_path
        )
        if early_src is not None and early_src.is_file():
            pt, ps = _extract_drum_transient_peaks(early_src)
            if len(ps) > 0:
                ref_p = max(1e-6, float(np.percentile(ps, 75)))
                for tv, sv in zip(pt, ps):
                    if tv > 0.045:
                        break
                    if sv >= 0.40 * ref_p:
                        raw_cands.append((float(tv), 0.85 * float(np.clip(sv / ref_p, 0.55, 1.0))))

    # Fall back to backtracked sub-stem kick/snare or full-drums audio transients when neural kick/snare is sparse
    if len(raw_cands) < 4:
        used_sub = False
        if drum_sub_paths:
            for sub_name, sub_w in (("kick", 0.85), ("snare", 0.75)):
                sub_p = drum_sub_paths.get(sub_name)
                if sub_p is not None and sub_p.is_file():
                    pt, ps = _extract_drum_transient_peaks(sub_p)
                    if len(ps) > 0:
                        used_sub = True
                        ref_p = max(1e-6, float(np.percentile(ps, 75)))
                        for tv, sv in zip(pt, ps):
                            raw_cands.append((float(tv), sub_w * float(np.clip(sv / ref_p, 0.35, 1.0))))
        if not used_sub and drums_wav_path is not None and drums_wav_path.is_file():
            pt, ps = _extract_drum_transient_peaks(drums_wav_path)
            if len(ps) > 0:
                ref_p = max(1e-6, float(np.percentile(ps, 75)))
                for tv, sv in zip(pt, ps):
                    raw_cands.append((float(tv), 0.60 * float(np.clip(sv / ref_p, 0.35, 1.0))))

    if not raw_cands:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    # Deduplicate co-occurring kick+snare within 22 ms keeping higher priority / tighter weight
    raw_cands.sort(key=lambda item: (-item[1], item[0]))
    kept: list[tuple[float, float]] = []
    for tv, wv in raw_cands:
        if any(abs(tv - kt) < 0.022 for kt, _ in kept):
            continue
        kept.append((tv, wv))
    kept.sort(key=lambda item: item[0])
    return (
        np.asarray([t for t, _ in kept], dtype=np.float64),
        np.asarray([w for _, w in kept], dtype=np.float64),
    )


def _compute_frame_drum_activity(
    mix_sig: np.ndarray,
    d_sig: np.ndarray,
    sr: int,
    n_frames: int,
    fps: float = 50.0,
) -> np.ndarray:
    """Compute smoothed 50 fps per-frame drum presence weights `[0..1]` for gap-free intro/drop logit gating."""
    if n_frames <= 0 or mix_sig.size == 0 or d_sig.size == 0:
        return np.zeros(max(1, n_frames), dtype=np.float64)

    m_mono = np.mean(mix_sig, axis=-1) if mix_sig.ndim > 1 else mix_sig
    d_mono = np.mean(d_sig, axis=-1) if d_sig.ndim > 1 else d_sig
    n_samp = min(len(m_mono), len(d_mono))
    m_sq = np.square(m_mono[:n_samp].astype(np.float64, copy=False))
    d_sq = np.square(d_mono[:n_samp].astype(np.float64, copy=False))

    win_half = max(1, int(round(0.18 * sr)))  # ~360 ms centered RMS envelope captures full kick/snare bar energy
    m_cs = np.concatenate([[0.0], np.cumsum(m_sq)])
    d_cs = np.concatenate([[0.0], np.cumsum(d_sq)])
    centres = np.clip(np.round(np.arange(n_frames, dtype=np.float64) * (sr / fps)).astype(np.int64), 0, n_samp)
    lo = np.maximum(0, centres - win_half)
    hi = np.minimum(n_samp, centres + win_half)
    cnt = np.maximum(1, hi - lo).astype(np.float64)
    m_rms = np.sqrt(np.maximum(0.0, m_cs[hi] - m_cs[lo]) / cnt)
    d_rms = np.sqrt(np.maximum(0.0, d_cs[hi] - d_cs[lo]) / cnt)

    ref_mix = float(np.percentile(m_rms[m_rms > 1e-4], 85)) if np.any(m_rms > 1e-4) else 0.0
    raw_gate = (d_rms >= np.maximum(2.5e-3, np.maximum(0.12 * m_rms, 0.05 * ref_mix))).astype(np.float64)
    # 0.35s symmetric cosine smoothing avoids abrupt logit phase steps at drop entry
    k_len = 19  # ~0.38 s @ 50 fps
    kern = np.hanning(k_len + 2)[1:-1]
    kern /= np.sum(kern)
    pad_g = np.pad(raw_gate, (k_len // 2, k_len // 2), mode="edge")
    return np.clip(np.convolve(pad_g, kern, mode="valid")[:n_frames], 0.0, 1.0)


def _decode_beats_dbn(prob_b: np.ndarray, prob_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode `(T,)` beat and downbeat probabilities via MIT `DBNDownBeatTrackingProcessor`."""
    from allin1_mlx.postprocessing.dbn_native import DBNDownBeatTrackingProcessor

    nf = len(prob_b)
    if nf < 10:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    # Check if downbeat periodicity strongly prefers compound duple [2] (e.g. 6/8 in 2 dotted quarters)
    b_pks = np.where((prob_b[1:-1] >= prob_b[:-2]) & (prob_b[1:-1] >= prob_b[2:]) & (prob_b[1:-1] >= 0.35))[0] + 1
    bpb_candidates: list[int] = [3, 4]
    if len(b_pks) >= 6:
        db_vals = prob_db[b_pks]
        even_m = float(np.median(db_vals[::2])) if len(db_vals) >= 4 else 0.0
        odd_m = float(np.median(db_vals[1::2])) if len(db_vals) >= 4 else 0.0
        alt_even_odd = abs(even_m - odd_m)
        if len(b_pks) >= 8:
            mod4_0 = float(np.median(db_vals[0::4]))
            mod4_2 = float(np.median(db_vals[2::4]))
            # Only offer 2-beat DBN if beats alternate downbeat/upbeat cleanly with nearly equal mod4 peaks
            if alt_even_odd > 0.25 and min(mod4_0, mod4_2) > 0.30 and abs(mod4_0 - mod4_2) < 0.15:
                bpb_candidates = [2, 3, 4]

    act = np.stack([np.maximum(0.0, prob_b - prob_db), prob_db], axis=1).astype(np.float32)
    try:
        dbn = DBNDownBeatTrackingProcessor(
            beats_per_bar=bpb_candidates,
            min_bpm=55.0,
            max_bpm=215.0,
            fps=50,
            transition_lambda=100,
        )
        out = dbn(act)
        if len(out) >= 2:
            beats_raw = out[:, 0].astype(np.float64)
            downbeats_raw = out[out[:, 1] == 1, 0].astype(np.float64)
            return beats_raw, downbeats_raw
    except Exception:
        pass

    # Fallback only for ultra-short clips where DBN returns < 2 beats
    from beat_this.model.postprocessor import Postprocessor

    pp = Postprocessor(type="minimal", fps=50)
    b_t, db_t = pp(
        torch.from_numpy(np.log(np.clip(prob_b, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(prob_b, 1e-6, 1.0 - 1e-6)))),
        torch.from_numpy(np.log(np.clip(prob_db, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(prob_db, 1e-6, 1.0 - 1e-6)))),
    )
    return np.asarray(b_t, dtype=np.float64), np.asarray(db_t, dtype=np.float64)


def _refine_beats_parabolic(beats_raw: np.ndarray, prob_b: np.ndarray, fps: float = 50.0) -> list[float]:
    n_frames = len(prob_b)
    out: list[float] = []
    for t in beats_raw:
        k_raw = int(round(float(t) * fps))
        if n_frames >= 3:
            lo = max(1, k_raw - 1)
            hi = min(n_frames - 2, k_raw + 1)
            if lo <= hi:
                c_idx = lo + int(np.argmax(prob_b[lo : hi + 1]))
            else:
                c_idx = max(1, min(n_frames - 2, k_raw))
            a, b, c = float(prob_b[c_idx - 1]), float(prob_b[c_idx]), float(prob_b[c_idx + 1])
            denom = a - 2.0 * b + c
            delta = 0.5 * (a - c) / denom if denom < -1e-9 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
            out.append(max(0.0, (c_idx + delta) / fps))
        else:
            out.append(max(0.0, float(t)))
    return out


def _weighted_median_1d(vals: np.ndarray, weights: np.ndarray) -> float:
    if len(vals) == 0:
        return 0.0
    order = np.argsort(vals)
    sv = vals[order]
    sw = np.cumsum(weights[order])
    idx = int(np.searchsorted(sw, 0.5 * sw[-1]))
    return float(sv[min(idx, len(sv) - 1)])


def _track_beats_beat_this(
    norm_wav_path: Path,
    manifest: dict[str, dict[str, str]],
    *,
    drums_wav_path: Path | None = None,
    drum_sub_paths: dict[str, Path] | None = None,
    neural_drum_hits: dict[str, Sequence[object]] | None = None,
    anchor_times_out: list[float] | None = None,
) -> tuple[list[float], list[float]]:
    """Run 2-pass frame-gated Beat This! + DBN tracking with neural kick/snare macro-phase lock."""
    from beat_this.inference import Audio2Frames
    from beat_this.preprocessing import load_audio

    ckpt = manifest["beat_this"]["ckpt"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tracker = None
    try:
        tracker = Audio2Frames(checkpoint_path=ckpt, device=device, float16=False)
        signal, sr = load_audio(str(norm_wav_path))
        beat_logits_np, db_logits_np = _predict_beat_this_overlap_add(tracker, signal, sr)
        n_frames = len(beat_logits_np)
        w_drum = np.zeros(n_frames, dtype=np.float64)

        if drums_wav_path is not None and drums_wav_path.is_file():
            d_sig, d_sr = load_audio(str(drums_wav_path))
            w_drum = _compute_frame_drum_activity(signal, d_sig, sr, n_frames, fps=50.0)
            if float(np.max(w_drum)) > 0.05:
                d_b_log, d_db_log = _predict_beat_this_overlap_add(tracker, d_sig, d_sr)
                n_cmp = min(n_frames, len(d_b_log))
                blend = 0.35 * w_drum[:n_cmp]
                beat_logits_np[:n_cmp] = (1.0 - blend) * beat_logits_np[:n_cmp] + blend * d_b_log[:n_cmp]
                db_logits_np[:n_cmp] = (1.0 - blend) * db_logits_np[:n_cmp] + blend * d_db_log[:n_cmp]

        anchor_times, anchor_weights = _collect_verified_drum_anchors(
            drums_wav_path,
            drum_sub_paths=drum_sub_paths,
            neural_drum_hits=neural_drum_hits,
        )
        if anchor_times_out is not None:
            anchor_times_out.extend(
                float(t) for t, w in zip(anchor_times, anchor_weights) if w >= 0.50
            )

        prob_b = 1.0 / (1.0 + np.exp(-np.clip(beat_logits_np, -30.0, 30.0)))
        prob_db = 1.0 / (1.0 + np.exp(-np.clip(db_logits_np, -30.0, 30.0)))

        # Pass 1: coarse DBN decode + macro-phase calibration against neural kick/snare within +-50 ms
        beats_p1_raw, downbeats_p1_raw = _decode_beats_dbn(prob_b, prob_db)
        beats_p1 = _refine_beats_parabolic(beats_p1_raw, prob_b, fps=50.0)
        beats_raw = beats_p1_raw
        downbeats_raw = downbeats_p1_raw
        prob_b_eval = prob_b

        fps = 50.0
        if len(beats_p1) >= 4 and len(anchor_times) >= 4:
            p1_arr = np.asarray(beats_p1, dtype=np.float64)
            p1_diffs = np.diff(p1_arr)
            valid_p1 = p1_diffs[p1_diffs > 0.14]
            beat_period = float(np.median(valid_p1)) if len(valid_p1) > 0 else 0.5
            macro_win = min(0.050, 0.14 * beat_period)

            matched_b_t: list[float] = []
            matched_dt: list[float] = []
            matched_w: list[float] = []
            matched_anchors: list[tuple[float, float]] = []
            for bt in beats_p1:
                fr = max(0, min(n_frames - 1, int(round(bt * fps))))
                if float(w_drum[fr]) < 0.25 and float(np.max(w_drum)) > 0.05:
                    continue
                idx_d = int(np.searchsorted(anchor_times, bt))
                cands = [i for i in (idx_d - 1, idx_d) if 0 <= i < len(anchor_times)]
                if not cands:
                    continue
                best_i = min(cands, key=lambda idx: abs(float(anchor_times[idx]) - bt))
                dt_m = float(anchor_times[best_i]) - bt
                if abs(dt_m) <= macro_win:
                    w_m = float(anchor_weights[best_i])
                    matched_b_t.append(bt)
                    matched_dt.append(dt_m)
                    matched_w.append(w_m)
                    matched_anchors.append((float(anchor_times[best_i]), w_m))

            if len(matched_dt) >= 4:
                m_t_arr = np.asarray(matched_b_t, dtype=np.float64)
                m_dt_arr = np.asarray(matched_dt, dtype=np.float64)
                m_w_arr = np.asarray(matched_w, dtype=np.float64)
                global_dc = _weighted_median_1d(m_dt_arr, m_w_arr)

                # Rolling 8-beat consensus macro-phase shift follows rubato NN latency smoothly without syncopation jitter
                half_win = 4
                roll_shifts = np.empty_like(m_dt_arr)
                for mi in range(len(m_dt_arr)):
                    lo_m = max(0, mi - half_win)
                    hi_m = min(len(m_dt_arr), mi + half_win + 1)
                    roll_shifts[mi] = _weighted_median_1d(m_dt_arr[lo_m:hi_m], m_w_arr[lo_m:hi_m])

                if abs(global_dc) >= 0.003 or float(np.max(np.abs(roll_shifts))) >= 0.004:
                    frame_times = np.arange(n_frames, dtype=np.float64) / fps
                    frame_shift = np.interp(frame_times, m_t_arr, roll_shifts)
                    if float(np.max(w_drum)) > 0.05:
                        # Zero shift in drumless sections so wash intros aren't dragged by the drop's NN bias before Pass 2
                        frame_shift *= w_drum
                    src_frames = frame_times - frame_shift
                    prob_b_p2 = np.interp(src_frames * fps, np.arange(n_frames, dtype=np.float64), prob_b)
                    prob_db_p2 = np.interp(src_frames * fps, np.arange(n_frames, dtype=np.float64), prob_db)

                    # Pass 2: reinforce DBN frame logits strictly near matched beat-aligned kick/snare anchors (no double-time fills)
                    sigma_f = 0.010 * fps  # 10 ms Gaussian kernel
                    for a_t, a_w in matched_anchors:
                        center_f = a_t * fps
                        f_lo = max(0, int(math.floor(center_f - 3.0 * sigma_f)))
                        f_hi = min(n_frames, int(math.ceil(center_f + 3.0 * sigma_f)) + 1)
                        if f_hi <= f_lo:
                            continue
                        dist_f = (np.arange(f_lo, f_hi, dtype=np.float64) - center_f) / sigma_f
                        pulse = 0.32 * a_w * np.exp(-0.5 * dist_f * dist_f)
                        prob_b_p2[f_lo:f_hi] = np.maximum(prob_b_p2[f_lo:f_hi], np.clip(prob_b_p2[f_lo:f_hi] + pulse, 0.0, 0.999))

                    beats_p2_raw, downs_p2_raw = _decode_beats_dbn(prob_b_p2, prob_db_p2)
                    if len(beats_p2_raw) >= max(2, int(round(0.85 * len(beats_p1_raw)))):
                        beats_raw = beats_p2_raw
                        downbeats_raw = downs_p2_raw
                        prob_b_eval = prob_b_p2

        beats_refined = _refine_beats_parabolic(beats_raw, prob_b_eval, fps=fps)

        # Recover beat 0 at t~0 if DBN started cleanly 1 beat late despite verified anchor near 0.0 s
        if len(beats_refined) >= 2 and len(anchor_times) > 0:
            med_dt = float(np.median(np.diff(beats_refined)))
            first_a = float(anchor_times[0])
            gap0 = beats_refined[0] - first_a
            if first_a <= 0.025 and med_dt > 0.25 and abs(gap0 - med_dt) <= 0.08 * med_dt:
                beats_refined.insert(0, first_a)
                inferred_bpb = 4
                if len(downbeats_raw) >= 2:
                    db_diffs = np.diff(np.asarray(downbeats_raw, dtype=np.float64))
                    pos_diffs = db_diffs[db_diffs > 0.25]
                    if len(pos_diffs) > 0:
                        est_bpb = int(round(float(np.median(pos_diffs)) / med_dt))
                        if 2 <= est_bpb <= 12:
                            inferred_bpb = est_bpb
                if (
                    len(downbeats_raw) > 0
                    and len(beats_refined) > inferred_bpb
                    and abs(float(downbeats_raw[0]) - beats_refined[inferred_bpb]) <= 0.12
                ):
                    downbeats_raw = np.concatenate([[first_a], np.asarray(downbeats_raw, dtype=np.float64)])

        # Fine consensus-guarded per-beat lock onto neural kick/snare/clap anchors within +-35 ms
        if len(anchor_times) > 0 and len(beats_refined) >= 2:
            raw_copy = list(beats_refined)
            med_dt = float(np.median(np.diff(raw_copy)))
            fine_win = min(0.035, 0.12 * med_dt)
            anchor_resids: list[float | None] = [None] * len(raw_copy)
            anchor_cand_i: list[int | None] = [None] * len(raw_copy)
            for bi, t_ref in enumerate(raw_copy):
                idx_d = int(np.searchsorted(anchor_times, t_ref))
                cands = [i for i in (idx_d - 1, idx_d) if 0 <= i < len(anchor_times)]
                if not cands:
                    continue
                best_i = min(cands, key=lambda idx: abs(float(anchor_times[idx]) - t_ref))
                dt_d = float(anchor_times[best_i]) - t_ref
                if abs(dt_d) <= fine_win:
                    anchor_resids[bi] = dt_d
                    anchor_cand_i[bi] = best_i

            for bi, t_ref in enumerate(raw_copy):
                dt_d = anchor_resids[bi]
                best_i = anchor_cand_i[bi]
                if dt_d is None or best_i is None:
                    continue
                a_w = float(anchor_weights[best_i])
                nbrs = [
                    anchor_resids[nj]
                    for nj in (bi - 1, bi + 1)
                    if 0 <= nj < len(raw_copy) and anchor_resids[nj] is not None
                ]
                consensus_ok = (a_w >= 0.72) or any(abs(float(nd) - dt_d) <= 0.025 for nd in nbrs if nd is not None)
                if not consensus_ok:
                    continue
                alpha = 0.92 if a_w >= 0.70 else 0.75
                snapped_t = max(0.0, t_ref + alpha * dt_d)
                prev_t = beats_refined[bi - 1] if bi > 0 else -1.0
                next_t = raw_copy[bi + 1] if bi + 1 < len(raw_copy) else 1e9
                if snapped_t > prev_t + 0.14 and snapped_t < next_t - 0.14:
                    beats_refined[bi] = snapped_t

        if beats_refined:
            beats_arr = np.asarray(beats_refined, dtype=np.float64)
            downbeats_refined = [
                float(beats_arr[int(np.argmin(np.abs(beats_arr - float(d))))])
                for d in downbeats_raw
            ]
            dedup_downs: list[float] = []
            for d in sorted(downbeats_refined):
                if not dedup_downs or (d - dedup_downs[-1]) > 0.15:
                    dedup_downs.append(d)
        else:
            dedup_downs = [float(d) for d in downbeats_raw]
    finally:
        del tracker
        _mps_cleanup()

    return beats_refined, dedup_downs


def _analyze_structure_allin1_mlx(
    norm_wav_path: Path,
    stems_dir: Path,
    work_dir: Path,
    manifest: dict[str, dict[str, str]],
) -> list[tuple[float, float, str]]:
    from allin1_mlx.analyze import analyze as allin1_analyze

    weights_dir = Path(manifest["allin1_mlx"]["dir"])
    out_dir = work_dir / "allin1_out"
    demix_dir = work_dir / "allin1_demix"
    spec_dir = work_dir / "allin1_spec"
    out_dir.mkdir(parents=True, exist_ok=True)

    result = allin1_analyze(
        paths=[str(norm_wav_path)],
        out_dir=str(out_dir),
        demix_dir=str(demix_dir),
        spec_dir=str(spec_dir),
        stems_dir=str(stems_dir),
        model="harmonix-all",
        device="mlx",
        multiprocess=False,
        keep_byproducts=False,
        mlx_weights_dir=str(weights_dir),
        demix_seed=42,
    )

    res_obj = result[0] if isinstance(result, list) else result
    return [(float(seg.start), float(seg.end), str(seg.label)) for seg in res_obj.segments]


def _separate_other_5s(
    other_wav: Path,
    out_dir: Path,
    manifest: dict,
) -> dict[str, Path]:
    """Optionally separate `other.wav` into 5 clean secondary tonal stems via OtherRoformer5."""
    o_sep = manifest.get("other_separator")
    if not isinstance(o_sep, dict) or not o_sep.get("ckpt") or not other_wav.is_file():
        return {}
    from groove_analyzer.other_separator import OtherSeparator5

    data, sr = sf.read(other_wav, dtype="float32")
    if data.ndim == 1:
        stereo = np.stack([data, data], axis=0)
    else:
        stereo = data.T[:2]
    if sr != 44100:
        stereo = librosa.resample(stereo, orig_sr=sr, target_sr=44100)
    wav_t = torch.from_numpy(np.ascontiguousarray(stereo, dtype=np.float32))

    sep = OtherSeparator5(Path(o_sep["ckpt"]), Path(o_sep["config"]) if o_sep.get("config") else None)
    try:
        stems_t = sep.separate(wav_t)
    finally:
        sep.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for stem_name in sorted(stems_t):
        out_wav = out_dir / f"{stem_name}.wav"
        arr = stems_t[stem_name].numpy().T.astype(np.float32, copy=False)
        sf.write(out_wav, arr, 44100, subtype="FLOAT")
        paths[stem_name] = out_wav
    return paths


def _build_4_stems_dir(stem_6_paths: dict[str, Path], stems_4_dir: Path) -> Path:
    """Materialize a standard 4-stem directory (`drums`, `bass`, `vocals`, `other`) for allin1-mlx."""
    stems_4_dir.mkdir(parents=True, exist_ok=True)
    for req in ("drums", "bass", "vocals"):
        src = stem_6_paths.get(req)
        if src is not None and src.is_file():
            dst = stems_4_dir / f"{req}.wav"
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
    other_parts: list[np.ndarray] = []
    for k in ("guitar", "piano", "other"):
        src = stem_6_paths.get(k)
        if src is not None and src.is_file():
            arr, f_sr = sf.read(src, dtype="float32")
            if f_sr != 44100:
                arr = librosa.resample(arr.T, orig_sr=f_sr, target_sr=44100).T
            if arr.ndim == 1:
                arr = np.stack([arr, arr], axis=1)
            other_parts.append(arr)
    if other_parts:
        min_len = min(len(a) for a in other_parts)
        other_sum = np.sum([a[:min_len] for a in other_parts], axis=0).astype(np.float32)
        sf.write(stems_4_dir / "other.wav", other_sum, 44100, subtype="FLOAT")
    return stems_4_dir


def run_analysis(
    input_audio: Path,
    out_blueprint_json: Path,
    *,
    work_dir: Optional[Path] = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    fast_mode: bool = False,
    seed: int = 0x5EED6B10,
    progress_cb: Optional[ProgressEmitter] = None,
) -> SongBlueprint:
    """Execute the complete offline ML analysis pipeline and write validated SongBlueprint JSON."""
    input_audio = Path(input_audio).expanduser().resolve()
    if not input_audio.is_file():
        raise FileNotFoundError(f"Input audio file not found: {input_audio}")

    out_blueprint_json = Path(out_blueprint_json).expanduser().resolve()
    models_dir = Path(models_dir).expanduser().resolve()

    def emit(stage: str, prog: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, float(min(1.0, max(0.0, prog))), msg)

    # Always isolate intermediate byproducts & allin1-mlx basenames inside a unique UUID directory
    owns_work_dir = work_dir is None
    job_uuid = uuid.uuid4().hex
    resolved_work_dir = (
        Path(work_dir).expanduser().resolve()
        if work_dir is not None
        else Path(os.environ.get("TMPDIR", "/tmp")) / f"groove-analyzer-{job_uuid}"
    )
    job_root = resolved_work_dir / f"job_{job_uuid}"
    job_root.mkdir(parents=True, exist_ok=True)

    # Route all third-party prints/warnings to stderr so stdout carries strictly NDJSON
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, force=True)

    try:
        with contextlib.redirect_stdout(sys.stderr):
            emit("verify_models", 0.02, "Inspecting your questionable source material...")
            manifest = verify_local_models(models_dir)

            emit("ingest", 0.06, "Inspecting your questionable source material...")
            input_sub = job_root / "input"
            norm_wav = input_sub / f"{job_uuid}.wav"
            source_sha, duration_sec, integrated_lufs = _ingest_and_normalize(
                input_audio, norm_wav
            )

            emit(
                "demix",
                0.16,
                "Separating the wheat from your mixdown...",
            )
            stems_6_dir = job_root / "stems_6"
            stems_4_dir = job_root / "stems_4"
            if not fast_mode and manifest.get("bs_roformer"):
                stem_6_paths = _separate_6_stems_bs_roformer(norm_wav, stems_6_dir, manifest)
                allin1_stems_dir = _build_4_stems_dir(stem_6_paths, stems_4_dir)
            elif not fast_mode:
                stem_6_paths = _separate_6_stems_vocal_first(
                    norm_wav,
                    stems_6_dir,
                    stems_4_dir,
                    job_root / "instrumental.wav",
                    manifest,
                )
                allin1_stems_dir = stems_4_dir
            else:
                stem_6_paths = _separate_6_stems_fast_demucs(norm_wav, stems_6_dir)
                allin1_stems_dir = _build_4_stems_dir(stem_6_paths, stems_4_dir)

            emit("drums", 0.42, "Isolating percussion before the Maestro loses patience...")
            drum_sub_paths = _separate_drums_6s(
                stem_6_paths["drums"], job_root / "drum_stems", manifest
            )
            neural_drum_hits = _transcribe_drums_neural(stem_6_paths["drums"], manifest)

            emit("beats", 0.60, "Measuring how badly the drummer drifted...")
            verified_drum_anchors: list[float] = []
            beats_s, downbeats_s = _track_beats_beat_this(
                norm_wav,
                manifest,
                drums_wav_path=stem_6_paths.get("drums"),
                drum_sub_paths=drum_sub_paths,
                neural_drum_hits=neural_drum_hits,
                anchor_times_out=verified_drum_anchors,
            )
            grid, tempo_map = build_beat_grid(
                beats_s,
                downbeats_s,
                duration_sec,
                drum_anchor_times=verified_drum_anchors,
            )

            emit("structure", 0.74, "Cataloguing movements and questionable drop decisions...")
            raw_segments = _analyze_structure_allin1_mlx(
                norm_wav, allin1_stems_dir, job_root, manifest
            )
            wav_data, _ = sf.read(norm_wav, dtype="float32")
            wav_mono = np.mean(wav_data, axis=1) if wav_data.ndim > 1 else wav_data
            win_n = 512
            n_frames = len(wav_mono) // win_n
            active_end_sec = duration_sec
            if n_frames > 0:
                rms_frames = np.sqrt(
                    np.mean(np.square(wav_mono[: n_frames * win_n].reshape(n_frames, win_n)), axis=1)
                )
                nonzero_frames = rms_frames[rms_frames > 1e-4]
                ref_rms = (
                    float(np.percentile(nonzero_frames, 90))
                    if len(nonzero_frames) > 0
                    else float(np.max(rms_frames))
                )
                active_idx = np.where(rms_frames >= max(2.0e-3, 0.08 * ref_rms))[0]
                if len(active_idx) > 0:
                    active_end_sec = float(
                        min(duration_sec, ((int(active_idx[-1]) + 1) * win_n) / 44100.0 + 0.04)
                    )
            snapped_sections = snap_sections_to_downbeats(raw_segments, grid, active_end_sec=active_end_sec)

            # Map exact variable-length/pickup bar boundaries back to seconds for energy window calculations
            section_spans_sec: list[tuple[str, float, float]] = []
            offs, _ = grid._bar_offsets()
            beat_sec = grid.beat_duration_sec()
            for sec_id, _, s_bar, e_bar in snapped_sections:
                s_idx = int(offs[s_bar - 1]) if (s_bar - 1) < len(offs) else int((s_bar - 1) * grid.time_sig[0])
                t0 = (
                    float(grid.beat_times_sec[s_idx])
                    if s_idx < len(grid.beat_times_sec)
                    else float(s_idx * beat_sec)
                )
                e_idx = int(offs[e_bar - 1]) if (e_bar - 1) < len(offs) else int((e_bar - 1) * grid.time_sig[0])
                t1 = (
                    float(grid.beat_times_sec[e_idx])
                    if e_idx < len(grid.beat_times_sec)
                    else max(t0 + 0.1, duration_sec)
                )
                section_spans_sec.append((sec_id, t0, max(t0 + 0.05, t1)))

            emit("features", 0.85, "Discarding your melodies. Keeping only the skeleton...")
            if neural_drum_hits is not None:
                drum_raw, drum_energy = extract_drum_stems_neural(
                    neural_drum_hits,
                    stem_6_paths["drums"],
                    drum_sub_paths,
                    grid,
                    section_spans_sec,
                )
            else:
                drum_raw, drum_energy = extract_drum_stems(
                    drum_sub_paths,
                    grid,
                    section_spans_sec,
                    drums_mix_wav=stem_6_paths["drums"],
                )

            tonal_paths = {k: v for k, v in stem_6_paths.items() if k != "drums"}
            if not fast_mode and manifest.get("other_separator") and "other" in tonal_paths:
                emit("other_sep", 0.87, "Untangling strings, brass, and synth leads from other.wav...")
                other_sub_paths = _separate_other_5s(
                    tonal_paths["other"], job_root / "other_stems", manifest
                )
                if other_sub_paths:
                    tonal_paths.pop("other", None)
                    tonal_paths.update(other_sub_paths)
            tonal_composite_path: Path | None = None
            other_ft_wav = stems_4_dir / "other.wav"
            if other_ft_wav.is_file():
                tonal_composite_path = other_ft_wav
            else:
                comp_parts: list[np.ndarray] = []
                for k in ("guitar", "piano", "strings_pad", "brass_winds", "synth_lead", "keys_organ", "other"):
                    p = tonal_paths.get(k)
                    if p is not None and p.is_file():
                        d, _ = sf.read(p, dtype="float32")
                        comp_parts.append(d if d.ndim == 2 else np.stack([d, d], axis=1))
                if comp_parts:
                    min_len = min(len(arr) for arr in comp_parts)
                    comp_sum = np.sum([arr[:min_len] for arr in comp_parts], axis=0)
                    comp_path = stems_6_dir / "_tonal_composite.wav"
                    sf.write(comp_path, comp_sum, 44100, subtype="FLOAT")
                    tonal_composite_path = comp_path

            from basic_pitch.inference import Model as BPModel

            bp_model = BPModel(manifest["basic_pitch"]["onnx"])
            inst_wav = job_root / "instrumental.wav"
            low_end_ref_path = inst_wav if inst_wav.is_file() else norm_wav
            tagger = None
            it_entry = manifest.get("instrument_tagger")
            if isinstance(it_entry, dict) and it_entry.get("safetensors"):
                from groove_analyzer.instrument_tagger import InstrumentTagger

                tagger = InstrumentTagger(
                    it_entry["safetensors"],
                    it_entry.get("config"),
                )
            try:
                tonal_raw, tonal_energy = extract_tonal_stems(
                    tonal_paths,
                    grid,
                    section_spans_sec,
                    bp_model,
                    fcpe_pt_path=Path(manifest["fcpe"]["pt"]),
                    tonal_composite_path=tonal_composite_path,
                    low_end_ref_path=low_end_ref_path,
                    snapped_sections=snapped_sections,
                    instrument_tagger=tagger,
                )
            finally:
                if tagger is not None:
                    tagger.close()

            detected_key, detected_scale, harmonic_grid = extract_harmonic_grid(tonal_paths, grid)

            all_raw_stems = drum_raw + tonal_raw
            if not all_raw_stems:
                raise RuntimeError("SILENT_AUDIO: no audible rhythmic or melodic stems extracted")
            all_energy = {**drum_energy, **tonal_energy}
            sections, stems = finalize_sections_and_stems(
                all_raw_stems, all_energy, snapped_sections
            )

            end_bar_limit = max((e_bar for _, _, _, e_bar in snapped_sections), default=None)
            if end_bar_limit is not None:
                harmonic_grid = [c for c in harmonic_grid if c.bar < end_bar_limit]
                for s in stems:
                    s.events = [ev for ev in s.events if ev.bar < end_bar_limit]
                stems = [s for s in stems if s.events]
                kept_stem_ids = {s.id for s in stems}
                for sec in sections:
                    sec.per_stem_energy = {
                        sid: val for sid, val in sec.per_stem_energy.items() if sid in kept_stem_ids
                    }
            if not stems:
                raise RuntimeError("SILENT_AUDIO: no audible rhythmic or melodic stems extracted")

            blueprint = SongBlueprint(
                source_meta=SourceMeta(
                    filename=input_audio.name,
                    sha256=source_sha,
                    duration_sec=round(duration_sec, 6),
                    sample_rate=44100,
                    detected_key=detected_key,
                    detected_scale=detected_scale,
                    median_bpm=grid.median_bpm,
                    tempo_stability=grid.tempo_stability,
                    integrated_lufs=integrated_lufs,
                ),
                tempo_map=tempo_map,
                sections=sections,
                harmonic_grid=harmonic_grid,
                stems=stems,
                generation_recipe=GenerationRecipe(
                    prng_algo=PrngAlgo.CHACHA8,
                    seed=seed,
                    seed_slot=0,
                    target_track_count=8,
                    drum_layout=DrumLayout.CONSOLIDATED_GM,
                    tempo_mode=TempoMode.HOST_SYNC,
                    target_bpm=grid.median_bpm,
                    target_key=detected_key,
                    target_scale=detected_scale,
                    groove_fidelity=0.90,
                    harmonic_divergence=0.65,
                    melodic_mutation=0.80,
                    discipline_mode=DisciplineMode.SLIGHTLY_PASKOVICH,
                    hardware_profile="gm_standard_16ch",
                ),
            )

            # Validate against packaged schema resource (fallback to workspace repo schema)
            import jsonschema

            pkg_schema = resources.files("groove_analyzer").joinpath("data/song_blueprint.schema.json")
            if pkg_schema.is_file():
                schema = json.loads(pkg_schema.read_text(encoding="utf-8"))
            else:
                resolved_file = Path(__file__).resolve()
                if len(resolved_file.parents) <= 4:
                    raise FileNotFoundError(
                        "Packaged song_blueprint.schema.json missing and workspace root unavailable"
                    )
                schema_candidate = resolved_file.parents[4] / "schema" / "song_blueprint.schema.json"
                schema = json.loads(schema_candidate.read_text(encoding="utf-8"))
            jsonschema.Draft202012Validator(schema).validate(
                blueprint.model_dump(mode="json")
            )

            out_blueprint_json.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = out_blueprint_json.with_suffix(".json.tmp")
            try:
                tmp_out.write_text(blueprint.model_dump_json(indent=2), encoding="utf-8")
                tmp_out.replace(out_blueprint_json)
            except Exception:
                tmp_out.unlink(missing_ok=True)
                raise

        emit("complete", 1.0, "Applying superior Paskovich counterpoint...")
        return blueprint
    finally:
        if owns_work_dir:
            shutil.rmtree(resolved_work_dir, ignore_errors=True)
        else:
            shutil.rmtree(job_root, ignore_errors=True)
        _mps_cleanup()
