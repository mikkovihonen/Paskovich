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
from typing import Callable, Optional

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

    candidates = [
        Path(sys.executable).resolve().parent / "ffmpeg",
        Path(__file__).resolve().parents[4]
        / "target"
        / "dist"
        / "ffmpeg-stage"
        / "bin"
        / "ffmpeg",
    ]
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
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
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

    sources = (sources[0] * std + mean).cpu()
    return source_names, sources


def _project_guitar_piano_residual(
    other_ft: torch.Tensor,
    other_6s: torch.Tensor,
    guitar_6s: torch.Tensor,
    piano_6s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project `htdemucs_6s` guitar/piano components strictly inside `htdemucs_ft`'s `other` residual."""
    n_fft = 2048
    hop = 512
    trim_len = other_ft.shape[-1]
    win = torch.hann_window(n_fft, periodic=True)

    def _stft_2ch(wav: torch.Tensor) -> torch.Tensor:
        w = wav[..., :trim_len]
        if w.shape[-1] < trim_len:
            w = torch.nn.functional.pad(w, (0, trim_len - w.shape[-1]))
        return torch.stft(
            w,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=win,
            center=True,
            return_complex=True,
        )

    s_ft = _stft_2ch(other_ft)
    p_o = _stft_2ch(other_6s).abs().pow(3)
    p_g = _stft_2ch(guitar_6s).abs().pow(3)
    p_p = _stft_2ch(piano_6s).abs().pow(3)
    denom = (p_g + p_p + p_o).clamp_min(1e-8)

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

    guitar_out = _istft_2ch(s_ft * (p_g / denom))
    piano_out = _istft_2ch(s_ft * (p_p / denom))
    other_out = _istft_2ch(s_ft * (p_o / denom))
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


def _extract_drum_transient_peaks(drums_wav_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2.9ms-resolution percussive onset curve and local peaks from separated drums."""
    import librosa

    wav, sr = sf.read(drums_wav_path, dtype="float32")
    mono = np.mean(wav, axis=1) if wav.ndim > 1 else wav
    if sr != 44100:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=44100)
        sr = 44100
    hop = 128
    oenv = librosa.onset.onset_strength(
        y=mono.astype(np.float32),
        sr=sr,
        hop_length=hop,
        fmin=40.0,
        fmax=8000.0,
    ).astype(np.float64)
    if len(oenv) < 3 or float(np.max(oenv)) <= 1e-6:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    peaks_idx = librosa.onset.onset_detect(
        onset_envelope=oenv,
        sr=sr,
        hop_length=hop,
        backtrack=False,
        units="frames",
        delta=0.12 * float(np.percentile(oenv[oenv > 0], 85)) if np.any(oenv > 0) else 0.05,
        wait=max(1, int(round(0.06 * sr / hop))),
    )
    peak_times: list[float] = []
    peak_strengths: list[float] = []
    for k in peaks_idx:
        idx = int(k)
        if 0 < idx < len(oenv) - 1:
            y0, y1, y2 = float(oenv[idx - 1]), float(oenv[idx]), float(oenv[idx + 1])
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if denom < -1e-9 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
        else:
            delta = 0.0
        peak_times.append(((idx + delta) * hop) / float(sr))
        peak_strengths.append(float(oenv[idx]))
    return np.asarray(peak_times, dtype=np.float64), np.asarray(peak_strengths, dtype=np.float64)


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


def _track_beats_beat_this(
    norm_wav_path: Path,
    manifest: dict[str, dict[str, str]],
    *,
    drums_wav_path: Path | None = None,
) -> tuple[list[float], list[float]]:
    """Track beats & downbeats using overlap-add Beat This!, drum logit fusion, DBN, and sub-frame refinement."""
    from beat_this.inference import Audio2Frames
    from beat_this.preprocessing import load_audio

    ckpt = manifest["beat_this"]["ckpt"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tracker = None
    drum_peak_times = np.empty(0, dtype=np.float64)
    drum_peak_strengths = np.empty(0, dtype=np.float64)
    try:
        tracker = Audio2Frames(checkpoint_path=ckpt, device=device, float16=False)
        signal, sr = load_audio(str(norm_wav_path))
        mix_rms = float(np.sqrt(np.mean(np.square(signal)))) if signal.size > 0 else 0.0
        beat_logits_np, db_logits_np = _predict_beat_this_overlap_add(tracker, signal, sr)

        if drums_wav_path is not None and drums_wav_path.is_file():
            d_sig, d_sr = load_audio(str(drums_wav_path))
            drum_rms = float(np.sqrt(np.mean(np.square(d_sig)))) if d_sig.size > 0 else 0.0
            if drum_rms >= max(2.0e-3, 0.04 * mix_rms):
                d_b_log, d_db_log = _predict_beat_this_overlap_add(tracker, d_sig, d_sr)
                n_cmp = min(len(beat_logits_np), len(d_b_log))
                beat_logits_np[:n_cmp] = 0.65 * beat_logits_np[:n_cmp] + 0.35 * d_b_log[:n_cmp]
                db_logits_np[:n_cmp] = 0.65 * db_logits_np[:n_cmp] + 0.35 * d_db_log[:n_cmp]
                drum_peak_times, drum_peak_strengths = _extract_drum_transient_peaks(drums_wav_path)

        prob_b = 1.0 / (1.0 + np.exp(-np.clip(beat_logits_np, -30.0, 30.0)))
        prob_db = 1.0 / (1.0 + np.exp(-np.clip(db_logits_np, -30.0, 30.0)))
        beats_raw, downbeats_raw = _decode_beats_dbn(prob_b, prob_db)

        fps = 50.0
        n_frames = len(prob_b)
        min_drum_strength = (
            float(np.percentile(drum_peak_strengths, 30)) if len(drum_peak_strengths) > 0 else 0.0
        )
        beats_refined: list[float] = []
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
                t_ref = max(0.0, (c_idx + delta) / fps)
            else:
                t_ref = max(0.0, float(t))

            # Optional transient alignment onto crisp separated drum hit within ±14 ms
            if len(drum_peak_times) > 0:
                idx_d = int(np.searchsorted(drum_peak_times, t_ref))
                cand_idxs = [i for i in (idx_d - 1, idx_d) if 0 <= i < len(drum_peak_times)]
                if cand_idxs:
                    best_i = min(cand_idxs, key=lambda idx: abs(float(drum_peak_times[idx]) - t_ref))
                    dt_d = float(drum_peak_times[best_i]) - t_ref
                    if abs(dt_d) <= 0.014 and float(drum_peak_strengths[best_i]) >= min_drum_strength:
                        t_ref = max(0.0, t_ref + 0.65 * dt_d)
            beats_refined.append(t_ref)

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

    prev_cwd = Path.cwd()
    os.chdir(work_dir)
    try:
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
    finally:
        os.chdir(prev_cwd)

    res_obj = result[0] if isinstance(result, list) else result
    return [(float(seg.start), float(seg.end), str(seg.label)) for seg in res_obj.segments]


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
                allin1_stems_dir = stems_6_dir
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
                allin1_stems_dir = stems_6_dir

            emit("drums", 0.42, "Isolating percussion before the Maestro loses patience...")
            drum_sub_paths = _separate_drums_6s(
                stem_6_paths["drums"], job_root / "drum_stems", manifest
            )
            neural_drum_hits = _transcribe_drums_neural(stem_6_paths["drums"], manifest)

            emit("beats", 0.60, "Measuring how badly the drummer drifted...")
            beats_s, downbeats_s = _track_beats_beat_this(
                norm_wav,
                manifest,
                drums_wav_path=stem_6_paths.get("drums"),
            )
            grid, tempo_map = build_beat_grid(beats_s, downbeats_s, duration_sec)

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
                drum_raw, drum_energy = extract_drum_stems(drum_sub_paths, grid, section_spans_sec)

            tonal_paths = {k: v for k, v in stem_6_paths.items() if k != "drums"}
            from basic_pitch.inference import Model as BPModel

            bp_model = BPModel(manifest["basic_pitch"]["onnx"])
            tonal_raw, tonal_energy = extract_tonal_stems(
                tonal_paths,
                grid,
                section_spans_sec,
                bp_model,
                fcpe_pt_path=Path(manifest["fcpe"]["pt"]),
            )

            detected_key, detected_scale, harmonic_grid = extract_harmonic_grid(tonal_paths, grid)

            all_raw_stems = drum_raw + tonal_raw
            if not all_raw_stems:
                raise RuntimeError("SILENT_AUDIO: no audible rhythmic or melodic stems extracted")
            all_energy = {**drum_energy, **tonal_energy}
            sections, stems = finalize_sections_and_stems(
                all_raw_stems, all_energy, snapped_sections
            )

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
                    drum_layout=DrumLayout.CONSOLIDATED_MC707,
                    tempo_mode=TempoMode.HOST_SYNC,
                    target_bpm=grid.median_bpm,
                    target_key=detected_key,
                    target_scale=detected_scale,
                    groove_fidelity=0.90,
                    harmonic_divergence=0.65,
                    melodic_mutation=0.80,
                    discipline_mode=DisciplineMode.CONSERVATORY,
                    hardware_profile="roland_mc707_8ch",
                ),
            )

            # Validate against packaged schema resource (fallback to workspace repo schema)
            import jsonschema

            pkg_schema = resources.files("groove_analyzer").joinpath("data/song_blueprint.schema.json")
            if pkg_schema.is_file():
                schema = json.loads(pkg_schema.read_text(encoding="utf-8"))
            else:
                schema_candidate = Path(__file__).resolve().parents[4] / "schema" / "song_blueprint.schema.json"
                schema = json.loads(schema_candidate.read_text(encoding="utf-8"))
            jsonschema.Draft202012Validator(schema).validate(
                blueprint.model_dump(mode="json")
            )

            out_blueprint_json.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = out_blueprint_json.with_suffix(".json.tmp")
            tmp_out.write_text(blueprint.model_dump_json(indent=2), encoding="utf-8")
            tmp_out.replace(out_blueprint_json)

        emit("complete", 1.0, "Applying superior Paskovich counterpoint...")
        return blueprint
    finally:
        if owns_work_dir:
            shutil.rmtree(resolved_work_dir, ignore_errors=True)
        else:
            shutil.rmtree(job_root, ignore_errors=True)
        _mps_cleanup()
