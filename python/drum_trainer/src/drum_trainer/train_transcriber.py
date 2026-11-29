"""Clean-room MPL-2.0 trainer for `DrumTranscriberNet` on StemGMD (`CC-BY 4.0`) + procedural electronic kits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, fftconvolve, sosfilt
from torch.utils.data import DataLoader, Dataset

from drum_trainer.dataset import TRAIN_KITS, VAL_KITS, _read_stereo_44k, _trim_silence_tail
from drum_trainer.gmd_labels import (
    DRUM_ROLES_10,
    GmdDrumEvent,
    StemGmdLabeledSession,
    evaluate_drum_transcription_against_gmd,
    index_stemgmd_midi_pairs,
    parse_gmd_midi_events,
)
from groove_analyzer.drum_transcriber import (
    DEFAULT_ROLE_THRESHOLDS,
    DRUM_TRANSCRIBER_ROLES,
    DrumTranscriberConfig,
    DrumTranscriberNet,
    pick_drum_hits_from_probs,
    predict_frame_maps_for_model,
    save_transcriber_safetensors,
)

SR = 44100
HOP = 128

_PIECE_TO_ROLE: dict[str, str] = {
    "kick": "drum_kick",
    "snare": "drum_snare",
    "low_tom": "drum_tom_low",
    "floor_tom": "drum_tom_low",
    "mid_tom": "drum_tom_mid",
    "hi_tom": "drum_tom_hi",
    "hihat_closed": "drum_closed_hh",
    "hihat_open": "drum_open_hh",
    "ride": "drum_ride",
    "crash_left": "drum_crash",
    "crash_right": "drum_crash",
    "crash": "drum_crash",
}

_ROLE_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(DRUM_TRANSCRIBER_ROLES)}


@dataclass(frozen=True)
class _IndexedSingleHit:
    kit: str
    role: str
    wave: np.ndarray  # (2, samples)


def _select_device(preferred: Optional[str] = None) -> torch.device:
    if preferred is not None:
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _load_single_hits(
    stemgmd_root: Path, kits: Iterable[str]
) -> dict[str, dict[str, list[np.ndarray]]]:
    """Load isolated `StemGMD_single_hits/<kit>/<piece>-*.wav` pre-trimmed in RAM."""
    base = stemgmd_root / "StemGMD_single_hits"
    out: dict[str, dict[str, list[np.ndarray]]] = {}
    if not base.is_dir():
        return out
    for kit in sorted(kits):
        kit_dir = base / kit
        if not kit_dir.is_dir():
            continue
        by_role: dict[str, list[np.ndarray]] = {}
        for wav_path in sorted(kit_dir.glob("*.wav")):
            prefix = wav_path.stem.split("-")[0]
            role = _PIECE_TO_ROLE.get(prefix)
            if role is None:
                continue
            arr = _trim_silence_tail(_read_stereo_44k(wav_path), thresh=2e-4)
            pk = float(np.max(np.abs(arr)))
            if pk > 1e-5:
                by_role.setdefault(role, []).append((arr / pk).astype(np.float32))
        if by_role:
            out[kit] = by_role
    return out


def _synth_electronic_hit(role: str, vel: float, rng: random.Random) -> np.ndarray:
    """Synthesize clean CC0 808/909/modern electronic drum one-shot `(2, N)` at 44.1 kHz."""
    np_rng = np.random.default_rng(rng.randrange(0, 2**31 - 1))
    if role == "drum_kick":
        n = int(0.45 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        f0 = rng.uniform(44.0, 62.0)
        f_sweep = f0 + rng.uniform(80.0, 170.0) * np.exp(-t * rng.uniform(28.0, 52.0))
        phase = 2.0 * np.pi * np.cumsum(f_sweep) / SR
        body = np.sin(phase) * np.exp(-t * rng.uniform(5.0, 11.0))
        click = np_rng.standard_normal(n).astype(np.float32) * np.exp(-t * 280.0) * 0.35
        mono = np.tanh((body + click) * (1.2 + 0.8 * vel)).astype(np.float32)
        return np.stack([mono, mono], axis=0)

    if role == "drum_snare":
        n = int(0.30 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        ft = rng.uniform(165.0, 230.0)
        body = np.sin(2.0 * np.pi * (ft + 90.0 * np.exp(-t * 50.0)) * t) * np.exp(-t * 18.0)
        noise = np_rng.standard_normal(n).astype(np.float32)
        sos = butter(2, [900.0, 8500.0], btype="bandpass", fs=SR, output="sos")
        wires = sosfilt(sos, noise).astype(np.float32) * np.exp(-t * rng.uniform(12.0, 22.0))
        mono = (0.55 * body + 0.65 * wires) * (0.45 + 0.55 * vel)
        s = np.stack([mono, mono], axis=0)
        pk = float(np.max(np.abs(s)))
        return (s / max(pk, 1e-6)).astype(np.float32)

    if role == "drum_clap":
        # Authentic multi-burst TR-808/909/modern handclap (3-5 crisp staggered pre-bursts + tail)
        n = int(0.32 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        n_bursts = rng.choice([3, 4])
        env = np.zeros(n, dtype=np.float32)
        delay_acc = 0.0
        for b_i in range(n_bursts):
            s0 = int(delay_acc * SR)
            decay = 190.0 if b_i < n_bursts - 1 else rng.uniform(18.0, 32.0)
            if s0 < n:
                tt = np.arange(n - s0, dtype=np.float32) / SR
                env[s0:] += (0.85 if b_i < n_bursts - 1 else 1.0) * np.exp(-tt * decay)
            delay_acc += rng.uniform(0.0085, 0.0135)
        raw_l = np_rng.standard_normal(n).astype(np.float32)
        raw_r = 0.72 * raw_l + 0.28 * np_rng.standard_normal(n).astype(np.float32)
        sos = butter(3, [rng.uniform(800.0, 1100.0), rng.uniform(2800.0, 4600.0)], btype="bandpass", fs=SR, output="sos")
        cl_l = sosfilt(sos, raw_l * env).astype(np.float32)
        cl_r = sosfilt(sos, raw_r * env).astype(np.float32)
        s = np.stack([cl_l, cl_r], axis=0)
        pk = float(np.max(np.abs(s)))
        return (s / max(pk, 1e-6) * (0.55 + 0.45 * vel)).astype(np.float32)

    if role in ("drum_closed_hh", "drum_open_hh"):
        dur = 0.09 if role == "drum_closed_hh" else rng.uniform(0.35, 0.75)
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        # 808-style 6 inharmonic square metallic bank + crisp noise
        freqs = np.array([205.3, 304.4, 369.6, 522.7, 540.0, 800.0], dtype=np.float32) * rng.uniform(0.92, 1.10)
        metal = np.zeros(n, dtype=np.float32)
        for f in freqs:
            metal += np.sign(np.sin(2.0 * np.pi * f * t))
        metal = metal / 6.0 + 0.45 * np_rng.standard_normal(n).astype(np.float32)
        sos = butter(3, rng.uniform(5200.0, 7400.0), btype="highpass", fs=SR, output="sos")
        decay = rng.uniform(32.0, 58.0) if role == "drum_closed_hh" else rng.uniform(3.5, 6.5)
        hh = sosfilt(sos, metal).astype(np.float32) * np.exp(-t * decay)
        pan = rng.uniform(-0.2, 0.2)
        s = np.stack([hh * (1.0 - pan), hh * (1.0 + pan)], axis=0)
        pk = float(np.max(np.abs(s)))
        return (s / max(pk, 1e-6) * (0.4 + 0.6 * vel)).astype(np.float32)

    if role in ("drum_tom_low", "drum_tom_mid", "drum_tom_hi"):
        f_ranges = {
            "drum_tom_low": (68.0, 96.0),
            "drum_tom_mid": (108.0, 145.0),
            "drum_tom_hi": (158.0, 225.0),
        }
        lo_f, hi_f = f_ranges[role]
        n = int(0.42 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        f0 = rng.uniform(lo_f, hi_f)
        f_sweep = f0 * (1.0 + 0.55 * np.exp(-t * 32.0))
        ph = 2.0 * np.pi * np.cumsum(f_sweep) / SR
        mono = (np.sin(ph) + 0.25 * np.sin(2.0 * ph)) * np.exp(-t * rng.uniform(7.5, 13.0))
        mono += 0.12 * np_rng.standard_normal(n).astype(np.float32) * np.exp(-t * 140.0)
        pan = rng.uniform(-0.35, 0.35)
        s = np.stack([mono * (1.0 - pan), mono * (1.0 + pan)], axis=0)
        pk = float(np.max(np.abs(s)))
        return (s / max(pk, 1e-6) * (0.45 + 0.55 * vel)).astype(np.float32)

    # drum_crash or drum_ride
    is_crash = role == "drum_crash"
    dur = rng.uniform(0.9, 1.5) if is_crash else rng.uniform(0.45, 0.85)
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    noise_l = np_rng.standard_normal(n).astype(np.float32)
    noise_r = np_rng.standard_normal(n).astype(np.float32) * (0.55 if is_crash else 0.85) + noise_l * (0.45 if is_crash else 0.15)
    if is_crash:
        sos = butter(3, [2200.0, 16500.0], btype="bandpass", fs=SR, output="sos")
        decay = rng.uniform(2.0, 3.8)
    else:
        bell_f = rng.uniform(2600.0, 4200.0)
        ping = (
            np.sin(2.0 * np.pi * bell_f * t)
            + 0.65 * np.sin(2.0 * np.pi * bell_f * 1.49 * t)
        ).astype(np.float32) * np.exp(-t * 12.0)
        noise_l = noise_l * 0.6 + ping * 0.9
        noise_r = noise_r * 0.6 + ping * 0.9
        sos = butter(3, [2500.0, 15500.0], btype="bandpass", fs=SR, output="sos")
        decay = rng.uniform(4.0, 7.0)
    cl = sosfilt(sos, noise_l).astype(np.float32) * np.exp(-t * decay)
    cr = sosfilt(sos, noise_r).astype(np.float32) * np.exp(-t * decay)
    s = np.stack([cl, cr], axis=0)
    pk = float(np.max(np.abs(s)))
    return (s / max(pk, 1e-6) * (0.45 + 0.55 * vel)).astype(np.float32)


def _synth_tonal_bleed_distractor(n_samples: int, rng: random.Random) -> np.ndarray:
    """Synthesize clean transient tonal leakage (bass/guitar/synth stabs) without drum hits."""
    buf = np.zeros((2, n_samples), dtype=np.float32)
    n_notes = rng.randint(4, 14)
    for _ in range(n_notes):
        s0 = rng.randint(0, max(0, n_samples - int(0.12 * SR)))
        midi = rng.choice([33, 36, 40, 45, 52, 57, 60, 64, 67, 72])
        f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        dur = min(n_samples - s0, int(rng.uniform(0.08, 0.35) * SR))
        t = np.arange(dur, dtype=np.float32) / SR
        env = np.minimum(1.0, t / 0.008) * np.exp(-t * rng.uniform(6.0, 14.0))
        wave = (
            np.sin(2.0 * np.pi * f0 * t)
            + 0.45 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        ).astype(np.float32) * env * rng.uniform(0.25, 0.8)
        pan = rng.uniform(-0.35, 0.35)
        buf[0, s0 : s0 + dur] += wave * (1.0 - pan)
        buf[1, s0 : s0 + dur] += wave * (1.0 + pan)
    pk = float(np.max(np.abs(buf)))
    return (buf / max(pk, 1e-6)).astype(np.float32)


def _build_frame_targets(
    events: list[tuple[str, float, float, float]],  # (role, t_rel_sec, vel_0_1, dur_sec)
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode `(onset_target, vel_target, vel_mask, sustain_target)` at `hop=128`."""
    n_roles = len(DRUM_TRANSCRIBER_ROLES)
    onset_tgt = np.zeros((n_roles, n_frames), dtype=np.float32)
    vel_tgt = np.zeros((n_roles, n_frames), dtype=np.float32)
    vel_mask = np.zeros((n_roles, n_frames), dtype=np.float32)
    sust_tgt = np.zeros((n_roles, n_frames), dtype=np.float32)

    sigma = 0.85
    for role, t_sec, vel, dur_sec in events:
        r_idx = _ROLE_TO_IDX.get(role)
        if r_idx is None or t_sec < 0.0:
            continue
        f_exact = t_sec * SR / HOP
        f_center = int(round(f_exact))
        if f_center < 0 or f_center >= n_frames:
            continue

        for df in range(-2, 3):
            f_i = f_center + df
            if 0 <= f_i < n_frames:
                g = math.exp(-0.5 * ((f_i - f_exact) / sigma) ** 2)
                if g > onset_tgt[r_idx, f_i]:
                    onset_tgt[r_idx, f_i] = g
                if abs(df) <= 1:
                    vel_mask[r_idx, f_i] = 1.0
                    vel_tgt[r_idx, f_i] = max(vel_tgt[r_idx, f_i], float(np.clip(vel, 0.05, 1.0)))

        # Acoustic sustain span
        if role in ("drum_open_hh", "drum_crash", "drum_ride"):
            f_end = min(n_frames, f_center + max(10, int(round(dur_sec * SR / HOP))))
            sust_tgt[r_idx, f_center:f_end] = 1.0
        elif role == "drum_closed_hh":
            f_end = min(n_frames, f_center + 8)  # ~23 ms crisp closed tick
            sust_tgt[r_idx, f_center:f_end] = 1.0
        else:
            f_end = min(n_frames, f_center + 14)
            sust_tgt[r_idx, f_center:f_end] = 1.0

    return onset_tgt, vel_tgt, vel_mask, sust_tgt


class DrumTranscriptionDataset(Dataset):
    """Mixed real StemGMD + single-hit groove + procedural electronic drum transcription dataset."""

    def __init__(
        self,
        sessions: list[StemGmdLabeledSession],
        single_hits_by_kit: dict[str, dict[str, list[np.ndarray]]],
        *,
        samples_per_epoch: int,
        chunk_frames: int = 1720,
        seed: int = 42,
        include_electronic_clap: bool = True,
    ) -> None:
        self.sessions = list(sessions)
        self.single_hits = dict(single_hits_by_kit)
        self.hit_kits = sorted(self.single_hits.keys())
        self.samples_per_epoch = samples_per_epoch
        self.chunk_frames = chunk_frames
        self.chunk_samples = (chunk_frames - 1) * HOP
        self.seed = seed
        self.include_electronic_clap = include_electronic_clap

        # Pre-parse all session MIDI events + compute per-role rare-hit anchor times once into RAM
        self._sess_events: list[list[GmdDrumEvent]] = []
        self._sess_dur: list[float] = []
        self._role_anchors: dict[str, list[tuple[int, float]]] = {
            r: []
            for r in (
                "drum_tom_low",
                "drum_tom_mid",
                "drum_tom_hi",
                "drum_crash",
                "drum_ride",
                "drum_open_hh",
            )
        }

        for idx, sess in enumerate(self.sessions):
            evs = parse_gmd_midi_events(sess.midi_path)
            self._sess_events.append(evs)
            ref_path = sess.stems.get("kick") or next(iter(sess.stems.values()))
            info = sf.info(ref_path)
            self._sess_dur.append(float(info.frames) / SR)
            for e in evs:
                if e.role in self._role_anchors:
                    self._role_anchors[e.role].append((idx, e.time_sec))
        self._populated_rare_roles = [r for r, pts in self._role_anchors.items() if pts]

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _render_real_session_crop(
        self, rng: random.Random
    ) -> tuple[np.ndarray, list[tuple[str, float, float, float]]]:
        chunk_sec = self.chunk_samples / SR
        if self._populated_rare_roles and rng.random() < 0.65:
            # Balance rare acoustic classes (especially mid/low/hi toms & crash) evenly across crops
            chosen_role = rng.choice(self._populated_rare_roles)
            s_idx, anchor = rng.choice(self._role_anchors[chosen_role])
            max_start = max(0.0, self._sess_dur[s_idx] - chunk_sec)
            start_s = float(np.clip(anchor - rng.uniform(0.3, chunk_sec - 0.5), 0.0, max_start))
        else:
            s_idx = rng.randrange(0, len(self.sessions))
            max_start = max(0.0, self._sess_dur[s_idx] - chunk_sec)
            # Include exact t=0.0 start often so downbeat t=0 hits generalize cleanly
            start_s = 0.0 if rng.random() < 0.20 else rng.uniform(0.0, max_start)

        sess = self.sessions[s_idx]
        evs = self._sess_events[s_idx]
        s0 = int(round(start_s * SR))
        frames_req = self.chunk_samples

        # Randomize individual stem gains & occasional stem-subset dropout cleanly
        active_roles: set[str] = set()
        mix = np.zeros((2, frames_req), dtype=np.float32)
        drop_piece = (
            rng.choice(["ride", "hihat_open", "none", "none", "none"])
            if rng.random() < 0.25
            else "none"
        )
        hihat_closed_wav: Optional[np.ndarray] = None
        hihat_open_wav: Optional[np.ndarray] = None

        for piece_name, wav_path in sorted(sess.stems.items()):
            if piece_name == drop_piece:
                continue
            role = _PIECE_TO_ROLE.get(piece_name)
            if role is None:
                continue
            arr, _ = sf.read(wav_path, start=s0, frames=frames_req, dtype="float32")
            if arr.size == 0:
                continue
            if arr.ndim == 1:
                arr = np.stack([arr, arr], axis=1)
            elif arr.shape[1] > 2:
                arr = arr[:, :2]
            seg = arr.T
            if seg.shape[1] < frames_req:
                seg = np.pad(seg, ((0, 0), (0, frames_req - seg.shape[1])))
            gain = 10.0 ** (rng.uniform(-4.5, 4.5) / 20.0)
            seg = seg * gain
            if piece_name == "hihat_closed":
                hihat_closed_wav = seg
            elif piece_name == "hihat_open":
                hihat_open_wav = seg
            mix += seg
            active_roles.add(role)

        # Infer true acoustic sustain durations for open hihat/crash/ride using closed-hh chokes
        in_win = [
            e
            for e in evs
            if start_s <= e.time_sec < start_s + chunk_sec - 0.02 and e.role in active_roles
        ]
        closed_ts = sorted(e.time_sec - start_s for e in in_win if e.role == "drum_closed_hh")
        labels: list[tuple[str, float, float, float]] = []
        for e in in_win:
            t_rel = e.time_sec - start_s
            vel = float(e.velocity) / 127.0
            dur = e.duration_sec
            if e.role == "drum_open_hh":
                dur = 0.55
                for ct in closed_ts:
                    if ct > t_rel + 0.015:
                        dur = max(0.05, ct - t_rel)
                        break
                if hihat_open_wav is not None and hihat_closed_wav is not None:
                    # Measure tail above threshold
                    s_hit = int(t_rel * SR)
                    tail = np.max(np.abs(hihat_open_wav[:, s_hit : min(frames_req, s_hit + int(0.8 * SR))]), axis=0)
                    pk = float(np.max(tail)) if len(tail) > 0 else 0.0
                    if pk > 1e-4:
                        above = np.where(tail >= 0.08 * pk)[0]
                        if len(above) > 0:
                            dur = max(0.06, min(dur, float(above[-1]) / SR))
            elif e.role in ("drum_crash", "drum_ride"):
                dur = 0.85 if e.role == "drum_crash" else 0.45
            labels.append((e.role, t_rel, vel, dur))

        return mix, labels

    def _render_synthetic_groove(
        self, rng: random.Random, *, electronic: bool
    ) -> tuple[np.ndarray, list[tuple[str, float, float, float]]]:
        n_samp = self.chunk_samples
        chunk_sec = n_samp / SR
        mix = np.zeros((2, n_samp), dtype=np.float32)

        kit_bank = None
        if not electronic and self.hit_kits:
            kit_bank = self.single_hits[rng.choice(self.hit_kits)]

        bpm = rng.uniform(76.0, 168.0)
        step_sec = (60.0 / bpm) / 4.0  # 16th-note grid
        n_steps = int(chunk_sec / step_sec)
        human_jitter = 0.012 if not electronic else 0.004

        open_hh_layer = np.zeros((2, n_samp), dtype=np.float32)
        labels: list[tuple[str, float, float, float]] = []
        active_open_start: Optional[float] = None

        # Choose stylistic role palette per groove (with guaranteed balanced rare classes!)
        use_clap = electronic or (self.include_electronic_clap and rng.random() < 0.25)
        use_toms = rng.random() < 0.70
        use_ride = rng.random() < 0.50
        use_crash = rng.random() < 0.55

        for step in range(n_steps):
            base_t = step * step_sec
            if base_t >= chunk_sec - 0.05:
                break
            t_hit = max(0.0, base_t + (0.0 if step == 0 and rng.random() < 0.4 else rng.uniform(-human_jitter, human_jitter)))
            if t_hit >= chunk_sec - 0.04:
                continue

            beat_slot = step % 16
            step_roles: list[tuple[str, float]] = []

            if beat_slot in (0, 8) or (beat_slot in (3, 6, 10, 14) and rng.random() < 0.28):
                step_roles.append(("drum_kick", rng.uniform(0.55, 1.0)))

            if beat_slot in (4, 12):
                if use_clap and rng.random() < 0.65:
                    step_roles.append(("drum_clap", rng.uniform(0.65, 1.0)))
                    if rng.random() < 0.35:
                        step_roles.append(("drum_snare", rng.uniform(0.55, 0.90)))
                else:
                    step_roles.append(("drum_snare", rng.uniform(0.60, 1.0)))
            elif beat_slot % 2 == 1 and rng.random() < 0.16:
                # Realistic ghost snare note!
                step_roles.append(("drum_snare", rng.uniform(0.14, 0.42)))

            if use_crash and step in (0, 16, 32) and rng.random() < 0.55:
                step_roles.append(("drum_crash", rng.uniform(0.65, 1.0)))
            elif step % 2 == 0 or rng.random() < 0.35:
                r_hat = rng.random()
                if use_ride and r_hat < 0.34:
                    step_roles.append(("drum_ride", rng.uniform(0.35, 0.92)))
                elif r_hat < 0.54:
                    step_roles.append(("drum_open_hh", rng.uniform(0.45, 0.95)))
                else:
                    step_roles.append(("drum_closed_hh", rng.uniform(0.25, 0.92)))

            # Rapid tom fills and melodic tom grooves across all 3 toms (avoid simultaneous kick masking)
            has_kick = any(r == "drum_kick" for r, _ in step_roles)
            if use_toms and not has_kick and (beat_slot >= 11 or rng.random() < 0.22):
                tom_role = rng.choice(["drum_tom_low", "drum_tom_mid", "drum_tom_hi"])
                step_roles.append((tom_role, rng.uniform(0.45, 0.96)))

            for role, vel in step_roles:
                t_j = max(0.0, min(chunk_sec - 0.04, t_hit + rng.uniform(-0.002, 0.002)))
                if electronic or (kit_bank is None) or (role not in kit_bank):
                    wav = _synth_electronic_hit(role, vel, rng)
                else:
                    wav = rng.choice(kit_bank[role]).copy()
                    # Subtle pitch/rate variation on isolated toms teaches relative kit bands across VAL_KITS
                    if role in ("drum_tom_low", "drum_tom_mid", "drum_tom_hi") and wav.shape[1] > 1024 and rng.random() < 0.50:
                        rate = rng.uniform(0.92, 1.09)
                        n_new = max(512, int(round(wav.shape[1] / rate)))
                        old_x = np.linspace(0.0, 1.0, wav.shape[1], dtype=np.float32)
                        new_x = np.linspace(0.0, 1.0, n_new, dtype=np.float32)
                        wav = np.stack(
                            [np.interp(new_x, old_x, wav[0]), np.interp(new_x, old_x, wav[1])],
                            axis=0,
                        ).astype(np.float32)
                    # Acoustic dynamic scaling matching soft ghost hits vs strong accents
                    wav = wav * (0.20 + 0.85 * (vel ** 1.35))
                    if rng.random() < 0.25:
                        wav = wav[:, : max(1024, int(wav.shape[1] * rng.uniform(0.6, 1.0)))]

                s0 = int(round(t_j * SR))
                avail = min(wav.shape[1], n_samp - s0)
                if avail < 64:
                    continue

                if role == "drum_open_hh":
                    open_hh_layer[:, s0 : s0 + avail] += wav[:, :avail]
                    active_open_start = t_j
                    dur = min(0.75, avail / SR)
                    labels.append((role, t_j, vel, dur))
                elif role == "drum_closed_hh":
                    if active_open_start is not None and s0 > int(active_open_start * SR):
                        # Acoustically choke open hi-hat ringing layer right when closed hi-hat strikes!
                        fade_n = min(176, n_samp - s0)
                        open_hh_layer[:, s0 : s0 + fade_n] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
                        open_hh_layer[:, s0 + fade_n :] = 0.0
                        # Clamp prior open_hh label duration cleanly
                        for li in range(len(labels) - 1, -1, -1):
                            if labels[li][0] == "drum_open_hh":
                                lr, lt, lv, ldur = labels[li]
                                labels[li] = (lr, lt, lv, min(ldur, max(0.04, t_j - lt)))
                                break
                        active_open_start = None
                    mix[:, s0 : s0 + avail] += wav[:, :avail]
                    labels.append((role, t_j, vel, 0.035))
                else:
                    mix[:, s0 : s0 + avail] += wav[:, :avail]
                    dur = min(0.85 if role == "drum_crash" else 0.40, avail / SR)
                    labels.append((role, t_j, vel, dur))

        mix += open_hh_layer
        return mix, labels

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed * 100003 + idx)
        p = rng.random()
        if self.sessions and p < 0.62:
            mix, labels = self._render_real_session_crop(rng)
        elif self.hit_kits and p < 0.82:
            mix, labels = self._render_synthetic_groove(rng, electronic=False)
        else:
            mix, labels = self._render_synthetic_groove(rng, electronic=True)

        # Optional tonal htdemucs_ft leakage bleed (12-28 dB SNR) with zero drum labels
        if rng.random() < 0.30:
            bleed = _synth_tonal_bleed_distractor(self.chunk_samples, rng)
            mix_rms = max(1e-4, float(np.sqrt(np.mean(mix * mix))))
            snr_db = rng.uniform(12.0, 26.0)
            bleed_rms = max(1e-4, float(np.sqrt(np.mean(bleed * bleed))))
            mix = mix + bleed * ((mix_rms / (10.0 ** (snr_db / 20.0))) / bleed_rms)

        # Normalize RMS into [0.06..0.24] matching `DrumTranscriber` inference normalization
        nz_rms = max(1e-4, float(np.sqrt(np.mean(mix * mix))))
        target_rms = rng.uniform(0.08, 0.22)
        gain = min(0.95 / max(1e-5, float(np.max(np.abs(mix)))), target_rms / nz_rms)
        mix = np.tanh(mix * gain * rng.uniform(0.85, 1.18)) if rng.random() < 0.20 else (mix * gain)
        mix = np.clip(mix, -1.0, 1.0).astype(np.float32)

        onset_t, vel_t, vel_m, sust_t = _build_frame_targets(labels, self.chunk_frames)
        return (
            torch.from_numpy(mix),
            torch.from_numpy(onset_t),
            torch.from_numpy(vel_t),
            torch.from_numpy(vel_m),
            torch.from_numpy(sust_t),
        )


def _transcriber_loss(
    onset_logits: Tensor,
    vel_pred: Tensor,
    sustain_logits: Tensor,
    onset_t: Tensor,
    vel_t: Tensor,
    vel_m: Tensor,
    sust_t: Tensor,
    pos_weights: Tensor,
) -> tuple[Tensor, dict[str, float]]:
    """Focal BCE (gamma=1.0) + Soft-Dice onset loss, onset-masked velocity L1, and sustain BCE."""
    probs = torch.sigmoid(onset_logits)
    bce = F.binary_cross_entropy_with_logits(onset_logits, onset_t, reduction="none")
    pt = torch.where(onset_t >= 0.5, probs, 1.0 - probs)
    focal_w = (1.0 - pt).clamp_min(1e-4)
    role_w = torch.where(onset_t >= 0.25, pos_weights.view(1, -1, 1), 1.0)
    onset_bce = (bce * focal_w * role_w).mean() * 4.5

    # Per-role Soft Dice sharpens rare-class F1 directly without peak blurring
    bin_t = (onset_t >= 0.65).to(dtype=probs.dtype)
    inter = (probs * bin_t).sum(dim=(0, 2))
    denom = probs.sum(dim=(0, 2)) + bin_t.sum(dim=(0, 2)) + 1e-4
    present = (bin_t.sum(dim=(0, 2)) > 0).to(dtype=probs.dtype)
    dice_per_role = 1.0 - (2.0 * inter + 1e-4) / denom
    onset_dice = (dice_per_role * present).sum() / present.sum().clamp_min(1.0)

    vel_cnt = vel_m.sum().clamp_min(1.0)
    vel_loss = (F.smooth_l1_loss(vel_pred, vel_t, beta=0.06, reduction="none") * vel_m).sum() / vel_cnt
    sust_loss = F.binary_cross_entropy_with_logits(sustain_logits, sust_t)

    total = onset_bce + 0.85 * onset_dice + 2.2 * vel_loss + 0.40 * sust_loss
    return total, {
        "bce": float(onset_bce.detach()),
        "dice": float(onset_dice.detach()),
        "vel": float(vel_loss.detach()),
        "sust": float(sust_loss.detach()),
    }


def _select_stratified_sessions(
    sessions: list[StemGmdLabeledSession], max_count: int
) -> list[StemGmdLabeledSession]:
    """Deterministically prioritize sessions containing rare toms/cymbals alongside standard grooves."""
    if len(sessions) <= max_count:
        return list(sessions)
    priority_roles = (
        "drum_tom_mid",
        "drum_crash",
        "drum_tom_low",
        "drum_tom_hi",
        "drum_ride",
        "drum_open_hh",
    )
    picked_idx: list[int] = []
    seen: set[int] = set()
    by_role: dict[str, list[int]] = {r: [] for r in priority_roles}
    for idx, sess in enumerate(sessions):
        roles_present = {e.role for e in parse_gmd_midi_events(sess.midi_path, max_duration_sec=20.0)}
        for r in priority_roles:
            if r in roles_present:
                by_role[r].append(idx)

    # Round-robin across rare-role buckets up to ~70% of budget, then fill evenly across sessions
    quota = max(1, (max_count * 7) // 10)
    round_pos = 0
    while len(picked_idx) < quota:
        progressed = False
        for r in priority_roles:
            bucket = by_role[r]
            for cand in bucket[round_pos:]:
                if cand not in seen:
                    seen.add(cand)
                    picked_idx.append(cand)
                    progressed = True
                    break
            if len(picked_idx) >= quota:
                break
        round_pos += 1
        if not progressed:
            break

    stride = max(1, len(sessions) // max(1, max_count - len(picked_idx)))
    for idx in range(0, len(sessions), stride):
        if len(picked_idx) >= max_count:
            break
        if idx not in seen:
            seen.add(idx)
            picked_idx.append(idx)
    for idx in range(len(sessions)):
        if len(picked_idx) >= max_count:
            break
        if idx not in seen:
            seen.add(idx)
            picked_idx.append(idx)
    return [sessions[i] for i in picked_idx]


def _evaluate_sessions_batched(
    model: DrumTranscriberNet,
    sessions: list[StemGmdLabeledSession],
    device: torch.device,
    *,
    thresholds: Optional[dict[str, float]] = None,
    max_sessions: Optional[int] = None,
    max_duration_sec: float = 20.0,
    ignore_roles: Iterable[str] = ("drum_clap",),
) -> dict[str, object]:
    """Run stitched evaluation across multi-stem StemGMD sessions vs GMD MIDI."""
    cfg = model.config
    if thresholds is not None:
        cfg = DrumTranscriberConfig(
            **{**cfg.__dict__, "thresholds": dict(thresholds)}
        )

    sel = (
        _select_stratified_sessions(sessions, max_sessions)
        if max_sessions is not None
        else sessions
    )
    all_gt: list[GmdDrumEvent] = []
    pred_agg: dict[str, list[tuple[float, int]]] = {}
    time_off = 0.0
    model.eval()
    n_req = int(max_duration_sec * SR)

    with torch.no_grad():
        for sess in sel:
            gt_evs = parse_gmd_midi_events(sess.midi_path, max_duration_sec=max_duration_sec)
            mix = np.zeros((2, n_req), dtype=np.float32)
            actual_len = n_req
            for wav_p in sess.stems.values():
                arr, _ = sf.read(wav_p, start=0, frames=n_req, dtype="float32")
                if arr.ndim == 1:
                    arr = np.stack([arr, arr], axis=1)
                elif arr.shape[1] > 2:
                    arr = arr[:, :2]
                seg = arr.T
                actual_len = min(actual_len, seg.shape[1]) if actual_len == n_req else actual_len
                if seg.shape[1] < n_req:
                    seg = np.pad(seg, ((0, 0), (0, n_req - seg.shape[1])))
                mix += seg
            pk = float(np.max(np.abs(mix)))
            if pk < 1e-6:
                continue
            mix_t = torch.from_numpy((mix * (0.85 / pk)).astype(np.float32))
            onset_p, vel_p, sust_p, _gain_comp = predict_frame_maps_for_model(model, mix_t, device)
            hits = pick_drum_hits_from_probs(
                onset_p,
                vel_p,
                sust_p,
                cfg,
            )
            for ev in gt_evs:
                all_gt.append(
                    GmdDrumEvent(
                        ev.time_sec + time_off, ev.role, ev.velocity, ev.duration_sec, ev.midi_note
                    )
                )
            for role, r_hits in hits.items():
                for h in r_hits:
                    pred_agg.setdefault(role, []).append((h.time_sec + time_off, h.velocity))
            time_off += max_duration_sec + 1.0

    return evaluate_drum_transcription_against_gmd(
        all_gt, pred_agg, tolerance_sec=0.050, ignore_roles=ignore_roles
    )


def _evaluate_synthetic_val_kits_10role(
    model: DrumTranscriberNet,
    val_hit_kits: dict[str, dict[str, list[np.ndarray]]],
    device: torch.device,
    *,
    thresholds: Optional[dict[str, float]] = None,
    n_clips: int = 24,
) -> dict[str, object]:
    """Blind 10-role evaluation on held-out `VAL_KITS` single hits + procedural electronic claps."""
    if not val_hit_kits:
        return {}
    cfg = model.config
    if thresholds is not None:
        cfg = DrumTranscriberConfig(**{**cfg.__dict__, "thresholds": dict(thresholds)})
    ds = DrumTranscriptionDataset(
        sessions=[],
        single_hits_by_kit=val_hit_kits,
        samples_per_epoch=n_clips,
        chunk_frames=cfg.chunk_frames,
        seed=88421,
        include_electronic_clap=True,
    )
    all_gt: list[GmdDrumEvent] = []
    pred_agg: dict[str, list[tuple[float, int]]] = {}
    t_off = 0.0
    for idx in range(len(ds)):
        sub_rng = random.Random(ds.seed * 100003 + idx)
        is_el = (idx % 4) == 0
        wav_arr, raw_labels = ds._render_synthetic_groove(sub_rng, electronic=is_el)
        if (idx % 3) == 1:
            bleed = _synth_tonal_bleed_distractor(ds.chunk_samples, sub_rng)
            mix_rms = max(1e-4, float(np.sqrt(np.mean(wav_arr * wav_arr))))
            b_rms = max(1e-4, float(np.sqrt(np.mean(bleed * bleed))))
            wav_arr = wav_arr + bleed * ((mix_rms / (10.0 ** (16.0 / 20.0))) / b_rms)
        op, vp, sp, _gc = predict_frame_maps_for_model(model, torch.from_numpy(wav_arr), device)
        hits = pick_drum_hits_from_probs(op, vp, sp, cfg)
        for role, t_rel, vel, _ in raw_labels:
            all_gt.append(GmdDrumEvent(t_rel + t_off, role, int(round(vel * 127)), 0.1, 36))
        for role, r_hits in hits.items():
            for h in r_hits:
                pred_agg.setdefault(role, []).append((h.time_sec + t_off, h.velocity))
        t_off += ds.chunk_samples / SR + 1.0
    rep = evaluate_drum_transcription_against_gmd(all_gt, pred_agg, tolerance_sec=0.050)
    return {
        "weighted_f1": rep["weighted_f1"],
        "macro_f1": rep["macro_f1"],
        "per_role": {
            r: {"f1": m.f1, "prec": m.precision, "rec": m.recall, "mae_ms": m.mean_abs_timing_ms, "vel_r": m.velocity_pearson_r, "gt": m.gt_count, "pred": m.pred_count}
            for r, m in rep["per_role"].items()  # type: ignore[union-attr]
        },
    }


def _calibrate_thresholds_on_dev(
    model: DrumTranscriberNet,
    dev_sessions: list[StemGmdLabeledSession],
    dev_hit_kits: dict[str, dict[str, list[np.ndarray]]],
    device: torch.device,
) -> dict[str, float]:
    """Grid-search per-role detection thresholds on held-out `TRAIN_KITS` dev subset (zero VAL leak)."""
    best = dict(DEFAULT_ROLE_THRESHOLDS)
    # Build synthetic rare-tom/crash/clap dev clips + real dev sessions so even rare roles calibrate cleanly
    rng = random.Random(991)
    syn_ds = DrumTranscriptionDataset(
        sessions=[],
        single_hits_by_kit=dev_hit_kits,
        samples_per_epoch=24,
        chunk_frames=model.config.chunk_frames,
        seed=7777,
        include_electronic_clap=True,
    )
    # Collect predicted maps on 16 dev sessions + 24 synthetic rare/clap clips
    all_gt_by_role: dict[str, list[tuple[float, int]]] = {}
    pred_maps: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, float]] = []
    time_off = 0.0
    model.eval()

    with torch.no_grad():
        for i in range(len(syn_ds)):
            mix, _, _, _, _ = syn_ds[i]
            # Extract exact ground truth from _render_synthetic_groove directly
            sub_rng = random.Random(syn_ds.seed * 100003 + i)
            is_el = sub_rng.random() >= 0.72
            wav_arr, raw_labels = syn_ds._render_synthetic_groove(sub_rng, electronic=is_el)
            op, vp, sp, gc = predict_frame_maps_for_model(model, torch.from_numpy(wav_arr), device)
            pred_maps.append((time_off, op, vp, sp, gc))
            for role, t_rel, vel, _ in raw_labels:
                all_gt_by_role.setdefault(role, []).append((t_rel + time_off, int(round(vel * 127))))
            time_off += syn_ds.chunk_samples / SR + 1.0

        n_req = int(18.0 * SR)
        for sess in _select_stratified_sessions(dev_sessions, 40):
            gt_evs = parse_gmd_midi_events(sess.midi_path, max_duration_sec=18.0)
            mix = np.zeros((2, n_req), dtype=np.float32)
            for wav_p in sess.stems.values():
                arr, _ = sf.read(wav_p, start=0, frames=n_req, dtype="float32")
                if arr.ndim == 1:
                    arr = np.stack([arr, arr], axis=1)
                elif arr.shape[1] > 2:
                    arr = arr[:, :2]
                seg = arr.T
                if seg.shape[1] < n_req:
                    seg = np.pad(seg, ((0, 0), (0, n_req - seg.shape[1])))
                mix += seg
            pk = float(np.max(np.abs(mix)))
            if pk < 1e-6:
                continue
            mix_t = torch.from_numpy((mix * (0.85 / pk)).astype(np.float32))
            op, vp, sp, gc = predict_frame_maps_for_model(model, mix_t, device)
            pred_maps.append((time_off, op, vp, sp, gc))
            for ev in gt_evs:
                all_gt_by_role.setdefault(ev.role, []).append((ev.time_sec + time_off, ev.velocity))
            time_off += 19.0

    # Sweep threshold independently per role high-to-low (highest margin wins exact F1 ties)
    flat_gt: list[GmdDrumEvent] = []
    for role, ev_l in sorted(all_gt_by_role.items()):
        for t_s, v in ev_l:
            flat_gt.append(GmdDrumEvent(t_s, role, v, 0.1, 36))

    for role in DRUM_TRANSCRIBER_ROLES:
        if role not in all_gt_by_role:
            continue
        best_th = DEFAULT_ROLE_THRESHOLDS[role]
        best_score = -1.0
        for th in (0.64, 0.56, 0.48, 0.42, 0.36, 0.30, 0.24, 0.18):
            cand_cfg = DrumTranscriberConfig(
                **{**model.config.__dict__, "thresholds": {**best, role: th}}
            )
            preds: dict[str, list[tuple[float, int]]] = {}
            for t_off, op, vp, sp, _gc in pred_maps:
                hits = pick_drum_hits_from_probs(op, vp, sp, cand_cfg)
                for h in hits.get(role, []):
                    preds.setdefault(role, []).append((h.time_sec + t_off, h.velocity))
            rep = evaluate_drum_transcription_against_gmd(
                [g for g in flat_gt if g.role == role],
                preds,
                tolerance_sec=0.050,
            )
            rm = rep["per_role"].get(role)  # type: ignore[union-attr]
            if rm is not None:
                sc = rm.f1 - (0.25 if rm.precision < 0.78 else 0.0)
                if sc > best_score:
                    best_score = sc
                    best_th = th
        best[role] = best_th
    return best


def train_transcriber(
    stemgmd_root: Path,
    out_checkpoint: Path,
    *,
    epochs: int = 24,
    batch_size: int = 8,
    samples_per_epoch: int = 800,
    lr: float = 1.6e-3,
    seed: int = 42,
    device_name: Optional[str] = None,
    warm_start: Optional[Path] = None,
    val_eval_sessions: int = 20,
) -> dict[str, object]:
    """Train clean-room `DrumTranscriberNet` on `TRAIN_KITS` and evaluate blind on `VAL_KITS`."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    t0 = time.monotonic()
    device = _select_device(device_name)
    root = Path(stemgmd_root).expanduser().resolve()

    all_train_sessions = index_stemgmd_midi_pairs(root, split="train")
    val_sessions = index_stemgmd_midi_pairs(root, split="val")
    if not all_train_sessions and not (root / "StemGMD_single_hits").is_dir():
        raise FileNotFoundError(f"No StemGMD data found under {root}")

    # Carve out a deterministic TRAIN_KITS internal dev fold for threshold selection & checkpoint choice
    dev_kit = "retro_rock"
    train_sessions = [s for s in all_train_sessions if s.kit != dev_kit]
    dev_sessions = [s for s in all_train_sessions if s.kit == dev_kit]
    if not train_sessions:
        train_sessions = all_train_sessions
        dev_sessions = all_train_sessions[-4:]

    train_hit_kits = tuple(k for k in TRAIN_KITS if k != dev_kit) or TRAIN_KITS
    single_hits_train = _load_single_hits(root, train_hit_kits)
    single_hits_dev = _load_single_hits(root, (dev_kit,)) or single_hits_train

    config = DrumTranscriberConfig()
    model = DrumTranscriberNet(config).to(device)
    if warm_start is not None and Path(warm_start).is_file():
        from safetensors.torch import load_file

        state = load_file(str(warm_start), device="cpu")
        model.load_state_dict(state, strict=False)

    ds = DrumTranscriptionDataset(
        sessions=train_sessions,
        single_hits_by_kit=single_hits_train,
        samples_per_epoch=samples_per_epoch,
        chunk_frames=config.chunk_frames,
        seed=seed,
        include_electronic_clap=True,
    )
    # Apple Silicon unified memory hygiene: num_workers=0, pin_memory=False
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-4
    )
    # Balanced rare-class positive weighting raising ghost snare, open_hh, toms, ride & crash recall
    pos_weights = torch.tensor(
        [1.8, 2.4, 2.6, 1.4, 3.6, 4.5, 4.5, 4.2, 6.0, 3.2],
        dtype=torch.float32,
        device=device,
    )

    out_ckpt = Path(out_checkpoint).expanduser().resolve()
    out_cfg = out_ckpt.with_suffix(".json")
    best_dev_f1 = -1.0
    print(
        f"[transcriber-trainer] device={device} train_sessions={len(train_sessions)} "
        f"dev_sessions={len(dev_sessions)} blind_val_sessions={len(val_sessions)}"
    )

    for epoch in range(1, epochs + 1):
        ds.seed = seed + epoch * 997
        model.train()
        loss_acc = 0.0
        n_batches = 0
        for mix, onset_t, vel_t, vel_m, sust_t in loader:
            mix = mix.to(device)
            onset_t = onset_t.to(device)
            vel_t = vel_t.to(device)
            vel_m = vel_m.to(device)
            sust_t = sust_t.to(device)

            optimizer.zero_grad(set_to_none=True)
            o_log, v_pr, s_log = model(mix)
            loss, _ = _transcriber_loss(
                o_log, v_pr, s_log, onset_t, vel_t, vel_m, sust_t, pos_weights
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_acc += float(loss.detach())
            n_batches += 1

        scheduler.step()
        avg_loss = loss_acc / max(1, n_batches)

        # Evaluate periodically on held-out TRAIN_KITS dev fold (never touching VAL_KITS!)
        if dev_sessions and (epoch % 2 == 0 or epoch == epochs):
            dev_rep = _evaluate_sessions_batched(
                model, dev_sessions, device, max_sessions=min(10, len(dev_sessions))
            )
            dev_macro = float(dev_rep["macro_f1"])  # type: ignore[arg-type]
            dev_wf1 = float(dev_rep["weighted_f1"])  # type: ignore[arg-type]
            dev_10 = _evaluate_synthetic_val_kits_10role(
                model, single_hits_dev, device, n_clips=12
            )
            dev_10_macro = float(dev_10.get("macro_f1", dev_macro))
            dev_combo = 0.55 * dev_macro + 0.45 * dev_10_macro
            print(
                f"[epoch {epoch:02d}/{epochs}] loss={avg_loss:.4f} "
                f"dev_wf1={dev_wf1:.4f} dev_macro={dev_macro:.4f} dev_10role={dev_10_macro:.4f}"
            )
            if dev_combo >= best_dev_f1:
                best_dev_f1 = dev_combo
                save_transcriber_safetensors(model, out_ckpt, out_cfg)
        else:
            print(f"[epoch {epoch:02d}/{epochs}] loss={avg_loss:.4f}")
            if best_dev_f1 < 0.0:
                save_transcriber_safetensors(model, out_ckpt, out_cfg)

    # Load best dev checkpoint, calibrate per-role thresholds on TRAIN_KITS dev subset only
    from safetensors.torch import load_file

    best_state = load_file(str(out_ckpt), device="cpu")
    model.load_state_dict(best_state, strict=True)
    model.to(device)

    calibrated_thresh = _calibrate_thresholds_on_dev(
        model, dev_sessions, single_hits_dev, device
    )
    model.config = DrumTranscriberConfig(
        **{**model.config.__dict__, "thresholds": calibrated_thresh}
    )
    save_transcriber_safetensors(model, out_ckpt, out_cfg)

    # Blind evaluation on held-out VAL_KITS (roots + socal)
    blind_val_summary: dict[str, object] = {}
    if val_sessions:
        n_val = len(val_sessions) if val_eval_sessions <= 0 else min(len(val_sessions), val_eval_sessions)
        blind_rep = _evaluate_sessions_batched(
            model,
            val_sessions,
            device,
            thresholds=calibrated_thresh,
            max_sessions=n_val,
        )
        per_role_short = {
            r: {
                "f1": m.f1,
                "prec": m.precision,
                "rec": m.recall,
                "mae_ms": m.mean_abs_timing_ms,
                "vel_r": m.velocity_pearson_r,
                "gt": m.gt_count,
                "pred": m.pred_count,
            }
            for r, m in blind_rep["per_role"].items()  # type: ignore[union-attr]
        }
        blind_val_summary = {
            "weighted_f1": blind_rep["weighted_f1"],
            "macro_f1": blind_rep["macro_f1"],
            "per_role": per_role_short,
        }
        print(f"[transcriber-trainer] Blind VAL_KITS report: {json.dumps(blind_val_summary)}")

    val_hit_kits = _load_single_hits(root, VAL_KITS)
    syn_val_summary = _evaluate_synthetic_val_kits_10role(
        model, val_hit_kits, device, thresholds=calibrated_thresh
    )
    if syn_val_summary:
        print(f"[transcriber-trainer] Blind 10-role VAL_KITS report: {json.dumps(syn_val_summary)}")

    sha = hashlib.sha256(out_ckpt.read_bytes()).hexdigest()
    elapsed = round(time.monotonic() - t0, 2)
    summary = {
        "checkpoint": str(out_ckpt),
        "config": str(out_cfg),
        "sha256": sha,
        "thresholds": calibrated_thresh,
        "best_dev_macro_f1": round(best_dev_f1, 4),
        "blind_val": blind_val_summary,
        "blind_val_10role": syn_val_summary,
        "elapsed_sec": elapsed,
    }
    print(f"[transcriber-trainer] Complete: {json.dumps(summary)}")
    return summary


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train clean-room DrumTranscriberNet on StemGMD (CC-BY 4.0) + electronic claps."
    )
    parser.add_argument("--stemgmd", type=Path, required=True, help="Root folder containing StemGMD & groove/")
    parser.add_argument("--out", type=Path, required=True, help="Output .safetensors checkpoint path")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--samples-per-epoch", type=int, default=800)
    parser.add_argument("--lr", type=float, default=1.6e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--warm-start", type=Path, default=None)
    parser.add_argument("--val-eval-sessions", type=int, default=40)
    args = parser.parse_args(argv)

    train_transcriber(
        args.stemgmd,
        args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        samples_per_epoch=args.samples_per_epoch,
        lr=args.lr,
        seed=args.seed,
        device_name=args.device,
        warm_start=args.warm_start,
        val_eval_sessions=args.val_eval_sessions,
    )


if __name__ == "__main__":
    main()
