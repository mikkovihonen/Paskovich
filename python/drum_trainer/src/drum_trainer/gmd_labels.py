"""Magenta Groove MIDI (`CC-BY 4.0`) ground-truth alignment and ADT evaluation utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import mido
import mir_eval
import numpy as np

from drum_trainer.dataset import STEMGMD_PIECE_TO_TARGET, TRAIN_KITS, VAL_KITS

# Canonical 10 drum roles matching Paskovich's `StemRole` enum (without legacy aliases).
DRUM_ROLES_10: tuple[str, ...] = (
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

# Roland TD-11 + General MIDI drum pitch mapping onto Paskovich canonical roles.
GMD_PITCH_TO_ROLE: dict[int, str] = {
    35: "drum_kick",
    36: "drum_kick",
    37: "drum_snare",
    38: "drum_snare",
    40: "drum_snare",
    39: "drum_clap",
    22: "drum_closed_hh",
    42: "drum_closed_hh",
    44: "drum_closed_hh",
    26: "drum_open_hh",
    46: "drum_open_hh",
    41: "drum_tom_low",
    43: "drum_tom_low",
    45: "drum_tom_mid",
    47: "drum_tom_mid",
    48: "drum_tom_hi",
    50: "drum_tom_hi",
    49: "drum_crash",
    52: "drum_crash",
    55: "drum_crash",
    57: "drum_crash",
    51: "drum_ride",
    53: "drum_ride",
    59: "drum_ride",
}


@dataclass(frozen=True)
class GmdDrumEvent:
    """Single sample-aligned ground-truth drum hit parsed from Magenta GMD MIDI."""

    time_sec: float
    role: str
    velocity: int
    duration_sec: float
    midi_note: int


@dataclass(frozen=True)
class StemGmdLabeledSession:
    """Aligned StemGMD multi-track audio session + Magenta GMD MIDI ground truth."""

    kit: str
    drummer: str
    session: str
    take_name: str
    style: str
    bpm: float
    midi_path: Path
    stems: dict[str, Path]


def parse_gmd_midi_events(
    midi_path: Path,
    *,
    max_duration_sec: Optional[float] = None,
    min_velocity: int = 1,
) -> list[GmdDrumEvent]:
    """Parse tempo-integrated note events `(time_sec, role, velocity, duration_sec)` cleanly."""
    mid = mido.MidiFile(midi_path)
    elapsed_sec = 0.0
    active_notes: dict[int, tuple[float, str, int]] = {}
    events: list[GmdDrumEvent] = []

    for msg in mid:
        elapsed_sec += float(msg.time)
        if msg.type == "note_on" and msg.velocity >= min_velocity:
            role = GMD_PITCH_TO_ROLE.get(int(msg.note))
            if role is None:
                continue
            if max_duration_sec is not None and elapsed_sec >= max_duration_sec:
                continue
            # If re-triggered before note_off, flush the earlier note cleanly
            if int(msg.note) in active_notes:
                t0, r0, v0 = active_notes.pop(int(msg.note))
                events.append(
                    GmdDrumEvent(
                        time_sec=round(t0, 6),
                        role=r0,
                        velocity=v0,
                        duration_sec=round(max(0.025, elapsed_sec - t0), 6),
                        midi_note=int(msg.note),
                    )
                )
            active_notes[int(msg.note)] = (elapsed_sec, role, int(msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            pitch = int(msg.note)
            if pitch in active_notes:
                t0, r0, v0 = active_notes.pop(pitch)
                dur = max(0.025, min(1.5, elapsed_sec - t0))
                events.append(
                    GmdDrumEvent(
                        time_sec=round(t0, 6),
                        role=r0,
                        velocity=v0,
                        duration_sec=round(dur, 6),
                        midi_note=pitch,
                    )
                )

    for pitch, (t0, r0, v0) in sorted(active_notes.items()):
        events.append(
            GmdDrumEvent(
                time_sec=round(t0, 6),
                role=r0,
                velocity=v0,
                duration_sec=0.12,
                midi_note=pitch,
            )
        )

    events.sort(key=lambda e: (e.time_sec, e.role, e.midi_note))

    # Enforce closed/pedal hi-hat chokes against preceding open hi-hat events
    last_open_idx: Optional[int] = None
    for idx, ev in enumerate(events):
        if ev.role == "drum_open_hh":
            last_open_idx = idx
        elif ev.role == "drum_closed_hh" and last_open_idx is not None:
            op = events[last_open_idx]
            if ev.time_sec > op.time_sec and op.time_sec + op.duration_sec > ev.time_sec:
                events[last_open_idx] = GmdDrumEvent(
                    time_sec=op.time_sec,
                    role=op.role,
                    velocity=op.velocity,
                    duration_sec=round(max(0.02, ev.time_sec - op.time_sec - 0.002), 6),
                    midi_note=op.midi_note,
                )
            last_open_idx = None

    return events


def _load_gmd_info_index(groove_dir: Path) -> dict[str, dict[str, str]]:
    csv_path = groove_dir / "info.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing Magenta GMD metadata CSV: {csv_path}")
    by_rel_wav: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            midi_rel = row.get("midi_filename", "").strip()
            if midi_rel:
                by_rel_wav[midi_rel] = row
    return by_rel_wav


def index_stemgmd_midi_pairs(
    stemgmd_root: Path,
    *,
    split: str = "val",
) -> list[StemGmdLabeledSession]:
    """Match StemGMD piece WAVs to Magenta GMD `.mid` files under strict kit split."""
    root = Path(stemgmd_root).expanduser().resolve()
    groove_dir = root / "groove"
    audio_root = root / "StemGMD" / "audio"
    if not groove_dir.is_dir():
        raise FileNotFoundError(f"Missing extracted GMD MIDI directory: {groove_dir}")
    if not audio_root.is_dir():
        raise FileNotFoundError(f"Missing StemGMD audio tree: {audio_root}")

    allowed_kits = set(TRAIN_KITS if split == "train" else VAL_KITS)
    info_by_mid = _load_gmd_info_index(groove_dir)

    results: list[StemGmdLabeledSession] = []
    for midi_rel, row in sorted(info_by_mid.items()):
        mid_path = groove_dir / midi_rel
        if not mid_path.is_file():
            continue
        rel_dir = Path(midi_rel).parent
        take_wav = f"{Path(midi_rel).stem}.wav"
        session_dir = audio_root / rel_dir
        if not session_dir.is_dir():
            continue

        for kit in sorted(allowed_kits):
            kit_dir = session_dir / kit
            if not kit_dir.is_dir():
                continue
            piece_wavs: dict[str, Path] = {}
            for piece_name in sorted(STEMGMD_PIECE_TO_TARGET):
                cand = kit_dir / piece_name / take_wav
                if cand.is_file():
                    piece_wavs[piece_name] = cand
            if len(piece_wavs) >= 3:
                results.append(
                    StemGmdLabeledSession(
                        kit=kit,
                        drummer=row.get("drummer", ""),
                        session=row.get("session", ""),
                        take_name=take_wav,
                        style=row.get("style", ""),
                        bpm=float(row.get("bpm") or 120.0),
                        midi_path=mid_path,
                        stems=piece_wavs,
                    )
                )
    return results


@dataclass
class DrumRoleMetric:
    """Per-role detection accuracy, timing MAE, and velocity Pearson correlation."""

    role: str
    gt_count: int
    pred_count: int
    precision: float
    recall: float
    f1: float
    mean_abs_timing_ms: Optional[float]
    velocity_pearson_r: Optional[float]


def evaluate_drum_transcription_against_gmd(
    gt_events: Sequence[GmdDrumEvent],
    pred_by_role: Dict[str, Sequence[tuple[float, int]]],
    *,
    tolerance_sec: float = 0.050,
    ignore_roles: Iterable[str] = (),
) -> dict[str, object]:
    """Evaluate predicted `(time_sec, velocity)` lists against GMD ground truth."""
    skip = set(ignore_roles)
    gt_by_role: dict[str, list[tuple[float, int]]] = {}
    for ev in gt_events:
        if ev.role not in skip:
            gt_by_role.setdefault(ev.role, []).append((ev.time_sec, ev.velocity))

    per_role: dict[str, DrumRoleMetric] = {}
    matched_f1s: list[float] = []
    tot_gt = 0
    tot_pred = 0

    for role in sorted((set(gt_by_role) | set(pred_by_role)) - skip):
        gt_pairs = sorted(gt_by_role.get(role, []))
        pr_pairs = sorted(pred_by_role.get(role, []))
        gt_t = np.asarray([t for t, _ in gt_pairs], dtype=np.float64)
        pr_t = np.asarray([t for t, _ in pr_pairs], dtype=np.float64)
        tot_gt += len(gt_t)
        tot_pred += len(pr_t)

        if len(gt_t) == 0 and len(pr_t) == 0:
            continue
        if len(gt_t) == 0:
            per_role[role] = DrumRoleMetric(role, 0, len(pr_t), 0.0, 1.0, 0.0, None, None)
            matched_f1s.append(0.0)
            continue
        if len(pr_t) == 0:
            per_role[role] = DrumRoleMetric(role, len(gt_t), 0, 1.0, 0.0, 0.0, None, None)
            matched_f1s.append(0.0)
            continue

        f1, prec, rec = mir_eval.onset.f_measure(gt_t, pr_t, window=tolerance_sec)
        matched_idxs = mir_eval.util.match_events(gt_t, pr_t, tolerance_sec)
        abs_errs_ms: list[float] = []
        gt_vels: list[float] = []
        pr_vels: list[float] = []
        for gi, pi in matched_idxs:
            abs_errs_ms.append(abs(float(gt_t[gi] - pr_t[pi])) * 1000.0)
            gt_vels.append(float(gt_pairs[gi][1]))
            pr_vels.append(float(pr_pairs[pi][1]))

        timing_mae = float(np.mean(abs_errs_ms)) if abs_errs_ms else None
        vel_r: Optional[float] = None
        if len(gt_vels) >= 3 and float(np.std(gt_vels)) > 1e-6 and float(np.std(pr_vels)) > 1e-6:
            vel_r = round(float(np.corrcoef(gt_vels, pr_vels)[0, 1]), 4)

        per_role[role] = DrumRoleMetric(
            role=role,
            gt_count=len(gt_t),
            pred_count=len(pr_t),
            precision=round(float(prec), 4),
            recall=round(float(rec), 4),
            f1=round(float(f1), 4),
            mean_abs_timing_ms=round(timing_mae, 2) if timing_mae is not None else None,
            velocity_pearson_r=vel_r,
        )
        matched_f1s.append(float(f1))

    macro_f1 = round(float(np.mean(matched_f1s)) if matched_f1s else 0.0, 4)
    weighted_num = sum(m.f1 * max(m.gt_count, m.pred_count) for m in per_role.values())
    weighted_den = sum(max(m.gt_count, m.pred_count) for m in per_role.values())
    weighted_f1 = round(weighted_num / max(1, weighted_den), 4)

    return {
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "total_gt": tot_gt,
        "total_pred": tot_pred,
        "per_role": per_role,
    }
