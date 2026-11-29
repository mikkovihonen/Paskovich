"""Musical feature extraction: beat/tempo maps, sections, drum onsets, Basic Pitch contours, chords, and energy."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf

from groove_analyzer.models import (
    ChordEvent,
    ChordQuality,
    EnergyTier,
    PitchClass,
    RhythmicEvent,
    ScaleKind,
    Section,
    SectionLabel,
    Stem,
    StemDomain,
    StemRole,
    SubdivisionKind,
    TempoPoint,
    energy_tier_from_score,
)


def _tick_in_bar(beat_pos: float, micro: float = 0.0, ppqn: int = 960) -> int:
    return int(np.clip(round(max(0.0, (beat_pos - 1.0) + micro) * ppqn), 0, 15360))


PITCH_CLASSES: tuple[PitchClass, ...] = (
    PitchClass.C,
    PitchClass.C_SHARP,
    PitchClass.D,
    PitchClass.D_SHARP,
    PitchClass.E,
    PitchClass.F,
    PitchClass.F_SHARP,
    PitchClass.G,
    PitchClass.G_SHARP,
    PitchClass.A,
    PitchClass.A_SHARP,
    PitchClass.B,
)

SCALE_INTERVALS: dict[ScaleKind, tuple[int, ...]] = {
    ScaleKind.MAJOR: (0, 2, 4, 5, 7, 9, 11),
    ScaleKind.MINOR: (0, 2, 3, 5, 7, 8, 10),
    ScaleKind.DORIAN: (0, 2, 3, 5, 7, 9, 10),
    ScaleKind.PHRYGIAN: (0, 1, 3, 5, 7, 8, 10),
    ScaleKind.LYDIAN: (0, 2, 4, 6, 7, 9, 11),
    ScaleKind.MIXOLYDIAN: (0, 2, 4, 5, 7, 9, 10),
    ScaleKind.LOCRIAN: (0, 1, 3, 5, 6, 8, 10),
    ScaleKind.HARMONIC_MINOR: (0, 2, 3, 5, 7, 8, 11),
    ScaleKind.MELODIC_MINOR: (0, 2, 3, 5, 7, 9, 11),
}

CHORD_TEMPLATES: dict[ChordQuality, tuple[int, ...]] = {
    ChordQuality.MAJ: (0, 4, 7),
    ChordQuality.MIN: (0, 3, 7),
    ChordQuality.DIM: (0, 3, 6),
    ChordQuality.AUG: (0, 4, 8),
    ChordQuality.SUS2: (0, 2, 7),
    ChordQuality.SUS4: (0, 5, 7),
    ChordQuality.DOM7: (0, 4, 7, 10),
    ChordQuality.MAJ7: (0, 4, 7, 11),
    ChordQuality.MIN7: (0, 3, 7, 10),
    ChordQuality.MIN7B5: (0, 3, 6, 10),
    ChordQuality.DIM7: (0, 3, 6, 9),
    ChordQuality.ADD9: (0, 2, 4, 7),
    ChordQuality.SUS4_7: (0, 5, 7, 10),
    ChordQuality.POWER: (0, 7),
}

CHORD_TENSION_BY_QUALITY: dict[ChordQuality, float] = {
    ChordQuality.MAJ: 0.15,
    ChordQuality.MIN: 0.22,
    ChordQuality.POWER: 0.20,
    ChordQuality.SUS2: 0.35,
    ChordQuality.SUS4: 0.42,
    ChordQuality.ADD9: 0.44,
    ChordQuality.MAJ7: 0.40,
    ChordQuality.MIN7: 0.48,
    ChordQuality.SUS4_7: 0.62,
    ChordQuality.DOM7: 0.72,
    ChordQuality.MIN7B5: 0.76,
    ChordQuality.DIM: 0.85,
    ChordQuality.DIM7: 0.88,
    ChordQuality.AUG: 0.88,
}


@dataclass
class BeatGrid:
    """Resolved local beat & bar grid derived from Beat This! with all-downbeat anchoring."""

    beats: np.ndarray
    downbeats: np.ndarray
    bar_starts: np.ndarray
    time_sig: tuple[int, int]
    median_bpm: float
    tempo_stability: float
    total_bars: int
    beat_times_sec: np.ndarray
    bar_beat_offsets: np.ndarray | None = None
    bar_bpbs: list[int] | None = None

    def beat_duration_sec(self, time_sig: tuple[int, int] | None = None) -> float:
        """Expected seconds per signature beat (`time_sig`) given quarter-note `median_bpm`."""
        sig = time_sig or self.time_sig
        quarter_sec = 60.0 / max(self.median_bpm, 20.0)
        return quarter_sec * (4.0 / float(max(1, int(sig[1]))))

    def _bar_offsets(self) -> tuple[np.ndarray, list[int]]:
        if self.bar_beat_offsets is not None and self.bar_bpbs is not None:
            return self.bar_beat_offsets, self.bar_bpbs
        bpb = max(1, int(self.time_sig[0]))
        n_bars = max(1, self.total_bars)
        offs = np.arange(0, (n_bars + 1) * bpb, bpb, dtype=np.int64)
        return offs, [bpb] * n_bars

    def time_to_abs_beat(self, t_sec: float) -> float:
        """Convert absolute seconds into continuous zero-based beat index along `beat_times_sec`."""
        beats = self.beat_times_sec
        if len(beats) < 2:
            beat_dur = self.beat_duration_sec()
            return t_sec / beat_dur
        idx = int(np.searchsorted(beats, t_sec, side="right")) - 1
        if idx < 0:
            beat_dur = float(max(0.05, beats[1] - beats[0]))
            return (t_sec - float(beats[0])) / beat_dur
        if idx >= len(beats) - 1:
            beat_dur = float(max(0.05, beats[-1] - beats[-2]))
            return (len(beats) - 1) + (t_sec - float(beats[-1])) / beat_dur
        beat_dur = float(max(0.05, beats[idx + 1] - beats[idx]))
        return idx + (t_sec - float(beats[idx])) / beat_dur

    def map_time_detailed(self, t_sec: float) -> tuple[int, float, int, SubdivisionKind, float]:
        """Map time (s) -> `(bar >= 1, beat_pos >= 1.0, tick_in_bar, subdivision_hint, microtiming_ratio)`."""
        abs_beat = self.time_to_abs_beat(t_sec)
        offs, bpbs = self._bar_offsets()
        if abs_beat < 0.0:
            micro = max(-0.5, min(0.5, abs_beat))
            return 1, 1.0, 0, SubdivisionKind.SIXTEENTH, float(round(micro, 4))

        bar_idx = int(np.searchsorted(offs, abs_beat, side="right")) - 1
        bar_idx = max(0, bar_idx)
        if bar_idx < len(bpbs):
            bpb = bpbs[bar_idx]
            beat_in_bar = abs_beat - float(offs[bar_idx])
        else:
            bpb = bpbs[-1] if bpbs else max(1, int(self.time_sig[0]))
            extra_from_last = abs_beat - float(offs[len(bpbs) - 1] + bpb) if bpbs else abs_beat
            extra_bars = int(math.floor(max(0.0, extra_from_last) / bpb))
            bar_idx = len(bpbs) + extra_bars
            beat_in_bar = max(0.0, extra_from_last - extra_bars * bpb)

        q16 = round(beat_in_bar * 4.0) / 4.0
        q12 = round(beat_in_bar * 3.0) / 3.0
        q32 = round(beat_in_bar * 8.0) / 8.0
        e16 = abs(beat_in_bar - q16)
        e12 = abs(beat_in_bar - q12)
        e32 = abs(beat_in_bar - q32)

        if e12 < e16 * 0.82 and abs(q12 - round(q12)) > 0.08:
            q = q12
            subdiv = SubdivisionKind.EIGHTH_TRIPLET
            best_err = e12
        elif e32 < e16 * 0.45 and abs(q32 - q16) > 0.06:
            q = q32
            subdiv = SubdivisionKind.THIRTY_SECOND
            best_err = e32
        else:
            q = q16
            subdiv = SubdivisionKind.SIXTEENTH
            best_err = e16

        if best_err > 0.11:
            subdiv = SubdivisionKind.FREE

        micro = max(-0.5, min(0.5, beat_in_bar - q))
        if q >= bpb:
            bar_idx += 1
            q -= bpb
            bpb_next = bpbs[bar_idx] if bar_idx < len(bpbs) else bpb
            q = max(0.0, min(float(bpb_next), q))

        bar = max(1, bar_idx + 1)
        beat_pos = max(1.0, 1.0 + q)
        tick_in_bar = int(np.clip(round(max(0.0, q + micro) * 960.0), 0, 15360))
        return bar, float(round(beat_pos, 4)), tick_in_bar, subdiv, float(round(micro, 4))

    def map_time(self, t_sec: float) -> tuple[int, float, float]:
        """Map absolute time (s) -> `(bar >= 1, beat_pos >= 1.0, microtiming_ratio in [-0.5, 0.5])`."""
        bar, beat_pos, _, _, micro = self.map_time_detailed(t_sec)
        return bar, beat_pos, micro

    def duration_to_beats(self, start_sec: float, end_sec: float) -> float:
        """Integrate exact piecewise-linear beat duration across `beat_times_sec`."""
        end_clamped = max(start_sec + 0.02, end_sec)
        beats = self.time_to_abs_beat(end_clamped) - self.time_to_abs_beat(start_sec)
        return float(max(0.0625, round(beats, 4)))

    def local_bpm_at(self, t_sec: float) -> float:
        """Return quarter-note DAW BPM active around `t_sec`."""
        beats = self.beat_times_sec
        if len(beats) < 2:
            return self.median_bpm
        idx = int(np.searchsorted(beats, t_sec, side="right")) - 1
        idx = max(0, min(idx, len(beats) - 2))
        dt = float(beats[idx + 1] - beats[idx])
        if dt <= 1e-4:
            return self.median_bpm
        bar = self.bar_for_time(t_sec)
        bar_bpb = (
            self.bar_bpbs[bar - 1]
            if self.bar_bpbs and (bar - 1) < len(self.bar_bpbs)
            else int(self.time_sig[0])
        )
        den = 8 if bar_bpb in (6, 9, 12) else int(self.time_sig[1])
        sig_factor = 4.0 / float(max(1, den))
        return float(np.clip((60.0 / dt) * sig_factor, 20.0, 300.0))

    def bar_for_time(self, t_sec: float) -> int:
        bar, _, _ = self.map_time(t_sec)
        return min(max(1, bar), self.total_bars)

    def bar_beat_to_time(self, bar: int, beat_in_bar: float) -> float:
        """Map 1-based `bar` and 0-based `beat_in_bar` back to exact seconds via `beat_times_sec`."""
        offs, bpbs = self._bar_offsets()
        b_idx = max(0, int(bar) - 1)
        if b_idx < len(offs):
            abs_beat = float(offs[b_idx]) + float(beat_in_bar)
        else:
            last_bpb = bpbs[-1] if bpbs else max(1, int(self.time_sig[0]))
            last_off = float(offs[-1]) if len(offs) > 0 else 0.0
            extra_bars = b_idx - max(0, len(offs) - 1)
            abs_beat = last_off + float(extra_bars * last_bpb) + float(beat_in_bar)

        beats = self.beat_times_sec
        if len(beats) < 2:
            beat_dur = self.beat_duration_sec()
            return float(max(0.0, abs_beat * beat_dur))
        if abs_beat < 0.0:
            beat_dur = float(max(0.05, beats[1] - beats[0]))
            return float(max(0.0, float(beats[0]) + abs_beat * beat_dur))
        if abs_beat >= len(beats) - 1:
            beat_dur = float(max(0.05, beats[-1] - beats[-2]))
            return float(float(beats[-1]) + (abs_beat - (len(beats) - 1)) * beat_dur)
        idx = int(math.floor(abs_beat))
        frac = abs_beat - idx
        beat_dur = float(max(0.05, beats[idx + 1] - beats[idx]))
        return float(float(beats[idx]) + frac * beat_dur)


def _repair_bar_beats(
    db_curr: float,
    db_next: float,
    inner_beats: list[float],
    target_bpb: int,
) -> list[float]:
    """Repair dropped or duplicate interior beats within `[db_curr, db_next)` without drifting next downbeat."""
    bar_beats = [db_curr] + [b for b in sorted(inner_beats) if db_curr + 0.08 < b < db_next - 0.08]
    span = max(0.25, db_next - db_curr)
    expected_dt = span / float(max(1, target_bpb))
    while len(bar_beats) < target_bpb:
        # Find widest interval [pt_i, pt_{i+1}] (with end fence db_next) and split it proportionally
        fences = bar_beats + [db_next]
        gaps = [fences[i + 1] - fences[i] for i in range(len(fences) - 1)]
        widest_idx = int(np.argmax(gaps))
        left = fences[widest_idx]
        right = fences[widest_idx + 1]
        insert_t = left + max(0.08, min(expected_dt, 0.5 * (right - left)))
        if insert_t >= right - 0.05:
            insert_t = 0.5 * (left + right)
        bar_beats.append(insert_t)
        bar_beats.sort()
    while len(bar_beats) > target_bpb and len(bar_beats) > 1:
        # Remove the interior beat creating the shortest inter-beat gap
        fences = bar_beats + [db_next]
        best_rm = 1
        best_gap = 1e9
        for i in range(1, len(bar_beats)):
            min_adj = min(bar_beats[i] - bar_beats[i - 1], fences[i + 1] - bar_beats[i])
            if min_adj < best_gap:
                best_gap = min_adj
                best_rm = i
        bar_beats.pop(best_rm)
    return bar_beats


def _fit_huber_steady_line(times: np.ndarray) -> tuple[float, float, np.ndarray, float, float]:
    """Fit an outlier-robust linear click grid `t(i) = intercept + slope * i` via Huber IRLS."""
    idx = np.arange(len(times), dtype=np.float64)
    if len(times) < 4:
        slope, intercept = np.polyfit(idx, times, 1)
        r = times - (intercept + slope * idx)
        return float(slope), float(intercept), np.ones(len(times), dtype=bool), 1.0, float(np.std(r))

    # Initialize from median pairwise interval so sparse outliers cannot skew starting slope
    diffs = np.diff(times)
    valid_dt = diffs[(diffs > 0.14) & (diffs < 1.8)]
    slope = float(np.median(valid_dt)) if len(valid_dt) > 0 else float(np.polyfit(idx, times, 1)[0])
    intercept = float(np.median(times - slope * idx))
    huber_k = 0.015
    for _ in range(18):
        resid = times - (intercept + slope * idx)
        abs_r = np.abs(resid)
        w = np.where(abs_r <= huber_k, 1.0, huber_k / np.maximum(abs_r, 1e-9))
        w_sum = float(np.sum(w))
        if w_sum <= 1e-9:
            break
        mx = float(np.sum(w * idx) / w_sum)
        mt = float(np.sum(w * times) / w_sum)
        dx = idx - mx
        denom = float(np.sum(w * dx * dx))
        if denom > 1e-12:
            slope = float(np.sum(w * dx * (times - mt)) / denom)
            intercept = mt - slope * mx

    resid = times - (intercept + slope * idx)
    inliers = np.abs(resid) <= 0.022
    inlier_frac = float(np.mean(inliers))
    if np.sum(inliers) >= 4:
        slope, intercept = np.polyfit(idx[inliers], times[inliers], 1)
        inlier_std = float(np.std(times[inliers] - (intercept + slope * idx[inliers])))
    else:
        inlier_std = float(np.std(resid))
    return float(slope), float(intercept), inliers, inlier_frac, inlier_std


def _smooth_rubato_beats(
    beats: np.ndarray,
    anchor_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply outlier-clamped 5-beat triangular smoothing with zero-DC median centering."""
    if len(beats) < 5:
        return beats.copy()
    dt = np.diff(beats)
    dt_clean = dt.copy()
    n_dt = len(dt)
    # Clamp single-beat glitches that spike >= +-3.5 BPM and invert immediately on adjacent beat
    for i in range(n_dt):
        lo = max(0, i - 2)
        hi = min(n_dt, i + 3)
        nbrs = [float(dt[j]) for j in range(lo, hi) if j != i and dt[j] > 0.14]
        if not nbrs:
            continue
        med_dt = float(np.median(nbrs))
        med_bpm = 60.0 / max(med_dt, 1e-3)
        cur_bpm = 60.0 / max(float(dt[i]), 1e-3)
        if abs(cur_bpm - med_bpm) >= 3.5:
            # Clamp extreme single-beat excursion toward local median interval
            clamped_bpm = med_bpm + np.clip(cur_bpm - med_bpm, -2.5, 2.5)
            dt_clean[i] = 60.0 / max(clamped_bpm, 20.0)

    # 5-tap symmetric triangular smoother [1, 2, 3, 2, 1] on clean beat intervals
    kern = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
    padded = np.pad(dt_clean, (2, 2), mode="edge")
    dt_smooth = np.convolve(padded, kern / np.sum(kern), mode="valid")
    # Integrate from 0.0 and center via weighted median residual (zero beat-0 clamping DC shift)
    cand_0 = np.empty_like(beats)
    cand_0[0] = 0.0
    span_raw = float(beats[-1] - beats[0])
    span_sm = float(np.sum(dt_smooth))
    scale = (span_raw / span_sm) if span_sm > 1e-6 else 1.0
    cand_0[1:] = np.cumsum(dt_smooth * scale)

    resid = beats - cand_0
    if anchor_mask is not None and len(anchor_mask) == len(beats) and np.any(anchor_mask):
        w = np.where(anchor_mask, 2.0, 0.5)
        order = np.argsort(resid)
        sorted_r = resid[order]
        sorted_w = np.cumsum(w[order])
        dc_idx = int(np.searchsorted(sorted_w, 0.5 * sorted_w[-1]))
        dc = float(sorted_r[min(dc_idx, len(sorted_r) - 1)])
    else:
        dc = float(np.median(resid))

    cand = cand_0 + dc
    shifts = np.clip(cand - beats, -0.025, 0.025)
    out = np.maximum(0.0, beats + shifts)
    for i in range(1, len(out)):
        if out[i] <= out[i - 1] + 0.15:
            out[i] = out[i - 1] + 0.15
    return out


def build_beat_grid(
    beats: Sequence[float],
    downbeats: Sequence[float],
    duration_sec: float,
    *,
    drum_anchor_times: Sequence[float] | None = None,
) -> tuple[BeatGrid, list[TempoPoint]]:
    """Construct a deterministic [`BeatGrid`] and quarter-note DAW `tempo_map` anchored cleanly to downbeats."""
    beats_arr = np.asarray(sorted(float(b) for b in beats if math.isfinite(b) and b >= 0.0), dtype=np.float64)
    down_arr = np.asarray(sorted(float(d) for d in downbeats if math.isfinite(d) and d >= 0.0), dtype=np.float64)

    if len(beats_arr) < 2:
        step = 0.5
        beats_arr = np.arange(0.0, max(duration_sec, 1.0), step, dtype=np.float64)

    # Infer primary meter numerator & exact 1:1 per-downbeat interval counts (no dropped-index shifts!)
    bpb = 4
    interval_counts: list[int] = []
    if len(down_arr) >= 2:
        for i in range(len(down_arr) - 1):
            interior = beats_arr[(beats_arr >= down_arr[i] - 0.05) & (beats_arr < down_arr[i + 1] - 0.05)]
            c = max(1, len(interior))
            interval_counts.append(c)
        valid_counts = [c for c in interval_counts if 2 <= c <= 12]
        if valid_counts:
            vals, freqs = np.unique(valid_counts, return_counts=True)
            bpb = int(vals[int(np.argmax(freqs))])
    primary_sig = (bpb, 8) if bpb in (6, 9, 12) else (max(1, min(16, bpb)), 4)
    sig_den = primary_sig[1]
    sig_factor = 4.0 / float(sig_den)

    # Estimate nominal beat-unit interval from raw diffs
    diffs = np.diff(beats_arr)
    valid_diffs = diffs[diffs > 0.15]
    raw_beat_unit_bpm = (
        float(np.clip(np.median(np.clip(60.0 / valid_diffs, 20.0, 300.0)), 20.0, 300.0))
        if len(valid_diffs) > 0
        else 120.0
    )
    est_beat_dt = 60.0 / max(raw_beat_unit_bpm, 20.0)

    # Recover missed Bar-1 downbeat(s) if Beat This! skipped t~0 and left >= bpb pre-beats
    if len(down_arr) >= 1 and down_arr[0] > 0.25:
        pre_beats_check = [float(b) for b in beats_arr if b < down_arr[0] - 0.05]
        if len(pre_beats_check) >= bpb:
            extra_downs: list[float] = []
            idx_p = len(pre_beats_check) - bpb
            while idx_p >= 0:
                extra_downs.append(pre_beats_check[idx_p])
                idx_p -= bpb
            down_arr = np.sort(np.concatenate([np.asarray(extra_downs, dtype=np.float64), down_arr]))
            interval_counts = [
                max(1, len(beats_arr[(beats_arr >= down_arr[i] - 0.05) & (beats_arr < down_arr[i + 1] - 0.05)]))
                for i in range(len(down_arr) - 1)
            ]

    # Split missed multi-bar downbeat spans & realign isolated 1-beat downbeat slips (e.g., 3+5 -> 4+4)
    if len(down_arr) >= 2 and bpb >= 2:
        split_downs: list[float] = []
        for i in range(len(down_arr) - 1):
            db0 = float(down_arr[i])
            db1 = float(down_arr[i + 1])
            split_downs.append(db0)
            bar_beats = [float(b) for b in beats_arr if db0 - 0.05 <= b < db1 - 0.05]
            obs_c = max(1, len(bar_beats))
            est_c_span = max(1, int(round((db1 - db0) / max(est_beat_dt, 0.1))))
            k = int(round(obs_c / float(bpb)))
            if (
                k >= 2
                and obs_c >= 2 * bpb
                and (abs(obs_c - k * bpb) <= 1 or abs(est_c_span - k * bpb) <= 1)
            ):
                for m in range(1, k):
                    b_idx = m * bpb
                    if b_idx < len(bar_beats):
                        split_downs.append(bar_beats[b_idx])
                    else:
                        split_downs.append(db0 + m * (db1 - db0) / float(k))
        split_downs.append(float(down_arr[-1]))
        down_arr = np.asarray(sorted(split_downs), dtype=np.float64)
        interval_counts = [
            max(1, len(beats_arr[(beats_arr >= down_arr[i] - 0.05) & (beats_arr < down_arr[i + 1] - 0.05)]))
            for i in range(len(down_arr) - 1)
        ]

        # Re-align isolated 1-beat downbeat slips where adjacent intervals sum to 2 * bpb (e.g. 3+5 or 5+3)
        for i in range(len(down_arr) - 2):
            c0 = interval_counts[i]
            c1 = interval_counts[i + 1]
            if c0 != bpb and c1 != bpb and (c0 + c1) == 2 * bpb and abs(c0 - bpb) <= 1:
                left_ok = (i == 0) or (interval_counts[i - 1] == bpb)
                right_ok = (i + 2 >= len(interval_counts)) or (interval_counts[i + 2] == bpb)
                if left_ok and right_ok and (i > 0 or i + 2 < len(interval_counts)):
                    span_beats = [
                        float(b)
                        for b in beats_arr
                        if down_arr[i] - 0.05 <= b < down_arr[i + 2] - 0.05
                    ]
                    if len(span_beats) > bpb:
                        down_arr[i + 1] = float(span_beats[bpb])
                    else:
                        down_arr[i + 1] = float(down_arr[i]) + float(bpb) * est_beat_dt
                    interval_counts[i] = bpb
                    interval_counts[i + 1] = bpb

    # Step 1: Repair missing/duplicate beats per bar FIRST so steady-tempo fit isn't corrupted by glitches
    beat_list: list[float] = []
    bar_beat_offsets_list: list[int] = [0]
    bar_bpbs: list[int] = []
    bar_sigs: list[tuple[int, int]] = []
    has_pickup_bar = False

    if len(down_arr) >= 2:
        if down_arr[0] > 0.25:
            pre_beats = [float(b) for b in beats_arr if b < down_arr[0] - 0.35 * est_beat_dt]
            if 1 <= len(pre_beats) < bpb:
                has_pickup_bar = True
                beat_list.extend(pre_beats)
                bar_bpbs.append(len(pre_beats))
                bar_sigs.append((len(pre_beats), sig_den))
                bar_beat_offsets_list.append(len(beat_list))

        run_lengths: list[tuple[int, bool]] = []
        n_iv = len(interval_counts)
        idx_r = 0
        while idx_r < n_iv:
            val_r = interval_counts[idx_r]
            end_r = idx_r + 1
            while end_r < n_iv and interval_counts[end_r] == val_r:
                end_r += 1
            r_len = end_r - idx_r
            at_end = end_r == n_iv
            for _ in range(r_len):
                run_lengths.append((r_len, at_end))
            idx_r = end_r

        for i in range(len(down_arr) - 1):
            db0 = float(down_arr[i])
            db1 = float(down_arr[i + 1])
            inner = [float(b) for b in beats_arr if db0 + 0.08 < b < db1 - 0.08]
            observed_c = 1 + len(inner)
            est_c_from_dt = max(1, int(round((db1 - db0) / est_beat_dt)))
            run_len, runs_to_end = run_lengths[i] if i < len(run_lengths) else (1, False)
            meter_switch = (
                2 <= observed_c <= 12
                and observed_c != bpb
                and abs(est_c_from_dt - observed_c) <= 1
                and (run_len >= 4 or (runs_to_end and run_len >= 3))
            )
            bar_target_bpb = observed_c if meter_switch else bpb
            sig = (bar_target_bpb, 8) if bar_target_bpb in (6, 9, 12) else (max(1, min(16, bar_target_bpb)), 4)

            repaired = _repair_bar_beats(db0, db1, inner, bar_target_bpb)
            beat_list.extend(repaired)
            bar_bpbs.append(bar_target_bpb)
            bar_sigs.append(sig)
            bar_beat_offsets_list.append(len(beat_list))

        last_db = float(down_arr[-1])
        tail_beats = [float(b) for b in beats_arr if b > last_db + 0.08]
        cur_bar_beats = [last_db] + tail_beats
        while cur_bar_beats[-1] + est_beat_dt < duration_sec + est_beat_dt * 0.5:
            cur_bar_beats.append(cur_bar_beats[-1] + est_beat_dt)

        pos = 0
        while pos < len(cur_bar_beats):
            chunk = cur_bar_beats[pos : pos + bpb]
            while len(chunk) < bpb:
                chunk.append(chunk[-1] + est_beat_dt)
            if pos == 0 or chunk[0] < duration_sec - 0.08:
                beat_list.extend(chunk)
                bar_bpbs.append(bpb)
                bar_sigs.append(primary_sig)
                bar_beat_offsets_list.append(len(beat_list))
            else:
                break
            pos += bpb
    else:
        aligned_beats = beats_arr
        if len(down_arr) == 1:
            nearest_idx = int(np.argmin(np.abs(beats_arr - float(down_arr[0]))))
            pre_beats = [float(b) for b in beats_arr[:nearest_idx] if b < float(down_arr[0]) - 0.35 * est_beat_dt]
            if 1 <= len(pre_beats) < bpb:
                has_pickup_bar = True
                beat_list.extend(pre_beats)
                bar_bpbs.append(len(pre_beats))
                bar_sigs.append((len(pre_beats), sig_den))
                bar_beat_offsets_list.append(len(beat_list))
            aligned_beats = beats_arr[nearest_idx:] if nearest_idx < len(beats_arr) - 1 else beats_arr
        tmp_beats = [float(x) for x in aligned_beats]
        while tmp_beats[0] > 1.5 * est_beat_dt and not has_pickup_bar:
            tmp_beats.insert(0, tmp_beats[0] - est_beat_dt)
        while tmp_beats[-1] + est_beat_dt < duration_sec + est_beat_dt * 0.5:
            tmp_beats.append(tmp_beats[-1] + est_beat_dt)
        pos = 0
        while pos < len(tmp_beats):
            chunk = tmp_beats[pos : pos + bpb]
            while len(chunk) < bpb:
                chunk.append(chunk[-1] + est_beat_dt)
            beat_list.extend(chunk)
            bar_bpbs.append(bpb)
            bar_sigs.append(primary_sig)
            bar_beat_offsets_list.append(len(beat_list))
            pos += bpb

    repaired_beats = np.asarray(beat_list, dtype=np.float64)
    bar_beat_offsets = np.asarray(bar_beat_offsets_list, dtype=np.int64)
    total_bars = max(2, len(bar_bpbs))

    # Match repaired beats against verified kick/snare/clap times for phase lock and intro-drop projection
    anchor_mask = np.zeros(len(repaired_beats), dtype=bool)
    if drum_anchor_times is not None and len(drum_anchor_times) > 0:
        anc_arr = np.sort(
            np.asarray(
                [float(a) for a in drum_anchor_times if math.isfinite(float(a)) and float(a) >= 0.0],
                dtype=np.float64,
            )
        )
        if len(anc_arr) > 0:
            anc_idxs = np.searchsorted(anc_arr, repaired_beats)
            anc_tol = min(0.022, 0.06 * est_beat_dt)
            for bi, bt in enumerate(repaired_beats):
                d_min = min(
                    abs(float(anc_arr[j]) - float(bt))
                    for j in (int(anc_idxs[bi]) - 1, int(anc_idxs[bi]))
                    if 0 <= j < len(anc_arr)
                )
                if d_min <= anc_tol:
                    anchor_mask[bi] = True

    # Step 2: Biased Click-Lock detector via Huber IRLS + local quarter-song slope consistency
    rep_diffs = np.diff(repaired_beats)
    rep_valid = rep_diffs[rep_diffs > 0.14]
    rep_local_bpms = np.clip(60.0 / rep_valid, 20.0, 300.0) if len(rep_valid) > 0 else np.array([120.0])

    is_steady_tempo = False
    beat_unit_bpm = raw_beat_unit_bpm
    resid_std = 0.0
    inliers = np.ones(len(repaired_beats), dtype=bool)

    def _quarter_span_from_bpms(local_bpms: np.ndarray) -> float:
        q_bpms: list[float] = []
        n_ld = len(local_bpms)
        if n_ld >= 8:
            q_size = n_ld // 4
            for qi in range(4):
                seg = local_bpms[qi * q_size : (qi + 1) * q_size if qi < 3 else n_ld]
                if len(seg) >= 2:
                    q_bpms.append(float(np.median(seg)))
        elif n_ld >= 4:
            half = n_ld // 2
            q_bpms = [float(np.median(local_bpms[:half])), float(np.median(local_bpms[half:]))]
        return (max(q_bpms) - min(q_bpms)) if len(q_bpms) >= 2 else 0.0

    # Restrict steady click-lock test to consistent-meter tracks
    uniform_meter = len(set(bar_sigs[1:] if has_pickup_bar else bar_sigs)) <= 1
    if len(repaired_beats) >= 6 and uniform_meter:
        slope, intercept, inliers, inlier_frac, inlier_std = _fit_huber_steady_line(repaired_beats)
        resid_std = inlier_std
        q_span = _quarter_span_from_bpms(rep_local_bpms)

        if slope > 0.15 and inlier_frac >= 0.80 and inlier_std < 0.0065 and q_span <= 0.75:
            is_steady_tempo = True
            beat_unit_bpm = float(np.clip(60.0 / slope, 20.0, 300.0))
        elif int(np.sum(anchor_mask)) >= 8:
            # Steady drop preceded by a long drumless intro that drifted >22 ms off drop pocket
            d_idx = np.where(anchor_mask)[0].astype(np.float64)
            d_times = repaired_beats[anchor_mask]
            d_slope, d_int = np.polyfit(d_idx, d_times, 1)
            if d_slope > 0.15:
                for _ in range(12):
                    dr = d_times - (d_int + d_slope * d_idx)
                    abs_dr = np.abs(dr)
                    w_d = np.where(abs_dr <= 0.015, 1.0, 0.015 / np.maximum(abs_dr, 1e-9))
                    ws_d = float(np.sum(w_d))
                    if ws_d <= 1e-9:
                        break
                    mx_d = float(np.sum(w_d * d_idx) / ws_d)
                    mt_d = float(np.sum(w_d * d_times) / ws_d)
                    dx_d = d_idx - mx_d
                    den_d = float(np.sum(w_d * dx_d * dx_d))
                    if den_d > 1e-12:
                        d_slope = float(np.sum(w_d * dx_d * (d_times - mt_d)) / den_d)
                        d_int = mt_d - d_slope * mx_d
                d_resid = d_times - (d_int + d_slope * d_idx)
                d_inliers = np.abs(d_resid) <= 0.020
                d_frac = float(np.mean(d_inliers))
                d_std = float(np.std(d_resid[d_inliers])) if np.sum(d_inliers) >= 4 else float(np.std(d_resid))
                consec_mask = anchor_mask[:-1] & anchor_mask[1:] & (rep_diffs > 0.14)
                d_local_bpms = np.clip(60.0 / rep_diffs[consec_mask], 20.0, 300.0) if np.any(consec_mask) else np.empty(0)
                d_qspan = _quarter_span_from_bpms(d_local_bpms) if len(d_local_bpms) >= 4 else 99.0
                if d_slope > 0.15 and d_frac >= 0.85 and d_std < 0.0065 and d_qspan <= 0.75:
                    is_steady_tempo = True
                    slope = float(d_slope)
                    resid_std = d_std
                    inliers = np.abs(repaired_beats - (d_int + d_slope * np.arange(len(repaired_beats), dtype=np.float64))) <= 0.022
                    beat_unit_bpm = float(np.clip(60.0 / slope, 20.0, 300.0))

    # Snap near-integer electronic BPM (checking both beat-unit BPM and DAW quarter-note BPM)
    if is_steady_tempo:
        q_bpm_cand = beat_unit_bpm * sig_factor
        if abs(q_bpm_cand - round(q_bpm_cand)) <= 0.15:
            q_bpm_cand = float(round(q_bpm_cand))
            beat_unit_bpm = q_bpm_cand / sig_factor
        elif abs(beat_unit_bpm - round(beat_unit_bpm)) <= 0.15:
            beat_unit_bpm = float(round(beat_unit_bpm))
        steady_dt = 60.0 / max(beat_unit_bpm, 20.0)
        idx_all = np.arange(len(repaired_beats), dtype=np.float64)
        drum_inliers = inliers & anchor_mask
        if int(np.sum(drum_inliers)) >= 4:
            ref_mask = drum_inliers
        elif int(np.sum(anchor_mask)) >= 6:
            ref_mask = anchor_mask
        elif np.any(inliers):
            ref_mask = inliers
        else:
            ref_mask = np.ones(len(repaired_beats), dtype=bool)
        t0_steady = max(0.0, float(np.median(repaired_beats[ref_mask] - steady_dt * idx_all[ref_mask])))
        beat_times = t0_steady + steady_dt * idx_all
        tempo_stability = float(np.clip(1.0 - resid_std * 10.0, 0.90, 1.0))
    else:
        beat_times = _smooth_rubato_beats(repaired_beats, anchor_mask=anchor_mask)
        sm_diffs = np.diff(beat_times)
        sm_valid = sm_diffs[sm_diffs > 0.14]
        sm_bpms = np.clip(60.0 / sm_valid, 20.0, 300.0) if len(sm_valid) > 0 else rep_local_bpms
        beat_unit_bpm = float(np.clip(np.median(sm_bpms), 20.0, 300.0))
        if len(sm_bpms) >= 2:
            q75, q25 = np.percentile(sm_bpms, [75.0, 25.0])
            iqr = float(q75 - q25)
            tempo_stability = float(np.clip(1.0 - (iqr / max(beat_unit_bpm, 1.0)) * 2.0, 0.0, 1.0))
        else:
            tempo_stability = 1.0

    # Sync bar_starts and downbeats cleanly with final (click-locked or smoothly curved) beat_times
    bar_start_list = [float(beat_times[int(off)]) for off in bar_beat_offsets[:-1] if int(off) < len(beat_times)]
    bar_starts = np.asarray(bar_start_list, dtype=np.float64)
    downbeats_out = np.asarray(
        bar_start_list[1:] if has_pickup_bar and len(bar_start_list) > 1 else bar_start_list,
        dtype=np.float64,
    )
    median_quarter_bpm = float(np.clip(beat_unit_bpm * sig_factor, 20.0, 300.0))

    # Build TempoPoint list anchored relative to Bar 1 Beat 1 (time_sec = 0.0) using exact segment integration BPM
    tempo_points: list[TempoPoint] = []
    t_origin = float(beat_times[0]) if len(beat_times) > 0 else 0.0

    def _seg_quarter_bpm(b_start: int, b_end: int) -> float:
        i0 = int(bar_beat_offsets[b_start])
        n_beats = len(beat_times)
        if i0 >= n_beats - 1:
            return float(np.clip(median_quarter_bpm, 20.0, 300.0))
        q_sum = 0.0
        for k in range(b_start, b_end):
            k0 = int(bar_beat_offsets[k])
            k1 = min(int(bar_beat_offsets[k + 1]), n_beats - 1)
            if k1 <= k0:
                break
            q_sum += float(k1 - k0) * (4.0 / float(max(1, bar_sigs[k][1])))
        i1 = min(n_beats - 1, int(bar_beat_offsets[b_end]))
        if i1 <= i0 or q_sum <= 1e-6:
            return float(np.clip(median_quarter_bpm, 20.0, 300.0))
        span_s = max(float(beat_times[i1] - beat_times[i0]), 1e-4)
        return float(np.clip((q_sum * 60.0) / span_s, 20.0, 300.0))

    if is_steady_tempo:
        first_sig = bar_sigs[0] if bar_sigs else primary_sig
        tempo_points.append(
            TempoPoint(
                bar=1,
                beat=1.0,
                time_sec=0.0,
                bpm=round(median_quarter_bpm, 4),
                time_sig=first_sig,
            )
        )
        prev_sig = first_sig
        for bar_idx, sig in enumerate(bar_sigs[1:], start=1):
            if sig != prev_sig:
                b0 = int(bar_beat_offsets[bar_idx])
                t_b = float(max(0.0, beat_times[min(b0, len(beat_times) - 1)] - t_origin))
                tempo_points.append(
                    TempoPoint(
                        bar=bar_idx + 1,
                        beat=1.0,
                        time_sec=round(t_b, 6),
                        bpm=round(median_quarter_bpm, 4),
                        time_sig=sig,
                    )
                )
                prev_sig = sig
    else:
        # Select bar-boundary change points where smooth bar tempo diverges >= 1.2 quarter-BPM or meter shifts
        anchor_bars: list[int] = [0]
        last_q_bpm: float | None = None
        last_sig: tuple[int, int] | None = None
        n_beats = len(beat_times)
        for bar_idx in range(len(bar_bpbs)):
            b0 = int(bar_beat_offsets[bar_idx])
            if b0 >= n_beats - 1:
                break
            b1_avail = min(n_beats - 1, int(bar_beat_offsets[bar_idx + 1]))
            sig = bar_sigs[bar_idx]
            q_bar_bpm = _seg_quarter_bpm(bar_idx, bar_idx + 1)
            if bar_idx == 0:
                last_q_bpm = q_bar_bpm
                last_sig = sig
            elif (b1_avail - b0) >= max(2, bar_bpbs[bar_idx]) and (
                last_sig != sig or (last_q_bpm is not None and abs(q_bar_bpm - last_q_bpm) >= 1.2)
            ):
                anchor_bars.append(bar_idx)
                last_q_bpm = q_bar_bpm
                last_sig = sig

        for k, a_bar in enumerate(anchor_bars):
            next_bar = anchor_bars[k + 1] if k + 1 < len(anchor_bars) else len(bar_bpbs)
            if next_bar <= a_bar:
                continue
            b0 = int(bar_beat_offsets[a_bar])
            t_b = float(max(0.0, beat_times[min(b0, len(beat_times) - 1)] - t_origin)) if a_bar > 0 else 0.0
            seg_bpm = _seg_quarter_bpm(a_bar, next_bar)
            tempo_points.append(
                TempoPoint(
                    bar=a_bar + 1,
                    beat=1.0,
                    time_sec=round(t_b, 6),
                    bpm=round(seg_bpm, 4),
                    time_sig=bar_sigs[a_bar],
                )
            )

    if not tempo_points:
        tempo_points.append(
            TempoPoint(
                bar=1,
                beat=1.0,
                time_sec=0.0,
                bpm=round(median_quarter_bpm, 4),
                time_sig=primary_sig,
            )
        )

    grid = BeatGrid(
        beats=beat_times.copy(),
        downbeats=downbeats_out,
        bar_starts=bar_starts,
        time_sig=primary_sig,
        median_bpm=round(median_quarter_bpm, 2),
        tempo_stability=round(tempo_stability, 4),
        total_bars=total_bars,
        beat_times_sec=beat_times,
        bar_beat_offsets=bar_beat_offsets,
        bar_bpbs=bar_bpbs,
    )
    return grid, tempo_points


def _map_section_label(raw_label: str) -> SectionLabel:
    norm = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "intro": SectionLabel.INTRO,
        "start": SectionLabel.INTRO,
        "verse": SectionLabel.VERSE,
        "pre_chorus": SectionLabel.PRE_CHORUS,
        "prechorus": SectionLabel.PRE_CHORUS,
        "chorus": SectionLabel.CHORUS,
        "inst": SectionLabel.OTHER,
        "instrumental": SectionLabel.OTHER,
        "drop": SectionLabel.DROP,
        "bridge": SectionLabel.BRIDGE,
        "break": SectionLabel.BREAKDOWN,
        "breakdown": SectionLabel.BREAKDOWN,
        "solo": SectionLabel.SOLO,
        "outro": SectionLabel.OUTRO,
        "end": SectionLabel.OUTRO,
    }
    return mapping.get(norm, SectionLabel.OTHER)


def snap_sections_to_downbeats(
    raw_segments: Sequence[tuple[float, float, str]],
    grid: BeatGrid,
    active_end_sec: float | None = None,
) -> list[tuple[str, SectionLabel, int, int]]:
    """Snap `allin1-mlx` segment timestamps to contiguous downbeat bar intervals `[start_bar, end_bar)`."""
    if active_end_sec is not None:
        raw_bar = grid.bar_for_time(active_end_sec)
        if raw_bar >= 3 and (raw_bar - 1) < len(grid.bar_starts):
            bar_start = float(grid.bar_starts[raw_bar - 1])
            beat_dt = grid.beat_duration_sec()
            if (active_end_sec - bar_start) < 0.40 * beat_dt:
                raw_bar -= 1
        active_bars = max(2, raw_bar)
    else:
        active_bars = max(2, grid.total_bars)
    total_bars = max(2, min(grid.total_bars, active_bars))
    end_bar_limit = total_bars + 1

    if not raw_segments:
        return [("section_1", SectionLabel.VERSE, 1, end_bar_limit)]

    snapped: list[tuple[SectionLabel, int, int]] = []
    for start_s, end_s, label_str in raw_segments:
        label = _map_section_label(label_str)
        # Skip zero-length marker tags like 'start' / 'end' if very short (< 0.5s)
        if (end_s - start_s) < 0.5 and label_str.lower() in {"start", "end"}:
            continue
        s_bar = grid.bar_for_time(start_s)
        e_bar = grid.bar_for_time(end_s)
        if e_bar <= s_bar:
            e_bar = s_bar + 1
        snapped.append((label, s_bar, min(e_bar, end_bar_limit)))

    if not snapped:
        return [("section_1", SectionLabel.VERSE, 1, end_bar_limit)]

    # Make contiguous & non-overlapping from bar 1..=end_bar_limit
    normalized: list[tuple[SectionLabel, int, int]] = []
    cur_start = 1
    for label, _, raw_end in snapped:
        if cur_start >= end_bar_limit:
            break
        e_bar = max(cur_start + 1, min(raw_end, end_bar_limit))
        normalized.append((label, cur_start, e_bar))
        cur_start = e_bar

    if not normalized:
        normalized.append((SectionLabel.VERSE, 1, end_bar_limit))
    elif normalized[-1][2] < end_bar_limit:
        lbl, sb, _ = normalized[-1]
        normalized[-1] = (lbl, sb, end_bar_limit)

    counts: Dict[SectionLabel, int] = {}
    out: list[tuple[str, SectionLabel, int, int]] = []
    for lbl, sb, eb in normalized:
        counts[lbl] = counts.get(lbl, 0) + 1
        sec_id = f"{lbl.value}_{counts[lbl]}"
        out.append((sec_id, lbl, sb, eb))
    return out


def _compute_stem_section_raw_features(
    audio_mono: np.ndarray,
    sr: int,
    onsets_sec: Sequence[float],
    section_spans_sec: Sequence[tuple[str, float, float]],
) -> tuple[dict[str, tuple[float, float, float]], tuple[float, float, float]]:
    """Compute `(rms, onset_density, spectral_flux)` per section and overall for a stem."""
    hop = 512
    onset_env = librosa.onset.onset_strength(y=audio_mono, sr=sr, hop_length=hop)
    rms_frames = librosa.feature.rms(y=audio_mono, frame_length=2048, hop_length=hop)[0]

    per_sec: dict[str, tuple[float, float, float]] = {}
    for sec_id, t0, t1 in section_spans_sec:
        dur = max(0.05, t1 - t0)
        s0 = max(0, int(t0 * sr))
        s1 = min(len(audio_mono), max(s0 + 1, int(t1 * sr)))
        seg = audio_mono[s0:s1]
        rms = float(np.sqrt(np.mean(np.square(seg)))) if len(seg) > 0 else 0.0

        f0 = max(0, librosa.time_to_frames(t0, sr=sr, hop_length=hop))
        f1 = min(len(onset_env), max(f0 + 1, librosa.time_to_frames(t1, sr=sr, hop_length=hop)))
        flux = float(np.mean(onset_env[f0:f1])) if f1 > f0 else 0.0

        count = sum(1 for t in onsets_sec if t0 <= t < t1)
        density = count / dur
        per_sec[sec_id] = (rms, density, flux)

    overall_rms = float(np.mean(rms_frames)) if len(rms_frames) > 0 else 0.0
    total_dur = max(0.05, len(audio_mono) / sr)
    overall_density = len(onsets_sec) / total_dur
    overall_flux = float(np.mean(onset_env)) if len(onset_env) > 0 else 0.0
    return per_sec, (overall_rms, overall_density, overall_flux)


def _measure_decay_ms(audio_mono: np.ndarray, sr: int, onset_s: float, next_onset_s: float | None) -> float:
    start_idx = max(0, int(onset_s * sr))
    max_samples = int(0.65 * sr)
    if next_onset_s is not None:
        max_samples = min(max_samples, max(int(0.03 * sr), int((next_onset_s - onset_s) * sr)))
    end_idx = min(len(audio_mono), start_idx + max_samples)
    seg = np.abs(audio_mono[start_idx:end_idx])
    if len(seg) < 64:
        return 60.0

    hop = 128
    win = 256
    frames = []
    for i in range(0, max(1, len(seg) - win), hop):
        frames.append(float(np.sqrt(np.mean(np.square(seg[i : i + win])))))
    if not frames:
        return 60.0
    env = np.asarray(frames, dtype=np.float64)
    peak = float(np.max(env))
    if peak <= 1e-6:
        return 50.0
    peak_idx = int(np.argmax(env))
    thresh = peak * 0.12  # ~ -18.4 dB decay
    below = np.where(env[peak_idx:] <= thresh)[0]
    if len(below) > 0:
        decay_samples = (peak_idx + int(below[0])) * hop
    else:
        decay_samples = len(seg)
    return float((decay_samples / sr) * 1000.0)


def _estimate_tom_fundamental_hz(
    audio_mono: np.ndarray,
    sr: int,
    onset_s: float,
    next_onset_s: float | None,
) -> float:
    """Estimate dominant tom fundamental in 45-360 Hz via harmonic-weighted HPS FFT scoring."""
    start_idx = max(0, int((onset_s - 0.004) * sr))
    max_samples = int(0.160 * sr)
    if next_onset_s is not None:
        max_samples = min(
            max_samples, max(int(0.035 * sr), int((next_onset_s - onset_s) * sr))
        )
    end_idx = min(len(audio_mono), start_idx + max_samples)
    seg = audio_mono[start_idx:end_idx]
    if len(seg) < 256:
        return 110.0

    seg = seg.astype(np.float64, copy=False) - float(np.mean(seg))
    try:
        from scipy.signal import butter, sosfilt

        sos = butter(2, 42.0, btype="highpass", fs=float(sr), output="sos")
        seg = sosfilt(sos, seg)
    except Exception:
        pass
    win = np.hanning(len(seg))
    n_fft = 16384
    spec = np.abs(np.fft.rfft(seg * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    lo_bin = int(np.searchsorted(freqs, 46.0, side="left"))
    hi_bin = int(np.searchsorted(freqs, 360.0, side="right")) - 1
    if hi_bin <= lo_bin:
        return 110.0

    band = spec[lo_bin : hi_bin + 1]
    peak_band = float(np.max(band))
    if peak_band <= 1e-9:
        return 110.0

    # Harmonic-weighted HPS prevents 2f / f/2 octave errors while tolerating pure sine synthetic toms
    idx_slice = np.arange(lo_bin, hi_bin + 1)
    s1 = spec[idx_slice]
    s2 = spec[np.minimum(len(spec) - 1, idx_slice * 2)]
    s3 = spec[np.minimum(len(spec) - 1, idx_slice * 3)]
    hps_score = 0.72 * s1 + 0.19 * s2 + 0.09 * s3
    hps_score = hps_score * (s1 >= 0.20 * peak_band)

    rel_idx = int(np.argmax(hps_score)) if float(np.max(hps_score)) > 0 else int(np.argmax(band))
    bin_idx = lo_bin + rel_idx
    delta = 0.0
    if 0 < bin_idx < len(spec) - 1:
        alpha = float(spec[bin_idx - 1])
        beta = float(spec[bin_idx])
        gamma = float(spec[bin_idx + 1])
        denom = alpha - 2.0 * beta + gamma
        if abs(denom) > 1e-12:
            delta = float(np.clip(0.5 * (alpha - gamma) / denom, -0.5, 0.5))

    df = sr / float(n_fft)
    return float(np.clip((bin_idx + delta) * df, 45.0, 360.0))


def _kmeans_1d_deterministic(
    values: Sequence[float], k: int
) -> tuple[list[float], list[int], float]:
    """Deterministically cluster sorted-order 1D semitone values into k ascending centroids."""
    lo, hi = min(values), max(values)
    if k <= 1 or abs(hi - lo) < 1e-9:
        center = sum(values) / float(len(values))
        sse = sum((v - center) ** 2 for v in values)
        return [center], [0] * len(values), sse

    centroids = [lo + (hi - lo) * (i / float(k - 1)) for i in range(k)]
    assignments = [0] * len(values)
    for _ in range(24):
        new_assign = [
            min(range(k), key=lambda c: (abs(v - centroids[c]), c)) for v in values
        ]
        if new_assign == assignments and _ > 0:
            break
        assignments = new_assign
        for c in range(k):
            members = [v for v, a in zip(values, assignments) if a == c]
            if members:
                centroids[c] = sum(members) / float(len(members))

    # Drop empty clusters and canonicalize centroid order ascending
    populated = sorted(
        (centroids[c], [i for i, a in enumerate(assignments) if a == c])
        for c in range(k)
        if any(a == c for a in assignments)
    )
    final_centroids = [c for c, _ in populated]
    final_assign = [0] * len(values)
    for new_idx, (_, idxs) in enumerate(populated):
        for i in idxs:
            final_assign[i] = new_idx
    sse = sum((values[i] - final_centroids[final_assign[i]]) ** 2 for i in range(len(values)))
    return final_centroids, final_assign, sse


def _midi_to_hz(midi_val: float) -> float:
    return float(440.0 * (2.0 ** ((midi_val - 69.0) / 12.0)))


def _role_for_single_tom_hz(f0_hz: float) -> StemRole:
    if f0_hz < 88.0:
        return StemRole.DRUM_TOM_LOW
    if f0_hz <= 135.0:
        return StemRole.DRUM_TOM_MID
    return StemRole.DRUM_TOM_HI


def _classify_tom_hits(
    hits_with_f0: Sequence[tuple[float, float, float, float]],
) -> list[StemRole]:
    """Map tom `(t_s, pk, dec_ms, f0_hz)` hits deterministically to LOW/MID/HI roles."""
    if not hits_with_f0:
        return []
    semis = [69.0 + 12.0 * math.log2(max(20.0, h[3]) / 440.0) for h in hits_with_f0]
    span = max(semis) - min(semis)
    if len(hits_with_f0) == 1 or span < 2.5:
        median_hz = float(np.median([h[3] for h in hits_with_f0]))
        role = _role_for_single_tom_hz(median_hz)
        return [role] * len(hits_with_f0)

    _, _, sse1 = _kmeans_1d_deterministic(semis, 1)
    c2, a2, sse2 = _kmeans_1d_deterministic(semis, 2)
    min_gap2 = min((c2[i + 1] - c2[i] for i in range(len(c2) - 1)), default=0.0)
    if len(c2) < 2 or min_gap2 < 2.2 or sse2 > 0.72 * max(sse1, 1e-9):
        median_hz = float(np.median([h[3] for h in hits_with_f0]))
        role = _role_for_single_tom_hz(median_hz)
        return [role] * len(hits_with_f0)

    c3, a3, sse3 = _kmeans_1d_deterministic(semis, 3)
    min_gap3 = min((c3[i + 1] - c3[i] for i in range(len(c3) - 1)), default=0.0)
    if (
        len(c3) == 3
        and span >= 4.8
        and min_gap3 >= 2.2
        and (sse3 <= 0.45 * max(sse2, 1e-9) or (span >= 5.5 and sse3 <= 0.60 * max(sse2, 1e-9)))
    ):
        role_by_cluster = (
            StemRole.DRUM_TOM_LOW,
            StemRole.DRUM_TOM_MID,
            StemRole.DRUM_TOM_HI,
        )
        return [role_by_cluster[idx] for idx in a3]

    c0_hz, c1_hz = _midi_to_hz(c2[0]), _midi_to_hz(c2[1])
    gap_st = c2[1] - c2[0]
    if c0_hz < 95.0 and (gap_st >= 6.5 or c1_hz >= 138.0):
        role_pair = (StemRole.DRUM_TOM_LOW, StemRole.DRUM_TOM_HI)
    elif c0_hz < 95.0:
        role_pair = (StemRole.DRUM_TOM_LOW, StemRole.DRUM_TOM_MID)
    else:
        role_pair = (StemRole.DRUM_TOM_MID, StemRole.DRUM_TOM_HI)
    return [role_pair[idx] for idx in a2]


def _gate_audio_to_hit_windows(
    audio_mono: np.ndarray,
    sr: int,
    bucket_hits: Sequence[tuple[float, float, float]],
    all_onset_times: Sequence[float],
) -> np.ndarray:
    """Extract waveform energy attributable to a sub-stem's onset windows using 5 ms Hann tapers."""
    gated = np.zeros_like(audio_mono)
    next_lookup = {
        float(t): (float(all_onset_times[i + 1]) if i + 1 < len(all_onset_times) else None)
        for i, t in enumerate(all_onset_times)
    }
    fade_target = max(16, int(round(0.005 * sr)))
    for t_s, _, _ in bucket_hits:
        s0 = max(0, int((t_s - 0.005) * sr))
        max_end = t_s + 0.350
        nxt = next_lookup.get(float(t_s))
        if nxt is not None:
            max_end = min(max_end, max(t_s + 0.030, nxt - 0.003))
        s1 = min(len(audio_mono), int(max_end * sr))
        if s1 > s0:
            seg = audio_mono[s0:s1].copy()
            fade_n = min(fade_target, len(seg) // 3)
            if fade_n > 1:
                taper = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32))
                seg[:fade_n] *= taper
                seg[-fade_n:] *= taper[::-1]
            gated[s0:s1] += seg
    return gated


def _estimate_swing_ratio(onset_times_sec: Sequence[float], grid: BeatGrid) -> float:
    """Estimate swing feel on clean off-beat 8ths (`0.42..0.70`), ignoring 16ths and triplets."""
    if len(onset_times_sec) < 4:
        return 0.5
    by_beat: dict[int, list[float]] = {}
    for t_s in onset_times_sec:
        abs_b = grid.time_to_abs_beat(float(t_s))
        beat_i = int(math.floor(abs_b + 0.11))
        frac = abs_b - float(beat_i)
        if -0.11 <= frac < 0.89:
            by_beat.setdefault(beat_i, []).append(frac)

    offbeats: list[float] = []
    for fracs in by_beat.values():
        has_straight_16 = any((0.20 <= f <= 0.30) or (0.71 <= f <= 0.80) for f in fracs)
        has_triplet = any(0.29 <= f <= 0.38 for f in fracs)
        if has_straight_16 or has_triplet:
            continue
        for f in fracs:
            if 0.42 <= f <= 0.70:
                offbeats.append(f)

    if len(offbeats) < 4:
        return 0.5
    med = float(np.median(offbeats))
    if abs(med - 0.50) <= 0.035:
        return 0.5
    return float(round(np.clip(med, 0.50, 0.72), 4))


def _append_percussive_stem(
    raw_stems: list[dict],
    raw_energy_map: dict[str, dict[str, tuple[float, float, float]]],
    *,
    stem_id: str,
    role: StemRole,
    midi_note: int,
    hits: Sequence[tuple[float, float, float]],
    max_peak: float,
    kit_presence: float = 1.0,
    stem_audio: np.ndarray,
    sr: int,
    grid: BeatGrid,
    section_spans_sec: Sequence[tuple[str, float, float]],
) -> None:
    if not hits:
        return
    events = _build_drum_events(hits, max_peak, grid, kit_presence=kit_presence)
    hit_times = [h[0] for h in hits]
    per_sec, overall_raw = _compute_stem_section_raw_features(
        stem_audio, sr, hit_times, section_spans_sec
    )
    raw_energy_map[stem_id] = per_sec
    raw_stems.append(
        {
            "id": stem_id,
            "role": role,
            "domain": StemDomain.PERCUSSIVE,
            "register_low": midi_note,
            "register_high": midi_note,
            "robust_register_low": midi_note,
            "robust_register_high": midi_note,
            "swing_ratio": _estimate_swing_ratio(hit_times, grid),
            "events": events,
            "overall_raw": overall_raw,
        }
    )


def _rolling_window_rms(audio: np.ndarray, sr: int, win_sec: float) -> tuple[float, float]:
    """Compute noise-floor p25 RMS and maximum localized window RMS."""
    overall = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) > 0 else 0.0
    frame_len = max(128, int(round(win_sec * sr)))
    hop = max(64, frame_len // 2)
    if len(audio) <= frame_len:
        return overall, overall
    rms_vals = librosa.feature.rms(y=audio, frame_length=frame_len, hop_length=hop, center=False)[0]
    if len(rms_vals) == 0:
        return overall, overall
    return float(np.percentile(rms_vals, 25)), float(np.max(rms_vals))


def _bandpass_rms(audio: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> np.ndarray:
    """Compute zero-phase filtered mono signal in `[lo_hz, hi_hz]` (eliminates causal IIR lag)."""
    try:
        from scipy.signal import butter, sosfilt, sosfiltfilt

        nyq = 0.5 * sr
        lo = max(15.0, lo_hz) / nyq
        hi = min(nyq * 0.96, hi_hz) / nyq
        if hi <= lo:
            return audio
        sos = butter(2, [lo, hi], btype="bandpass", output="sos")
        if len(audio) > 3 * (2 * len(sos) + 1):
            return sosfiltfilt(sos, audio).astype(np.float32, copy=False)
        return sosfilt(sos, audio).astype(np.float32, copy=False)
    except Exception:
        return audio


def _window_rms(audio: np.ndarray, sr: int, t_sec: float, pre_s: float = 0.004, post_s: float = 0.036) -> float:
    s0 = max(0, int((t_sec - pre_s) * sr))
    s1 = min(len(audio), int((t_sec + post_s) * sr))
    if s1 <= s0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio[s0:s1]))))


def _refine_drum_onset_sec(
    band: np.ndarray,
    sr: int,
    raw_t_sec: float,
    *,
    is_transient_hf: bool,
) -> float:
    """Refine SuperFlux candidate time onto the true transient rise point without pre-hit backtrack drift."""
    win = 128
    hop = 64  # ~1.45 ms precision
    search_pre = 0.015
    search_post = 0.018
    s0 = max(0, int((raw_t_sec - search_pre) * sr))
    s1 = min(len(band), int((raw_t_sec + search_post + 0.010) * sr))
    seg = band[s0:s1]
    if len(seg) < win + hop:
        return max(0.0, raw_t_sec)

    pad = np.pad(seg.astype(np.float64), (win, 0))
    sq = np.cumsum(pad * pad)
    env = np.sqrt(np.maximum(0.0, sq[win::hop] - sq[:-win:hop]) / float(win))
    if len(env) < 3:
        return max(0.0, raw_t_sec)

    pk_idx = int(np.argmax(env))
    pk_val = float(env[pk_idx])
    if pk_val <= 1e-6:
        return max(0.0, raw_t_sec)

    pre_floor = float(np.min(env[: max(1, pk_idx)]))
    thresh = pre_floor + (0.22 if is_transient_hf else 0.28) * (pk_val - pre_floor)
    onset_idx = pk_idx
    back_limit = max(0, pk_idx - int(round(0.010 * sr / hop)))
    for i in range(pk_idx, back_limit - 1, -1):
        if env[i] >= thresh:
            onset_idx = i
        else:
            break

    refined = (s0 + onset_idx * hop) / float(sr)
    if refined < 0.012:
        return 0.0
    return max(0.0, refined)


def _superflux_onsets(
    mono: np.ndarray,
    sr: int,
    lo_hz: float,
    hi_hz: float,
    *,
    delta: float = 0.055,
    wait_ms: float = 28.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-padded front/tail 2.9 ms SuperFlux peak picker with attack-rise refinement (no flux backtracking)."""
    from scipy.ndimage import maximum_filter1d

    if len(mono) == 0:
        return np.array([], dtype=np.float64), mono

    pad_front = 4096
    pad_back = 1024
    padded = np.concatenate(
        [
            np.zeros(pad_front, dtype=np.float32),
            mono.astype(np.float32, copy=False),
            np.zeros(pad_back, dtype=np.float32),
        ]
    )
    band_padded = _bandpass_rms(padded, sr, lo_hz, hi_hz)
    band = band_padded[pad_front : pad_front + len(mono)]

    hop = 128
    n_fft = 2048 if lo_hz < 300.0 else 1024
    stft_mag = np.abs(librosa.stft(y=band_padded, n_fft=n_fft, hop_length=hop, center=True))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    lo_bin = int(np.searchsorted(freqs, max(25.0, lo_hz), side="left"))
    hi_bin = int(np.searchsorted(freqs, min(18000.0, hi_hz), side="right")) - 1
    if hi_bin < lo_bin or stft_mag.shape[1] < 4:
        return np.array([], dtype=np.float64), band

    sub_mag = stft_mag[lo_bin : hi_bin + 1]
    log_s = np.log1p(28.0 * sub_mag)
    max_prev = maximum_filter1d(log_s, size=min(3, log_s.shape[0]), axis=0)
    lag = 2
    diff = np.maximum(0.0, log_s[:, lag:] - max_prev[:, :-lag])
    flux = np.pad(np.sum(diff, axis=0), (lag, 0))
    if float(np.max(flux)) <= 1e-8:
        return np.array([], dtype=np.float64), band
    wait_frames = max(2, int(round((wait_ms / 1000.0) * sr / hop)))
    raw_times = (
        librosa.onset.onset_detect(
            onset_envelope=flux,
            sr=sr,
            hop_length=hop,
            units="time",
            delta=delta,
            wait=wait_frames,
            pre_max=2,
            post_max=2,
            pre_avg=6,
            post_avg=6,
            backtrack=False,
        )
        - (pad_front / float(sr))
    )

    is_hf = lo_hz >= 1200.0
    min_sep = (wait_ms / 1000.0) * 0.78
    refined: list[float] = []
    for raw_t in raw_times:
        if raw_t < -0.025 or raw_t > (len(mono) / float(sr)) - 0.005:
            continue
        t_ref = _refine_drum_onset_sec(band, sr, max(0.0, float(raw_t)), is_transient_hf=is_hf)
        if not refined or (t_ref - refined[-1]) >= min_sep:
            refined.append(t_ref)
    return np.asarray(refined, dtype=np.float64), band


def _extract_drum_perc_residual_stem(
    raw_stems: list[dict],
    raw_energy_map: dict[str, dict[str, tuple[float, float, float]]],
    *,
    mix_mono: np.ndarray,
    loaded_mono: dict[str, np.ndarray],
    existing_hit_times: Sequence[float],
    bus_max_peak: float,
    sr: int,
    grid: BeatGrid,
    section_spans_sec: Sequence[tuple[str, float, float]],
) -> None:
    """Detect independent auxiliary percussion (`perc_1`, MIDI 54) from the 6-stem drum residual."""
    sub_keys = [
        k
        for k in ("kick", "snare", "toms", "hihat", "ride", "crash")
        if k in loaded_mono and len(loaded_mono[k]) > 0
    ]
    if len(sub_keys) < 2 or len(mix_mono) < 512:
        return

    n_align = min([len(mix_mono)] + [len(loaded_mono[k]) for k in sub_keys])
    if n_align < 512:
        return

    mix_slice = mix_mono[:n_align]
    resid_sum = np.zeros(n_align, dtype=np.float64)
    for k in sub_keys:
        resid_sum += loaded_mono[k][:n_align].astype(np.float64, copy=False)
    perc_resid = (mix_slice.astype(np.float64, copy=False) - resid_sum).astype(np.float32)

    mix_rms = float(np.sqrt(np.mean(np.square(mix_slice))))
    resid_rms = float(np.sqrt(np.mean(np.square(perc_resid))))
    noise_p25, win_peak = _rolling_window_rms(perc_resid, sr, 0.04)
    snr = win_peak / max(noise_p25, 1e-6)
    if resid_rms < max(1.5e-3, 0.04 * mix_rms) or snr < 5.5:
        return

    onset_times, resid_band = _superflux_onsets(
        perc_resid, sr, 350.0, 14000.0, delta=0.065, wait_ms=40.0
    )
    if len(onset_times) < 4:
        return

    noise_p25_band, _ = _rolling_window_rms(resid_band, sr, 0.04)
    raw_rms_vals = [
        _window_rms(resid_band, sr, float(t_s), pre_s=0.002, post_s=0.025)
        for t_s in onset_times
    ]
    resid_p95 = float(np.percentile(raw_rms_vals, 95))
    min_hit_rms = max(0.003, 2.5 * noise_p25_band, 0.08 * resid_p95)

    sorted_existing = sorted(float(t) for t in existing_hit_times)
    clean_hits: list[tuple[float, float, float]] = []
    for idx, (t_raw, resid_hit_rms) in enumerate(zip(onset_times, raw_rms_vals)):
        t_s = float(t_raw)
        if resid_hit_rms < min_hit_rms:
            continue

        pos = bisect_left(sorted_existing, t_s)
        near_existing = (
            (pos > 0 and abs(t_s - sorted_existing[pos - 1]) <= 0.025)
            or (pos < len(sorted_existing) and abs(sorted_existing[pos] - t_s) <= 0.025)
        )
        if near_existing:
            mix_hit_rms = _window_rms(mix_slice, sr, t_s, pre_s=0.002, post_s=0.025)
            if t_s >= 0.029:
                pre_s0 = max(0, int((t_s - 0.029) * sr))
                pre_s1 = max(pre_s0 + 1, int((t_s - 0.004) * sr))
                resid_pre_rms = float(np.sqrt(np.mean(np.square(resid_band[pre_s0:pre_s1]))))
            else:
                resid_pre_rms = 0.0
            if resid_hit_rms < 0.35 * mix_hit_rms or resid_hit_rms < 1.8 * resid_pre_rms:
                continue

        next_t = float(onset_times[idx + 1]) if idx + 1 < len(onset_times) else None
        dec_ms = _measure_decay_ms(perc_resid, sr, t_s, next_t)
        clean_hits.append((t_s, resid_hit_rms, dec_ms))

    if len(clean_hits) < 4:
        return

    max_pk = float(np.percentile([h[1] for h in clean_hits], 95))
    kit_presence = float(
        np.clip((max(max_pk, 1e-6) / max(bus_max_peak, 1e-5)) ** 0.28, 0.62, 1.0)
    )
    _append_percussive_stem(
        raw_stems,
        raw_energy_map,
        stem_id="perc_1",
        role=StemRole.DRUM_PERC,
        midi_note=54,
        hits=clean_hits,
        max_peak=max_pk,
        kit_presence=kit_presence,
        stem_audio=perc_resid,
        sr=sr,
        grid=grid,
        section_spans_sec=section_spans_sec,
    )


def extract_drum_stems_neural(
    neural_hits: dict[str, Sequence[object]],
    drums_mix_wav: Path,
    drum_wavs: dict[str, Path],
    grid: BeatGrid,
    section_spans_sec: Sequence[tuple[str, float, float]],
) -> tuple[list[dict], dict[str, dict[str, tuple[float, float, float]]]]:
    """Build 10-role percussive `RhythmicEvent` stems from `DrumTranscriber` predictions + stem energy."""
    sr = 44100
    role_spec: dict[str, tuple[str, StemRole, int, str]] = {
        "drum_kick": ("kick_1", StemRole.DRUM_KICK, 36, "kick"),
        "drum_snare": ("snare_1", StemRole.DRUM_SNARE, 38, "snare"),
        "drum_clap": ("clap_1", StemRole.DRUM_CLAP, 39, "snare"),
        "drum_closed_hh": ("closed_hh_1", StemRole.DRUM_CLOSED_HH, 42, "hihat"),
        "drum_open_hh": ("open_hh_1", StemRole.DRUM_OPEN_HH, 46, "hihat"),
        "drum_tom_low": ("tom_low_1", StemRole.DRUM_TOM_LOW, 41, "toms"),
        "drum_tom_mid": ("tom_mid_1", StemRole.DRUM_TOM_MID, 45, "toms"),
        "drum_tom_hi": ("tom_hi_1", StemRole.DRUM_TOM_HI, 48, "toms"),
        "drum_crash": ("crash_1", StemRole.DRUM_CRASH, 49, "crash"),
        "drum_ride": ("ride_1", StemRole.DRUM_RIDE, 51, "ride"),
    }

    mix_data, mix_sr = sf.read(drums_mix_wav, dtype="float32")
    mix_mono = np.mean(mix_data, axis=1) if mix_data.ndim > 1 else mix_data
    if mix_sr != sr:
        mix_mono = librosa.resample(mix_mono, orig_sr=mix_sr, target_sr=sr)

    loaded_mono: dict[str, np.ndarray] = {}
    for sub_name, wav_path in sorted(drum_wavs.items()):
        if not wav_path.is_file():
            continue
        data, file_sr = sf.read(wav_path, dtype="float32")
        mono = np.mean(data, axis=1) if data.ndim > 1 else data
        if file_sr != sr:
            mono = librosa.resample(mono, orig_sr=file_sr, target_sr=sr)
        loaded_mono[sub_name] = mono

    role_band_hz: dict[str, tuple[float, float]] = {
        "drum_kick": (35.0, 160.0),
        "drum_snare": (150.0, 4500.0),
        "drum_clap": (150.0, 4500.0),
        "drum_tom_low": (60.0, 1200.0),
        "drum_tom_mid": (80.0, 1600.0),
        "drum_tom_hi": (100.0, 2200.0),
        "drum_closed_hh": (2200.0, 16000.0),
        "drum_open_hh": (2200.0, 16000.0),
        "drum_crash": (2000.0, 16000.0),
        "drum_ride": (2000.0, 16000.0),
    }
    mix_band_cache: dict[tuple[float, float], np.ndarray] = {}

    roles_by_sep: dict[str, list[str]] = {}
    active_hits: dict[str, list[object]] = {}
    kick_sep_mono = loaded_mono.get("kick")
    sparse_stem_guard_roles = (
        "drum_tom_low",
        "drum_tom_mid",
        "drum_tom_hi",
        "drum_ride",
        "drum_crash",
    )
    for role_key, hits in sorted(neural_hits.items()):
        if role_key not in role_spec or not hits:
            continue
        sep_k = role_spec[role_key][3]
        sub_mono = loaded_mono.get(sep_k)
        alt_mono = loaded_mono.get("hihat") if role_key == "drum_clap" else None
        kept: list[object] = []
        for h in hits:
            t_s = float(h.time_sec)  # type: ignore[attr-defined]
            mix_rms = _window_rms(mix_mono, sr, t_s, pre_s=0.005, post_s=0.045)
            if mix_rms < 3.0e-4:
                continue
            if sub_mono is not None and len(sub_mono) > 0:
                sub_rms = _window_rms(sub_mono, sr, t_s, pre_s=0.005, post_s=0.045)
                if alt_mono is not None and len(alt_mono) > 0:
                    sub_rms = max(sub_rms, _window_rms(alt_mono, sr, t_s, pre_s=0.005, post_s=0.045))
                if role_key in sparse_stem_guard_roles and sub_rms < max(8.0e-4, 0.015 * mix_rms):
                    continue
                if (
                    role_key == "drum_tom_low"
                    and kick_sep_mono is not None
                    and len(kick_sep_mono) > 0
                    and sub_rms < 0.015
                ):
                    k_sep_rms = _window_rms(kick_sep_mono, sr, t_s, pre_s=0.005, post_s=0.045)
                    if k_sep_rms > 4.5 * sub_rms:
                        continue
                conf = float(h.confidence)  # type: ignore[attr-defined]
                if conf < 0.50 and sub_rms < max(3.5e-4, 0.03 * mix_rms):
                    band_hz = role_band_hz[role_key]
                    if band_hz not in mix_band_cache:
                        mix_band_cache[band_hz] = _bandpass_rms(mix_mono, sr, band_hz[0], band_hz[1])
                    band_rms = _window_rms(mix_band_cache[band_hz], sr, t_s, pre_s=0.005, post_s=0.045)
                    if band_rms < max(3.5e-4, 0.03 * mix_rms):
                        continue
            kept.append(h)
        if kept:
            active_hits[role_key] = kept
            roles_by_sep.setdefault(sep_k, []).append(role_key)

    # Conservative sub-bass kick recovery using DrumSeparator6's kick.wav for masked backbeats/crashes
    kick_mono = loaded_mono.get("kick")
    if kick_mono is not None and len(kick_mono) > 0 and len(mix_mono) > 0:
        kick_sub = _bandpass_rms(kick_mono, sr, 35.0, 130.0)
        mix_sub = _bandpass_rms(mix_mono, sr, 35.0, 130.0)
        confirmed_kicks = list(active_hits.get("drum_kick", []))
        sf_times, _ = _superflux_onsets(kick_mono, sr, 35.0, 160.0, delta=0.055, wait_ms=52.0)

        has_strong_sub = bool(confirmed_kicks) or (
            len(sf_times) > 0 and float(np.max(np.abs(kick_sub))) >= 0.015
        )
        if has_strong_sub:
            ref_k_list: list[float] = []
            ref_m_list: list[float] = []
            vel_ratios: list[float] = []
            high_kicks = [k for k in confirmed_kicks if float(k.confidence) >= 0.60]  # type: ignore[attr-defined]
            ref_source = high_kicks if high_kicks else confirmed_kicks
            for k in ref_source:
                kt = float(k.time_sec)  # type: ignore[attr-defined]
                kr = _window_rms(kick_sub, sr, kt, pre_s=0.004, post_s=0.040)
                mr = _window_rms(mix_sub, sr, kt, pre_s=0.004, post_s=0.040)
                if kr > 1e-4:
                    ref_k_list.append(kr)
                    vel_ratios.append(float(k.velocity) / kr)  # type: ignore[attr-defined]
                if mr > 1e-4:
                    ref_m_list.append(mr)
            if not ref_k_list and len(sf_times) > 0:
                sf_k_rms = [
                    _window_rms(kick_sub, sr, float(t_sf), pre_s=0.004, post_s=0.040)
                    for t_sf in sf_times
                ]
                sf_m_rms = [
                    _window_rms(mix_sub, sr, float(t_sf), pre_s=0.004, post_s=0.040)
                    for t_sf in sf_times
                ]
                if sf_k_rms:
                    ref_k_list = [float(np.percentile(sf_k_rms, 75))]
                if sf_m_rms:
                    ref_m_list = [float(np.percentile(sf_m_rms, 75))]

            ref_kick_sub = float(np.median(ref_k_list)) if ref_k_list else 0.0
            ref_mix_sub = float(np.median(ref_m_list)) if ref_m_list else 0.0
            med_vel_scale = float(np.median(vel_ratios)) if vel_ratios else 0.0

            toms_mono = loaded_mono.get("toms")
            tom_sub = (
                _bandpass_rms(toms_mono, sr, 35.0, 130.0)
                if toms_mono is not None and len(toms_mono) > 0
                else None
            )
            low_tom_times = [
                float(h.time_sec)  # type: ignore[attr-defined]
                for h in active_hits.get("drum_tom_low", [])
            ]

            cand_ts: list[float] = [float(t) for t in sf_times]
            for co_role in ("drum_snare", "drum_clap", "drum_crash"):
                for h in active_hits.get(co_role, []):
                    cand_ts.append(float(h.time_sec))  # type: ignore[attr-defined]
            cand_ts.sort()

            existing_k_times = sorted(float(k.time_sec) for k in confirmed_kicks)  # type: ignore[attr-defined]
            recovered_kicks: list[object] = []
            last_rec_t = -1.0
            if ref_kick_sub > 0.0 or ref_mix_sub > 0.0:
                from groove_analyzer.drum_transcriber import PredictedDrumHit

                k_min = max(0.010, 0.38 * ref_kick_sub)
                m_min = max(0.010, 0.38 * ref_mix_sub)
                for raw_tc in cand_ts:
                    t_c = _refine_drum_onset_sec(kick_sub, sr, raw_tc, is_transient_hf=False)
                    if last_rec_t >= 0.0 and abs(t_c - last_rec_t) < 0.055:
                        continue
                    if any(abs(t_c - kt) <= 0.035 for kt in existing_k_times):
                        continue
                    k_rms = _window_rms(kick_sub, sr, t_c, pre_s=0.004, post_s=0.040)
                    if k_rms < k_min:
                        continue
                    m_rms = _window_rms(mix_sub, sr, t_c, pre_s=0.004, post_s=0.040)
                    if m_rms < m_min:
                        continue
                    if t_c >= 0.030:
                        pre_s0 = max(0, int((t_c - 0.029) * sr))
                        pre_s1 = max(pre_s0 + 1, int((t_c - 0.004) * sr))
                        pre_rms = float(np.sqrt(np.mean(np.square(mix_sub[pre_s0:pre_s1]))))
                        if pre_rms > 1e-6 and m_rms < 1.75 * pre_rms:
                            continue
                    if tom_sub is not None and any(abs(t_c - tt) <= 0.025 for tt in low_tom_times):
                        tom_rms = _window_rms(tom_sub, sr, t_c, pre_s=0.004, post_s=0.040)
                        if k_rms < 1.35 * tom_rms:
                            continue

                    if med_vel_scale > 0.0:
                        est_vel = int(np.clip(round(k_rms * med_vel_scale), 48, 125))
                    else:
                        est_vel = int(np.clip(round(88.0 * k_rms / max(ref_kick_sub, 1e-5)), 55, 118))
                    est_conf = round(
                        float(np.clip(0.55 + 0.30 * min(1.0, 0.5 * k_rms / max(ref_kick_sub, 1e-5)), 0.55, 0.85)),
                        4,
                    )
                    recovered_kicks.append(
                        PredictedDrumHit(
                            role="drum_kick",
                            time_sec=round(t_c, 6),
                            velocity=est_vel,
                            duration_sec=0.18,
                            confidence=est_conf,
                            sustain_prob=0.15,
                        )
                    )
                    last_rec_t = t_c
                    existing_k_times.append(t_c)

            if recovered_kicks:
                merged_kicks = sorted(
                    confirmed_kicks + recovered_kicks,
                    key=lambda h: float(h.time_sec),  # type: ignore[attr-defined]
                )
                active_hits["drum_kick"] = merged_kicks
                if "drum_kick" not in roles_by_sep.get("kick", []):
                    roles_by_sep.setdefault("kick", []).append("drum_kick")

    if not active_hits:
        return extract_drum_stems(drum_wavs, grid, section_spans_sec)

    raw_stems: list[dict] = []
    raw_energy_map: dict[str, dict[str, tuple[float, float, float]]] = {}
    for role_key, hits in sorted(active_hits.items()):
        stem_id, role, midi_note, sep_key = role_spec[role_key]
        base_mono = loaded_mono.get(sep_key, mix_mono)
        shared_roles = roles_by_sep.get(sep_key, [role_key])
        if len(shared_roles) > 1:
            all_shared_ts = sorted(
                float(h.time_sec)  # type: ignore[attr-defined]
                for rk in shared_roles
                for h in active_hits[rk]
            )
            bucket_tuples = [(float(h.time_sec), 1.0, float(h.duration_sec) * 1000.0) for h in hits]  # type: ignore[attr-defined]
            stem_audio = _gate_audio_to_hit_windows(base_mono, sr, bucket_tuples, all_shared_ts)
        else:
            stem_audio = base_mono

        events: list[RhythmicEvent] = []
        hit_times: list[float] = []
        for h in hits:
            t_s = float(h.time_sec)  # type: ignore[attr-defined]
            vel = int(np.clip(int(h.velocity), 1, 127))  # type: ignore[attr-defined]
            dur_s = float(max(0.035, h.duration_sec))  # type: ignore[attr-defined]
            conf = float(np.clip(float(h.confidence), 0.05, 1.0))  # type: ignore[attr-defined]
            bar, beat_pos, tick_in_bar, subdiv, micro = grid.map_time_detailed(t_s)
            is_downbeat = abs(beat_pos - 1.0) < 0.08
            accent = min(1.0, max(0.05, 0.78 * (vel / 127.0) + (0.22 if is_downbeat else 0.0)))
            dur_beats = grid.duration_to_beats(t_s, t_s + dur_s)
            hit_times.append(t_s)
            events.append(
                RhythmicEvent(
                    bar=bar,
                    beat_pos=beat_pos,
                    tick_in_bar=tick_in_bar,
                    subdivision_hint=subdiv,
                    microtiming_ratio=micro,
                    duration_beats=dur_beats,
                    velocity=vel,
                    accent_weight=round(accent, 4),
                    voice_index=0,
                    pitch_bend_cents=0,
                    confidence=round(conf, 4),
                )
            )
        per_sec, overall_raw = _compute_stem_section_raw_features(
            stem_audio, sr, hit_times, section_spans_sec
        )
        raw_energy_map[stem_id] = per_sec
        raw_stems.append(
            {
                "id": stem_id,
                "role": role,
                "domain": StemDomain.PERCUSSIVE,
                "register_low": midi_note,
                "register_high": midi_note,
                "robust_register_low": midi_note,
                "robust_register_high": midi_note,
                "swing_ratio": _estimate_swing_ratio(hit_times, grid),
                "events": events,
                "overall_raw": overall_raw,
            }
        )

    bus_max_peak_n = max(
        (float(h.velocity) for hs in active_hits.values() for h in hs),  # type: ignore[attr-defined]
        default=100.0,
    )
    existing_drum_times = [
        float(h.time_sec)  # type: ignore[attr-defined]
        for hs in active_hits.values()
        for h in hs
    ]
    _extract_drum_perc_residual_stem(
        raw_stems,
        raw_energy_map,
        mix_mono=mix_mono,
        loaded_mono=loaded_mono,
        existing_hit_times=existing_drum_times,
        bus_max_peak=max(0.05, bus_max_peak_n / 127.0 * 0.25),
        sr=sr,
        grid=grid,
        section_spans_sec=section_spans_sec,
    )

    return raw_stems, raw_energy_map


def extract_drum_stems(
    drum_wavs: dict[str, Path],
    grid: BeatGrid,
    section_spans_sec: Sequence[tuple[str, float, float]],
    *,
    drums_mix_wav: Path | None = None,
) -> tuple[list[dict], dict[str, dict[str, tuple[float, float, float]]]]:
    """Extract drum sub-stem RhythmicEvents with zero-padded SuperFlux, perceptual velocity scaling, and cross-bleed suppression."""
    sr = 44100
    role_map = {
        "kick": ("kick_1", StemRole.DRUM_KICK, 36),
        "snare": ("snare_1", StemRole.DRUM_SNARE, 38),
        "clap": ("clap_1", StemRole.DRUM_CLAP, 39),
        "ride": ("ride_1", StemRole.DRUM_RIDE, 51),
        "crash": ("crash_1", StemRole.DRUM_CRASH, 49),
        "cymbals": ("crash_1", StemRole.DRUM_CRASH, 49),
    }
    band_map = {
        "kick": (35.0, 200.0, 0.065, 52.0),
        "snare": (140.0, 8000.0, 0.045, 42.0),
        "toms": (45.0, 600.0, 0.055, 45.0),
        "hihat": (4500.0, 18000.0, 0.048, 28.0),
        "ride": (2500.0, 16000.0, 0.050, 38.0),
        "crash": (1800.0, 18000.0, 0.055, 65.0),
        "cymbals": (1800.0, 18000.0, 0.055, 65.0),
    }
    tom_specs = {
        StemRole.DRUM_TOM_LOW: ("tom_low_1", 41),
        StemRole.DRUM_TOM_MID: ("tom_mid_1", 45),
        StemRole.DRUM_TOM_HI: ("tom_hi_1", 48),
    }

    loaded_mono: dict[str, np.ndarray] = {}
    stats: dict[str, tuple[float, float, float]] = {}
    for sub_name, wav_path in sorted(drum_wavs.items()):
        if not wav_path.is_file():
            continue
        data, file_sr = sf.read(wav_path, dtype="float32")
        mono = np.mean(data, axis=1) if data.ndim > 1 else data
        if file_sr != sr:
            mono = librosa.resample(mono, orig_sr=file_sr, target_sr=sr)
        overall_rms = float(np.sqrt(np.mean(np.square(mono)))) if len(mono) > 0 else 0.0
        noise_p25, win_peak = _rolling_window_rms(mono, sr, 0.04)
        loaded_mono[sub_name] = mono
        stats[sub_name] = (overall_rms, noise_p25, win_peak)

    if not loaded_mono:
        return [], {}

    drum_bus_rms = max((s[0] for s in stats.values()), default=0.0)
    drum_bus_peak_win = max((s[2] for s in stats.values()), default=0.0)

    candidates: dict[str, list[tuple[float, float, float]]] = {}
    for sub_name, mono in sorted(loaded_mono.items()):
        overall_rms, noise_p25, win_peak = stats[sub_name]
        snr = win_peak / max(noise_p25, 1e-6)
        # Allow soft/sparse metallic stems (ride/crash) when localized SNR is sharp, reject noise/bleed-only tracks
        if overall_rms < max(6.0e-4, 0.012 * drum_bus_rms) and win_peak < max(0.0055, 0.032 * drum_bus_peak_win):
            continue
        if snr < 5.0 and win_peak < 0.015:
            continue

        lo_hz, hi_hz, delta, wait_ms = band_map.get(sub_name, (60.0, 16000.0, 0.05, 30.0))
        onset_times, band_sig = _superflux_onsets(mono, sr, lo_hz, hi_hz, delta=delta, wait_ms=wait_ms)
        if len(onset_times) == 0:
            continue

        post_win = 0.018 if sub_name in ("hihat", "ride", "crash", "cymbals") else 0.034
        raw_hits: list[tuple[float, float, float]] = []
        for idx, t_s in enumerate(onset_times):
            t_f = float(t_s)
            rms_hit = _window_rms(mono, sr, t_f, pre_s=0.002, post_s=post_win)
            band_hit = _window_rms(band_sig, sr, t_f, pre_s=0.002, post_s=post_win)
            crest = max(rms_hit, band_hit)
            next_t = float(onset_times[idx + 1]) if idx + 1 < len(onset_times) else None
            dec_ms = _measure_decay_ms(mono, sr, t_f, next_t)
            raw_hits.append((t_f, crest, dec_ms))

        if not raw_hits:
            continue
        stem_p95 = float(np.percentile([h[1] for h in raw_hits], 95))
        min_hit_rms = max(0.0018, 2.2 * noise_p25, 0.045 * stem_p95)
        kept_hits = [h for h in raw_hits if h[1] >= min_hit_rms]
        if kept_hits:
            candidates[sub_name] = kept_hits

    # Cross-stem collision bleed suppression
    if "kick" in candidates and "toms" in candidates:
        kick_low = _bandpass_rms(loaded_mono["kick"], sr, 40.0, 160.0)
        tom_band = _bandpass_rms(loaded_mono["toms"], sr, 45.0, 360.0)
        kick_times = [h[0] for h in candidates["kick"]]
        filtered_toms = []
        for t_f, pk, dec_ms in candidates["toms"]:
            if any(abs(t_f - kt) <= 0.025 for kt in kick_times):
                k_e = _window_rms(kick_low, sr, t_f, pre_s=0.004, post_s=0.036)
                t_e = _window_rms(tom_band, sr, t_f, pre_s=0.004, post_s=0.036)
                if k_e > 1.8 * max(t_e, 1e-6):
                    continue
            filtered_toms.append((t_f, pk, dec_ms))
        if filtered_toms:
            candidates["toms"] = filtered_toms
        else:
            candidates.pop("toms", None)

    if "snare" in candidates and ("kick" in candidates or "hihat" in candidates):
        snare_mid = _bandpass_rms(loaded_mono["snare"], sr, 160.0, 1400.0)
        snare_p95 = float(np.percentile([h[1] for h in candidates["snare"]], 95))
        kick_low = _bandpass_rms(loaded_mono["kick"], sr, 35.0, 160.0) if "kick" in candidates else None
        kick_times = [h[0] for h in candidates.get("kick", [])]
        hh_hf = _bandpass_rms(loaded_mono["hihat"], sr, 4000.0, 16000.0) if "hihat" in candidates else None
        hh_times = [h[0] for h in candidates.get("hihat", [])]
        filtered_snare = []
        for t_f, pk, dec_ms in candidates["snare"]:
            sn_m = _window_rms(snare_mid, sr, t_f, pre_s=0.002, post_s=0.032)
            if kick_low is not None and any(abs(t_f - kt) <= 0.022 for kt in kick_times):
                k_e = _window_rms(kick_low, sr, t_f, pre_s=0.002, post_s=0.032)
                if pk < 0.25 * snare_p95 and k_e > 2.6 * max(sn_m, 1e-6):
                    continue
            if hh_hf is not None and any(abs(t_f - ht) <= 0.018 for ht in hh_times):
                h_e = _window_rms(hh_hf, sr, t_f, pre_s=0.002, post_s=0.022)
                if pk < 0.22 * snare_p95 and h_e > 1.6 * max(sn_m, 1e-6):
                    continue
            filtered_snare.append((t_f, pk, dec_ms))
        if filtered_snare:
            candidates["snare"] = filtered_snare
        else:
            candidates.pop("snare", None)

    if "hihat" in candidates:
        hh_hf = _bandpass_rms(loaded_mono["hihat"], sr, 4000.0, 16000.0)
        hh_times = [h[0] for h in candidates["hihat"]]
        for cym_key in ("ride", "crash", "cymbals"):
            if cym_key not in candidates:
                continue
            cym_hf = _bandpass_rms(loaded_mono[cym_key], sr, 3000.0, 16000.0)
            kept_cym = []
            for t_f, pk, dec_ms in candidates[cym_key]:
                near_hh = any(abs(t_f - ht) <= 0.022 for ht in hh_times)
                if near_hh and dec_ms < 165.0:
                    h_e = _window_rms(hh_hf, sr, t_f, pre_s=0.002, post_s=0.024)
                    c_e = _window_rms(cym_hf, sr, t_f, pre_s=0.002, post_s=0.024)
                    if h_e > 1.6 * max(c_e, 1e-6):
                        continue
                kept_cym.append((t_f, pk, dec_ms))
            if kept_cym:
                candidates[cym_key] = kept_cym
            else:
                candidates.pop(cym_key, None)

    # Prevent crash wash collisions in ride stem within +-25ms
    if "crash" in candidates and "ride" in candidates:
        crash_times = [h[0] for h in candidates["crash"]]
        crash_hf = _bandpass_rms(loaded_mono["crash"], sr, 1800.0, 16000.0)
        ride_hf = _bandpass_rms(loaded_mono["ride"], sr, 1800.0, 16000.0)
        kept_ride = []
        for t_f, pk, dec_ms in candidates["ride"]:
            if any(abs(t_f - ct) <= 0.028 for ct in crash_times):
                c_e = _window_rms(crash_hf, sr, t_f, pre_s=0.002, post_s=0.060)
                r_e = _window_rms(ride_hf, sr, t_f, pre_s=0.002, post_s=0.060)
                if c_e > 1.45 * max(r_e, 1e-6):
                    continue
            kept_ride.append((t_f, pk, dec_ms))
        if kept_ride:
            candidates["ride"] = kept_ride
        else:
            candidates.pop("ride", None)

    bus_max_peak = max((h[1] for hs in candidates.values() for h in hs), default=1e-5)
    raw_stems: list[dict] = []
    raw_energy_map: dict[str, dict[str, tuple[float, float, float]]] = {}

    for sub_name, hits in sorted(candidates.items()):
        mono = loaded_mono[sub_name]
        stem_p95 = float(np.percentile([h[1] for h in hits], 95))
        # Perceptual loudness scaling: HF cymbals/hats aren't crushed to vel=49 by sub-bass kick RMS
        kit_presence = float(np.clip((max(stem_p95, 1e-6) / max(bus_max_peak, 1e-5)) ** 0.28, 0.62, 1.0))

        if sub_name == "hihat":
            closed_list: list[tuple[float, float, float]] = []
            open_raw: list[tuple[float, float, float]] = []
            for i, (t_s, pk, dec_ms) in enumerate(hits):
                ioi_ms = ((hits[i + 1][0] - t_s) * 1000.0) if i + 1 < len(hits) else 1000.0
                beat_sec = 60.0 / max(grid.local_bpm_at(t_s), 20.0)
                open_thresh_ms = float(np.clip(0.32 * beat_sec * 1000.0, 95.0, 210.0))
                tail_ratio = _window_rms(mono, sr, t_s + 0.085, pre_s=0.0, post_s=0.045) / max(pk, 1e-6)
                is_open = dec_ms > open_thresh_ms or (
                    dec_ms > 0.65 * ioi_ms and dec_ms > 90.0 and tail_ratio > 0.22
                )
                if is_open:
                    open_raw.append((float(t_s), pk, dec_ms))
                else:
                    closed_list.append((float(t_s), pk, dec_ms))

            # Truncate ringing open hi-hat duration cleanly at the next closed hi-hat (choke)
            closed_times = [h[0] for h in closed_list]
            open_choked: list[tuple[float, float, float]] = []
            for t_o, pk, dec_ms in open_raw:
                nxt_c = next((tc for tc in closed_times if tc > t_o + 0.015), None)
                eff_dec = dec_ms
                if nxt_c is not None:
                    eff_dec = min(eff_dec, max(35.0, (nxt_c - t_o) * 1000.0 - 8.0))
                open_choked.append((t_o, pk, eff_dec))

            all_hh_ts = [float(h[0]) for h in hits]
            both_hh = bool(closed_list) and bool(open_choked)
            for role, stem_id, midi_note, hh_hits in (
                (StemRole.DRUM_CLOSED_HH, "closed_hh_1", 42, closed_list),
                (StemRole.DRUM_OPEN_HH, "open_hh_1", 46, open_choked),
            ):
                hh_audio = (
                    _gate_audio_to_hit_windows(mono, sr, hh_hits, all_hh_ts)
                    if both_hh and hh_hits
                    else mono
                )
                _append_percussive_stem(
                    raw_stems,
                    raw_energy_map,
                    stem_id=stem_id,
                    role=role,
                    midi_note=midi_note,
                    hits=hh_hits,
                    max_peak=stem_p95,
                    kit_presence=kit_presence,
                    stem_audio=hh_audio,
                    sr=sr,
                    grid=grid,
                    section_spans_sec=section_spans_sec,
                )
        elif sub_name == "toms":
            hits_with_f0 = []
            for idx, (t_s, pk, dec_ms) in enumerate(hits):
                next_t = float(hits[idx + 1][0]) if idx + 1 < len(hits) else None
                f0_hz = _estimate_tom_fundamental_hz(mono, sr, float(t_s), next_t)
                hits_with_f0.append((float(t_s), pk, dec_ms, f0_hz))

            assigned_roles = _classify_tom_hits(hits_with_f0)
            tom_buckets: dict[StemRole, list[tuple[float, float, float]]] = {
                role: [] for role in tom_specs
            }
            for (t_s, pk, dec_ms, _), role in zip(hits_with_f0, assigned_roles):
                tom_buckets[role].append((t_s, pk, dec_ms))

            active_roles = [r for r, h in tom_buckets.items() if h]
            all_onsets_f = [float(h[0]) for h in hits]
            for role in active_roles:
                stem_id, midi_note = tom_specs[role]
                t_hits = tom_buckets[role]
                stem_audio = (
                    mono
                    if len(active_roles) == 1
                    else _gate_audio_to_hit_windows(mono, sr, t_hits, all_onsets_f)
                )
                _append_percussive_stem(
                    raw_stems,
                    raw_energy_map,
                    stem_id=stem_id,
                    role=role,
                    midi_note=midi_note,
                    hits=t_hits,
                    max_peak=stem_p95,
                    kit_presence=kit_presence,
                    stem_audio=stem_audio,
                    sr=sr,
                    grid=grid,
                    section_spans_sec=section_spans_sec,
                )
        elif sub_name in role_map:
            stem_id, role, midi_note = role_map[sub_name]
            _append_percussive_stem(
                raw_stems,
                raw_energy_map,
                stem_id=stem_id,
                role=role,
                midi_note=midi_note,
                hits=hits,
                max_peak=stem_p95,
                kit_presence=kit_presence,
                stem_audio=mono,
                sr=sr,
                grid=grid,
                section_spans_sec=section_spans_sec,
            )

    if drums_mix_wav is not None and drums_mix_wav.is_file():
        mix_data, mix_sr = sf.read(drums_mix_wav, dtype="float32")
        mix_mono = np.mean(mix_data, axis=1) if mix_data.ndim > 1 else mix_data
        if mix_sr != sr:
            mix_mono = librosa.resample(mix_mono, orig_sr=mix_sr, target_sr=sr)
        existing_times = [h[0] for hs in candidates.values() for h in hs]
        _extract_drum_perc_residual_stem(
            raw_stems,
            raw_energy_map,
            mix_mono=mix_mono,
            loaded_mono=loaded_mono,
            existing_hit_times=existing_times,
            bus_max_peak=bus_max_peak,
            sr=sr,
            grid=grid,
            section_spans_sec=section_spans_sec,
        )

    return raw_stems, raw_energy_map


def _build_drum_events(
    hits: Sequence[tuple[float, float, float]],
    max_peak: float,
    grid: BeatGrid,
    *,
    kit_presence: float = 1.0,
) -> list[RhythmicEvent]:
    events: list[RhythmicEvent] = []
    denom = max(max_peak, 1e-6)
    presence = float(np.clip(kit_presence, 0.55, 1.0))
    for t_s, pk, dec_ms in hits:
        rel_amp = min(1.0, max(0.05, pk / denom))
        vel = int(np.clip(round(24.0 + 98.0 * presence * (rel_amp**0.62)), 18, 127))
        bar, beat_pos, tick_in_bar, subdiv, micro = grid.map_time_detailed(t_s)
        is_downbeat = abs(beat_pos - 1.0) < 0.08
        accent = min(1.0, max(0.05, 0.78 * rel_amp + (0.22 if is_downbeat else 0.0)))
        dur_beats = grid.duration_to_beats(t_s, t_s + max(0.04, dec_ms / 1000.0))
        events.append(
            RhythmicEvent(
                bar=bar,
                beat_pos=beat_pos,
                tick_in_bar=tick_in_bar,
                subdivision_hint=subdiv,
                microtiming_ratio=micro,
                duration_beats=dur_beats,
                velocity=vel,
                accent_weight=round(accent, 4),
                voice_index=0,
                pitch_bend_cents=0,
                confidence=round(rel_amp, 4),
            )
        )
    return events


def _subband_fundamental_energy(mono: np.ndarray, sr: int, t0: float, t1: float, hz: float) -> float:
    """Measure DFT energy near `hz` across `[t0, t1]` to disambiguate octave harmonics."""
    s0 = max(0, int(t0 * sr))
    s1 = min(len(mono), max(s0 + 512, int(min(t1, t0 + 0.35) * sr)))
    seg = mono[s0:s1]
    if len(seg) < 128 or hz < 20.0 or hz > sr * 0.45:
        return 0.0
    n = np.arange(len(seg), dtype=np.float64)
    win = np.hanning(len(seg))
    omega = 2.0 * np.pi * hz / sr
    best_e = 0.0
    for mult in (0.985, 1.0, 1.015):
        w = omega * mult
        c = float(np.sum(seg * win * np.cos(w * n)))
        s = float(np.sum(seg * win * np.sin(w * n)))
        best_e = max(best_e, c * c + s * s)
    return math.sqrt(best_e)


def _prune_bass_overtones(
    raw_notes: Sequence[tuple[float, float, int, float, object]],
) -> list[tuple[float, float, int, float, object]]:
    """Drop weaker harmonic-series overtones ringing inside a stronger lower bass note."""
    if len(raw_notes) <= 1:
        return list(raw_notes)
    harmonic_intervals = (12, 19, 24, 28, 31, 36)
    by_pitch = sorted(raw_notes, key=lambda ev: (int(ev[2]), -float(ev[3]), float(ev[0])))
    kept: list[tuple[float, float, int, float, object]] = []
    for ev in by_pitch:
        t0_h, t1_h, p_h, amp_h = float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3])
        is_overtone = False
        for k in kept:
            t0_l, t1_l, p_l, amp_l = float(k[0]), float(k[1]), int(k[2]), float(k[3])
            if p_h <= p_l + 1:
                continue
            matched_iv = next((iv for iv in harmonic_intervals if abs((p_h - p_l) - iv) <= 1), None)
            if matched_iv is None:
                continue
            if matched_iv == 12:
                # Preserve delayed octave-jumping bass notes while dropping simultaneous
                # octave hallucinations and weaker mid-sustain 2*f0 echoes strictly inside a hold
                sim_ov = abs(t0_h - t0_l) <= 0.055 and t1_h <= t1_l + 0.12 and amp_h <= 0.90 * amp_l
                mid_ov = t0_h >= t0_l - 0.05 and t1_h <= t1_l - 0.05 and amp_h <= 0.75 * amp_l
                if sim_ov or mid_ov:
                    is_overtone = True
                    break
            elif t0_h >= t0_l - 0.05 and t1_h <= t1_l + 0.12 and amp_h <= 0.90 * amp_l:
                is_overtone = True
                break
        if not is_overtone:
            kept.append(ev)
    return kept


def _deoctave_bass_notes(
    raw_notes: Sequence[tuple[float, float, int, float, object]],
    mono: np.ndarray,
    sr: int,
) -> list[tuple[float, float, int, float, object]]:
    """Apply monophonic Viterbi DP over bass notes to eliminate +12 octave harmonic hallucinations."""
    if not raw_notes:
        return []
    pruned = _prune_bass_overtones(raw_notes)
    ordered = sorted(pruned, key=lambda n: (float(n[0]), -float(n[3]), int(n[2])))
    # Merge simultaneous note detections within 55 ms onset cluster keeping dominant candidates
    clusters: list[list[tuple[float, float, int, float, object]]] = []
    for ev in ordered:
        t0 = float(ev[0])
        if not clusters or (t0 - float(clusters[-1][0][0])) > 0.055:
            clusters.append([ev])
        else:
            clusters[-1].append(ev)

    # For each onset cluster, build candidate pitches (observed + octave shifts inside B0..C4 [23..60])
    states_per_step: list[list[tuple[int, float, tuple[float, float, int, float, object]]]] = []
    for cl in clusters:
        rep = max(cl, key=lambda e: float(e[3]))
        peak_amp = float(rep[3])
        credible = [float(e[0]) for e in cl if float(e[3]) >= 0.45 * peak_amp]
        t0 = float(min(credible)) if credible else float(rep[0])
        t1 = float(max(t0 + 0.05, rep[1]))
        cands: dict[int, float] = {}
        for ev in cl:
            p = int(np.clip(ev[2], 23, 67))
            amp = float(ev[3])
            for shift, base_bonus in ((0, 0.15), (-12, 0.08), (12, -0.25)):
                cand_p = p + shift
                if not (23 <= cand_p <= 60):
                    continue
                hz = _midi_to_hz(float(cand_p))
                e_sub = _subband_fundamental_energy(mono, sr, t0, t1, hz)
                e_2f0 = _subband_fundamental_energy(mono, sr, t0, t1, 2.0 * hz)
                sub_share = e_sub / max(e_sub + e_2f0, 1e-6)
                e_obs = _subband_fundamental_energy(mono, sr, t0, t1, _midi_to_hz(float(p)))
                ratio = e_sub / max(e_obs, 1e-6)
                if shift < 0 and sub_share < 0.20:
                    continue
                score = (
                    math.log(max(amp, 0.05))
                    + base_bonus
                    + (0.65 * math.log(min(4.0, ratio + 0.25)) if shift != 0 else 0.0)
                    + 0.45 * sub_share
                )
                if cand_p not in cands or score > cands[cand_p]:
                    cands[cand_p] = score
        if not cands:
            p_fb = int(np.clip(rep[2], 23, 60))
            cands[p_fb] = 0.0
        states_per_step.append(
            [
                (p, sc, (t0, t1, p, float(rep[3]), rep[4] if p == int(rep[2]) else None))
                for p, sc in sorted(cands.items())
            ]
        )

    # Forward Viterbi favoring register continuity and low bass tessitura
    dp_scores: list[dict[int, float]] = []
    back: list[dict[int, int]] = []
    first = {}
    for p, sc, _ in states_per_step[0]:
        # Mild gravity toward genuine E1-E2 bass range cleanly breaks octave ties
        first[p] = sc - (0.04 * max(0, p - 44))
    dp_scores.append(first)
    back.append({})

    for step in range(1, len(states_per_step)):
        cur_scores: dict[int, float] = {}
        cur_back: dict[int, int] = {}
        prev_dp = dp_scores[-1]
        for p, emit, _ in states_per_step[step]:
            best_prev_p = -1
            best_tot = -1e9
            for pp, p_sc in prev_dp.items():
                jump = abs(p - pp)
                trans = -0.11 * min(jump, 15)
                if jump >= 10:
                    trans -= 0.45
                tot = p_sc + trans + emit - 0.025 * max(0, p - 45)
                if tot > best_tot:
                    best_tot = tot
                    best_prev_p = pp
            cur_scores[p] = best_tot
            cur_back[p] = best_prev_p
        dp_scores.append(cur_scores)
        back.append(cur_back)

    chosen_pitches = [0] * len(states_per_step)
    last_p = max(dp_scores[-1].items(), key=lambda kv: kv[1])[0]
    chosen_pitches[-1] = last_p
    for step in range(len(states_per_step) - 1, 0, -1):
        chosen_pitches[step - 1] = back[step][chosen_pitches[step]]

    out: list[tuple[float, float, int, float, object]] = []
    for i, target_p in enumerate(chosen_pitches):
        ev = next(item[2] for item in states_per_step[i] if item[0] == target_p)
        t0, t1, p, amp, pb = ev
        if i + 1 < len(chosen_pitches):
            nxt_t0 = states_per_step[i + 1][0][2][0]
            t1 = max(t0 + 0.04, min(t1, nxt_t0 - 0.01))
        out.append((t0, t1, p, amp, pb))
    return out


_FCPE_MODELS: dict[str, object] = {}


def _get_fcpe_model(fcpe_pt_path: Path | None = None) -> object:
    """Load offline MIT torchfcpe model once deterministically (`num_workers=0`, CPU inference)."""
    import torchfcpe

    resolved = (
        Path(fcpe_pt_path).expanduser().resolve()
        if fcpe_pt_path is not None
        else (Path(torchfcpe.__file__).parent / "assets" / "fcpe_c_v001.pt").resolve()
    )
    key = str(resolved)
    if key not in _FCPE_MODELS:
        _FCPE_MODELS[key] = torchfcpe.spawn_infer_model_from_pt(
            key, device="cpu", bundled_model=True
        )
    return _FCPE_MODELS[key]


def _extract_fcpe_contour(
    mono: np.ndarray,
    sr: int,
    role: StemRole,
    fcpe_pt_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run bundled MIT torchfcpe (`10 ms` grid) returning `(timestamps_sec, pitch_hz, voiced_mask)`."""
    import torch

    if len(mono) < 512:
        empty_f = np.empty(0, dtype=np.float64)
        return empty_f, empty_f, np.empty(0, dtype=bool)

    wav16 = mono if sr == 16000 else librosa.resample(mono.astype(np.float32, copy=False), orig_sr=sr, target_sr=16000)
    if len(wav16) < 320:
        empty_f = np.empty(0, dtype=np.float64)
        return empty_f, empty_f, np.empty(0, dtype=bool)

    fmin = 50.0 if role == StemRole.BASS else 70.0
    fmax = 360.0 if role == StemRole.BASS else 1200.0
    model = _get_fcpe_model(fcpe_pt_path)
    n_frames = (len(wav16) // 160) + 1
    wt = torch.from_numpy(wav16.astype(np.float32, copy=False)).unsqueeze(0).unsqueeze(-1)
    with torch.no_grad():
        f0_t, uv_t = model.infer(  # type: ignore[attr-defined]
            wt,
            sr=16000,
            decoder_mode="local_argmax",
            threshold=0.006,
            f0_min=fmin,
            f0_max=fmax,
            interp_uv=False,
            output_interp_target_length=n_frames,
            retur_uv=True,
        )
    hz = f0_t.squeeze().detach().cpu().numpy().astype(np.float64)
    uv = uv_t.squeeze().detach().cpu().numpy().astype(np.float64)
    ts = np.arange(len(hz), dtype=np.float64) * (160.0 / 16000.0)
    voiced = (uv < 0.5) & (hz >= fmin)
    return ts, hz, voiced


def _goertzel_subbass_midi(
    mono: np.ndarray,
    sr: int,
    t0: float,
    t1: float,
    midi_guess: int,
) -> float | None:
    """Resolve 44.1 kHz sub-bass fundamentals (`D1..G2`) down to `~30 Hz` via Goertzel harmonic sum."""
    dur = max(0.0, t1 - t0)
    pad = 0.12 * dur if dur >= 0.09 else 0.0
    s0 = max(0, int((t0 + pad) * sr))
    s1 = min(len(mono), max(s0 + 1024, int((t1 - pad) * sr)))
    seg = mono[s0:s1].astype(np.float64)
    if len(seg) < 512:
        return None
    seg = seg * np.hanning(len(seg))
    n = np.arange(len(seg), dtype=np.float64)

    def _mag(hz: float) -> float:
        if hz < 22.0 or hz > sr * 0.45:
            return 0.0
        w = 2.0 * np.pi * hz / sr
        c = float(np.sum(seg * np.cos(w * n)))
        s = float(np.sum(seg * np.sin(w * n)))
        return math.sqrt(c * c + s * s)

    best_base_m = midi_guess
    best_e = -1.0
    for cand_m in (midi_guess, midi_guess - 12, midi_guess + 12):
        if not (23 <= cand_m <= 60):
            continue
        f1 = _midi_to_hz(float(cand_m))
        e1 = max(_mag(f1 * m) for m in (0.988, 1.0, 1.012))
        e2 = max(_mag(2.0 * f1 * m) for m in (0.988, 1.0, 1.012))
        e3 = max(_mag(3.0 * f1 * m) for m in (0.988, 1.0, 1.012))
        # Downward octave shift requires strong genuine fundamental relative to 2*f0
        if cand_m < midi_guess and e1 < 0.28 * max(e2, 1e-6):
            continue
        if cand_m > midi_guess and e1 < 2.2 * max(_mag(_midi_to_hz(float(midi_guess))), 1e-6):
            continue
        score = e1 + 0.35 * e2 + 0.15 * e3
        if score > best_e:
            best_e = score
            best_base_m = cand_m

    best_c = 0.0
    best_sc = -1.0
    for c_step in range(-55, 56, 5):
        f0 = 440.0 * (2.0 ** ((best_base_m - 69 + c_step / 100.0) / 12.0))
        sc = _mag(f0) + 0.45 * _mag(2.0 * f0)
        if sc > best_sc:
            best_sc = sc
            best_c = float(c_step)
    return float(best_base_m + best_c / 100.0)


def _refine_monophonic_with_fcpe(
    note_events: Sequence[tuple[float, float, int, float, object]],
    mono: np.ndarray,
    sr: int,
    role: StemRole,
    fcpe_pt_path: Path | None = None,
) -> tuple[list[tuple[float, float, int, float, object]], np.ndarray, np.ndarray, np.ndarray]:
    """Cross-check monophonic bass/vocal notes with bundled MIT torchfcpe + sub-bass Goertzel refiner."""
    if not note_events or len(mono) < 512:
        empty_f = np.empty(0, dtype=np.float64)
        return list(note_events), empty_f, empty_f, np.empty(0, dtype=bool)

    ts, hz, voiced = _extract_fcpe_contour(mono, sr, role, fcpe_pt_path=fcpe_pt_path)
    refined: list[tuple[float, float, int, float, object]] = []
    for ev in note_events:
        t0, t1, pitch_i, amp_v, raw_pb = float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3]), ev[4]
        dur = max(0.0, t1 - t0)
        pad = 0.12 * dur if dur >= 0.09 else 0.0
        w0, w1 = t0 + pad, t1 - pad

        midi_f0: float | None = None
        if role == StemRole.BASS and pitch_i <= 48:
            # Below ~130 Hz, 16 kHz FCPE Mel bins have coarse spacing; solve directly on 44.1 kHz Goertzel
            midi_f0 = _goertzel_subbass_midi(mono, sr, t0, t1, pitch_i)
        if midi_f0 is None:
            in_win = (ts >= w0) & (ts <= w1)
            n_win = int(np.sum(in_win))
            if n_win >= 3:
                voiced_mask = in_win & voiced
                n_voiced = int(np.sum(voiced_mask))
                if n_voiced >= 3 and (n_voiced / float(n_win)) >= 0.45:
                    med_hz = float(np.median(hz[voiced_mask]))
                    midi_f0 = 69.0 + 12.0 * math.log2(med_hz / 440.0)
                    if role == StemRole.BASS and midi_f0 <= 48.0:
                        g_midi = _goertzel_subbass_midi(mono, sr, t0, t1, int(round(midi_f0)))
                        if g_midi is not None:
                            midi_f0 = g_midi

        if midi_f0 is None:
            refined.append((t0, t1, pitch_i, amp_v, raw_pb))
            continue

        new_pitch = pitch_i
        if abs(pitch_i - midi_f0) >= 10.5 and abs(abs(pitch_i - midi_f0) - 12.0) <= 0.70:
            cand = int(np.clip(round(midi_f0), 23, 96))
            if role != StemRole.BASS or 23 <= cand <= 60:
                new_pitch = cand
        elif role == StemRole.BASS and abs(midi_f0 - pitch_i) <= 0.85:
            new_pitch = int(np.clip(round(midi_f0), 23, 60))

        out_pb: object = raw_pb
        if abs(midi_f0 - new_pitch) <= 0.85:
            cents = int(np.clip(round((midi_f0 - new_pitch) * 100.0), -200, 200))
            out_pb = 0 if abs(cents) < 12 else cents

        refined.append((t0, t1, new_pitch, amp_v, out_pb))
    return refined, ts, hz, voiced


def _split_fused_bass_notes(
    note_events: Sequence[tuple[float, float, int, float, object]],
    mono: np.ndarray,
    sr: int,
    fcpe_ts: np.ndarray,
    fcpe_hz: np.ndarray,
    fcpe_voiced: np.ndarray,
    beat_dur_sec: float,
) -> list[tuple[float, float, int, float, object]]:
    """Split fused long bass holds (`> 0.75` beats) at internal octave shifts or re-attacks."""
    if not note_events:
        return []
    min_hold_s = max(0.36, 0.75 * beat_dur_sec)
    min_piece_s = 0.060
    hop = 64
    out: list[tuple[float, float, int, float, object]] = []

    for ev in note_events:
        stack: list[tuple[float, float, int, float, object]] = [
            (float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3]), ev[4])
        ]
        splits = 0
        while stack:
            t0, t1, pitch_i, amp_v, pb_v = stack.pop()
            dur = t1 - t0
            if dur <= min_hold_s or dur < 2.0 * min_piece_s or splits >= 6:
                out.append((t0, t1, pitch_i, amp_v, pb_v))
                continue

            did_split = False
            # 1. Check FCPE contour for sustained >= 7-semitone / octave shift (>= 60 ms each side)
            if len(fcpe_ts) > 0 and len(fcpe_ts) == len(fcpe_hz) == len(fcpe_voiced):
                mask = (fcpe_ts >= t0 + 0.015) & (fcpe_ts <= t1 - 0.015) & fcpe_voiced & (fcpe_hz > 20.0)
                t_seg = fcpe_ts[mask]
                h_seg = fcpe_hz[mask]
                if len(t_seg) >= 12:
                    m_seg = 69.0 + 12.0 * np.log2(h_seg / 440.0)
                    best_k = -1
                    best_jump = 0.0
                    best_left_m = float(pitch_i)
                    best_right_m = float(pitch_i)
                    for k in range(5, len(m_seg) - 5):
                        t_sp = float(t_seg[k])
                        if (t_sp - t0) < min_piece_s or (t1 - t_sp) < min_piece_s:
                            continue
                        w_l = m_seg[max(0, k - 8) : k]
                        w_r = m_seg[k : min(len(m_seg), k + 8)]
                        if len(w_l) < 5 or len(w_r) < 5:
                            continue
                        med_l = float(np.median(w_l))
                        med_r = float(np.median(w_r))
                        jump = abs(med_r - med_l)
                        if jump > best_jump:
                            best_jump = jump
                            best_k = k
                            best_left_m = float(np.median(m_seg[:k]))
                            best_right_m = float(np.median(m_seg[k:]))
                    if best_k >= 0 and best_jump >= 6.8:
                        t_split = float(t_seg[best_k])
                        p_l = int(np.clip(round(best_left_m), 23, 60))
                        p_r = int(np.clip(round(best_right_m), 23, 60))
                        if len(mono) > 0 and p_l <= 48:
                            gm_l = _goertzel_subbass_midi(mono, sr, t0, t_split - 0.008, p_l)
                            if gm_l is not None:
                                p_l = int(np.clip(round(gm_l), 23, 60))
                        if len(mono) > 0 and p_r <= 48:
                            gm_r = _goertzel_subbass_midi(mono, sr, t_split, t1, p_r)
                            if gm_r is not None:
                                p_r = int(np.clip(round(gm_r), 23, 60))
                        if abs(p_l - p_r) >= 7:
                            stack.append((t_split, t1, p_r, amp_v, 0))
                            stack.append((t0, max(t0 + min_piece_s, t_split - 0.008), p_l, amp_v, 0))
                            splits += 1
                            did_split = True

            if did_split:
                continue

            # 2. Check narrowband amplitude dip-and-reattack inside same-pitch fused holds
            s0 = max(0, int(round(t0 * sr)))
            s1 = min(len(mono), int(round(t1 * sr)))
            if s1 - s0 >= hop * 8:
                env = _harmonic_demod_env(mono[s0:s1], sr, _midi_to_hz(float(pitch_i)), hop=hop)
                max_env = float(np.max(env)) if len(env) > 0 else 0.0
                if len(env) >= 12 and max_env > 1e-5:
                    k_min = int(math.ceil(min_piece_s * sr / hop))
                    k_max = len(env) - int(math.ceil(min_piece_s * sr / hop))
                    if k_max > k_min:
                        pref_max = np.maximum.accumulate(env)
                        suf_max = np.maximum.accumulate(env[::-1])[::-1]
                        best_kv = -1
                        best_ratio = 1.0
                        for k in range(k_min, k_max):
                            pre_pk = float(pref_max[k - 1])
                            post_pk = float(suf_max[k + 1])
                            val = float(env[k])
                            if pre_pk > 0.25 * max_env and post_pk >= max(0.35 * max_env, 2.0 * val):
                                ratio = val / max(pre_pk, 1e-8)
                                if ratio <= 0.40 and ratio < best_ratio:
                                    best_ratio = ratio
                                    best_kv = k
                        if best_kv >= 0:
                            valley = float(env[best_kv])
                            post_pk = float(np.max(env[best_kv + 1 :]))
                            thr = valley + 0.28 * (post_pk - valley)
                            k_atk = best_kv
                            while k_atk < k_max and float(env[k_atk]) < thr:
                                k_atk += 1
                            t_split = (s0 + k_atk * hop) / float(sr)
                            if (t_split - t0) >= min_piece_s and (t1 - t_split) >= min_piece_s:
                                stack.append((t_split, t1, pitch_i, amp_v, 0))
                                stack.append((t0, max(t0 + min_piece_s, t_split - 0.008), pitch_i, amp_v, pb_v))
                                splits += 1
                                did_split = True

            if not did_split:
                out.append((t0, t1, pitch_i, amp_v, pb_v))

    out.sort(key=lambda n: (float(n[0]), int(n[2])))
    return out


def _bass_beat_distance(
    t_sec: float,
    beat_dur_sec: float,
    grid: BeatGrid | None = None,
) -> float:
    """Return distance in `[0.0, 0.5]` beats from `t_sec` to the nearest integer beat boundary."""
    if grid is not None:
        abs_b = grid.time_to_abs_beat(t_sec)
    else:
        abs_b = t_sec / max(beat_dur_sec, 1e-3)
    return abs(abs_b - round(abs_b))


def _absorb_bass_glitch_prefixes_tracked(
    note_events: Sequence[tuple[float, float, int, float, object]],
    beat_dur_sec: float,
    grid: BeatGrid | None = None,
) -> tuple[list[tuple[float, float, int, float, object]], set[tuple[float, int]]]:
    """Merge transient drum-bleed glitch prefixes into the following bass note with beat-anchor safety."""
    if len(note_events) <= 1:
        return list(note_events), set()
    ordered = sorted(
        [(float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3]), ev[4]) for ev in note_events],
        key=lambda n: (n[0], n[2]),
    )
    max_onset_span = min(0.085, 0.18 * beat_dur_sec)
    max_glitch_dur = min(0.095, 0.19 * beat_dur_sec)
    out: list[tuple[float, float, int, float, object]] = []
    absorbed_keys: set[tuple[float, int]] = set()
    i = 0
    while i < len(ordered):
        t0, t1, p, amp, pb = ordered[i]
        dur = t1 - t0
        pb_cents = _extract_pitch_bend_cents(pb)
        if (
            i + 1 < len(ordered)
            and dur <= max_glitch_dur
            and (abs(pb_cents) >= 30 or amp < 0.35)
        ):
            nt0, nt1, np_, namp, npb = ordered[i + 1]
            ndur = nt1 - nt0
            if (
                (nt0 - t0) <= max_onset_span
                and (nt0 - t1) <= 0.04
                and (ndur > dur or namp > amp)
                and (abs(np_ - p) <= 1 or abs(np_ - p) in (11, 12, 13) or amp < 0.35)
            ):
                dist_prev = _bass_beat_distance(t0, beat_dur_sec, grid)
                dist_next = _bass_beat_distance(nt0, beat_dur_sec, grid)
                if dist_prev <= dist_next:
                    merged = (t0, max(t1, nt1), np_, namp, npb)
                    out.append(merged)
                    absorbed_keys.add((round(merged[0], 6), merged[2]))
                    i += 2
                    continue
                if amp < 0.35:
                    # Drop low-confidence off-beat glitch without dragging the on-beat note backward
                    merged = (nt0, max(t1, nt1), np_, namp, npb)
                    out.append(merged)
                    absorbed_keys.add((round(merged[0], 6), merged[2]))
                    i += 2
                    continue
        out.append((t0, t1, p, amp, pb))
        i += 1
    return out, absorbed_keys


def _absorb_bass_glitch_prefixes(
    note_events: Sequence[tuple[float, float, int, float, object]],
    beat_dur_sec: float,
    grid: BeatGrid | None = None,
) -> list[tuple[float, float, int, float, object]]:
    """Merge short pitch-bend drum-bleed glitch prefixes into the following real bass note."""
    out, _ = _absorb_bass_glitch_prefixes_tracked(note_events, beat_dur_sec, grid=grid)
    return out


def _bass_has_reattack_at(
    mono: np.ndarray,
    sr: int,
    t0: float,
    pitch: int,
) -> bool:
    """Return True if bass audio exhibits a true amplitude dip + re-attack around `t0`."""
    if len(mono) < 512:
        return True
    hz = _midi_to_hz(float(pitch))
    if hz < 22.0 or hz > sr * 0.44:
        return False

    def _hann_pair_amp(t_a: float, t_b: float) -> float:
        s0 = max(0, int(round(t_a * sr)))
        s1 = min(len(mono), int(round(t_b * sr)))
        seg = mono[s0:s1].astype(np.float64, copy=False)
        if len(seg) < 64:
            return 0.0
        win = np.hanning(len(seg))
        w_sum = max(float(np.sum(win)), 1.0)
        n = np.arange(len(seg), dtype=np.float64)
        tot = 0.0
        for mult, wt in ((1.0, 1.0), (2.0, 0.70)):
            f_m = hz * mult
            if f_m >= sr * 0.45:
                continue
            w = 2.0 * np.pi * f_m / sr
            c = float(np.sum(seg * win * np.cos(w * n)))
            s = float(np.sum(seg * win * np.sin(w * n)))
            tot += wt * 2.0 * math.hypot(c, s) / w_sum
        return tot

    win_len = max(0.032, min(0.055, 2.0 / hz))
    pre_vals = [_hann_pair_amp(t0 - dt - win_len, t0 - dt) for dt in (0.004, 0.014, 0.024)]
    post_vals = [_hann_pair_amp(t0 + dt, t0 + dt + win_len) for dt in (0.008, 0.022, 0.038)]
    pre_min = min(pre_vals)
    post_pk = max(post_vals)
    return post_pk >= 1.25 * max(pre_min, 1e-6) and post_pk > 1e-4


def _coalesce_bass_sustain_slices(
    notes: Sequence[tuple[float, float, int, float, object]],
    mono: np.ndarray,
    sr: int,
    beat_dur_sec: float | None = None,
    grid: BeatGrid | None = None,
) -> list[tuple[float, float, int, float, object]]:
    """Merge same-pitch micro-sliver attack prefixes and continuous sustain slices without a re-attack."""
    if len(notes) <= 1:
        return list(notes)
    ordered = sorted(
        [(float(n[0]), float(n[1]), int(n[2]), float(n[3]), n[4]) for n in notes],
        key=lambda n: (n[0], n[2]),
    )
    eff_beat_dur = float(beat_dur_sec) if beat_dur_sec is not None else (
        grid.beat_duration_sec() if grid is not None else 0.5
    )
    sliver_max_dur = (
        min(0.080, 0.15 * max(0.20, eff_beat_dur))
        if beat_dur_sec is not None
        else 0.0
    )
    merged: list[tuple[float, float, int, float, object]] = []
    last_idx_by_pitch: dict[int, int] = {}
    for t0, t1, p_raw, amp_v, pb_v in ordered:
        prev_i = last_idx_by_pitch.get(p_raw)
        if prev_i is not None:
            p0, p1, pp, pamp, ppb = merged[prev_i]
            is_micro_sliver = (
                sliver_max_dur > 0.0
                and (p1 - p0) < sliver_max_dur
                and (t0 - p1) <= 0.025
                and t0 >= p0
            )
            if t0 - p1 <= 0.045 and t0 >= p0:
                if is_micro_sliver or not _bass_has_reattack_at(mono, sr, t0, p_raw):
                    merged_t0 = p0
                    if is_micro_sliver and (grid is not None or beat_dur_sec is not None):
                        dist_p = _bass_beat_distance(p0, eff_beat_dur, grid)
                        dist_c = _bass_beat_distance(t0, eff_beat_dur, grid)
                        if dist_c <= 0.07 and dist_c < dist_p:
                            merged_t0 = t0
                    merged_pb = pb_v if (t1 - t0) > (p1 - p0) else ppb
                    merged[prev_i] = (merged_t0, max(merged_t0 + 0.04, p1, t1), pp, max(pamp, amp_v), merged_pb)
                    continue
        last_idx_by_pitch[p_raw] = len(merged)
        merged.append((t0, t1, p_raw, amp_v, pb_v))
    return merged


def _compute_vocal_band_envelopes(
    mono: np.ndarray, sr: int, hop: int = 128, win: int = 512
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute short-window (`~2.9 ms`) vocal midrange (`180-4000 Hz`) & consonant HF (`>2200 Hz`) RMS envelopes."""
    n = len(mono)
    if n < win:
        z = np.zeros(1, dtype=np.float64)
        return z, z.copy(), sr / float(hop)
    y_bp = _bandpass_rms(mono.astype(np.float64), sr, 180.0, 4000.0)
    y_hf = _bandpass_rms(mono.astype(np.float64), sr, 2200.0, 9000.0)
    pad = win // 2
    y_bp_p = np.pad(y_bp, (pad, pad))
    y_hf_p = np.pad(y_hf, (pad, pad))
    n_frames = (n // hop) + 1
    idx = np.arange(n_frames, dtype=np.int64) * hop
    cs_bp = np.concatenate(([0.0], np.cumsum(np.square(y_bp_p), dtype=np.float64)))
    cs_hf = np.concatenate(([0.0], np.cumsum(np.square(y_hf_p), dtype=np.float64)))
    bp_rms = np.sqrt((cs_bp[idx + win] - cs_bp[idx]) / float(win) + 1e-12)
    hf_rms = np.sqrt((cs_hf[idx + win] - cs_hf[idx]) / float(win) + 1e-12)
    return bp_rms, hf_rms, float(sr) / float(hop)


def _merge_vocal_vibrato_fragments(
    note_events: Sequence[tuple[float, float, int, float, object]],
    bp_rms: np.ndarray,
    hf_rms: np.ndarray,
    fps: float,
    fcpe_ts: np.ndarray,
    fcpe_hz: np.ndarray,
    fcpe_voiced: np.ndarray,
) -> list[tuple[float, float, int, float, object]]:
    """Glue rapid same-pitch/vibrato splits while keeping distinct re-articulated consonants separate."""
    ordered = sorted(note_events, key=lambda n: (float(n[0]), int(n[2])))
    if len(ordered) < 2 or len(bp_rms) < 4:
        return [
            (float(e[0]), float(e[1]), int(e[2]), float(e[3]), e[4])
            for e in ordered
        ]

    glued: list[tuple[float, float, int, float, object]] = []
    for ev in ordered:
        t0, t1, m, a, pb = float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3]), ev[4]
        if glued and abs(m - glued[-1][2]) <= 1 and 0.0 <= (t0 - glued[-1][1]) <= 0.055:
            p0, p1, pm, pa, ppb = glued[-1]
            g0 = max(0, int((p1 - 0.015) * fps))
            g1 = min(len(bp_rms), int((t0 + 0.015) * fps) + 1)
            c0 = max(0, int(p0 * fps))
            c1 = min(len(bp_rms), int(t1 * fps))
            gap_min = float(np.min(bp_rms[g0:g1])) if g1 > g0 else 0.0
            core_pk = float(np.percentile(bp_rms[c0:c1], 80)) if c1 > c0 else 1.0
            hf_gap_pk = float(np.max(hf_rms[g0:g1])) if g1 > g0 else 0.0

            # Confirm pitch continuity inside FCPE (within +-1.4 st) & no strong consonant re-attack
            pitch_cont = True
            if len(fcpe_ts) > 0:
                f_mask = (fcpe_ts >= p1 - 0.025) & (fcpe_ts <= t0 + 0.025) & fcpe_voiced
                if np.any(f_mask):
                    med_gap_midi = 69.0 + 12.0 * math.log2(float(np.median(fcpe_hz[f_mask])) / 440.0)
                    pitch_cont = abs(med_gap_midi - pm) <= 1.4

            if gap_min >= 0.40 * core_pk and hf_gap_pk < 0.70 * core_pk and pitch_cont:
                merged_end = max(p1, t1)
                # Keep vibrato pitch centered if adjacent semitone glitch dipped briefly
                dom_pitch = pm if (p1 - p0) >= (t1 - t0) else m
                glued[-1] = (p0, merged_end, dom_pitch, max(pa, a), ppb)
                continue
        glued.append((t0, t1, m, a, pb))
    return glued


def _backtrack_vocal_onsets(
    note_events: Sequence[tuple[float, float, int, float, object]],
    bp_rms: np.ndarray,
    hf_rms: np.ndarray,
    fps: float,
    fcpe_ts: np.ndarray,
    fcpe_hz: np.ndarray,
    fcpe_voiced: np.ndarray,
) -> list[tuple[float, float, int, float, object]]:
    """Pull late Basic Pitch vocal note starts back to acoustic phonation/consonant rise (max 160 ms)."""
    if not note_events or len(bp_rms) < 4:
        return list(note_events)

    out: list[tuple[float, float, int, float, object]] = []
    prev_end = 0.0
    n_f = len(bp_rms)
    for ev in sorted(note_events, key=lambda n: float(n[0])):
        t0, t1, m, a, pb = float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3]), ev[4]
        k0 = max(0, min(n_f - 1, int(round(t0 * fps))))
        earliest_sec = max(prev_end + 0.008, t0 - 0.160) if prev_end > 0.0 else max(0.0, t0 - 0.160)
        k_lo = max(0, int(round(earliest_sec * fps)))
        c_hi = min(n_f, max(k0 + 1, int(round(min(t1, t0 + 0.220) * fps))))
        pk_r = float(np.percentile(bp_rms[k0:c_hi], 85)) if c_hi > k0 else float(bp_rms[k0])
        thr = 0.12 * pk_r

        best_k = k0
        local_min = float(bp_rms[k0])
        for ki in range(k0, k_lo - 1, -1):
            val = float(bp_rms[ki])
            if val < local_min:
                local_min = val
            elif val > local_min * 1.45 and local_min < 0.45 * pk_r:
                break
            # Check FCPE pitch guard if voiced well inside backtracking window
            if len(fcpe_ts) > 0 and ki < k0:
                t_cur = ki / fps
                fi = int(np.searchsorted(fcpe_ts, t_cur))
                if 0 <= fi < len(fcpe_ts) and abs(float(fcpe_ts[fi]) - t_cur) <= 0.015 and bool(fcpe_voiced[fi]):
                    est_m = 69.0 + 12.0 * math.log2(float(fcpe_hz[fi]) / 440.0)
                    if abs(est_m - m) > 2.2:
                        break
            if val < thr:
                # Allow brief preceding unvoiced consonant puff (up to 35 ms) if hf_rms is strong
                c_win = max(k_lo, ki - int(round(0.035 * fps)))
                cons_hit = best_k
                for ci in range(ki, c_win - 1, -1):
                    if float(hf_rms[ci]) >= 0.14 * pk_r:
                        cons_hit = ci
                    else:
                        break
                best_k = min(best_k, cons_hit)
                break
            best_k = ki

        bt_t0 = max(prev_end + 0.004 if prev_end > 0.0 else 0.0, best_k / fps)
        bt_t0 = min(t0, bt_t0)
        out.append((bt_t0, t1, m, a, pb))
        prev_end = max(prev_end, t1)
    return out


def _extract_pitch_bend_cents(raw_bends: object) -> int:
    if raw_bends is None:
        return 0
    if isinstance(raw_bends, (int, np.integer)):
        cents_i = int(np.clip(int(raw_bends), -200, 200))
        return 0 if abs(cents_i) < 12 else cents_i
    arr = np.asarray(raw_bends, dtype=np.float64).ravel()
    if len(arr) == 0:
        return 0
    # Ignore initial transient / release tail bins
    lo = len(arr) // 6
    hi = max(lo + 1, len(arr) - len(arr) // 6)
    med = float(np.median(arr[lo:hi]))
    # Basic Pitch 3-bin/semitone contour head centers exact 12-TET pitches at bin +1.0 (+33.33c);
    # require >= 20c so half-bin ties (median=1.5 -> 17c) do not inject false bends.
    cents = int(np.clip(round((med - 1.0) * (100.0 / 3.0)), -200, 200))
    return 0 if abs(cents) < 20 else cents


_BLEED_DOMINANCE_AMP_RATIO = 10.0 ** (9.0 / 20.0)


def _goertzel_tone_pair_amp(
    mono: np.ndarray,
    sr: int,
    t0: float,
    t1: float,
    pitch_midi: int,
) -> float:
    """Measure normalized coherent amplitude at fundamental `f0` and 2nd harmonic `2*f0`."""
    n_total = len(mono)
    if n_total < 256:
        return 0.0
    dur = max(0.0, t1 - t0)
    pad = 0.10 * dur if dur >= 0.08 else 0.0
    s0 = max(0, int((t0 + pad) * sr))
    s1 = min(n_total, int((t1 - pad) * sr))
    if s1 - s0 < 512:
        mid = int(0.5 * (t0 + t1) * sr)
        s0 = max(0, mid - 512)
        s1 = min(n_total, max(s0 + 512, mid + 512))
    seg = mono[s0:s1].astype(np.float64)
    if len(seg) < 256:
        return 0.0
    hann = np.hanning(len(seg))
    scale = 2.0 / max(1e-6, float(np.sum(hann)))
    seg_w = seg * hann
    n = np.arange(len(seg), dtype=np.float64)

    f0 = _midi_to_hz(float(pitch_midi))

    def _peak_amp(center_hz: float) -> float:
        if center_hz < 22.0 or center_hz > sr * 0.45:
            return 0.0
        best = 0.0
        for detune in (0.988, 1.0, 1.012):
            w = 2.0 * np.pi * (center_hz * detune) / sr
            c = float(np.sum(seg_w * np.cos(w * n)))
            s = float(np.sum(seg_w * np.sin(w * n)))
            mag = math.sqrt(c * c + s * s) * scale
            if mag > best:
                best = mag
        return best

    return math.hypot(_peak_amp(f0), _peak_amp(2.0 * f0))


def _suppress_cross_stem_bleed(
    prepared: dict[str, tuple[np.ndarray, list[tuple[float, float, int, float, object]], bool]],
    sr: int,
) -> dict[str, list[tuple[float, float, int, float, object]]]:
    """Suppress phantom tonal notes dominated by >= +9 dB in another overlapping stem."""
    kept: dict[str, list[tuple[float, float, int, float, object]]] = {}
    items = sorted(prepared.items())
    for stem_a, (mono_a, notes_a, _) in items:
        surviving: list[tuple[float, float, int, float, object]] = []
        for ev_a in notes_a:
            t0_a, t1_a, pitch_a = float(ev_a[0]), float(ev_a[1]), int(ev_a[2])
            if stem_a == "bass":
                bass_amp = _goertzel_tone_pair_amp(mono_a, sr, t0_a, t1_a, pitch_a)
                if bass_amp >= 1.5e-3:
                    surviving.append(ev_a)
                    continue
            dominated = False
            for stem_b, (mono_b, notes_b, _) in items:
                if stem_b == stem_a:
                    continue
                for ev_b in notes_b:
                    t0_b, t1_b, pitch_b = float(ev_b[0]), float(ev_b[1]), int(ev_b[2])
                    if t0_b > t1_a + 0.06:
                        break
                    if abs(pitch_b - pitch_a) > 1 or t1_b < t0_a - 0.06:
                        continue
                    ov0 = max(t0_a, t0_b)
                    ov1 = min(t1_a, t1_b)
                    w0, w1 = (ov0, ov1) if (ov1 - ov0) >= 0.04 else (t0_a, t1_a)
                    amp_a = _goertzel_tone_pair_amp(mono_a, sr, w0, w1, pitch_a)
                    amp_b = _goertzel_tone_pair_amp(mono_b, sr, w0, w1, pitch_a)
                    if amp_b >= _BLEED_DOMINANCE_AMP_RATIO * max(amp_a, 1e-6):
                        dominated = True
                        break
                if dominated:
                    break
            if not dominated:
                surviving.append(ev_a)
        kept[stem_a] = surviving
    return kept


def _transcribe_bp_exact(
    wav_path: Path,
    bp_model: object,
    bp_cfg: dict[str, float],
    *,
    return_activations: bool = False,
) -> (
    list[tuple[float, float, int, float, object]]
    | tuple[list[tuple[float, float, int, float, object]], dict[str, object]]
):
    """Run Basic Pitch ONNX with sample-exact frame timestamps and 3-point parabolic onset peaks."""
    from basic_pitch.constants import (
        ANNOT_N_FRAMES,
        AUDIO_N_SAMPLES,
        AUDIO_SAMPLE_RATE,
        FFT_HOP,
    )
    from basic_pitch.inference import no_tf_warnings, run_inference as bp_run_inference
    from basic_pitch.note_creation import (
        MIDI_OFFSET,
        get_pitch_bends,
        output_to_notes_polyphonic,
    )

    with no_tf_warnings():
        model_output = bp_run_inference(str(wav_path), bp_model)

    frames = model_output["note"]
    onsets = model_output["onset"]
    contours = model_output["contour"]
    n_frames = int(onsets.shape[0])
    if n_frames == 0:
        if return_activations:
            return [], {
                "onsets": onsets,
                "frames": frames,
                "times_s": np.empty(0, dtype=np.float64),
                "midi_offset": int(MIDI_OFFSET),
            }
        return []

    # unwrap_output drops n_overlapping_frames=30 (15 front + 15 back), leaving 142 frames/chunk spaced at hop_size=36164 samples.
    # Because get_audio_input prepends overlap_len//2 = 15*256 samples, the -15*256 prefix cancels chunk frame 15*256 identically.
    n_olap_frames = 30
    chunk_valid_frames = max(1, ANNOT_N_FRAMES - n_olap_frames)
    chunk_hop_samples = AUDIO_N_SAMPLES - n_olap_frames * FFT_HOP
    idx = np.arange(n_frames, dtype=np.float64)
    times_s = (
        (idx // chunk_valid_frames) * float(chunk_hop_samples)
        + (idx % chunk_valid_frames) * float(FFT_HOP)
    ) / float(AUDIO_SAMPLE_RATE)
    activations = {
        "onsets": onsets,
        "frames": frames,
        "times_s": times_s,
        "midi_offset": int(MIDI_OFFSET),
    }

    min_note_len = int(np.round(bp_cfg["min_ms"] / 1000.0 * (AUDIO_SAMPLE_RATE / FFT_HOP)))
    est_notes = output_to_notes_polyphonic(
        frames,
        onsets,
        onset_thresh=bp_cfg["onset"],
        frame_thresh=bp_cfg["frame"],
        infer_onsets=True,
        min_note_len=min_note_len,
        min_freq=bp_cfg["min_hz"],
        max_freq=bp_cfg["max_hz"],
        melodia_trick=True,
    )
    if not est_notes:
        return ([], activations) if return_activations else []
    est_notes_pb = get_pitch_bends(contours, est_notes)

    calibrated_notes: list[tuple[float, float, int, float, object]] = []
    min_onset_peak = 0.45 * float(bp_cfg["onset"])
    for st_i, en_i, pitch_raw, amp_v, raw_pb in est_notes_pb:
        st_clamped = max(0, min(n_frames - 1, int(st_i)))
        en_clamped = max(st_clamped, min(n_frames - 1, int(en_i)))
        t0 = float(times_s[st_clamped])
        t1 = float(times_s[en_clamped])

        f_idx = int(pitch_raw) - int(MIDI_OFFSET)
        if 0 <= f_idx < onsets.shape[1] and 1 <= st_clamped <= n_frames - 2:
            col = onsets[:, f_idx]
            lo_k = max(1, st_clamped - 1)
            hi_k = min(n_frames - 2, st_clamped + 1)
            if lo_k <= hi_k:
                k0 = lo_k + int(np.argmax(col[lo_k : hi_k + 1]))
                y0, y1, y2 = float(col[k0 - 1]), float(col[k0]), float(col[k0 + 1])
                denom = y0 - 2.0 * y1 + y2
                if y1 >= min_onset_peak and y1 >= y0 and y1 >= y2 and denom < -1e-9:
                    delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                    dt_hop = 0.5 * float(times_s[min(n_frames - 1, k0 + 1)] - times_s[max(0, k0 - 1)])
                    t0_par = max(0.0, float(times_s[k0]) + delta * dt_hop + 0.0033)
                    t0 = t0_par

        t1 = max(t0 + 0.04, t1)
        calibrated_notes.append((max(0.0, t0), t1, int(pitch_raw), float(amp_v), raw_pb))
    if return_activations:
        return calibrated_notes, activations
    return calibrated_notes


def _harmonic_demod_env(seg: np.ndarray, sr: int, f0_hz: float, hop: int = 64) -> np.ndarray:
    """Compute zero-phase narrowband (f0 + 2*f0) envelope at 1.45 ms hop without cross-register bleed."""
    if len(seg) < hop * 2 or f0_hz < 22.0 or f0_hz > sr * 0.44:
        return np.empty(0, dtype=np.float64)
    n = np.arange(len(seg), dtype=np.float64)
    x = seg.astype(np.float64, copy=False)
    win = max(96, int(round(max(0.008, 1.35 / max(f0_hz, 35.0)) * sr)))
    # Odd symmetric boxcar via cumsum has exact zero phase delay across every frequency band
    half_w = win // 2
    full_w = 2 * half_w + 1

    def _band_env(hz: float) -> np.ndarray:
        if hz <= 20.0 or hz >= sr * 0.45:
            return np.zeros(max(1, len(seg) // hop), dtype=np.float64)
        w = 2.0 * np.pi * hz / sr
        re = np.pad(x * np.cos(w * n), (half_w, half_w), mode="edge")
        im = np.pad(x * np.sin(w * n), (half_w, half_w), mode="edge")
        cs_r = np.concatenate([[0.0], np.cumsum(re)])
        cs_i = np.concatenate([[0.0], np.cumsum(im)])
        centres = np.arange(0, len(seg), hop, dtype=np.int64)
        sr_m = (cs_r[centres + full_w] - cs_r[centres]) / float(full_w)
        si_m = (cs_i[centres + full_w] - cs_i[centres]) / float(full_w)
        return 2.0 * np.hypot(sr_m, si_m)

    env1 = _band_env(f0_hz)
    env2 = 0.70 * _band_env(2.0 * f0_hz)
    return env1 + env2


def _backtrack_tonal_onsets(
    note_events: Sequence[tuple[float, float, int, float, object]],
    stem_mono: np.ndarray,
    sr: int,
    role: StemRole,
    *,
    tonal_composite_mono: np.ndarray | None = None,
) -> list[tuple[float, float, int, float, object]]:
    """Recover late non-vocal tonal onsets via zero-phase narrowband f0+2*f0 perceptual rise (28% threshold, <=85ms)."""
    if not note_events or len(stem_mono) < 512:
        return list(note_events)

    hop = 64  # 1.45 ms precision
    fps = float(sr) / float(hop)
    is_monophonic = role == StemRole.BASS
    use_composite = (
        tonal_composite_mono is not None
        and len(tonal_composite_mono) >= len(stem_mono) // 2
        and role in (StemRole.BASS, StemRole.HARMONY_GUITAR, StemRole.HARMONY_KEYS, StemRole.OTHER)
    )
    max_lookback_s = 0.110 if (role == StemRole.BASS and use_composite) else 0.085
    rise_frac = 0.28

    out: list[tuple[float, float, int, float, object]] = []
    prev_end_mono = 0.0
    prev_end_by_pitch: dict[int, float] = {}
    for ev in sorted(note_events, key=lambda n: (float(n[0]), int(n[2]))):
        t0, t1, midi_p, amp_v, pb_v = float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3]), ev[4]
        prev_end = prev_end_mono if is_monophonic else prev_end_by_pitch.get(midi_p, 0.0)
        earliest_s = max(prev_end + 0.006 if prev_end > 0.0 else 0.0, t0 - max_lookback_s)
        if earliest_s >= t0 - 0.003:
            out.append((t0, t1, midi_p, amp_v, pb_v))
            prev_end_mono = max(prev_end_mono, t1)
            prev_end_by_pitch[midi_p] = max(prev_end_by_pitch.get(midi_p, 0.0), t1)
            continue

        s0 = max(0, int(round((earliest_s - 0.015) * sr)))
        s1 = min(len(stem_mono), int(round(min(t1, t0 + 0.085) * sr)))
        if s1 - s0 < hop * 4:
            out.append((t0, t1, midi_p, amp_v, pb_v))
            prev_end_mono = max(prev_end_mono, t1)
            prev_end_by_pitch[midi_p] = max(prev_end_by_pitch.get(midi_p, 0.0), t1)
            continue

        f0 = _midi_to_hz(float(midi_p))
        env_s = _harmonic_demod_env(stem_mono[s0:s1], sr, f0, hop=hop)
        k0 = max(0, min(len(env_s) - 1, int(round(((t0 * sr) - s0) / hop))))
        k_lo = max(0, int(round(((earliest_s * sr) - s0) / hop)))
        env_ref = env_s

        if use_composite and tonal_composite_mono is not None and s1 <= len(tonal_composite_mono):
            env_c = _harmonic_demod_env(tonal_composite_mono[s0:s1], sr, f0, hop=hop)
            if len(env_c) == len(env_s) and k0 > k_lo + 1:
                body_c = float(np.percentile(env_c[k0:], 85)) if k0 < len(env_c) else float(env_c[k0])
                pre_c = float(np.min(env_c[k_lo : k0 + 1]))
                body_s = float(np.percentile(env_s[k0:], 85)) if k0 < len(env_s) else float(env_s[k0])
                early_s_peak = float(np.max(env_s[k_lo:k0])) if k0 > k_lo else 0.0
                # Switch to pre-Wiener f0+2*f0 envelope when isolated stem attack was eroded relative to sustain
                if body_c > 1e-4 and pre_c < 0.35 * body_c and (early_s_peak < 0.55 * max(body_s, 1e-6)):
                    env_ref = env_c

        if len(env_ref) < 3 or k0 <= k_lo:
            out.append((t0, t1, midi_p, amp_v, pb_v))
            prev_end_mono = max(prev_end_mono, t1)
            prev_end_by_pitch[midi_p] = max(prev_end_by_pitch.get(midi_p, 0.0), t1)
            continue

        pk_r = float(np.percentile(env_ref[k0:], 85)) if k0 < len(env_ref) else float(env_ref[k0])
        if pk_r <= 1e-6:
            out.append((t0, t1, midi_p, amp_v, pb_v))
            prev_end_mono = max(prev_end_mono, t1)
            prev_end_by_pitch[midi_p] = max(prev_end_by_pitch.get(midi_p, 0.0), t1)
            continue

        pre_floor = float(np.min(env_ref[k_lo : k0 + 1]))
        # Guard against sustained earlier resonance: only backtrack cleanly if trough dropped well below peak
        if pre_floor > 0.55 * pk_r:
            out.append((t0, t1, midi_p, amp_v, pb_v))
            prev_end_mono = max(prev_end_mono, t1)
            prev_end_by_pitch[midi_p] = max(prev_end_by_pitch.get(midi_p, 0.0), t1)
            continue

        thr = pre_floor + rise_frac * (pk_r - pre_floor)
        best_k = k0
        if role == StemRole.BASS and float(env_ref[k0]) < thr:
            # Basic Pitch CQT window pre-smeared an abrupt bass attack into pre-note silence:
            # advance forward up to 50 ms to the actual 28% acoustic rise point.
            k_fwd_lim = min(len(env_ref) - 1, k0 + int(round(0.050 * fps)))
            kf = k0
            while kf < k_fwd_lim and float(env_ref[kf]) < thr:
                kf += 1
            if float(env_ref[kf]) >= thr:
                fwd_t0 = (s0 + kf * hop) / float(sr)
                if fwd_t0 <= t1 - 0.04:
                    best_k = kf
            bt_t0 = max(0.0, (s0 + best_k * hop) / float(sr)) if best_k > k0 else t0
            bt_t0 = min(max(0.0, t1 - 0.04), max(t0, bt_t0)) if best_k > k0 else t0
        else:
            local_min = float(env_ref[k0])
            for ki in range(k0, k_lo - 1, -1):
                val = float(env_ref[ki])
                if val < local_min:
                    local_min = val
                elif val > local_min * 1.45 and local_min < 0.45 * pk_r:
                    break
                if val < thr:
                    break
                best_k = ki

            bt_t0 = max(earliest_s, (s0 + best_k * hop) / float(sr))
            bt_t0 = min(t0, max(0.0, bt_t0))
        out.append((bt_t0, max(bt_t0 + 0.04, t1), midi_p, amp_v, pb_v))
        prev_end_mono = max(prev_end_mono, t1)
        prev_end_by_pitch[midi_p] = max(prev_end_by_pitch.get(midi_p, 0.0), t1)
    return out


def _reseat_early_bleed_pretriggers(
    prepared: dict[str, tuple[np.ndarray, list[tuple[float, float, int, float, object]], bool]],
    sr: int,
) -> dict[str, tuple[np.ndarray, list[tuple[float, float, int, float, object]], bool]]:
    """Re-seat early -20..-60 ms polyphonic attack triggers dominated by another stem onto sustained body."""
    items = sorted(prepared.items())
    out: dict[str, tuple[np.ndarray, list[tuple[float, float, int, float, object]], bool]] = {}
    for stem_a, (mono_a, notes_a, had_raw_a) in items:
        if stem_a in ("bass", "vocals") or not notes_a:
            out[stem_a] = (mono_a, list(notes_a), had_raw_a)
            continue
        adjusted: list[tuple[float, float, int, float, object]] = []
        for ev_a in notes_a:
            t0, t1, pitch_a, amp_a_raw, pb_a = float(ev_a[0]), float(ev_a[1]), int(ev_a[2]), float(ev_a[3]), ev_a[4]
            # Short <=70 ms muted staccato plucks stay completely untouched
            if (t1 - t0) < 0.075:
                adjusted.append(ev_a)
                continue
            atk_w1 = min(t1, t0 + 0.025)
            amp_a_atk = _goertzel_tone_pair_amp(mono_a, sr, t0, atk_w1, pitch_a)
            dom_other: tuple[np.ndarray, float] | None = None
            for stem_b, (mono_b, notes_b, _) in items:
                if stem_b == stem_a:
                    continue
                if not any(abs(int(eb[2]) - pitch_a) <= 1 and float(eb[0]) <= atk_w1 + 0.02 and float(eb[1]) >= t0 - 0.02 for eb in notes_b):
                    continue
                amp_b_atk = _goertzel_tone_pair_amp(mono_b, sr, t0, atk_w1, pitch_a)
                if amp_b_atk >= _BLEED_DOMINANCE_AMP_RATIO * max(amp_a_atk, 1e-6):
                    if dom_other is None or amp_b_atk > dom_other[1]:
                        dom_other = (mono_b, amp_b_atk)

            if dom_other is not None:
                mono_b_dom = dom_other[0]
                new_t0 = t0
                for step_ms in range(15, 70, 10):
                    cand_t = t0 + step_ms / 1000.0
                    if t1 - cand_t < 0.045:
                        break
                    w_late_end = min(t1, cand_t + 0.055)
                    a_late = _goertzel_tone_pair_amp(mono_a, sr, cand_t, w_late_end, pitch_a)
                    b_late = _goertzel_tone_pair_amp(mono_b_dom, sr, cand_t, w_late_end, pitch_a)
                    if b_late < _BLEED_DOMINANCE_AMP_RATIO * max(a_late, 1e-6):
                        new_t0 = cand_t
                        break
                adjusted.append((new_t0, t1, pitch_a, amp_a_raw, pb_a))
            else:
                adjusted.append(ev_a)
        adjusted.sort(key=lambda ev: (float(ev[0]), int(ev[2])))
        out[stem_a] = (mono_a, adjusted, had_raw_a)
    return out


def _refine_bass_with_section_consensus(
    notes: Sequence[tuple[float, float, int, float, object]],
    bass_mono: np.ndarray,
    sr: int,
    grid: BeatGrid,
    snapped_sections: Sequence[tuple[str, SectionLabel, int, int]] | None,
    *,
    bp_activations: dict[str, object] | None = None,
    fcpe_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    low_ref_mono: np.ndarray | None = None,
) -> list[tuple[float, float, int, float, object]]:
    """Refine Pass-1 bass detections per section via audio-verified P in {1, 2, 4} bar consensus."""
    if not notes or len(bass_mono) < 512:
        return list(notes)

    # Working items: [t0, t1, pitch, amp, pb]
    work: list[list[object]] = [
        [float(n[0]), float(max(float(n[0]) + 0.04, float(n[1]))), int(n[2]), float(n[3]), n[4]]
        for n in sorted(notes, key=lambda x: (float(x[0]), int(x[2])))
    ]

    bass_sub = _bandpass_rms(bass_mono, sr, 28.0, 260.0)
    low_ref_sub = (
        _bandpass_rms(low_ref_mono, sr, 28.0, 260.0)
        if (low_ref_mono is not None and len(low_ref_mono) > 0)
        else None
    )

    def _span_rms(arr: np.ndarray | None, t_a: float, t_b: float) -> float:
        if arr is None or len(arr) == 0:
            return 0.0
        s0 = max(0, int(round(t_a * sr)))
        s1 = min(len(arr), int(round(t_b * sr)))
        if s1 <= s0:
            return 0.0
        seg = arr[s0:s1].astype(np.float64, copy=False)
        return float(np.sqrt(np.mean(np.square(seg))))

    offs, bpbs = grid._bar_offsets()

    def _bpb_of(bar: int) -> int:
        if 1 <= bar <= len(bpbs):
            return max(1, int(bpbs[bar - 1]))
        return max(1, int(grid.time_sig[0]))

    def _bar_beat_in_bar(t_sec: float) -> tuple[int, float]:
        bar, beat_pos, _, _, micro = grid.map_time_detailed(t_sec)
        bpb_b = _bpb_of(bar)
        bib = (beat_pos - 1.0) + micro
        if bib >= bpb_b - 0.125:
            next_b = bar + 1
            t_next_db = grid.bar_beat_to_time(next_b, 0.0)
            if abs(t_sec - t_next_db) < abs(t_sec - grid.bar_beat_to_time(bar, float(bpb_b - 1))):
                bar = next_b
                bib -= float(bpb_b)
        return bar, float(bib)

    eff_sections: list[tuple[str, SectionLabel, int, int]] = (
        list(snapped_sections)
        if snapped_sections
        else [("full_song", SectionLabel.VERSE, 1, max(2, int(grid.total_bars) + 1))]
    )

    def _is_turnaround(bar: int, s_bar: int, e_bar: int) -> bool:
        return ((bar - s_bar) % 4 == 3) or (bar == e_bar - 1)

    def _mask_jaccard(m1: tuple[bool, ...], m2: tuple[bool, ...]) -> float:
        inter = sum(1 for a, b in zip(m1, m2) if a and b)
        union = sum(1 for a, b in zip(m1, m2) if a or b)
        return (inter / float(union)) if union > 0 else 0.0

    def _build_bar_map(
        s_bar: int, e_bar: int, dom_bpb: int
    ) -> dict[int, tuple[tuple[bool, ...], dict[int, tuple[float, int, float, float]]]]:
        n_slots = dom_bpb * 4
        bmap: dict[int, tuple[tuple[bool, ...], dict[int, tuple[float, int, float, float]]]] = {}
        notes_by_bar: dict[int, list[tuple[float, list[object]]]] = {
            b: [] for b in range(s_bar, e_bar) if _bpb_of(b) == dom_bpb
        }
        for item in work:
            b, bib = _bar_beat_in_bar(float(item[0]))
            if b in notes_by_bar:
                notes_by_bar[b].append((bib, item))
        for b, b_items in sorted(notes_by_bar.items()):
            mask = [False] * n_slots
            slot_info: dict[int, tuple[float, int, float, float]] = {}
            best_dist: dict[int, float] = {}
            for bib, item in b_items:
                dur_beats = grid.duration_to_beats(float(item[0]), float(item[1]))
                pitch_i = int(item[2])
                amp_v = float(item[3])
                for s in range(n_slots):
                    off = bib - (s * 0.25)
                    if abs(off) <= 0.16:
                        mask[s] = True
                        d = abs(off)
                        if s not in best_dist or d < best_dist[s]:
                            best_dist[s] = d
                            slot_info[s] = (off, pitch_i, dur_beats, amp_v)
            bmap[b] = (tuple(mask), slot_info)
        return bmap

    fcpe_ts, fcpe_hz, fcpe_voiced = (
        fcpe_data
        if fcpe_data is not None
        else (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
        )
    )
    bp_onsets = bp_activations.get("onsets") if bp_activations else None
    bp_frames = bp_activations.get("frames") if bp_activations else None
    bp_times = bp_activations.get("times_s") if bp_activations else None
    bp_midi_off = int(bp_activations.get("midi_offset", 21)) if bp_activations else 21
    song_end_sec = len(bass_mono) / float(sr)

    def _estimate_audio_pitch(
        t_exp: float,
        probe_end: float,
        bar_notes_ref: list[list[object]],
        consensus_tier: str | None,
    ) -> tuple[int | None, float, float]:
        max_on = 0.0
        max_fr = 0.0
        bp_pitch: int | None = None
        if (
            bp_onsets is not None
            and bp_frames is not None
            and bp_times is not None
            and len(bp_times) > 0
        ):
            t_arr = np.asarray(bp_times, dtype=np.float64)
            f_on0 = int(np.searchsorted(t_arr, t_exp - 0.035, side="left"))
            f_on1 = int(np.searchsorted(t_arr, t_exp + 0.035, side="right"))
            f_fr1 = int(np.searchsorted(t_arr, max(t_exp + 0.035, min(probe_end, t_exp + 0.14)), side="right"))
            col_lo = max(0, 23 - bp_midi_off)
            col_hi = min(bp_onsets.shape[1], 61 - bp_midi_off)
            if f_on1 > f_on0 and col_hi > col_lo:
                on_win = bp_onsets[f_on0:f_on1, col_lo:col_hi]
                fr_win = bp_frames[f_on0:max(f_on1, f_fr1), col_lo:col_hi]
                max_on = float(np.max(on_win))
                max_fr = float(np.max(fr_win)) if fr_win.size > 0 else 0.0
                if max_on >= 0.14 or max_fr >= 0.16:
                    bin_scores = 0.65 * np.max(on_win, axis=0) + 0.35 * (
                        np.mean(fr_win, axis=0) if fr_win.size > 0 else 0.0
                    )
                    best_bin = int(np.argmax(bin_scores))
                    bp_pitch = col_lo + best_bin + bp_midi_off

        fcpe_pitch: int | None = None
        if len(fcpe_ts) > 0 and len(fcpe_ts) == len(fcpe_hz) == len(fcpe_voiced):
            f_mask = (
                (fcpe_ts >= t_exp + 0.008)
                & (fcpe_ts <= min(probe_end, t_exp + 0.22))
                & fcpe_voiced
                & (fcpe_hz >= 25.0)
            )
            if int(np.sum(f_mask)) >= 2:
                med_hz = float(np.median(fcpe_hz[f_mask]))
                fcpe_pitch = int(np.clip(round(69.0 + 12.0 * math.log2(med_hz / 440.0)), 23, 60))

        est_p: int | None = None
        if bp_pitch is not None:
            g_m = _goertzel_subbass_midi(bass_mono, sr, t_exp, probe_end, bp_pitch)
            est_p = int(np.clip(round(g_m), 23, 60)) if g_m is not None else bp_pitch
        elif fcpe_pitch is not None:
            g_m = _goertzel_subbass_midi(bass_mono, sr, t_exp, probe_end, fcpe_pitch)
            est_p = int(np.clip(round(g_m), 23, 60)) if g_m is not None else fcpe_pitch
        else:
            # Single zero-padded rfft (n=16384) across bass range [23..60] with 3.0x noise floor gate
            eval_mono = bass_mono if _span_rms(bass_sub, t_exp - 0.01, t_exp + 0.08) >= 2.0e-3 else (
                low_ref_mono if low_ref_mono is not None else bass_mono
            )
            s0_r = max(0, int(round(t_exp * sr)))
            s1_r = min(len(eval_mono), max(s0_r + 512, int(round(min(probe_end, t_exp + 0.35) * sr))))
            seg_r = eval_mono[s0_r:s1_r].astype(np.float64, copy=False)
            best_sc = 0.0
            best_m: int | None = None
            if len(seg_r) >= 128:
                n_fft = 16384
                win_r = np.hanning(len(seg_r))
                mag = np.abs(np.fft.rfft(seg_r * win_r, n=n_fft))
                df = float(sr) / float(n_fft)
                freqs = np.arange(len(mag), dtype=np.float64) * df
                band_mask = (freqs >= 28.0) & (freqs <= 260.0)
                band_med = float(np.median(mag[band_mask])) if np.any(band_mask) else 0.0
                for cand_m in range(23, 61):
                    f1 = _midi_to_hz(float(cand_m))
                    lo1 = max(1, int(math.floor(f1 * 0.98 / df)))
                    hi1 = min(len(mag), int(math.ceil(f1 * 1.02 / df)) + 1)
                    e1 = float(np.max(mag[lo1:hi1])) if hi1 > lo1 else 0.0
                    f2 = 2.0 * f1
                    lo2 = max(1, int(math.floor(f2 * 0.98 / df)))
                    hi2 = min(len(mag), int(math.ceil(f2 * 1.02 / df)) + 1)
                    e2 = float(np.max(mag[lo2:hi2])) if hi2 > lo2 else 0.0
                    sc = e1 + 0.35 * e2
                    if (
                        e1 >= 0.16 * max(e1 + e2, 1e-6)
                        and max(e1, e2) >= 3.0 * max(band_med, 1e-9)
                        and sc > best_sc
                    ):
                        best_sc = sc
                        best_m = cand_m
            if best_m is not None and best_sc > 0.0:
                g_m = _goertzel_subbass_midi(eval_mono, sr, t_exp, probe_end, best_m)
                est_p = int(np.clip(round(g_m), 23, 60)) if g_m is not None else best_m
            elif bar_notes_ref:
                # Local same-bar pitch-class fallback ONLY if acoustic subband energy confirms it
                local_ps = sorted({int(x[2]) for x in bar_notes_ref})
                bar_min_l = min(local_ps)
                cand_list: list[int] = []
                for lp in local_ps:
                    if consensus_tier == "low" and lp - 12 >= 23:
                        cand_list.append(lp - 12)
                    elif consensus_tier == "high" and lp + 12 <= 60:
                        cand_list.append(lp + 12)
                    cand_list.append(lp)
                best_fb_sc = 0.0
                for cp in cand_list:
                    if not (23 <= cp <= 60):
                        continue
                    hz_c = _midi_to_hz(float(cp))
                    ec = _subband_fundamental_energy(bass_mono, sr, t_exp, probe_end, hz_c)
                    if consensus_tier == "high" and cp <= bar_min_l + 4:
                        ec *= 0.85
                    if ec > best_fb_sc:
                        best_fb_sc = ec
                        est_p = cp

        if est_p is not None and consensus_tier in ("low", "high"):
            bar_ps = [int(x[2]) for x in bar_notes_ref] if bar_notes_ref else []
            bar_min_l = min(bar_ps) if bar_ps else est_p
            if consensus_tier == "low" and est_p - 12 >= 23:
                has_low_peer = any(p == est_p - 12 for p in bar_ps) or (
                    bool(bar_ps) and (max(bar_ps) - bar_min_l >= 9) and est_p >= bar_min_l + 8
                )
                if has_low_peer:
                    cand_low = est_p - 12
                    hz_low = _midi_to_hz(float(cand_low))
                    e_sub = _subband_fundamental_energy(bass_mono, sr, t_exp, probe_end, hz_low)
                    e_2f0 = _subband_fundamental_energy(bass_mono, sr, t_exp, probe_end, 2.0 * hz_low)
                    if e_sub / max(e_sub + e_2f0, 1e-6) >= 0.16:
                        est_p = cand_low
            elif consensus_tier == "high" and est_p + 12 <= 60:
                has_high_peer = any(p == est_p + 12 for p in bar_ps) or (
                    bool(bar_ps) and (max(bar_ps) - bar_min_l >= 9) and est_p <= bar_min_l + 4
                )
                if has_high_peer:
                    cand_hi = est_p + 12
                    e_orig = _subband_fundamental_energy(bass_mono, sr, t_exp, probe_end, _midi_to_hz(float(est_p)))
                    e_hi = _subband_fundamental_energy(bass_mono, sr, t_exp, probe_end, _midi_to_hz(float(cand_hi)))
                    if e_hi >= 0.45 * max(e_orig, 1e-9):
                        est_p = cand_hi

        return est_p, max_on, max_fr

    # Pre-scan dominant bpb per section for optional cross-section pooling
    sec_dom_bpbs: dict[str, tuple[int, list[int]]] = {}
    for sec_id, _lbl, s_bar, e_bar in eff_sections:
        counts: dict[int, int] = {}
        for b in range(s_bar, e_bar):
            bpb_b = _bpb_of(b)
            counts[bpb_b] = counts.get(bpb_b, 0) + 1
        if not counts:
            continue
        dom_bpb = max(sorted(counts.keys()), key=lambda k: (counts[k], k == int(grid.time_sig[0])))
        u_bars = [b for b in range(s_bar, e_bar) if _bpb_of(b) == dom_bpb]
        sec_dom_bpbs[sec_id] = (dom_bpb, u_bars)

    for sec_id, sec_lbl, s_bar, e_bar in eff_sections:
        if sec_id not in sec_dom_bpbs:
            continue
        dom_bpb, sec_bars = sec_dom_bpbs[sec_id]
        if not sec_bars:
            continue
        n_slots = dom_bpb * 4
        bmap = _build_bar_map(s_bar, e_bar, dom_bpb)

        # Tuple entries for template estimation: (bar, bar_rel, sec_start, sec_end, mask, slot_info)
        template_bars: list[
            tuple[int, int, int, int, tuple[bool, ...], dict[int, tuple[float, int, float, float]]]
        ] = [
            (b, b - s_bar, s_bar, e_bar, bmap[b][0], bmap[b][1])
            for b in sec_bars
        ]

        if len(sec_bars) < 4:
            # Pool with same-label sections only if cross-section Jaccard >= 0.65
            for o_id, o_lbl, o_s, o_e in eff_sections:
                if o_id == sec_id or o_lbl != sec_lbl or o_id not in sec_dom_bpbs:
                    continue
                o_bpb, o_bars = sec_dom_bpbs[o_id]
                if o_bpb != dom_bpb or not o_bars:
                    continue
                o_bmap = _build_bar_map(o_s, o_e, dom_bpb)
                pair_sims = [
                    _mask_jaccard(bmap[ba][0], o_bmap[bb][0])
                    for ba in sec_bars
                    for bb in o_bars
                ]
                if pair_sims and float(np.mean(pair_sims)) >= 0.65:
                    for bb in o_bars:
                        template_bars.append(
                            (bb, bb - o_s, o_s, o_e, o_bmap[bb][0], o_bmap[bb][1])
                        )

        if len(template_bars) < 4:
            continue

        # 2.1 Period discovery P in {1, 2, 4} (require >= 3 bars in at least one phase so count >= 3 is reachable)
        period_sims: dict[int, float] = {}
        for p_cand in (1, 2, 4):
            if len(template_bars) < max(4, 2 * p_cand):
                continue
            max_ph_len = max(
                sum(1 for tb in template_bars if (tb[1] % p_cand) == ph)
                for ph in range(p_cand)
            )
            if max_ph_len < 3:
                continue
            ph_means: list[float] = []
            for ph in range(p_cand):
                ph_all = [tb for tb in template_bars if (tb[1] % p_cand) == ph]
                ph_clean = [tb for tb in ph_all if not _is_turnaround(tb[0], tb[2], tb[3])]
                ph_eval = ph_clean if len(ph_clean) >= 2 else ph_all
                if len(ph_eval) < 2:
                    continue
                sims = [
                    _mask_jaccard(ph_eval[ia][4], ph_eval[ib][4])
                    for ia in range(len(ph_eval))
                    for ib in range(ia + 1, len(ph_eval))
                ]
                if sims:
                    ph_means.append(float(np.mean(sims)))
            if ph_means:
                period_sims[p_cand] = float(np.mean(ph_means))

        if not period_sims:
            continue
        best_sim = max(period_sims.values())
        if best_sim < 0.55:
            continue
        best_period = min(p for p, sc in period_sims.items() if sc >= best_sim - 0.03)

        # Collect section notes by bar across work (used for pitch tier voting and ref RMS)
        sec_bar_set = set(sec_bars)
        bar_to_notes: dict[int, list[list[object]]] = {b: [] for b in sec_bars}
        for tb in template_bars:
            if tb[0] not in bar_to_notes:
                bar_to_notes[tb[0]] = []
        for item in work:
            b_i, _ = _bar_beat_in_bar(float(item[0]))
            if b_i in bar_to_notes:
                bar_to_notes[b_i].append(item)

        # 2.2 Consensus slot templates per phase ph in 0..best_period-1
        phase_templates: dict[int, dict[int, tuple[float, float, float, str | None]]] = {}
        for ph in range(best_period):
            ph_bars = [tb for tb in template_bars if (tb[1] % best_period) == ph]
            if not ph_bars:
                continue
            anchors: dict[int, tuple[float, float, float, str | None]] = {}
            for s in range(n_slots):
                sup = [tb[5][s] for tb in ph_bars if s in tb[5]]
                sup_bars = [tb[0] for tb in ph_bars if s in tb[5]]
                cnt = len(sup)
                if cnt < 3 or (cnt / float(len(ph_bars))) < 0.65:
                    continue
                med_off = float(np.median([x[0] for x in sup]))
                med_dur = float(np.median([x[2] for x in sup]))
                med_amp = float(np.median([x[3] for x in sup]))
                low_v = 0
                high_v = 0
                for b_id, slot_tup in zip(sup_bars, sup):
                    b_notes = bar_to_notes.get(b_id, [])
                    if not b_notes:
                        continue
                    b_ps = [int(bn[2]) for bn in b_notes]
                    b_min, b_max = min(b_ps), max(b_ps)
                    if (b_max - b_min) < 9:
                        continue
                    sp_p = int(slot_tup[1])
                    if sp_p <= b_min + 4:
                        low_v += 1
                    elif sp_p >= b_min + 8:
                        high_v += 1
                tier_tot = low_v + high_v
                c_tier: str | None = None
                if tier_tot > 0:
                    if (low_v / float(tier_tot)) >= 0.80:
                        c_tier = "low"
                    elif (high_v / float(tier_tot)) >= 0.80:
                        c_tier = "high"
                anchors[s] = (med_off, med_dur, med_amp, c_tier)
            phase_templates[ph] = anchors

        if not any(phase_templates.values()):
            continue

        # Section sub-bass reference RMS from Pass-1 bass notes in this section
        sec_note_items = [
            it for b in sec_bars for it in bar_to_notes.get(b, [])
        ]
        if not sec_note_items:
            continue
        ref_bass_vals = [
            _span_rms(bass_sub, float(it[0]) - 0.015, float(it[0]) + 0.080)
            for it in sec_note_items
        ]
        ref_bass = float(np.median(ref_bass_vals)) if ref_bass_vals else 0.0
        if low_ref_sub is not None:
            ref_low_vals = [
                _span_rms(low_ref_sub, float(it[0]) - 0.015, float(it[0]) + 0.080)
                for it in sec_note_items
            ]
            ref_low = float(np.median(ref_low_vals)) if ref_low_vals else 0.0
        else:
            ref_low = 0.0

        # Maintain parallel sorted onset times list for O(log N) bar-window lookups
        work.sort(key=lambda x: (float(x[0]), int(x[2])))
        work_times: list[float] = [float(it[0]) for it in work]

        def _bar_notes_live(b_target: int) -> list[tuple[int, float, list[object]]]:
            t_b0 = grid.bar_beat_to_time(b_target, 0.0)
            t_b1 = grid.bar_beat_to_time(b_target + 1, 0.0)
            margin = 0.55 * (60.0 / max(grid.local_bpm_at(t_b0), 20.0))
            lo_idx = bisect_left(work_times, t_b0 - margin)
            hi_idx = bisect_right(work_times, t_b1 + margin)
            res: list[tuple[int, float, list[object]]] = []
            for w_idx in range(lo_idx, hi_idx):
                it = work[w_idx]
                b_i, bib = _bar_beat_in_bar(float(it[0]))
                if b_i == b_target:
                    res.append((w_idx, bib, it))
            return res

        # 2.3 Op B -> Op A -> Op C per section bar (sorted ascending)
        for bar in sorted(sec_bars):
            ph = (bar - s_bar) % best_period
            anchors = phase_templates.get(ph, {})
            if not anchors:
                continue

            # Op B: Correct isolated eroded late attacks (e.g. 2.125 -> 2.0)
            b_live = _bar_notes_live(bar)
            for s, (med_off, _med_dur, _med_amp, _c_tier) in sorted(anchors.items()):
                max_med_off = 0.075 if (s % 2 == 0) else 0.04
                if abs(med_off) > max_med_off or (s + 1) in anchors:
                    continue
                slot_beat = s * 0.25
                target_bib = slot_beat + float(np.clip(med_off, -0.02, 0.03))
                if any(abs(bib - slot_beat) <= 0.07 for _, bib, _ in b_live):
                    continue
                late_cands = [
                    (w_idx, bib, it)
                    for w_idx, bib, it in b_live
                    if 0.075 <= (bib - slot_beat) <= 0.20 and (bib - target_bib) >= 0.06
                ]
                if len(late_cands) != 1:
                    continue
                _, _bib, it = late_cands[0]
                t_exp = max(0.0, grid.bar_beat_to_time(bar, target_bib))
                if float(it[0]) - t_exp < 0.025:
                    continue
                if low_ref_sub is not None:
                    eb_ok = _span_rms(low_ref_sub, t_exp - 0.015, t_exp + 0.080) >= max(2.0e-3, 0.20 * ref_low)
                else:
                    eb_ok = _span_rms(bass_sub, t_exp - 0.015, t_exp + 0.080) >= max(2.0e-3, 0.20 * ref_bass)
                if not eb_ok:
                    continue
                t0_old = float(it[0])
                k_lo = bisect_left(work_times, t0_old)
                cur_pos = next((k for k in range(k_lo, len(work)) if work[k] is it), -1)
                if cur_pos < 0:
                    continue
                if cur_pos > 0:
                    prev_it = work[cur_pos - 1]
                    if t_exp < float(prev_it[0]) + 0.06:
                        continue
                    if float(prev_it[1]) > t_exp - 0.010:
                        prev_it[1] = max(float(prev_it[0]) + 0.04, t_exp - 0.010)
                it[0] = t_exp
                it[1] = max(t_exp + 0.04, float(it[1]))
                work_times[cur_pos] = t_exp
                b_live = _bar_notes_live(bar)

            # Op A: Recover masked consensus hits
            turnaround = _is_turnaround(bar, s_bar, e_bar)
            for s, (med_off, med_dur_b, med_amp, c_tier) in sorted(anchors.items()):
                if turnaround and (s % 4 != 0):
                    continue
                target_beat = (s * 0.25) + med_off
                if any(abs(bib - target_beat) <= 0.22 for _, bib, _ in b_live):
                    continue
                t_exp = max(0.0, grid.bar_beat_to_time(bar, target_beat))
                if t_exp >= song_end_sec - 0.04:
                    continue

                b_dur_local = 60.0 / max(grid.local_bpm_at(t_exp), 20.0)
                ins_pos = bisect_right(work_times, t_exp)
                prev_idx = (ins_pos - 1) if ins_pos > 0 else None
                next_idx = ins_pos if ins_pos < len(work) else None
                prev_t0 = float(work_times[prev_idx]) if prev_idx is not None else -1e9
                next_t0 = float(work_times[next_idx]) if next_idx is not None else song_end_sec

                # Cross-barline duplicate check (e.g. Bar b-1 beat 4.85 anticipation into Bar b beat 1.0)
                if prev_idx is not None and abs(t_exp - prev_t0) <= 0.22 * b_dur_local:
                    continue
                if next_idx is not None and abs(next_t0 - t_exp) <= 0.22 * b_dur_local:
                    continue
                if prev_idx is not None and (t_exp - prev_t0) < 0.06:
                    continue
                if (next_t0 - t_exp) < 0.068:
                    continue

                med_dur_s = max(0.06, med_dur_b * b_dur_local)
                t_end = min(next_t0 - 0.010, t_exp + med_dur_s)
                if t_end < t_exp + 0.06:
                    t_end = min(next_t0 - 0.008, t_exp + 0.06)
                if t_end <= t_exp + 0.04:
                    continue

                # Unconditional bass body silence veto (prevents kick drums in instrumental.wav bypassing stop-time rests)
                body_bass = _span_rms(bass_sub, t_exp, t_exp + min(0.180, med_dur_s))
                if body_bass < max(1.5e-3, 0.14 * ref_bass):
                    continue
                win_bass = _span_rms(bass_sub, t_exp - 0.015, t_exp + 0.080)
                win_low = _span_rms(low_ref_sub, t_exp - 0.015, t_exp + 0.080) if low_ref_sub is not None else 0.0
                if win_bass < max(2.0e-3, 0.22 * ref_bass) and (
                    low_ref_sub is None or win_low < max(2.0e-3, 0.22 * ref_low)
                ):
                    continue

                # Check audio verification (BP raw activations or sub-bass RMS + pitch)
                max_on = 0.0
                max_fr = 0.0
                if (
                    bp_onsets is not None
                    and bp_frames is not None
                    and bp_times is not None
                    and len(bp_times) > 0
                ):
                    t_arr = np.asarray(bp_times, dtype=np.float64)
                    f0 = int(np.searchsorted(t_arr, t_exp - 0.035, side="left"))
                    f1 = int(np.searchsorted(t_arr, t_exp + 0.035, side="right"))
                    col_lo = max(0, 23 - bp_midi_off)
                    col_hi = min(bp_onsets.shape[1], 61 - bp_midi_off)
                    if f1 > f0 and col_hi > col_lo:
                        max_on = float(np.max(bp_onsets[f0:f1, col_lo:col_hi]))
                        max_fr = float(np.max(bp_frames[f0:f1, col_lo:col_hi]))

                bp_verified = (max_on >= 0.20) or (max_fr >= 0.22)
                bass_narrow_rms = _span_rms(bass_sub, t_exp - 0.010, t_exp + 0.070)
                rms_strong = bass_narrow_rms >= max(2.0e-3, 0.35 * ref_bass)
                if not bp_verified and not rms_strong:
                    continue

                est_p, _, _ = _estimate_audio_pitch(
                    t_exp, min(next_t0 - 0.008, t_exp + max(0.10, med_dur_s)), [it for _, _, it in b_live], c_tier
                )
                if est_p is None or not (23 <= est_p <= 60):
                    continue

                if prev_idx is not None:
                    prev_it = work[prev_idx]
                    if float(prev_it[0]) + 0.05 < t_exp < float(prev_it[1]):
                        prev_it[1] = max(float(prev_it[0]) + 0.04, t_exp - 0.010)

                rms_ratio = min(1.0, max(win_bass / max(ref_bass, 1e-6), win_low / max(ref_low, 1e-6) if ref_low > 0 else 0.0))
                bp_pk = max(max_on, max_fr)
                cal_amp = max(med_amp * (0.65 + 0.35 * rms_ratio), 0.35 + 0.45 * max(rms_ratio, bp_pk))
                cal_amp = float(np.clip(cal_amp, 0.35, 0.85))
                new_item: list[object] = [t_exp, t_end, int(est_p), cal_amp, 0]
                work.insert(ins_pos, new_item)
                work_times.insert(ins_pos, t_exp)
                b_live = _bar_notes_live(bar)

            # Op C: Stabilize isolated octave slips (±12 st)
            if len(b_live) >= 2:
                bar_ps = [int(it[2]) for _, _, it in b_live]
                bar_min = min(bar_ps)
                bar_span = max(bar_ps) - bar_min
                for _, bib, it in b_live:
                    p_cur = int(it[2])
                    t0_cur, t1_cur = float(it[0]), float(it[1])
                    matched_tiers = [
                        (abs(bib - ((s * 0.25) + med_off)), c_tier)
                        for s, (med_off, _, _, c_tier) in anchors.items()
                        if c_tier in ("low", "high") and abs(bib - ((s * 0.25) + med_off)) <= 0.16
                    ]
                    if not matched_tiers:
                        continue
                    _, tier = min(matched_tiers, key=lambda x: x[0])
                    has_oct_pair = (bar_span >= 9) or any(
                        (op % 12) == (p_cur % 12) and abs(op - p_cur) == 12
                        for op in bar_ps
                    )
                    if not has_oct_pair:
                        continue
                    if tier == "low" and p_cur >= bar_min + 8:
                        cand_p = p_cur - 12
                        if 23 <= cand_p <= 60:
                            hz_c = _midi_to_hz(float(cand_p))
                            e_sub = _subband_fundamental_energy(bass_mono, sr, t0_cur, t1_cur, hz_c)
                            e_2f0 = _subband_fundamental_energy(bass_mono, sr, t0_cur, t1_cur, 2.0 * hz_c)
                            if e_sub / max(e_sub + e_2f0, 1e-6) >= 0.16:
                                it[2] = cand_p
                    elif tier == "high" and p_cur <= bar_min + 4:
                        cand_p = p_cur + 12
                        if 23 <= cand_p <= 60:
                            e_orig = _subband_fundamental_energy(bass_mono, sr, t0_cur, t1_cur, _midi_to_hz(float(p_cur)))
                            e_cand = _subband_fundamental_energy(bass_mono, sr, t0_cur, t1_cur, _midi_to_hz(float(cand_p)))
                            if e_cand >= 0.45 * max(e_orig, 1e-9):
                                it[2] = cand_p

    # Final invariant check: strictly sorted by t0 and strictly monophonic (non-overlapping)
    work.sort(key=lambda x: (float(x[0]), int(x[2])))
    for i in range(len(work) - 1):
        t0_i, t1_i = float(work[i][0]), float(work[i][1])
        t0_next = float(work[i + 1][0])
        if t1_i > t0_next - 0.005:
            work[i][1] = max(t0_i + 0.04, min(t1_i, t0_next - 0.005))

    return [
        (float(x[0]), float(x[1]), int(x[2]), float(x[3]), x[4])
        for x in work
    ]


def _decompose_other_stem(
    notes: Sequence[tuple[float, float, int, float, object]],
    mono: np.ndarray,
    sr: int,
    grid: BeatGrid,
    vocal_notes: Sequence[tuple[float, float, int, float, object]] | None = None,
    *,
    fcpe_pt_path: Path | None = None,
) -> dict[str, tuple[StemRole, list[tuple[float, float, int, float, object]]]]:
    """Partition `other` into up to three roles: `pad_1`, `lead_1`, and `other_1`."""
    if not notes:
        return {}

    ordered: list[tuple[float, float, int, float, object]] = sorted(
        [
            (float(max(0.0, n[0])), float(max(float(n[0]) + 0.04, n[1])), int(n[2]), float(n[3]), n[4])
            for n in notes
        ],
        key=lambda x: (x[0], x[2]),
    )
    beat_dur = max(0.20, grid.beat_duration_sec())
    strum_window_sec = min(0.055, 0.18 * beat_dur)

    groups: list[list[tuple[float, float, int, float, object]]] = []
    for ev in ordered:
        if not groups or (ev[0] - groups[-1][0][0]) > strum_window_sec:
            groups.append([ev])
        else:
            groups[-1].append(ev)

    def _is_slow_attack_hold(t0: float, t1: float) -> bool:
        if len(mono) < 512:
            return False
        s0 = max(0, int((t0 - 0.012) * sr))
        s1 = min(len(mono), int(min(t1, t0 + 0.280) * sr))
        seg = mono[s0:s1]
        win = 256
        hop = 64
        if len(seg) < win + hop * 2:
            return False
        pad = np.pad(seg.astype(np.float64), (win // 2, win // 2))
        sq = np.cumsum(pad * pad)
        env = np.sqrt(np.maximum(0.0, sq[win::hop] - sq[:-win:hop]) / float(win))
        if len(env) < 3:
            return False
        pk_idx = int(np.argmax(env))
        pk_val = float(env[pk_idx])
        if pk_val <= 1e-6:
            return False
        low_thr = 0.15 * pk_val
        high_thr = 0.85 * pk_val
        idx_15 = 0
        for ki in range(pk_idx, -1, -1):
            if env[ki] <= low_thr:
                idx_15 = ki
                break
        idx_85 = pk_idx
        for ki in range(idx_15, pk_idx + 1):
            if env[ki] >= high_thr:
                idx_85 = ki
                break
        rise_ms = max(0, idx_85 - idx_15) * (hop / float(sr)) * 1000.0
        atk_rms = _window_rms(mono, sr, t0, pre_s=0.002, post_s=0.025)
        body_rms = _window_rms(mono, sr, t0 + 0.065, pre_s=0.0, post_s=0.180)
        low_transient = body_rms > 1e-4 and (atk_rms / max(body_rms, 1e-6)) < 1.15
        return rise_ms >= 25.0 or low_transient

    # 1. Partition sustained pad chords / slow-attack holds into `pad_1`
    pad_cands: list[tuple[float, float, int, float, object]] = []
    rem_groups: list[list[tuple[float, float, int, float, object]]] = []
    for grp in groups:
        durs_b = [grid.duration_to_beats(n[0], n[1]) for n in grp]
        durs_s = [n[1] - n[0] for n in grp]
        sustained = [
            n for n, db, ds in zip(grp, durs_b, durs_s) if db >= 1.5 or ds >= 0.75
        ]
        if len(sustained) >= 2:
            max_sus_p = max(n[2] for n in sustained)
            short_rem: list[tuple[float, float, int, float, object]] = []
            pad_keep: list[tuple[float, float, int, float, object]] = []
            for n, db, ds in zip(grp, durs_b, durs_s):
                is_detached_short = (db < 1.35 and ds < 0.68) and (
                    n[2] >= max_sus_p + 5 or db <= 0.65
                )
                if is_detached_short:
                    short_rem.append(n)
                else:
                    pad_keep.append(n)
            if len(pad_keep) >= 2:
                pad_cands.extend(pad_keep)
                if short_rem:
                    rem_groups.append(short_rem)
                continue
        med_db = float(np.median(durs_b))
        med_ds = float(np.median(durs_s))
        t0_g = grp[0][0]
        t1_g = max(n[1] for n in grp)
        if (med_db >= 1.5 or med_ds >= 0.75) and (len(grp) >= 2 or _is_slow_attack_hold(t0_g, t1_g)):
            pad_cands.extend(grp)
        else:
            rem_groups.append(grp)

    # 2. Extract monophonic lead / clear skyline melody candidates into `lead_1`
    all_pitches = [n[2] for n in ordered]
    min_p = min(all_pitches)
    max_p = max(all_pitches)
    upper_reg_thresh = min_p + 0.55 * float(max_p - min_p)

    cand_mel: list[tuple[tuple[float, float, int, float, object], bool]] = []
    other_cands: list[tuple[float, float, int, float, object]] = []
    for grp in rem_groups:
        if len(grp) == 1:
            cand_mel.append((grp[0], False))
        else:
            gs = sorted(grp, key=lambda n: n[2])
            top_n = gs[-1]
            sec_n = gs[-2]
            top_db = grid.duration_to_beats(top_n[0], top_n[1])
            sec_db = grid.duration_to_beats(sec_n[0], sec_n[1])
            is_skyline = (top_n[2] - sec_n[2] >= 7 and top_n[2] >= 60) or (
                top_db >= 0.45 and sec_db < 0.38 and top_n[2] >= 58
            )
            if is_skyline:
                cand_mel.append((top_n, True))
                other_cands.extend(gs[:-1])
            else:
                other_cands.extend(gs)

    vocal_list = sorted(
        [(float(v[0]), float(v[1]), int(v[2])) for v in (vocal_notes or [])],
        key=lambda x: x[0],
    )
    vocal_starts = [v[0] for v in vocal_list]

    def _vocal_status(t0: float, t1: float, p: int) -> str:
        if not vocal_list:
            return "inactive"
        lo_i = max(0, bisect_left(vocal_starts, t0 - 2.0) - 2)
        hi_i = bisect_right(vocal_starts, t1 + 0.12)
        overlaps: list[tuple[float, float, int]] = []
        for vi in range(lo_i, hi_i):
            vt0, vt1, vp = vocal_list[vi]
            if vt1 >= t0 - 0.12 and vt0 <= t1 + 0.12:
                overlaps.append((vt0, vt1, vp))
        if not overlaps:
            return "inactive"
        for vt0, _vt1, vp in overlaps:
            if (abs(p - vp) % 12) <= 1 and abs(t0 - vt0) <= 0.06:
                return "unison_bleed"
        ov_sec = sum(max(0.0, min(t1, vt1) - max(t0, vt0)) for vt0, vt1, _ in overlaps)
        if ov_sec / max(t1 - t0, 0.04) < 0.35:
            return "mostly_inactive"
        return "counter"

    cand_times = [ev[0] for ev, _ in cand_mel]
    med_other_p = float(np.median([x[2] for x in other_cands])) if other_cands else float(min_p)
    lead_cands: list[tuple[float, float, int, float, object]] = []
    for idx_m, (ev, is_sky) in enumerate(cand_mel):
        t0, t1, p, _amp, _pb = ev
        if not (p >= 58 or p >= upper_reg_thresh):
            other_cands.append(ev)
            continue

        dur_b = grid.duration_to_beats(t0, t1)
        v_stat = _vocal_status(t0, t1, p)
        score = 0.40 if dur_b >= 0.50 else (0.18 if dur_b >= 0.38 else -0.24)
        if is_sky:
            score += 0.25
        if v_stat == "inactive":
            score += 0.25
        elif v_stat == "mostly_inactive":
            score += 0.15
        elif v_stat == "counter":
            score -= 0.04
        else:
            # Strict vocal unison/octave shadow is not an independent instrumental lead
            score -= 0.90

        # Penalize fast uniform staccato arp clusters
        win_lo = bisect_left(cand_times, t0 - 0.8 * beat_dur)
        win_hi = bisect_right(cand_times, t0 + 0.8 * beat_dur)
        nbrs = [cand_mel[k][0] for k in range(win_lo, win_hi)]
        if len(nbrs) >= 3:
            n_durs = [grid.duration_to_beats(x[0], x[1]) for x in nbrs]
            n_iois = [(nbrs[k + 1][0] - nbrs[k][0]) / beat_dur for k in range(len(nbrs) - 1)]
            if max(n_durs) < 0.42 and n_iois and float(np.median(n_iois)) <= 0.38:
                score -= 0.40

        if other_cands and p >= med_other_p + 7:
            score += 0.15

        has_melodic_nbr = False
        for k in (idx_m - 1, idx_m + 1):
            if 0 <= k < len(cand_mel):
                n_ev = cand_mel[k][0]
                if abs(n_ev[0] - t0) <= 2.5 * beat_dur and 1 <= abs(n_ev[2] - p) <= 5:
                    has_melodic_nbr = True
                    break
        if has_melodic_nbr:
            score += 0.14

        thresh = 0.20 if v_stat in ("inactive", "mostly_inactive") else 0.28
        if score >= thresh:
            lead_cands.append(ev)
        else:
            other_cands.append(ev)

    # Reject static single-pitch ostinato or pure staccato 16th-note arps from lead_1
    if lead_cands:
        lead_cands.sort(key=lambda x: (x[0], x[2]))
        distinct_p = {n[2] for n in lead_cands}
        p_changes = sum(1 for k in range(1, len(lead_cands)) if lead_cands[k][2] != lead_cands[k - 1][2])
        if len(distinct_p) < 2 or (len(lead_cands) >= 3 and p_changes < 2):
            other_cands.extend(lead_cands)
            lead_cands = []
        elif len(lead_cands) >= 4:
            l_durs = [grid.duration_to_beats(n[0], n[1]) for n in lead_cands]
            l_iois = [(lead_cands[k + 1][0] - lead_cands[k][0]) / beat_dur for k in range(len(lead_cands) - 1)]
            if float(np.median(l_durs)) < 0.40 and float(np.percentile(l_durs, 80)) < 0.48 and (
                not l_iois or float(np.median(l_iois)) < 0.38
            ):
                other_cands.extend(lead_cands)
                lead_cands = []

    # Enforce minimum salience guardrail BEFORE expensive FCPE refinement:
    # >= 4 notes AND >= 12% of total note-duration energy
    buckets: dict[str, list[tuple[float, float, int, float, object]]] = {
        k: v
        for k, v in (
            ("pad_1", pad_cands),
            ("lead_1", lead_cands),
            ("other_1", sorted(other_cands, key=lambda x: (x[0], x[2]))),
        )
        if v
    }
    if not buckets:
        return {}

    def _dur_energy(items: Sequence[tuple[float, float, int, float, object]]) -> float:
        # Collapse polyphonic simultaneities so 3-4 voice pad chords don't inflate duration energy 3-4x
        if not items:
            return 0.0
        s_items = sorted(items, key=lambda x: (x[0], x[2]))
        c_groups: list[list[tuple[float, float, int, float, object]]] = []
        for it in s_items:
            if not c_groups or (it[0] - c_groups[-1][0][0]) > strum_window_sec:
                c_groups.append([it])
            else:
                c_groups[-1].append(it)
        tot = 0.0
        for cg in c_groups:
            c_dur = max(0.04, max(x[1] for x in cg) - min(x[0] for x in cg))
            c_amp = max(0.05, max(x[3] for x in cg))
            tot += c_dur * c_amp
        return tot

    total_de = max(1e-9, sum(_dur_energy(v) for v in buckets.values()))
    tie_prio = {"other_1": 2, "pad_1": 1, "lead_1": 0}
    surviving = [
        k
        for k, v in buckets.items()
        if len(v) >= 4 and (_dur_energy(v) / total_de) >= 0.12
    ]
    if surviving:
        target_key = max(
            surviving,
            key=lambda k: (_dur_energy(buckets[k]), len(buckets[k]), tie_prio[k]),
        )
    else:
        target_key = max(
            buckets.keys(),
            key=lambda k: (_dur_energy(buckets[k]), len(buckets[k]), tie_prio[k]),
        )
        surviving = [target_key]

    final_buckets: dict[str, list[tuple[float, float, int, float, object]]] = {
        k: list(buckets[k]) for k in surviving
    }
    for k, v in buckets.items():
        if k not in final_buckets:
            final_buckets[target_key].extend(v)

    role_by_id = {
        "pad_1": StemRole.HARMONY_PAD,
        "lead_1": StemRole.LEAD_MELODY,
        "other_1": StemRole.OTHER,
    }
    result: dict[str, tuple[StemRole, list[tuple[float, float, int, float, object]]]] = {}
    for sub_id in sorted(final_buckets.keys()):
        sub_notes = sorted(final_buckets[sub_id], key=lambda x: (x[0], x[2]))
        if sub_id == "lead_1":
            # Keep lead_1 strictly monophonic and run FCPE pitch/bend refinement
            collapse_win = min(0.055, 0.14 * beat_dur)
            mono_lead: list[tuple[float, float, int, float, object]] = []
            for t0, t1, p, amp, pb in sub_notes:
                if mono_lead and (t0 - mono_lead[-1][0]) <= collapse_win:
                    p0, p1, pp, pamp, ppb = mono_lead[-1]
                    if p > pp or (p == pp and amp > pamp):
                        mono_lead[-1] = (t0, max(t0 + 0.04, p1, t1), p, amp, pb)
                    else:
                        mono_lead[-1] = (p0, max(p1, t1), pp, pamp, ppb)
                else:
                    if mono_lead and mono_lead[-1][1] > t0 - 0.005:
                        p0, p1, pp, pamp, ppb = mono_lead[-1]
                        mono_lead[-1] = (p0, max(p0 + 0.04, min(p1, t0 - 0.005)), pp, pamp, ppb)
                    mono_lead.append((t0, t1, p, amp, pb))
            if mono_lead and len(mono) >= 512:
                has_other_layers = len(final_buckets) > 1
                if has_other_layers:
                    min_lead_hz = _midi_to_hz(float(max(36, min(n[2] for n in mono_lead) - 2)))
                    fcpe_mono = _bandpass_rms(mono, sr, max(70.0, min_lead_hz), 4000.0)
                else:
                    fcpe_mono = mono
                mono_lead, _, _, _ = _refine_monophonic_with_fcpe(
                    mono_lead, fcpe_mono, sr, StemRole.LEAD_MELODY, fcpe_pt_path=fcpe_pt_path
                )
            sub_notes = mono_lead
        result[sub_id] = (role_by_id[sub_id], sub_notes)
    return result


def _gate_audio_to_note_intervals(
    audio_mono: np.ndarray,
    sr: int,
    notes: Sequence[tuple[float, float, int, float, object]],
) -> np.ndarray:
    """Gate waveform cleanly onto `[t0, t1]` note intervals with 6 ms Hann fades."""
    gated = np.zeros_like(audio_mono)
    mask = np.zeros(len(audio_mono), dtype=np.float32)
    fade_target = max(16, int(round(0.006 * sr)))
    for n in notes:
        s0 = max(0, int((float(n[0]) - 0.005) * sr))
        s1 = min(len(audio_mono), int((float(n[1]) + 0.012) * sr))
        if s1 <= s0:
            continue
        seg_mask = np.ones(s1 - s0, dtype=np.float32)
        fade_n = min(fade_target, len(seg_mask) // 3)
        if fade_n > 1:
            taper = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32))
            seg_mask[:fade_n] *= taper
            seg_mask[-fade_n:] *= taper[::-1]
        mask[s0:s1] = np.maximum(mask[s0:s1], seg_mask)
    np.multiply(audio_mono, mask, out=gated)
    return gated


def _isolate_other_substem_audio(
    mono: np.ndarray,
    sr: int,
    sub_id: str,
    bucket_notes: Sequence[tuple[float, float, int, float, object]],
    all_onset_times: Sequence[float],
    harm_mono: np.ndarray | None = None,
) -> np.ndarray:
    """Isolate `pad_1` / `lead_1` / `other_1` audio so section energy scores do not duplicate."""
    if not bucket_notes or len(mono) == 0:
        return mono
    if sub_id == "pad_1":
        src = harm_mono if harm_mono is not None else mono
        return _gate_audio_to_note_intervals(src, sr, bucket_notes)
    if sub_id == "lead_1":
        min_lead_p = min(int(n[2]) for n in bucket_notes)
        lo_hz = max(140.0, _midi_to_hz(float(max(36, min_lead_p - 2))))
        bp_mono = _bandpass_rms(mono, sr, lo_hz, 6500.0)
        return _gate_audio_to_note_intervals(bp_mono, sr, bucket_notes)
    bucket_tuples = [
        (float(n[0]), float(n[3]), (float(n[1]) - float(n[0])) * 1000.0)
        for n in bucket_notes
    ]
    return _gate_audio_to_hit_windows(mono, sr, bucket_tuples, all_onset_times)


def _build_tonal_events_from_notes(
    sorted_notes: Sequence[tuple[float, float, int, float, object]],
    role: StemRole,
    grid: BeatGrid,
    strum_window_sec: float,
) -> tuple[list[RhythmicEvent], list[float], int, int, int, int]:
    """Convert raw tonal note tuples into sorted `RhythmicEvent` list and register bounds."""
    groups: list[list[tuple[float, float, int, float, object]]] = []
    if role in (StemRole.BASS, StemRole.LEAD_MELODY):
        groups = [[ev] for ev in sorted_notes]
    else:
        for ev_raw in sorted_notes:
            t_start = float(max(0.0, ev_raw[0]))
            if not groups or (t_start - float(groups[-1][0][0])) > strum_window_sec:
                groups.append([ev_raw])
            else:
                groups[-1].append(ev_raw)

    final_notes = [ev for grp in groups for ev in grp]
    pitches = [int(np.clip(n[2], 0, 127)) for n in final_notes]
    reg_lo = min(pitches)
    reg_hi = max(pitches)
    robust_lo = int(np.clip(round(float(np.percentile(pitches, 5))), reg_lo, reg_hi))
    robust_hi = int(np.clip(round(float(np.percentile(pitches, 95))), robust_lo, reg_hi))
    span = max(1, reg_hi - reg_lo)

    events: list[RhythmicEvent] = []
    onset_times_sec: list[float] = []
    prev_skyline: int | None = None
    for poly_group, grp in enumerate(groups):
        grp_sorted = sorted(grp, key=lambda n: (int(n[2]), float(n[0])))
        top_pitch = int(np.clip(grp_sorted[-1][2], 0, 127))
        for voice_idx, (start_s, end_s, pitch_raw, amp, raw_pb) in enumerate(grp_sorted):
            t_start = float(max(0.0, start_s))
            t_end = float(max(t_start + 0.04, end_s))
            pitch = int(np.clip(pitch_raw, 0, 127))

            if len(grp_sorted) == 1 or voice_idx == len(grp_sorted) - 1:
                contour = 0 if prev_skyline is None else int(np.clip(pitch - prev_skyline, -24, 24))
            else:
                contour = int(np.clip(pitch - top_pitch, -24, 0))

            reg_norm = float(np.clip((pitch - reg_lo) / span, 0.0, 1.0)) if reg_hi > reg_lo else 0.5
            bar, beat_pos, tick_in_bar, subdiv, micro = grid.map_time_detailed(t_start)
            dur_beats = grid.duration_to_beats(t_start, t_end)
            amp_clamped = float(np.clip(amp, 0.05, 1.0))
            vel = int(np.clip(round(28.0 + 99.0 * amp_clamped), 1, 127))
            is_downbeat = abs(beat_pos - 1.0) < 0.08
            accent = min(1.0, 0.75 * amp_clamped + (0.25 if is_downbeat else 0.0))

            onset_times_sec.append(t_start)
            events.append(
                RhythmicEvent(
                    bar=bar,
                    beat_pos=beat_pos,
                    tick_in_bar=tick_in_bar,
                    subdivision_hint=subdiv,
                    microtiming_ratio=micro,
                    duration_beats=dur_beats,
                    velocity=vel,
                    accent_weight=round(accent, 4),
                    voice_index=min(15, voice_idx),
                    pitch_bend_cents=(
                        _extract_pitch_bend_cents(raw_pb) if len(grp_sorted) == 1 else 0
                    ),
                    confidence=round(amp_clamped, 4),
                    contour_step=contour,
                    pitch_register_norm=round(reg_norm, 4),
                    poly_group_id=poly_group,
                )
            )
        prev_skyline = top_pitch
    return events, onset_times_sec, reg_lo, reg_hi, robust_lo, robust_hi


def _is_polyphonic_note_stream(
    notes: Sequence[tuple[float, float, int, float, object]],
    strum_window_sec: float,
) -> bool:
    """Return True when >= 25% of simultaneity groups or notes exhibit chord polyphony."""
    if len(notes) < 2:
        return False
    ordered = sorted(notes, key=lambda n: (float(n[0]), int(n[2])))
    chord_groups = 0
    total_groups = 0
    cur_pitches: set[int] = {int(ordered[0][2])}
    grp_start = float(ordered[0][0])
    grp_end = float(ordered[0][1])

    for t0, t1, p, _, _ in ordered[1:]:
        t0_f = float(t0)
        t1_f = float(t1)
        p_i = int(p)
        overlaps_distinct = (t0_f < grp_end - 0.04) and (p_i not in cur_pitches)
        in_strum = (t0_f - grp_start) <= max(strum_window_sec, 0.035)
        if in_strum or overlaps_distinct:
            cur_pitches.add(p_i)
            grp_end = max(grp_end, t1_f)
        else:
            total_groups += 1
            if len(cur_pitches) >= 2:
                chord_groups += 1
            cur_pitches = {p_i}
            grp_start = t0_f
            grp_end = t1_f

    total_groups += 1
    if len(cur_pitches) >= 2:
        chord_groups += 1
    return (chord_groups / max(1, total_groups)) >= 0.25


def _tag_tonal_stem_with_passt(
    audio_mono: np.ndarray,
    sr: int,
    role: StemRole,
    notes: Sequence[tuple[float, float, int, float, object]],
    strum_window_sec: float,
    section_spans_sec: Sequence[tuple[str, float, float]],
    instrument_tagger: object | None,
) -> tuple[str | None, bool]:
    """Run offline PaSST instrument tagging on note-gated active stem audio."""
    is_poly = _is_polyphonic_note_stream(notes, strum_window_sec)
    if instrument_tagger is None or len(audio_mono) == 0 or not notes:
        return None, is_poly
    taggable_roles = {
        StemRole.HARMONY_PAD,
        StemRole.LEAD_MELODY,
        StemRole.OTHER,
        StemRole.HARMONY_GUITAR,
        StemRole.HARMONY_KEYS,
    }
    if role not in taggable_roles:
        return None, is_poly

    gated = _gate_audio_to_note_intervals(audio_mono, sr, notes)
    sec_windows = [(float(s0), float(s1)) for _, s0, s1 in section_spans_sec if float(s1) > float(s0)]
    tag, _conf, _probs = instrument_tagger.tag_stem_audio(
        gated,
        sr,
        section_spans_sec=sec_windows or None,
        stem_role=role.value,
        is_polyphonic=is_poly,
    )
    return tag, is_poly


def _collapse_to_monophonic_lead(
    notes: Sequence[tuple[float, float, int, float, object]],
    mono: np.ndarray,
    sr: int,
    *,
    has_other_layers: bool,
    fcpe_pt_path: Path | None,
) -> list[tuple[float, float, int, float, object]]:
    """Collapse residual polyphonic overlaps to monophonic lead + FCPE refinement."""
    ordered = sorted(notes, key=lambda n: (float(n[0]), -float(n[3]), int(n[2])))
    mono_lead: list[tuple[float, float, int, float, object]] = []
    for t0, t1, p, amp, pb in ordered:
        t0_f = float(t0)
        t1_f = max(t0_f + 0.04, float(t1))
        p_i = int(p)
        amp_f = float(amp)
        if mono_lead and (t0_f - float(mono_lead[-1][0])) <= 0.035:
            if amp_f > float(mono_lead[-1][3]):
                mono_lead[-1] = (float(mono_lead[-1][0]), max(float(mono_lead[-1][1]), t1_f), p_i, amp_f, pb)
        else:
            if mono_lead and float(mono_lead[-1][1]) > t0_f - 0.005:
                p0, p1, pp, pamp, ppb = mono_lead[-1]
                mono_lead[-1] = (p0, max(p0 + 0.04, min(p1, t0_f - 0.005)), pp, pamp, ppb)
            mono_lead.append((t0_f, t1_f, p_i, amp_f, pb))

    if mono_lead and len(mono) >= 512:
        if has_other_layers:
            min_lead_hz = _midi_to_hz(float(max(36, min(int(n[2]) for n in mono_lead) - 2)))
            fcpe_mono = _bandpass_rms(mono, sr, max(70.0, min_lead_hz), 4000.0)
        else:
            fcpe_mono = mono
        mono_lead, _, _, _ = _refine_monophonic_with_fcpe(
            mono_lead, fcpe_mono, sr, StemRole.LEAD_MELODY, fcpe_pt_path=fcpe_pt_path
        )
    return mono_lead


def extract_tonal_stems(
    tonal_wavs: dict[str, Path],
    grid: BeatGrid,
    section_spans_sec: Sequence[tuple[str, float, float]],
    bp_model: object,
    *,
    fcpe_pt_path: Path | None = None,
    tonal_composite_path: Path | None = None,
    low_end_ref_path: Path | None = None,
    snapped_sections: Sequence[tuple[str, SectionLabel, int, int]] | None = None,
    instrument_tagger: object | None = None,
) -> tuple[list[dict], dict[str, dict[str, tuple[float, float, float]]]]:
    """Run role-tuned Basic Pitch ONNX transcription into polyphonic/monophonic contour IR."""

    from groove_analyzer.other_separator import OTHER_STEM_ROLE_MAP

    role_map = {
        "bass": ("bass_1", StemRole.BASS, (28, 52), {"onset": 0.38, "frame": 0.26, "min_ms": 45.0, "min_hz": 28.0, "max_hz": 330.0}),
        "piano": ("keys_1", StemRole.HARMONY_KEYS, (48, 76), {"onset": 0.45, "frame": 0.28, "min_ms": 55.0, "min_hz": 55.0, "max_hz": 2100.0}),
        "guitar": ("guitar_1", StemRole.HARMONY_GUITAR, (45, 76), {"onset": 0.45, "frame": 0.28, "min_ms": 55.0, "min_hz": 65.0, "max_hz": 1800.0}),
        "vocals": ("vocals_1", StemRole.VOCAL_MELODY, (55, 84), {"onset": 0.50, "frame": 0.35, "min_ms": 85.0, "min_hz": 80.0, "max_hz": 1200.0}),
        "other": ("other_1", StemRole.OTHER, (48, 80), {"onset": 0.45, "frame": 0.28, "min_ms": 55.0, "min_hz": 55.0, "max_hz": 2100.0}),
    }
    separated_other_mode = any(
        k in tonal_wavs for k in ("strings_pad", "brass_winds", "synth_lead", "keys_organ")
    )
    default_other_tag_by_key: dict[str, str] = {}
    if separated_other_mode:
        for k, (sid, r_enum, default_tag, reg, bp_cfg) in OTHER_STEM_ROLE_MAP.items():
            role_map[k] = (sid, r_enum, reg, bp_cfg)
            default_other_tag_by_key[k] = default_tag

    sr = 44100
    tonal_composite_mono: np.ndarray | None = None
    if tonal_composite_path is not None and tonal_composite_path.is_file():
        cdata, c_sr = sf.read(tonal_composite_path, dtype="float32")
        c_mono = np.mean(cdata, axis=1) if cdata.ndim > 1 else cdata
        if c_sr != sr:
            c_mono = librosa.resample(c_mono, orig_sr=c_sr, target_sr=sr)
        tonal_composite_mono = c_mono

    bass_low_ref_mono: np.ndarray | None = None
    if low_end_ref_path is not None and low_end_ref_path.is_file():
        ldata, l_sr = sf.read(low_end_ref_path, dtype="float32")
        l_mono = np.mean(ldata, axis=1) if ldata.ndim > 1 else ldata
        if l_sr != sr:
            l_mono = librosa.resample(l_mono, orig_sr=l_sr, target_sr=sr)
        # Keep raw composite waveform: _harmonic_demod_env performs zero-phase f0+2*f0
        # filtering without sosfiltfilt backward IIR pre-ringing before true transients.
        bass_low_ref_mono = l_mono

    loaded_tonal: dict[str, tuple[Path, np.ndarray, float, float]] = {}
    for stem_key, wav_path in sorted(tonal_wavs.items()):
        if stem_key not in role_map or not wav_path.is_file():
            continue
        data, file_sr = sf.read(wav_path, dtype="float32")
        mono = np.mean(data, axis=1) if data.ndim > 1 else data
        if file_sr != sr:
            mono = librosa.resample(mono, orig_sr=file_sr, target_sr=sr)
        rms = float(np.sqrt(np.mean(np.square(mono)))) if len(mono) > 0 else 0.0
        _, win_250 = _rolling_window_rms(mono, sr, 0.25)
        loaded_tonal[stem_key] = (wav_path, mono, rms, win_250)

    if not loaded_tonal:
        return [], {}

    max_tonal_rms = max(item[2] for item in loaded_tonal.values())
    max_tonal_win = max(item[3] for item in loaded_tonal.values())
    beat_dur_s = grid.beat_duration_sec()

    prepared_stems: dict[str, tuple[np.ndarray, list[tuple[float, float, int, float, object]], bool]] = {}
    absorbed_bass_keys: set[tuple[float, int]] = set()
    bass_bp_activations: dict[str, object] | None = None
    bass_fcpe_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    for stem_key, (wav_path, mono, rms, win_250) in sorted(loaded_tonal.items()):
        if (
            rms < max(1.5e-3, 0.055 * max_tonal_rms)
            and win_250 < max(4.5e-3, 0.14 * max_tonal_win)
        ):
            continue

        _, role, _, bp_cfg = role_map[stem_key]
        bp_res = _transcribe_bp_exact(
            wav_path, bp_model, bp_cfg, return_activations=(role == StemRole.BASS)
        )
        if isinstance(bp_res, tuple) and len(bp_res) == 2 and isinstance(bp_res[1], dict):
            raw_notes, bp_acts = bp_res
        else:
            raw_notes, bp_acts = list(bp_res), None
        if role == StemRole.BASS:
            bass_bp_activations = bp_acts
        stem_min_local_rms = max(1.5e-3, 0.055 * rms)
        note_events = [
            ev
            for ev in raw_notes
            if _window_rms(mono, sr, float(ev[0]), pre_s=0.01, post_s=max(0.06, float(ev[1] - ev[0])))
            >= stem_min_local_rms
        ]
        if role == StemRole.BASS and note_events:
            note_events = _coalesce_bass_sustain_slices(note_events, mono, sr)
            note_events = _deoctave_bass_notes(note_events, mono, sr)
        if role in (StemRole.BASS, StemRole.VOCAL_MELODY) and note_events:
            note_events, fcpe_ts, fcpe_hz, fcpe_voiced = _refine_monophonic_with_fcpe(
                note_events, mono, sr, role, fcpe_pt_path=fcpe_pt_path
            )
            if role == StemRole.BASS:
                bass_fcpe_data = (fcpe_ts, fcpe_hz, fcpe_voiced)
            if role == StemRole.BASS and note_events:
                note_events = _split_fused_bass_notes(
                    note_events, mono, sr, fcpe_ts, fcpe_hz, fcpe_voiced, beat_dur_s
                )
            if role == StemRole.VOCAL_MELODY and note_events:
                v_bp_rms, v_hf_rms, v_fps = _compute_vocal_band_envelopes(mono, sr)
                note_events = _merge_vocal_vibrato_fragments(
                    note_events, v_bp_rms, v_hf_rms, v_fps, fcpe_ts, fcpe_hz, fcpe_voiced
                )
                note_events = _backtrack_vocal_onsets(
                    note_events, v_bp_rms, v_hf_rms, v_fps, fcpe_ts, fcpe_hz, fcpe_voiced
                )
        if role != StemRole.VOCAL_MELODY and note_events:
            ref_mono = bass_low_ref_mono if role == StemRole.BASS else tonal_composite_mono
            note_events = _backtrack_tonal_onsets(
                note_events,
                mono,
                sr,
                role,
                tonal_composite_mono=ref_mono,
            )
            if role == StemRole.BASS and note_events:
                note_events, absorbed_bass_keys = _absorb_bass_glitch_prefixes_tracked(
                    note_events, beat_dur_s, grid=grid
                )

        sorted_notes = sorted(note_events, key=lambda n: (float(n[0]), int(n[2])))
        # Coalesce micro-split same-pitch vibrato/sustain fragments (< 25 ms gap);
        # for BASS, merge tiny attack slivers (< 0.15 beats) and continuous sustain slices.
        if role == StemRole.BASS:
            merged_notes = _coalesce_bass_sustain_slices(
                sorted_notes, mono, sr, beat_dur_sec=beat_dur_s, grid=grid
            )
        else:
            merged_notes = []
            last_idx_by_pitch: dict[int, int] = {}
            for ev in sorted_notes:
                t0, t1, p_raw, amp_v, pb_v = float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3]), ev[4]
                prev_i = last_idx_by_pitch.get(p_raw)
                if prev_i is not None:
                    p0, p1, pp, pamp, ppb = merged_notes[prev_i]
                    if t0 - p1 <= 0.025 and t0 >= p0:
                        merged_notes[prev_i] = (p0, max(p1, t1), pp, max(pamp, amp_v), ppb)
                        continue
                last_idx_by_pitch[p_raw] = len(merged_notes)
                merged_notes.append((t0, t1, p_raw, amp_v, pb_v))
        prepared_stems[stem_key] = (mono, merged_notes, len(raw_notes) > 0)

    prepared_stems = _reseat_early_bleed_pretriggers(prepared_stems, sr)
    filtered_notes_map = _suppress_cross_stem_bleed(prepared_stems, sr)

    raw_stems: list[dict] = []
    raw_energy_map: dict[str, dict[str, tuple[float, float, float]]] = {}
    strum_window_sec = min(0.055, 0.18 * grid.beat_duration_sec())

    vocal_notes_filtered = filtered_notes_map.get("vocals", [])

    for stem_key, (mono, _, had_raw_notes) in sorted(prepared_stems.items()):
        stem_id, role, fallback_reg, _ = role_map[stem_key]
        sorted_notes = filtered_notes_map.get(stem_key, [])

        if not sorted_notes and had_raw_notes:
            continue

        if sorted_notes:
            # Keep BASS strictly monophonic (collapse sub-14%-beat double-triggers, never voice_index > 0)
            if role == StemRole.BASS:
                collapse_win = max(0.070, 0.14 * beat_dur_s)
                mono_collapsed: list[tuple[float, float, int, float, object]] = []
                collapsed_flags: list[bool] = []
                for ev_raw in sorted_notes:
                    t0_c = float(max(0.0, ev_raw[0]))
                    t1_c = float(max(t0_c + 0.04, ev_raw[1]))
                    p_c = int(ev_raw[2])
                    amp_c = float(ev_raw[3])
                    pb_c = ev_raw[4]
                    cur_key = (round(t0_c, 6), p_c)
                    if mono_collapsed and (t0_c - float(mono_collapsed[-1][0])) <= collapse_win:
                        p0, p1, pp, pamp, ppb = mono_collapsed[-1]
                        prev_key = (round(p0, 6), pp)
                        already_merged = (
                            collapsed_flags[-1]
                            or (cur_key in absorbed_bass_keys)
                            or (prev_key in absorbed_bass_keys)
                        )
                        if (t0_c - p0) > 0.025 and already_merged:
                            if p1 > t0_c - 0.005:
                                trimmed_end = max(p0 + 0.04, min(p1, t0_c - 0.005))
                                mono_collapsed[-1] = (p0, trimmed_end, pp, pamp, ppb)
                            mono_collapsed.append((t0_c, t1_c, p_c, amp_c, pb_c))
                            collapsed_flags.append(False)
                            continue
                        dur_p = p1 - p0
                        dur_c = t1_c - t0_c
                        dist_p = _bass_beat_distance(p0, beat_dur_s, grid)
                        dist_c = _bass_beat_distance(t0_c, beat_dur_s, grid)
                        # Preserve stronger downbeat onset instead of pulling backward onto an off-beat prefix
                        if dist_c <= 0.07 and dist_c < dist_p and amp_c > pamp:
                            mono_collapsed[-1] = (t0_c, max(t0_c + 0.04, p1, t1_c), p_c, amp_c, pb_c)
                            collapsed_flags[-1] = True
                            continue
                        cur_wins = (dur_c > dur_p * 1.25) or (dur_p <= dur_c * 1.25 and amp_c > pamp)
                        win_p, win_amp, win_pb = (p_c, amp_c, pb_c) if cur_wins else (pp, pamp, ppb)
                        mono_collapsed[-1] = (p0, max(p1, t1_c), win_p, win_amp, win_pb)
                        collapsed_flags[-1] = True
                    else:
                        mono_collapsed.append((t0_c, t1_c, p_c, amp_c, pb_c))
                        collapsed_flags.append(False)
                sorted_notes = _refine_bass_with_section_consensus(
                    mono_collapsed,
                    mono,
                    sr,
                    grid,
                    snapped_sections,
                    bp_activations=bass_bp_activations,
                    fcpe_data=bass_fcpe_data,
                    low_ref_mono=bass_low_ref_mono,
                )
                if not sorted_notes:
                    continue

            if stem_key == "other" and not separated_other_mode:
                sub_map = _decompose_other_stem(
                    sorted_notes,
                    mono,
                    sr,
                    grid,
                    vocal_notes_filtered,
                    fcpe_pt_path=fcpe_pt_path,
                )
                if not sub_map:
                    continue
                if len(sub_map) >= 2:
                    all_other_ts = sorted(float(n[0]) for _, n_list in sub_map.values() for n in n_list)
                    harm_mono = (
                        librosa.effects.harmonic(mono, margin=2.0)
                        if "pad_1" in sub_map and len(mono) >= 2048 and float(np.max(np.abs(mono))) > 1e-6
                        else None
                    )
                else:
                    all_other_ts = []
                    harm_mono = None
                for sub_id, (sub_role, sub_notes) in sorted(sub_map.items()):
                    if not sub_notes:
                        continue
                    stem_audio = (
                        _isolate_other_substem_audio(
                            mono, sr, sub_id, sub_notes, all_other_ts, harm_mono=harm_mono
                        )
                        if len(sub_map) >= 2
                        else mono
                    )
                    inst_tag, is_poly = _tag_tonal_stem_with_passt(
                        stem_audio,
                        sr,
                        sub_role,
                        sub_notes,
                        strum_window_sec,
                        section_spans_sec,
                        instrument_tagger,
                    )
                    if sub_role == StemRole.OTHER and inst_tag is not None and not is_poly:
                        from groove_analyzer.instrument_tagger import MONOPHONIC_SOLO_TAGS

                        if inst_tag in MONOPHONIC_SOLO_TAGS:
                            sub_role = StemRole.LEAD_MELODY
                            sub_notes = _collapse_to_monophonic_lead(
                                sub_notes,
                                mono,
                                sr,
                                has_other_layers=(len(sub_map) > 1),
                                fcpe_pt_path=fcpe_pt_path,
                            )
                            if len(sub_map) == 1:
                                stem_audio = mono
                            else:
                                min_lead_p = min(int(n[2]) for n in sub_notes) if sub_notes else 48
                                lo_hz = max(140.0, _midi_to_hz(float(max(36, min_lead_p - 2))))
                                stem_audio = _gate_audio_to_note_intervals(
                                    _bandpass_rms(mono, sr, lo_hz, 6500.0), sr, sub_notes
                                )

                    events, onset_times_sec, reg_lo, reg_hi, robust_lo, robust_hi = (
                        _build_tonal_events_from_notes(
                            sub_notes, sub_role, grid, strum_window_sec
                        )
                    )
                    per_sec, overall_raw = _compute_stem_section_raw_features(
                        stem_audio, sr, onset_times_sec, section_spans_sec
                    )
                    raw_energy_map[sub_id] = per_sec
                    raw_stems.append(
                        {
                            "id": sub_id,
                            "role": sub_role,
                            "domain": StemDomain.TONAL,
                            "instrument_tag": inst_tag,
                            "register_low": reg_lo,
                            "register_high": reg_hi,
                            "robust_register_low": robust_lo,
                            "robust_register_high": robust_hi,
                            "swing_ratio": _estimate_swing_ratio(onset_times_sec, grid),
                            "events": events,
                            "overall_raw": overall_raw,
                        }
                    )
                continue

            if separated_other_mode and stem_key in default_other_tag_by_key:
                if role == StemRole.LEAD_MELODY and not _is_polyphonic_note_stream(
                    sorted_notes, strum_window_sec
                ):
                    sorted_notes = _collapse_to_monophonic_lead(
                        sorted_notes,
                        mono,
                        sr,
                        has_other_layers=True,
                        fcpe_pt_path=fcpe_pt_path,
                    )
                events, onset_times_sec, reg_lo, reg_hi, robust_lo, robust_hi = (
                    _build_tonal_events_from_notes(sorted_notes, role, grid, strum_window_sec)
                )
                if stem_key == "other":
                    refined_tag, _ = _tag_tonal_stem_with_passt(
                        mono,
                        sr,
                        role,
                        sorted_notes,
                        strum_window_sec,
                        section_spans_sec,
                        instrument_tagger,
                    )
                    non_other_tag = refined_tag or default_other_tag_by_key[stem_key]
                else:
                    non_other_tag = default_other_tag_by_key[stem_key]
            else:
                events, onset_times_sec, reg_lo, reg_hi, robust_lo, robust_hi = (
                    _build_tonal_events_from_notes(sorted_notes, role, grid, strum_window_sec)
                )
                non_other_tag, _ = _tag_tonal_stem_with_passt(
                    mono,
                    sr,
                    role,
                    sorted_notes,
                    strum_window_sec,
                    section_spans_sec,
                    instrument_tagger,
                )
        else:
            onset_times = librosa.onset.onset_detect(
                y=mono, sr=sr, hop_length=256, backtrack=True, units="time", delta=0.08
            )
            if len(onset_times) == 0:
                continue
            events = []
            onset_times_sec = []
            non_other_tag = None
            reg_lo, reg_hi = fallback_reg
            robust_lo, robust_hi = reg_lo, reg_hi
            for idx, t_s in enumerate(onset_times):
                t_start = float(t_s)
                bar, beat_pos, tick_in_bar, subdiv, micro = grid.map_time_detailed(t_start)
                onset_times_sec.append(t_start)
                events.append(
                    RhythmicEvent(
                        bar=bar,
                        beat_pos=beat_pos,
                        tick_in_bar=tick_in_bar,
                        subdivision_hint=subdiv,
                        microtiming_ratio=micro,
                        duration_beats=0.5,
                        velocity=84,
                        accent_weight=0.7 if abs(beat_pos - 1.0) < 0.08 else 0.45,
                        voice_index=0,
                        pitch_bend_cents=0,
                        confidence=0.7,
                        contour_step=0,
                        pitch_register_norm=0.5,
                        poly_group_id=idx,
                    )
                )

        per_sec, overall_raw = _compute_stem_section_raw_features(
            mono, sr, onset_times_sec, section_spans_sec
        )
        raw_energy_map[stem_id] = per_sec
        raw_stems.append(
            {
                "id": stem_id,
                "role": role,
                "domain": StemDomain.TONAL,
                "instrument_tag": non_other_tag,
                "register_low": reg_lo,
                "register_high": reg_hi,
                "robust_register_low": robust_lo,
                "robust_register_high": robust_hi,
                "swing_ratio": _estimate_swing_ratio(onset_times_sec, grid),
                "events": events,
                "overall_raw": overall_raw,
            }
        )

    return raw_stems, raw_energy_map


def _pc_to_scale_degree(pc: int, key_scale_pcs: Sequence[int]) -> tuple[int, int]:
    if pc in key_scale_pcs:
        return key_scale_pcs.index(pc) + 1, 0
    diffs = [((pc - sc) + 6) % 12 - 6 for sc in key_scale_pcs]
    idx = int(np.argmin([abs(d) for d in diffs]))
    return idx + 1, int(np.clip(diffs[idx], -1, 1))


def _accumulate_mono_track(acc: np.ndarray | None, mono: np.ndarray) -> np.ndarray:
    """Zero-pad and sum variable-length mono tracks without mutating inputs."""
    if acc is None:
        return mono.copy()
    n = max(len(acc), len(mono))
    a = np.pad(acc, (0, n - len(acc))) if len(acc) < n else acc
    b = np.pad(mono, (0, n - len(mono))) if len(mono) < n else mono
    return a + b


def _sync_chroma_intervals(
    treble_chroma: np.ndarray,
    bass_chroma: np.ndarray,
    beat_times_sec: np.ndarray,
    sr: int,
    hop_length: int,
    fallback_beat_dur: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate median chroma per exact `[beat_i, beat_{i+1})` interval with zero frame-0 shift."""
    min_frames = min(treble_chroma.shape[1], bass_chroma.shape[1])
    if min_frames <= 0 or len(beat_times_sec) == 0:
        return (
            np.mean(treble_chroma, axis=1, keepdims=True),
            np.mean(bass_chroma, axis=1, keepdims=True),
            np.array([0.0], dtype=np.float64),
        )

    t_cols: list[np.ndarray] = []
    b_cols: list[np.ndarray] = []
    valid_times: list[float] = []
    n_beats = len(beat_times_sec)
    for idx in range(n_beats):
        t0 = float(beat_times_sec[idx])
        raw_f0 = int(round(t0 * sr / hop_length))
        if raw_f0 >= min_frames:
            break
        f0 = max(0, raw_f0)
        t1 = float(beat_times_sec[idx + 1]) if idx + 1 < n_beats else (t0 + max(0.08, fallback_beat_dur))
        f1 = int(np.clip(round(t1 * sr / hop_length), f0 + 1, min_frames))
        if f1 - f0 >= 5:
            sl = slice(f0 + 1, f1 - 1)
        else:
            sl = slice(f0, f1)
        t_cols.append(np.median(treble_chroma[:, sl], axis=1))
        b_cols.append(np.median(bass_chroma[:, sl], axis=1))
        valid_times.append(t0)

    if not t_cols:
        return (
            np.mean(treble_chroma, axis=1, keepdims=True),
            np.mean(bass_chroma, axis=1, keepdims=True),
            np.array([float(beat_times_sec[0])], dtype=np.float64),
        )

    return (
        np.stack(t_cols, axis=1),
        np.stack(b_cols, axis=1),
        np.asarray(valid_times, dtype=np.float64),
    )


def extract_harmonic_grid(
    tonal_wavs: dict[str, Path],
    grid: BeatGrid,
) -> tuple[PitchClass, ScaleKind, list[ChordEvent]]:
    """Tuning-aware HPSS + bass-weighted Viterbi HMM chord & functional bass extraction."""
    sr = 44100
    mix: np.ndarray | None = None
    nonvocal_treble: np.ndarray | None = None
    vocals_mono: np.ndarray | None = None
    bass_mono: np.ndarray | None = None
    for key, path in sorted(tonal_wavs.items()):
        if not path.is_file():
            continue
        data, file_sr = sf.read(path, dtype="float32")
        mono = np.mean(data, axis=1) if data.ndim > 1 else data
        if file_sr != sr:
            mono = librosa.resample(mono, orig_sr=file_sr, target_sr=sr)
        if key == "bass":
            bass_mono = mono.copy()
        elif key == "vocals":
            vocals_mono = mono.copy()
        else:
            nonvocal_treble = _accumulate_mono_track(nonvocal_treble, mono)
        mix = _accumulate_mono_track(mix, mono)

    if mix is None or float(np.max(np.abs(mix))) < 1e-4:
        return PitchClass.C, ScaleKind.MINOR, []

    mix_rms = float(np.sqrt(np.mean(np.square(mix))))
    nonvocal_rms = (
        float(np.sqrt(np.mean(np.square(nonvocal_treble))))
        if nonvocal_treble is not None and len(nonvocal_treble) > 0
        else 0.0
    )
    bass_rms = (
        float(np.sqrt(np.mean(np.square(bass_mono))))
        if bass_mono is not None and len(bass_mono) > 0
        else 0.0
    )
    has_nonvocal_treble = nonvocal_treble is not None and nonvocal_rms >= max(5e-4, 0.05 * mix_rms)
    has_bass = bass_mono is not None and bass_rms >= max(5e-4, 0.05 * mix_rms)

    hop = 512
    if has_nonvocal_treble:
        harm_src = nonvocal_treble
    elif has_bass:
        harm_src = (
            _accumulate_mono_track(bass_mono, 0.08 * vocals_mono)
            if vocals_mono is not None
            else bass_mono
        )
    else:
        harm_src = mix
    y_harm = librosa.effects.harmonic(harm_src, margin=2.5)
    if float(np.max(np.abs(y_harm))) < 1e-4:
        y_harm = harm_src
    tuning = float(np.clip(librosa.estimate_tuning(y=y_harm, sr=sr, bins_per_octave=36), -0.5, 0.5))

    treble_chroma = librosa.feature.chroma_cqt(
        y=y_harm,
        sr=sr,
        hop_length=hop,
        fmin=librosa.note_to_hz("C3"),
        bins_per_octave=36,
        tuning=tuning,
    )
    bass_src = bass_mono if (bass_mono is not None and float(np.max(np.abs(bass_mono))) >= 1e-4) else y_harm
    bass_lp = _bandpass_rms(bass_src, sr, 28.0, 240.0)
    bass_chroma = librosa.feature.chroma_cqt(
        y=bass_lp,
        sr=sr,
        hop_length=hop,
        fmin=librosa.note_to_hz("E1"),
        n_octaves=2,
        bins_per_octave=36,
        tuning=tuning,
    )

    min_frames = min(treble_chroma.shape[1], bass_chroma.shape[1])
    treble_chroma = treble_chroma[:, :min_frames]
    bass_chroma = bass_chroma[:, :min_frames]
    combined_frames = 0.62 * treble_chroma + 0.38 * bass_chroma

    sync_treble, sync_bass, beat_times = _sync_chroma_intervals(
        treble_chroma,
        bass_chroma,
        grid.beat_times_sec,
        sr=sr,
        hop_length=hop,
        fallback_beat_dur=grid.beat_duration_sec(),
    )

    # Global key + scale detection via energy-weighted pitch-class profile correlation
    rms_env = librosa.feature.rms(y=y_harm, frame_length=2048, hop_length=hop)[0, :min_frames]
    max_rms = float(np.max(rms_env)) if len(rms_env) > 0 else 0.0
    if max_rms > 1e-8 and len(rms_env) == min_frames:
        weights = np.where(rms_env >= 0.05 * max_rms, rms_env, 0.0)
        w_sum = float(np.sum(weights))
        global_chroma = (
            (combined_frames @ weights) / w_sum
            if w_sum > 1e-8
            else np.mean(combined_frames, axis=1)
        )
    else:
        global_chroma = np.mean(combined_frames, axis=1)
    global_norm = global_chroma / (np.linalg.norm(global_chroma) + 1e-8)

    n_beats_sync = sync_bass.shape[1]
    bass_norms = np.linalg.norm(sync_bass, axis=0)
    nz_bn = bass_norms[bass_norms > 1e-4]
    ref_bn = float(np.percentile(nz_bn, 80)) if len(nz_bn) > 0 else 0.0
    bass_active_thr = max(1e-4, 0.12 * ref_bn)

    bass_all = np.zeros(12, dtype=np.float64)
    bass_all_w = 0.0
    bass_phrase = np.zeros(12, dtype=np.float64)
    bass_phrase_w = 0.0
    active_bass_bars: list[tuple[int, np.ndarray]] = []
    first_active_bar: int | None = None

    for b_idx in range(n_beats_sync):
        bv = sync_bass[:, b_idx]
        bn = float(bass_norms[b_idx])
        if bn < bass_active_thr:
            continue
        bu = bv / max(float(np.sum(bv)), 1e-8)
        t_sec = float(beat_times[min(b_idx, len(beat_times) - 1)])
        bar, beat_pos, _ = grid.map_time(t_sec)
        bass_all += bu
        bass_all_w += 1.0
        active_bass_bars.append((bar, bu))
        if abs(beat_pos - 1.0) < 0.09:
            if first_active_bar is None:
                first_active_bar = bar
            if bar == first_active_bar or ((bar - 1) % 4 == 0):
                w_ph = 2.0 if bar == first_active_bar else 1.0
                bass_phrase += w_ph * bu
                bass_phrase_w += w_ph

    bass_profile = np.zeros(12, dtype=np.float64)
    has_bass_grounding = bass_all_w > 0.0
    if has_bass_grounding:
        bass_mean = bass_all / bass_all_w
        phrase_mean = (bass_phrase / bass_phrase_w) if bass_phrase_w > 0.0 else bass_mean
        last_bar = active_bass_bars[-1][0]
        final_vecs = [vec for b_i, vec in active_bass_bars if b_i == last_bar]
        final_mean = np.mean(final_vecs, axis=0) if final_vecs else active_bass_bars[-1][1]
        bass_profile = 0.35 * bass_mean + 0.45 * phrase_mean + 0.20 * final_mean
        dom_bass_pc = int(np.argmax(bass_profile))
        dom_bass_share = float(bass_profile[dom_bass_pc])
    else:
        dom_bass_pc = -1
        dom_bass_share = 0.0

    best_score = -1e9
    best_key = PitchClass.C
    best_scale = ScaleKind.MINOR
    for root_pc, pc_enum in enumerate(PITCH_CLASSES):
        for scale_kind, intervals in SCALE_INTERVALS.items():
            tmpl = np.zeros(12, dtype=np.float64)
            for idx, iv in enumerate(intervals):
                weight = 1.6 if idx == 0 else (1.25 if idx in (2, 4) else 0.9)
                tmpl[(root_pc + iv) % 12] = weight
            tmpl /= np.linalg.norm(tmpl) + 1e-8
            score = float(np.dot(global_norm, tmpl))
            if scale_kind in (ScaleKind.MAJOR, ScaleKind.MINOR):
                score += 0.025
            if has_bass_grounding:
                score += 0.12 * float(bass_profile[root_pc])
                if dom_bass_pc >= 0 and dom_bass_share >= 0.25:
                    third_pc = (root_pc + intervals[2]) % 12
                    fifth_pc = (root_pc + intervals[4]) % 12
                    if root_pc == dom_bass_pc:
                        score += 0.020
                    elif dom_bass_pc in (third_pc, fifth_pc):
                        score += 0.005
            if score > best_score:
                best_score = score
                best_key = pc_enum
                best_scale = scale_kind

    key_root = PITCH_CLASSES.index(best_key)
    key_scale_pcs = [(key_root + iv) % 12 for iv in SCALE_INTERVALS[best_scale]]

    # Build 12 * 14 = 168 normalized (root, quality) states for Viterbi decoding
    states: list[tuple[int, ChordQuality, np.ndarray, float]] = []
    qual_list = list(CHORD_TEMPLATES.items())
    for c_root in range(12):
        diatonic_bonus = 0.055 if c_root in key_scale_pcs else 0.0
        for qual, ivs in qual_list:
            tmpl = np.zeros(12, dtype=np.float64)
            for pos, iv in enumerate(ivs):
                tmpl[(c_root + iv) % 12] = 1.45 if pos == 0 else 1.0
            tmpl /= np.linalg.norm(tmpl) + 1e-8
            # Favor 3-note triads over bare 5th/power dyads or 4-note extension flicker
            parsimony = 0.025 if len(ivs) == 3 else (-0.045 if qual == ChordQuality.POWER else 0.0)
            states.append((c_root, qual, tmpl, diatonic_bonus + parsimony))

    n_states = len(states)
    state_vecs = np.stack([s[2] for s in states], axis=0)  # (168, 12)
    state_priors = np.asarray([s[3] for s in states], dtype=np.float64)
    state_roots = np.asarray([s[0] for s in states], dtype=np.int64)
    state_is_power = np.asarray([s[1] == ChordQuality.POWER for s in states], dtype=bool)

    n_beats = sync_treble.shape[1]
    treble_norms = np.linalg.norm(sync_treble, axis=0)
    nz_tn = treble_norms[treble_norms > 1e-5]
    ref_treble_norm = float(np.percentile(nz_tn, 80)) if len(nz_tn) > 0 else 0.0
    emit_scores = np.zeros((n_beats, n_states), dtype=np.float64)
    active_beats: list[int] = []
    beat_low_treble: dict[int, bool] = {}
    bass_dominant_pc: list[int | None] = []
    for b_idx in range(n_beats):
        tv = sync_treble[:, b_idx]
        bv = sync_bass[:, b_idx]
        tn = float(np.linalg.norm(tv))
        bn = float(np.linalg.norm(bv))
        if tn < 1e-5 and bn < 1e-5:
            bass_dominant_pc.append(None)
            continue
        tu = tv / max(tn, 1e-8)
        bu = bv / max(bn, 1e-8)
        low_treble = tn < max(1e-4, 0.04 * ref_treble_norm)
        beat_low_treble[b_idx] = low_treble
        bass_w = 0.38 if (bn > 1e-4 and not low_treble) else (0.55 if bn > 1e-4 else 0.0)
        vec = (1.0 - bass_w) * tu + (bass_w * bu if bass_w > 0.0 else 0.0)
        vec /= max(float(np.linalg.norm(vec)), 1e-8)
        raw_cos = state_vecs @ vec
        # Root bass boost when bass strongly holds chord root
        bass_pc = int(np.argmax(bu)) if bn > 1e-4 else -1
        bass_peak_share = float(bu[bass_pc]) / max(float(np.sum(bu)), 1e-8) if bass_pc >= 0 else 0.0
        root_boost = np.where(state_roots == bass_pc, 0.11 * bass_peak_share * 3.2, 0.0)
        # Penalize POWER dyads whenever treble chroma contains an explicit major or minor 3rd
        third_m = tu[(state_roots + 3) % 12]
        third_M = tu[(state_roots + 4) % 12]
        rf_ref = np.maximum(np.maximum(tu[state_roots], tu[(state_roots + 7) % 12]), 1e-6)
        has_third = state_is_power & (np.maximum(third_m, third_M) >= 0.20 * rf_ref)
        power_penalty = np.where(has_third, -0.20, 0.0)
        emit_scores[b_idx] = raw_cos + state_priors + root_boost + power_penalty
        active_beats.append(b_idx)
        bass_dominant_pc.append(bass_pc if (bass_pc >= 0 and bass_peak_share >= 0.42) else None)

    if not active_beats:
        return best_key, best_scale, []

    # Viterbi HMM across active beats with downbeat-aware chord change cost
    v_dp = np.zeros((len(active_beats), n_states), dtype=np.float64)
    v_back = np.zeros((len(active_beats), n_states), dtype=np.int64)
    b0 = active_beats[0]
    v_dp[0] = emit_scores[b0]

    for step in range(1, len(active_beats)):
        b_idx = active_beats[step]
        t_sec = float(beat_times[min(b_idx, len(beat_times) - 1)])
        _, beat_pos, _ = grid.map_time(t_sec)
        is_downbeat = abs(beat_pos - 1.0) < 0.09
        base_pen = 0.34 if is_downbeat else 0.85
        change_penalty = base_pen + (0.95 if beat_low_treble.get(b_idx, False) else 0.0)

        prev = v_dp[step - 1]
        best_prev_state = int(np.argmax(prev))
        best_prev_val = float(prev[best_prev_state])
        stay_scores = prev
        switch_scores = np.full(n_states, best_prev_val - change_penalty, dtype=np.float64)
        switch_better = switch_scores > stay_scores
        chosen_prev_vals = np.where(switch_better, switch_scores, stay_scores)
        v_back[step] = np.where(switch_better, best_prev_state, np.arange(n_states, dtype=np.int64))
        v_dp[step] = chosen_prev_vals + emit_scores[b_idx]

    path = [0] * len(active_beats)
    path[-1] = int(np.argmax(v_dp[-1]))
    for step in range(len(active_beats) - 1, 0, -1):
        path[step - 1] = int(v_back[step, path[step]])

    detected_beats: list[tuple[float, int, ChordQuality, int | None, float, float]] = []
    for step, b_idx in enumerate(active_beats):
        st_idx = path[step]
        c_root, c_q, _, _ = states[st_idx]
        t_sec = float(beat_times[min(b_idx, len(beat_times) - 1)])
        row_e = emit_scores[b_idx]
        alt_mask = state_roots != c_root
        alt_best = float(np.max(row_e[alt_mask])) if np.any(alt_mask) else 0.0
        conf = float(np.clip(0.55 + (row_e[st_idx] - alt_best) * 2.5, 0.30, 1.0))

        non_diatonic = 0.25 if c_root not in key_scale_pcs else 0.0
        tension = float(np.clip(CHORD_TENSION_BY_QUALITY[c_q] + non_diatonic, 0.0, 1.0))
        b_pc = bass_dominant_pc[b_idx]
        slash_pc = b_pc if (b_pc is not None and b_pc != c_root) else None
        detected_beats.append((t_sec, c_root, c_q, slash_pc, conf, tension))

    # Merge consecutive identical (root, quality, slash_pc) beats cleanly
    merged: list[tuple[float, float, int, ChordQuality, int | None, list[float], list[float]]] = []
    for i, (t_s, c_root, c_q, s_pc, conf, ten) in enumerate(detected_beats):
        t_end = (
            detected_beats[i + 1][0]
            if i + 1 < len(detected_beats)
            else t_s + grid.beat_duration_sec()
        )
        if merged and merged[-1][2] == c_root and merged[-1][3] == c_q and merged[-1][4] == s_pc:
            prev = merged[-1]
            prev[5].append(conf)
            prev[6].append(ten)
            merged[-1] = (prev[0], t_end, prev[2], prev[3], prev[4], prev[5], prev[6])
        else:
            merged.append((t_s, t_end, c_root, c_q, s_pc, [conf], [ten]))

    chord_events: list[ChordEvent] = []
    for t_s, t_end, c_root, c_q, s_pc, confs, tens in merged:
        bar, beat_pos, _ = grid.map_time(t_s)
        dur_beats = grid.duration_to_beats(t_s, t_end)
        degree, accidental = _pc_to_scale_degree(c_root, key_scale_pcs)
        if s_pc is not None:
            bass_deg, bass_acc = _pc_to_scale_degree(s_pc, key_scale_pcs)
        else:
            bass_deg, bass_acc = None, 0
        chord_events.append(
            ChordEvent(
                bar=bar,
                beat=beat_pos,
                duration_beats=dur_beats,
                degree=degree,
                accidental=accidental,
                quality=c_q,
                bass_degree=bass_deg,
                bass_accidental=bass_acc,
                confidence=round(float(np.mean(confs)), 4),
                tension=round(float(np.mean(tens)), 4),
            )
        )

    return best_key, best_scale, chord_events


def finalize_sections_and_stems(
    raw_stems: list[dict],
    raw_energy_map: dict[str, dict[str, tuple[float, float, float]]],
    snapped_sections: list[tuple[str, SectionLabel, int, int]],
) -> tuple[list[Section], list[Stem]]:
    """Normalize per-stem dynamics + active mix energy into realistic Low..Peak tiers."""
    all_rms: list[float] = []
    stem_max: dict[str, tuple[float, float, float]] = {}
    for stem_dict in raw_stems:
        sid = stem_dict["id"]
        or_r, or_d, or_f = stem_dict["overall_raw"]
        max_r = max(float(or_r), 1e-6)
        max_d = max(float(or_d), 0.0)
        max_f = max(float(or_f), 0.0)
        all_rms.append(float(or_r))
        for sr_v, sd_v, sf_v in raw_energy_map.get(sid, {}).values():
            all_rms.append(float(sr_v))
            max_r = max(max_r, float(sr_v))
            max_d = max(max_d, float(sd_v))
            max_f = max(max_f, float(sf_v))
        stem_max[sid] = (max_r, max_d, max_f)

    max_rms = max(max(all_rms, default=1e-5), 1e-5)

    def score_stem_fn(sid: str, r: float, d: float, f: float) -> float:
        s_max_r, s_max_d, s_max_f = stem_max.get(sid, (max_rms, 0.0, 0.0))
        nr_global = min(1.0, float(r) / max_rms)
        nr_local = min(1.0, float(r) / max(s_max_r, 1e-6))
        nd_local = min(1.0, float(d) / s_max_d) if s_max_d > 1e-6 else 0.0
        nf_local = min(1.0, float(f) / s_max_f) if s_max_f > 1e-6 else 0.0
        val = 0.50 * nr_global + 0.20 * nr_local + 0.15 * nd_local + 0.15 * nf_local
        return float(round(min(1.0, max(0.0, val)), 4))

    overall_e_by_id: dict[str, float] = {
        stem_dict["id"]: score_stem_fn(stem_dict["id"], *stem_dict["overall_raw"])
        for stem_dict in raw_stems
    }
    salient_ids = [sid for sid, oe in overall_e_by_id.items() if oe >= 0.15]
    if not salient_ids:
        salient_ids = list(overall_e_by_id.keys())

    sec_mix_rms: dict[str, float] = {}
    for sec_id, _, _, _ in snapped_sections:
        sq_sum = sum(
            float(raw_energy_map.get(stem_dict["id"], {}).get(sec_id, (0.0, 0.0, 0.0))[0]) ** 2
            for stem_dict in raw_stems
        )
        sec_mix_rms[sec_id] = math.sqrt(sq_sum)
    max_sec_mix_rms = max(max(sec_mix_rms.values(), default=1e-4), 1e-4)

    sections: list[Section] = []
    for sec_id, lbl, s_bar, e_bar in snapped_sections:
        per_stem_energy: dict[str, float] = {}
        for stem_dict in raw_stems:
            sid = stem_dict["id"]
            r, d, f = raw_energy_map.get(sid, {}).get(sec_id, (0.0, 0.0, 0.0))
            per_stem_energy[sid] = score_stem_fn(sid, r, d, f)

        if per_stem_energy:
            w_num = 0.0
            w_local_num = 0.0
            w_den = 0.0
            for sid in salient_ids:
                w_s = max(0.05, overall_e_by_id[sid]) ** 2
                w_num += w_s * per_stem_energy.get(sid, 0.0)
                r, d, f = raw_energy_map.get(sid, {}).get(sec_id, (0.0, 0.0, 0.0))
                s_max_r, s_max_d, s_max_f = stem_max.get(sid, (max_rms, 0.0, 0.0))
                nr_local = min(1.0, float(r) / max(s_max_r, 1e-6))
                nd_local = min(1.0, float(d) / s_max_d) if s_max_d > 1e-6 else nr_local
                nf_local = min(1.0, float(f) / s_max_f) if s_max_f > 1e-6 else nr_local
                s_local = 0.55 * nr_local + 0.225 * nd_local + 0.225 * nf_local
                w_local_num += w_s * s_local
                w_den += w_s
            salient_mean = (w_num / w_den) if w_den > 1e-9 else 0.0
            local_mean = (w_local_num / w_den) if w_den > 1e-9 else 0.0
            rel_mix_rms = min(1.0, sec_mix_rms[sec_id] / max_sec_mix_rms)
            if len(snapped_sections) > 1:
                raw_sec = (
                    0.40 * (rel_mix_rms ** 1.35)
                    + 0.40 * (local_mean ** 1.25)
                    + 0.20 * salient_mean
                )
            else:
                raw_sec = 0.65 * (local_mean ** 1.25) + 0.35 * salient_mean
            sec_score = float(round(min(1.0, max(0.0, raw_sec)), 4))
        else:
            sec_score = 0.35

        sections.append(
            Section(
                id=sec_id,
                label=lbl,
                start_bar=s_bar,
                end_bar=e_bar,
                energy_score=sec_score,
                energy_tier=energy_tier_from_score(sec_score),
                per_stem_energy=per_stem_energy,
            )
        )

    stems: list[Stem] = []
    for stem_dict in raw_stems:
        sid = stem_dict["id"]
        overall_e = overall_e_by_id[sid]
        peak_sec = max(
            sections,
            key=lambda s: (s.per_stem_energy.get(sid, 0.0), s.energy_score),
        )
        stems.append(
            Stem(
                id=sid,
                role=stem_dict["role"],
                domain=stem_dict["domain"],
                instrument_tag=stem_dict.get("instrument_tag"),
                overall_energy=overall_e,
                energy_tier=energy_tier_from_score(overall_e),
                peak_section_id=peak_sec.id,
                register_midi_low=stem_dict["register_low"],
                register_midi_high=stem_dict["register_high"],
                robust_register_low=stem_dict.get("robust_register_low", stem_dict["register_low"]),
                robust_register_high=stem_dict.get("robust_register_high", stem_dict["register_high"]),
                swing_ratio=stem_dict.get("swing_ratio", 0.5),
                events=stem_dict["events"],
            )
        )

    return sorted(sections, key=lambda s: s.start_bar), sorted(stems, key=lambda s: s.id)
