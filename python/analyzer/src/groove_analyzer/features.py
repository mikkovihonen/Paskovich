"""Musical feature extraction: beat/tempo maps, sections, drum onsets, Basic Pitch contours, chords, and energy."""

from __future__ import annotations

import math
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
            beat_dur = 60.0 / max(self.median_bpm, 20.0)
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
        beats = self.beat_times_sec
        if len(beats) < 2:
            return self.median_bpm
        idx = int(np.searchsorted(beats, t_sec, side="right")) - 1
        idx = max(0, min(idx, len(beats) - 2))
        dt = float(beats[idx + 1] - beats[idx])
        if dt <= 1e-4:
            return self.median_bpm
        return float(np.clip(60.0 / dt, 20.0, 300.0))

    def bar_for_time(self, t_sec: float) -> int:
        bar, _, _ = self.map_time(t_sec)
        return min(max(1, bar), self.total_bars)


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


def build_beat_grid(
    beats: Sequence[float], downbeats: Sequence[float], duration_sec: float
) -> tuple[BeatGrid, list[TempoPoint]]:
    """Construct a [`BeatGrid`] and `tempo_map` anchored to every Beat This! downbeat."""
    beats_arr = np.asarray(sorted(float(b) for b in beats if math.isfinite(b) and b >= 0.0), dtype=np.float64)
    down_arr = np.asarray(sorted(float(d) for d in downbeats if math.isfinite(d) and d >= 0.0), dtype=np.float64)

    if len(beats_arr) < 2:
        step = 0.5
        beats_arr = np.arange(0.0, max(duration_sec, 1.0), step, dtype=np.float64)

    # Infer primary meter numerator from median beat counts between consecutive downbeats
    bpb = 4
    raw_counts: list[int] = []
    if len(down_arr) >= 2:
        for i in range(len(down_arr) - 1):
            interior = beats_arr[(beats_arr >= down_arr[i] - 0.05) & (beats_arr < down_arr[i + 1] - 0.05)]
            c = max(1, len(interior))
            if 2 <= c <= 12:
                raw_counts.append(c)
        if raw_counts:
            vals, freqs = np.unique(raw_counts, return_counts=True)
            bpb = int(vals[int(np.argmax(freqs))])
    primary_sig = (bpb, 8) if bpb in (6, 9, 12) else (max(1, min(16, bpb)), 4)

    diffs = np.diff(beats_arr)
    valid_diffs = diffs[diffs > 0.15]
    local_bpms = np.clip(60.0 / valid_diffs, 20.0, 300.0) if len(valid_diffs) > 0 else np.array([120.0])
    median_bpm = float(np.clip(np.median(local_bpms), 20.0, 300.0))
    if len(local_bpms) >= 2:
        q75, q25 = np.percentile(local_bpms, [75.0, 25.0])
        iqr = float(q75 - q25)
        tempo_stability = float(np.clip(1.0 - (iqr / max(median_bpm, 1.0)) * 2.0, 0.0, 1.0))
    else:
        tempo_stability = 1.0

    median_beat_dt = 60.0 / max(median_bpm, 20.0)
    beat_list: list[float] = []
    bar_start_list: list[float] = []
    bar_beat_offsets_list: list[int] = [0]
    bar_bpbs: list[int] = []
    bar_sigs: list[tuple[int, int]] = []

    if len(down_arr) >= 2:
        # Handle optional pre-downbeat pickup measure cleanly
        if down_arr[0] > 0.25:
            pre_beats = [float(b) for b in beats_arr if b < down_arr[0] - 0.05]
            if pre_beats:
                bar_start_list.append(pre_beats[0])
                beat_list.extend(pre_beats)
                bar_bpbs.append(len(pre_beats))
                bar_sigs.append(primary_sig)
                bar_beat_offsets_list.append(len(beat_list))

        # Anchor every verified consecutive [down_arr[i], down_arr[i+1]) interval
        for i in range(len(down_arr) - 1):
            db0 = float(down_arr[i])
            db1 = float(down_arr[i + 1])
            inner = [float(b) for b in beats_arr if db0 + 0.08 < b < db1 - 0.08]
            observed_c = 1 + len(inner)
            span = db1 - db0
            est_c_from_dt = max(1, int(round(span / median_beat_dt)))
            prev_c = raw_counts[i - 1] if i > 0 and i - 1 < len(raw_counts) else observed_c
            next_c = raw_counts[i + 1] if i + 1 < len(raw_counts) else observed_c
            meter_switch = (
                2 <= observed_c <= 12
                and observed_c != bpb
                and abs(est_c_from_dt - observed_c) <= 1
                and (observed_c == prev_c or observed_c == next_c)
            )
            bar_target_bpb = observed_c if meter_switch else bpb
            sig = (bar_target_bpb, 8) if bar_target_bpb in (6, 9, 12) else (max(1, min(16, bar_target_bpb)), 4)

            repaired = _repair_bar_beats(db0, db1, inner, bar_target_bpb)
            bar_start_list.append(repaired[0])
            beat_list.extend(repaired)
            bar_bpbs.append(bar_target_bpb)
            bar_sigs.append(sig)
            bar_beat_offsets_list.append(len(beat_list))

        # Final downbeat + tail bars up to duration_sec
        last_db = float(down_arr[-1])
        tail_beats = [float(b) for b in beats_arr if b > last_db + 0.08]
        cur_bar_beats = [last_db] + tail_beats
        while cur_bar_beats[-1] + median_beat_dt < duration_sec + median_beat_dt * 0.5:
            cur_bar_beats.append(cur_bar_beats[-1] + median_beat_dt)

        pos = 0
        while pos < len(cur_bar_beats):
            chunk = cur_bar_beats[pos : pos + bpb]
            while len(chunk) < bpb:
                chunk.append(chunk[-1] + median_beat_dt)
            if pos == 0 or chunk[0] < duration_sec - 0.08:
                bar_start_list.append(chunk[0])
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
            aligned_beats = beats_arr[nearest_idx:] if nearest_idx < len(beats_arr) - 1 else beats_arr
        tmp_beats = list(float(x) for x in aligned_beats)
        while tmp_beats[-1] + median_beat_dt < duration_sec + median_beat_dt * 0.5:
            tmp_beats.append(tmp_beats[-1] + median_beat_dt)
        pos = 0
        while pos < len(tmp_beats):
            chunk = tmp_beats[pos : pos + bpb]
            while len(chunk) < bpb:
                chunk.append(chunk[-1] + median_beat_dt)
            bar_start_list.append(chunk[0])
            beat_list.extend(chunk)
            bar_bpbs.append(bpb)
            bar_sigs.append(primary_sig)
            bar_beat_offsets_list.append(len(beat_list))
            pos += bpb

    beat_times = np.asarray(beat_list, dtype=np.float64)
    bar_starts = np.asarray(bar_start_list, dtype=np.float64)
    bar_beat_offsets = np.asarray(bar_beat_offsets_list, dtype=np.int64)
    total_bars = max(2, len(bar_bpbs))

    # Build beat-resolution TempoPoint list tracking bar transitions + within-bar rubato (>= 0.8 BPM delta)
    tempo_points: list[TempoPoint] = []
    last_bpm: float | None = None
    last_sig: tuple[int, int] | None = None
    for bar_idx in range(len(bar_bpbs)):
        b0 = int(bar_beat_offsets[bar_idx])
        b1 = int(bar_beat_offsets[bar_idx + 1])
        sig = bar_sigs[bar_idx]
        if b0 >= len(beat_times) - 1:
            break
        span_end = min(len(beat_times) - 1, b1)
        span_beats = max(1, span_end - b0)
        bar_bpm = float(
            np.clip((60.0 * span_beats) / max(float(beat_times[span_end] - beat_times[b0]), 1e-3), 20.0, 300.0)
        )
        if last_bpm is None or last_sig != sig or abs(bar_bpm - last_bpm) >= 0.3:
            tempo_points.append(
                TempoPoint(
                    bar=bar_idx + 1,
                    beat=1.0,
                    time_sec=float(max(0.0, beat_times[b0] if bar_idx > 0 else 0.0)),
                    bpm=round(bar_bpm, 2),
                    time_sig=sig,
                )
            )
            last_bpm = bar_bpm
            last_sig = sig

        for rel_b in range(1, b1 - b0):
            cur_i = b0 + rel_b
            if cur_i >= len(beat_times) - 1:
                break
            dt = float(beat_times[cur_i + 1] - beat_times[cur_i])
            beat_bpm = float(np.clip(60.0 / max(dt, 1e-3), 20.0, 300.0))
            if last_bpm is not None and abs(beat_bpm - last_bpm) >= 1.5:
                tempo_points.append(
                    TempoPoint(
                        bar=bar_idx + 1,
                        beat=float(1 + rel_b),
                        time_sec=float(max(0.0, beat_times[cur_i])),
                        bpm=round(beat_bpm, 2),
                        time_sig=sig,
                    )
                )
                last_bpm = beat_bpm

    if not tempo_points:
        tempo_points.append(
            TempoPoint(bar=1, beat=1.0, time_sec=0.0, bpm=round(median_bpm, 2), time_sig=primary_sig)
        )

    grid = BeatGrid(
        beats=beats_arr,
        downbeats=down_arr,
        bar_starts=bar_starts,
        time_sig=primary_sig,
        median_bpm=round(median_bpm, 2),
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
    active_bars = (
        max(2, grid.bar_for_time(active_end_sec)) if active_end_sec is not None else max(2, grid.total_bars)
    )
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
    """Estimate swing feel on off-beat 8ths (`0.38..0.78` beat fraction) clamped to `[0.50, 0.72]`."""
    if len(onset_times_sec) < 3:
        return 0.5
    offbeats: list[float] = []
    for t_s in onset_times_sec:
        abs_b = grid.time_to_abs_beat(float(t_s))
        frac = abs_b - math.floor(abs_b)
        if 0.38 <= frac <= 0.78:
            offbeats.append(frac)
    if len(offbeats) < 3:
        return 0.5
    med = float(np.median(offbeats))
    if 0.47 <= med <= 0.53:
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
    stem_audio: np.ndarray,
    sr: int,
    grid: BeatGrid,
    section_spans_sec: Sequence[tuple[str, float, float]],
) -> None:
    if not hits:
        return
    events = _build_drum_events(hits, max_peak, grid)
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
    """Compute filtered mono signal in `[lo_hz, hi_hz]` for sub-stem bleed dominance checks."""
    try:
        from scipy.signal import butter, sosfilt

        nyq = 0.5 * sr
        lo = max(15.0, lo_hz) / nyq
        hi = min(nyq * 0.96, hi_hz) / nyq
        if hi <= lo:
            return audio
        sos = butter(2, [lo, hi], btype="bandpass", output="sos")
        return sosfilt(sos, audio).astype(np.float32, copy=False)
    except Exception:
        return audio


def _window_rms(audio: np.ndarray, sr: int, t_sec: float, pre_s: float = 0.015, post_s: float = 0.045) -> float:
    s0 = max(0, int((t_sec - pre_s) * sr))
    s1 = min(len(audio), int((t_sec + post_s) * sr))
    if s1 <= s0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio[s0:s1]))))


def _superflux_onsets(
    mono: np.ndarray,
    sr: int,
    lo_hz: float,
    hi_hz: float,
    *,
    delta: float = 0.06,
    wait_ms: float = 28.0,
) -> np.ndarray:
    """Band-limited 2.9 ms SuperFlux onset peak picker using local spectral maximum trajectory."""
    from scipy.ndimage import maximum_filter1d

    band = _bandpass_rms(mono, sr, lo_hz, hi_hz)
    hop = 128
    n_fft = 2048
    stft_mag = np.abs(librosa.stft(y=band, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    lo_bin = int(np.searchsorted(freqs, max(25.0, lo_hz), side="left"))
    hi_bin = int(np.searchsorted(freqs, min(18000.0, hi_hz), side="right")) - 1
    if hi_bin < lo_bin or stft_mag.shape[1] < 4:
        return np.array([], dtype=np.float64)

    sub_mag = stft_mag[lo_bin : hi_bin + 1]
    log_s = np.log1p(25.0 * sub_mag)
    max_prev = maximum_filter1d(log_s, size=min(3, log_s.shape[0]), axis=0)
    lag = 2
    diff = np.maximum(0.0, log_s[:, lag:] - max_prev[:, :-lag])
    flux = np.pad(np.sum(diff, axis=0), (lag, 0))
    if float(np.max(flux)) <= 1e-8:
        return np.array([], dtype=np.float64)
    wait_frames = max(2, int(round((wait_ms / 1000.0) * sr / hop)))
    return librosa.onset.onset_detect(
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
        backtrack=True,
    )


def extract_drum_stems(
    drum_wavs: dict[str, Path],
    grid: BeatGrid,
    section_spans_sec: Sequence[tuple[str, float, float]],
) -> tuple[list[dict], dict[str, dict[str, tuple[float, float, float]]]]:
    """Extract drum sub-stem RhythmicEvents with sub-band SuperFlux, bus velocity norm, and bleed suppression."""
    sr = 44100
    role_map = {
        "kick": ("kick_1", StemRole.DRUM_KICK, 36),
        "snare": ("snare_1", StemRole.DRUM_SNARE, 38),
        "ride": ("ride_1", StemRole.DRUM_RIDE, 51),
        "crash": ("crash_1", StemRole.DRUM_CRASH, 49),
        "cymbals": ("crash_1", StemRole.DRUM_CRASH, 49),
    }
    band_map = {
        "kick": (35.0, 200.0, 0.08, 60.0),
        "snare": (140.0, 8000.0, 0.07, 45.0),
        "toms": (45.0, 600.0, 0.06, 45.0),
        "hihat": (4500.0, 18000.0, 0.06, 28.0),
        "ride": (2500.0, 16000.0, 0.065, 40.0),
        "crash": (1800.0, 18000.0, 0.07, 70.0),
        "cymbals": (1800.0, 18000.0, 0.07, 70.0),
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
        if overall_rms < max(1.0e-3, 0.03 * drum_bus_rms) and win_peak < max(0.012, 0.08 * drum_bus_peak_win):
            continue
        if snr < 3.0 and win_peak < 0.015:
            continue

        lo_hz, hi_hz, delta, wait_ms = band_map.get(sub_name, (60.0, 16000.0, 0.06, 30.0))
        onset_times = _superflux_onsets(mono, sr, lo_hz, hi_hz, delta=delta, wait_ms=wait_ms)
        if len(onset_times) == 0:
            continue

        min_hit_rms = max(0.006, 2.8 * noise_p25)
        kept_hits: list[tuple[float, float, float]] = []
        for idx, t_s in enumerate(onset_times):
            t_f = float(t_s)
            rms_hit = _window_rms(mono, sr, t_f, pre_s=0.005, post_s=0.045)
            if rms_hit < min_hit_rms:
                continue
            next_t = float(onset_times[idx + 1]) if idx + 1 < len(onset_times) else None
            dec_ms = _measure_decay_ms(mono, sr, t_f, next_t)
            kept_hits.append((t_f, rms_hit, dec_ms))
        if kept_hits:
            candidates[sub_name] = kept_hits

    if "kick" in candidates and "toms" in candidates:
        kick_low = _bandpass_rms(loaded_mono["kick"], sr, 40.0, 160.0)
        tom_band = _bandpass_rms(loaded_mono["toms"], sr, 45.0, 360.0)
        kick_times = [h[0] for h in candidates["kick"]]
        filtered_toms = []
        for t_f, pk, dec_ms in candidates["toms"]:
            near_kick = any(abs(t_f - kt) <= 0.025 for kt in kick_times)
            if near_kick:
                k_e = _window_rms(kick_low, sr, t_f)
                t_e = _window_rms(tom_band, sr, t_f)
                if k_e > 2.0 * max(t_e, 1e-6):
                    continue
            filtered_toms.append((t_f, pk, dec_ms))
        if filtered_toms:
            candidates["toms"] = filtered_toms
        else:
            candidates.pop("toms", None)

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
                if near_hh and dec_ms < 175.0:
                    h_e = _window_rms(hh_hf, sr, t_f)
                    c_e = _window_rms(cym_hf, sr, t_f)
                    if h_e > 1.8 * max(c_e, 1e-6):
                        continue
                kept_cym.append((t_f, pk, dec_ms))
            if kept_cym:
                candidates[cym_key] = kept_cym
            else:
                candidates.pop(cym_key, None)

    bus_max_peak = max((h[1] for hs in candidates.values() for h in hs), default=1e-5)
    raw_stems: list[dict] = []
    raw_energy_map: dict[str, dict[str, tuple[float, float, float]]] = {}

    for sub_name, hits in sorted(candidates.items()):
        mono = loaded_mono[sub_name]
        stem_max_peak = max(max(h[1] for h in hits), 1e-5)
        vel_ref = 0.75 * bus_max_peak + 0.25 * stem_max_peak

        if sub_name == "hihat":
            buckets: dict[StemRole, tuple[str, int, list[tuple[float, float, float]]]] = {
                StemRole.DRUM_CLOSED_HH: ("closed_hh_1", 42, []),
                StemRole.DRUM_OPEN_HH: ("open_hh_1", 46, []),
            }
            for i, (t_s, pk, dec_ms) in enumerate(hits):
                ioi_ms = ((hits[i + 1][0] - t_s) * 1000.0) if i + 1 < len(hits) else 1000.0
                beat_sec = 60.0 / max(grid.local_bpm_at(t_s), 20.0)
                open_thresh_ms = float(np.clip(0.32 * beat_sec * 1000.0, 95.0, 210.0))
                tail_ratio = _window_rms(mono, sr, t_s + 0.085, pre_s=0.0, post_s=0.045) / max(pk, 1e-6)
                is_open = dec_ms > open_thresh_ms or (
                    dec_ms > 0.65 * ioi_ms and dec_ms > 90.0 and tail_ratio > 0.22
                )
                role = StemRole.DRUM_OPEN_HH if is_open else StemRole.DRUM_CLOSED_HH
                buckets[role][2].append((float(t_s), pk, dec_ms))

            for role, (stem_id, midi_note, hh_hits) in buckets.items():
                _append_percussive_stem(
                    raw_stems,
                    raw_energy_map,
                    stem_id=stem_id,
                    role=role,
                    midi_note=midi_note,
                    hits=hh_hits,
                    max_peak=vel_ref,
                    stem_audio=mono,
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
                    max_peak=vel_ref,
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
                max_peak=vel_ref,
                stem_audio=mono,
                sr=sr,
                grid=grid,
                section_spans_sec=section_spans_sec,
            )

    return raw_stems, raw_energy_map


def _build_drum_events(
    hits: Sequence[tuple[float, float, float]],
    max_peak: float,
    grid: BeatGrid,
) -> list[RhythmicEvent]:
    events: list[RhythmicEvent] = []
    for t_s, pk, dec_ms in hits:
        rel_amp = min(1.0, max(0.05, pk / max_peak))
        vel = int(np.clip(round(36.0 + 91.0 * (rel_amp**0.65)), 1, 127))
        bar, beat_pos, tick_in_bar, subdiv, micro = grid.map_time_detailed(t_s)
        is_downbeat = abs(beat_pos - 1.0) < 0.08
        accent = min(1.0, max(0.05, 0.78 * rel_amp + (0.22 if is_downbeat else 0.0)))
        dur_beats = grid.duration_to_beats(t_s, t_s + max(0.05, dec_ms / 1000.0))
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
    s1 = min(len(mono), max(s0 + 256, int(min(t1, t0 + 0.16) * sr)))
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


def _deoctave_bass_notes(
    raw_notes: Sequence[tuple[float, float, int, float, object]],
    mono: np.ndarray,
    sr: int,
) -> list[tuple[float, float, int, float, object]]:
    """Apply monophonic Viterbi DP over bass notes to eliminate +12 octave harmonic hallucinations."""
    if not raw_notes:
        return []
    ordered = sorted(raw_notes, key=lambda n: (float(n[0]), -float(n[3]), int(n[2])))
    # Merge simultaneous note detections within 55 ms onset cluster keeping dominant candidates
    clusters: list[list[tuple[float, float, int, float, object]]] = []
    for ev in ordered:
        t0 = float(ev[0])
        if not clusters or (t0 - float(clusters[-1][0][0])) > 0.055:
            clusters.append([ev])
        else:
            clusters[-1].append(ev)

    # For each onset cluster, build candidate pitches (observed + octave shifts inside E1..G3 [28..58])
    states_per_step: list[list[tuple[int, float, tuple[float, float, int, float, object]]]] = []
    for cl in clusters:
        rep = max(cl, key=lambda e: float(e[3]))
        t0 = float(rep[0])
        t1 = float(max(t0 + 0.05, rep[1]))
        cands: dict[int, float] = {}
        for ev in cl:
            p = int(np.clip(ev[2], 24, 67))
            amp = float(ev[3])
            for shift, base_bonus in ((0, 0.15), (-12, 0.05), (12, -0.25)):
                cand_p = p + shift
                if not (26 <= cand_p <= 58):
                    continue
                hz = _midi_to_hz(float(cand_p))
                e_sub = _subband_fundamental_energy(mono, sr, t0, t1, hz)
                e_obs = _subband_fundamental_energy(mono, sr, t0, t1, _midi_to_hz(float(p)))
                ratio = e_sub / max(e_obs, 1e-6)
                score = math.log(max(amp, 0.05)) + base_bonus + (0.65 * math.log(min(4.0, ratio + 0.25)) if shift != 0 else 0.0)
                if cand_p not in cands or score > cands[cand_p]:
                    cands[cand_p] = score
        if not cands:
            p_fb = int(np.clip(rep[2], 26, 58))
            cands[p_fb] = 0.0
        states_per_step.append([(p, sc, (t0, t1, p, float(rep[3]), rep[4])) for p, sc in sorted(cands.items())])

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


def _extract_pitch_bend_cents(raw_bends: object) -> int:
    if raw_bends is None:
        return 0
    arr = np.asarray(raw_bends, dtype=np.float64).ravel()
    if len(arr) == 0:
        return 0
    # Ignore initial transient / release tail bins
    lo = len(arr) // 6
    hi = max(lo + 1, len(arr) - len(arr) // 6)
    med = float(np.median(arr[lo:hi]))
    # Basic Pitch bins are 1/3 semitone = 33.33 cents per bin centered at 0
    cents = int(np.clip(round(med * (100.0 / 3.0)), -200, 200))
    return 0 if abs(cents) < 8 else cents


def extract_tonal_stems(
    tonal_wavs: dict[str, Path],
    grid: BeatGrid,
    section_spans_sec: Sequence[tuple[str, float, float]],
    bp_model: object,
) -> tuple[list[dict], dict[str, dict[str, tuple[float, float, float]]]]:
    """Run role-tuned Basic Pitch ONNX transcription into polyphonic/monophonic contour IR."""
    from basic_pitch.inference import predict as bp_predict

    role_map = {
        "bass": ("bass_1", StemRole.BASS, (28, 52), {"onset": 0.50, "frame": 0.35, "min_ms": 70.0, "min_hz": 28.0, "max_hz": 330.0}),
        "piano": ("keys_1", StemRole.HARMONY_KEYS, (48, 76), {"onset": 0.45, "frame": 0.28, "min_ms": 55.0, "min_hz": 55.0, "max_hz": 2100.0}),
        "guitar": ("guitar_1", StemRole.HARMONY_GUITAR, (45, 76), {"onset": 0.45, "frame": 0.28, "min_ms": 55.0, "min_hz": 65.0, "max_hz": 1800.0}),
        "vocals": ("vocals_1", StemRole.VOCAL_MELODY, (55, 84), {"onset": 0.50, "frame": 0.35, "min_ms": 85.0, "min_hz": 80.0, "max_hz": 1200.0}),
        "other": ("other_1", StemRole.OTHER, (48, 80), {"onset": 0.45, "frame": 0.28, "min_ms": 55.0, "min_hz": 55.0, "max_hz": 2100.0}),
    }

    sr = 44100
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
    min_local_rms = max(2.0e-3, 0.055 * max_tonal_rms)

    raw_stems: list[dict] = []
    raw_energy_map: dict[str, dict[str, tuple[float, float, float]]] = {}
    strum_window_sec = min(0.055, 0.18 * (60.0 / max(grid.median_bpm, 20.0)))

    for stem_key, (wav_path, mono, rms, win_250) in sorted(loaded_tonal.items()):
        if (
            rms < max(1.5e-3, 0.055 * max_tonal_rms)
            and win_250 < max(4.5e-3, 0.14 * max_tonal_win)
        ):
            continue

        stem_id, role, fallback_reg, bp_cfg = role_map[stem_key]
        _, _, raw_notes = bp_predict(
            str(wav_path),
            model_or_model_path=bp_model,
            onset_threshold=bp_cfg["onset"],
            frame_threshold=bp_cfg["frame"],
            minimum_note_length=bp_cfg["min_ms"],
            minimum_frequency=bp_cfg["min_hz"],
            maximum_frequency=bp_cfg["max_hz"],
            midi_tempo=grid.median_bpm,
        )
        note_events = [
            ev
            for ev in raw_notes
            if _window_rms(mono, sr, float(ev[0]), pre_s=0.01, post_s=max(0.06, float(ev[1] - ev[0])))
            >= min_local_rms
        ]
        if role == StemRole.BASS and note_events:
            note_events = _deoctave_bass_notes(note_events, mono, sr)

        sorted_notes = sorted(note_events, key=lambda n: (float(n[0]), int(n[2])))
        events: list[RhythmicEvent] = []
        onset_times_sec: list[float] = []

        if sorted_notes:
            pitches = [int(np.clip(n[2], 0, 127)) for n in sorted_notes]
            reg_lo = min(pitches)
            reg_hi = max(pitches)
            robust_lo = int(np.clip(round(float(np.percentile(pitches, 5))), reg_lo, reg_hi))
            robust_hi = int(np.clip(round(float(np.percentile(pitches, 95))), robust_lo, reg_hi))
            span = max(1, reg_hi - reg_lo)

            # Group into strum/simultaneity clusters by adaptive onset window
            groups: list[list[tuple[float, float, int, float, object]]] = []
            for ev_raw in sorted_notes:
                t_start = float(max(0.0, ev_raw[0]))
                if not groups or (t_start - float(groups[-1][0][0])) > strum_window_sec:
                    groups.append([ev_raw])
                else:
                    groups[-1].append(ev_raw)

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
                        # Lower chord voices encode negative spacing relative to skyline voice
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
                            pitch_bend_cents=_extract_pitch_bend_cents(raw_pb),
                            confidence=round(amp_clamped, 4),
                            contour_step=contour,
                            pitch_register_norm=round(reg_norm, 4),
                            poly_group_id=poly_group,
                        )
                    )
                prev_skyline = top_pitch
        else:
            onset_times = librosa.onset.onset_detect(
                y=mono, sr=sr, hop_length=256, backtrack=True, units="time", delta=0.08
            )
            if len(onset_times) == 0:
                continue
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


def extract_harmonic_grid(
    tonal_wavs: dict[str, Path],
    grid: BeatGrid,
) -> tuple[PitchClass, ScaleKind, list[ChordEvent]]:
    """Tuning-aware HPSS + bass-weighted Viterbi HMM chord & functional bass extraction."""
    sr = 44100
    mix: np.ndarray | None = None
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
        if mix is None:
            mix = mono.copy()
        else:
            n = max(len(mix), len(mono))
            if len(mix) < n:
                mix = np.pad(mix, (0, n - len(mix)))
            if len(mono) < n:
                mono = np.pad(mono, (0, n - len(mono)))
            mix += mono

    if mix is None or float(np.max(np.abs(mix))) < 1e-4:
        return PitchClass.C, ScaleKind.MINOR, []

    hop = 512
    y_harm = librosa.effects.harmonic(mix, margin=2.5)
    if float(np.max(np.abs(y_harm))) < 1e-4:
        y_harm = mix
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

    beat_frames = librosa.time_to_frames(grid.beat_times_sec, sr=sr, hop_length=hop)
    beat_frames = np.unique(np.clip(beat_frames, 0, max(0, min_frames - 1)))
    if len(beat_frames) < 2:
        sync_treble = np.mean(treble_chroma, axis=1, keepdims=True)
        sync_bass = np.mean(bass_chroma, axis=1, keepdims=True)
        beat_times = np.array([0.0])
    else:
        sync_treble = librosa.util.sync(treble_chroma, beat_frames, aggregate=np.median)
        sync_bass = librosa.util.sync(bass_chroma, beat_frames, aggregate=np.median)
        beat_times = grid.beat_times_sec[: sync_treble.shape[1]]

    # Global key + scale detection via weighted pitch-class profile correlation
    global_chroma = np.mean(combined_frames, axis=1)
    global_norm = global_chroma / (np.linalg.norm(global_chroma) + 1e-8)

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
            # Mild parsimony bias prevents triads from spuriously flickering to 4-note extensions
            parsimony = 0.025 if len(ivs) == 3 else (0.015 if qual == ChordQuality.POWER else 0.0)
            states.append((c_root, qual, tmpl, diatonic_bonus + parsimony))

    n_states = len(states)
    state_vecs = np.stack([s[2] for s in states], axis=0)  # (168, 12)
    state_priors = np.asarray([s[3] for s in states], dtype=np.float64)
    state_roots = np.asarray([s[0] for s in states], dtype=np.int64)

    n_beats = sync_treble.shape[1]
    emit_scores = np.zeros((n_beats, n_states), dtype=np.float64)
    active_beats: list[int] = []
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
        vec = 0.55 * tu + (0.45 * bu if bn > 1e-4 else 0.45 * tu)
        vec /= max(float(np.linalg.norm(vec)), 1e-8)
        raw_cos = state_vecs @ vec
        # Root bass boost when bass strongly holds chord root
        bass_pc = int(np.argmax(bu)) if bn > 1e-4 else -1
        bass_peak_share = float(bu[bass_pc]) / max(float(np.sum(bu)), 1e-8) if bass_pc >= 0 else 0.0
        root_boost = np.where(state_roots == bass_pc, 0.14 * bass_peak_share * 4.0, 0.0)
        emit_scores[b_idx] = raw_cos + state_priors + root_boost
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
        change_penalty = 0.34 if is_downbeat else 0.85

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
            else t_s + (60.0 / grid.median_bpm)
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
    """Normalize RMS/onset density/spectral flux across track and compute exact energy_score & tiers."""
    all_rms = []
    all_den = []
    all_flux = []
    for stem_dict in raw_stems:
        r, d, f = stem_dict["overall_raw"]
        all_rms.append(r)
        all_den.append(d)
        all_flux.append(f)
    for sec_map in raw_energy_map.values():
        for r, d, f in sec_map.values():
            all_rms.append(r)
            all_den.append(d)
            all_flux.append(f)

    max_rms = max(max(all_rms, default=1e-5), 1e-5)
    max_den = max(max(all_den, default=1e-5), 1e-5)
    max_flux = max(max(all_flux, default=1e-5), 1e-5)

    def score_fn(r: float, d: float, f: float) -> float:
        nr = min(1.0, r / max_rms)
        nd = min(1.0, d / max_den)
        nf = min(1.0, f / max_flux)
        return float(round(min(1.0, max(0.0, 0.45 * nr + 0.35 * nd + 0.20 * nf)), 4))

    sections: list[Section] = []
    for sec_id, lbl, s_bar, e_bar in snapped_sections:
        per_stem_energy: dict[str, float] = {}
        for stem_dict in raw_stems:
            sid = stem_dict["id"]
            r, d, f = raw_energy_map.get(sid, {}).get(sec_id, (0.0, 0.0, 0.0))
            per_stem_energy[sid] = score_fn(r, d, f)
        sec_score = (
            float(round(sum(per_stem_energy.values()) / max(1, len(per_stem_energy)), 4))
            if per_stem_energy
            else 0.35
        )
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
        r, d, f = stem_dict["overall_raw"]
        overall_e = score_fn(r, d, f)
        peak_sec = max(
            sections,
            key=lambda s: (s.per_stem_energy.get(sid, 0.0), s.energy_score),
        )
        stems.append(
            Stem(
                id=sid,
                role=stem_dict["role"],
                domain=stem_dict["domain"],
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
