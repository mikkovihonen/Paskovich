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
    TempoPoint,
    energy_tier_from_score,
)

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
    ChordQuality.POWER: (0, 7),
}


@dataclass
class BeatGrid:
    """Resolved local beat & bar grid derived from Beat This!."""

    beats: np.ndarray
    downbeats: np.ndarray
    bar_starts: np.ndarray
    time_sig: tuple[int, int]
    median_bpm: float
    tempo_stability: float
    total_bars: int
    beat_times_sec: np.ndarray

    def map_time(self, t_sec: float) -> tuple[int, float, float]:
        """Map absolute time (s) -> `(bar >= 1, beat_pos >= 1.0, microtiming_ratio in [-0.5, 0.5])`."""
        beats = self.beat_times_sec
        bpb = self.time_sig[0]
        if len(beats) < 2:
            beat_dur = 60.0 / max(self.median_bpm, 20.0)
            total_beats = max(0.0, t_sec / beat_dur)
            bar_idx = int(total_beats // bpb)
            rem = total_beats - bar_idx * bpb
            q = round(rem * 4.0) / 4.0
            micro = max(-0.5, min(0.5, rem - q))
            if q >= bpb:
                bar_idx += 1
                q -= bpb
            return bar_idx + 1, 1.0 + q, micro

        # Find bounding beat interval
        idx = int(np.searchsorted(beats, t_sec, side="right")) - 1
        if idx < 0:
            beat_dur = float(max(0.05, beats[1] - beats[0]))
            raw = (t_sec - float(beats[0])) / beat_dur
            micro = max(-0.5, min(0.5, raw))
            return 1, 1.0, micro

        if idx >= len(beats) - 1:
            beat_dur = float(max(0.05, beats[-1] - beats[-2]))
            extra_beats = (t_sec - float(beats[-1])) / beat_dur
            abs_beat = (len(beats) - 1) + extra_beats
        else:
            beat_dur = float(max(0.05, beats[idx + 1] - beats[idx]))
            frac = (t_sec - float(beats[idx])) / beat_dur
            abs_beat = idx + frac

        bar_idx = int(math.floor(abs_beat / bpb))
        beat_in_bar = abs_beat - bar_idx * bpb

        # Snap to closest 16th or 8th-triplet grid while preserving exact microtiming offset
        q16 = round(beat_in_bar * 4.0) / 4.0
        q12 = round(beat_in_bar * 3.0) / 3.0
        q = q16 if abs(beat_in_bar - q16) <= abs(beat_in_bar - q12) else q12
        micro = max(-0.5, min(0.5, beat_in_bar - q))

        if q >= bpb:
            bar_idx += 1
            q -= bpb
        bar = max(1, bar_idx + 1)
        beat_pos = max(1.0, 1.0 + q)
        return bar, float(round(beat_pos, 4)), float(round(micro, 4))

    def duration_to_beats(self, start_sec: float, end_sec: float) -> float:
        dur_s = max(0.02, end_sec - start_sec)
        local_bpm = self.local_bpm_at(start_sec)
        beats = dur_s * (local_bpm / 60.0)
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


def build_beat_grid(beats: Sequence[float], downbeats: Sequence[float], duration_sec: float) -> tuple[BeatGrid, list[TempoPoint]]:
    """Construct a [`BeatGrid`] and `tempo_map` from Beat This! beat/downbeat timestamps."""
    beats_arr = np.asarray(sorted(float(b) for b in beats if math.isfinite(b) and b >= 0.0), dtype=np.float64)
    down_arr = np.asarray(sorted(float(d) for d in downbeats if math.isfinite(d) and d >= 0.0), dtype=np.float64)

    if len(beats_arr) < 2:
        # Synthesize uniform 120 BPM fallback only if Beat This! could not find >=2 beats
        step = 0.5
        beats_arr = np.arange(0.0, max(duration_sec, 1.0), step, dtype=np.float64)

    # Infer meter numerator from beat intervals between consecutive downbeats
    bpb = 4
    if len(down_arr) >= 2:
        counts = []
        for i in range(len(down_arr) - 1):
            c = int(np.sum((beats_arr >= down_arr[i] - 0.04) & (beats_arr < down_arr[i + 1] - 0.04)))
            if 2 <= c <= 12:
                counts.append(c)
        if counts:
            vals, freqs = np.unique(counts, return_counts=True)
            bpb = int(vals[int(np.argmax(freqs))])
    time_sig = (bpb, 8) if bpb in (6, 9, 12) else (max(1, min(16, bpb)), 4)

    # Compute consecutive beat BPMs
    diffs = np.diff(beats_arr)
    valid_diffs = diffs[diffs > 0.15]
    if len(valid_diffs) == 0:
        local_bpms = np.array([120.0], dtype=np.float64)
    else:
        local_bpms = np.clip(60.0 / valid_diffs, 20.0, 300.0)

    median_bpm = float(np.clip(np.median(local_bpms), 20.0, 300.0))
    if len(local_bpms) >= 2:
        q75, q25 = np.percentile(local_bpms, [75.0, 25.0])
        iqr = float(q75 - q25)
        tempo_stability = float(np.clip(1.0 - (iqr / max(median_bpm, 1.0)) * 2.0, 0.0, 1.0))
    else:
        tempo_stability = 1.0

    # Align beat grid to first downbeat if available
    if len(down_arr) >= 1:
        first_db = float(down_arr[0])
        nearest_idx = int(np.argmin(np.abs(beats_arr - first_db)))
        aligned_beats = beats_arr[nearest_idx:] if nearest_idx < len(beats_arr) - 1 else beats_arr
    else:
        aligned_beats = beats_arr

    # Extrapolate remaining beats up to duration_sec so tail notes stay within total_bars
    beat_list = list(float(x) for x in aligned_beats)
    tail_dt = float(60.0 / median_bpm)
    while beat_list[-1] + tail_dt < duration_sec + tail_dt * 0.5:
        beat_list.append(beat_list[-1] + tail_dt)

    beat_times = np.asarray(beat_list, dtype=np.float64)
    total_bars = max(2, int(math.ceil(len(beat_times) / bpb)))
    bar_starts = beat_times[::bpb]

    # Build TempoPoint list capturing bar-by-bar tempo drift when delta >= 0.3 BPM
    tempo_points: list[TempoPoint] = []
    last_emitted_bpm: float | None = None
    for bar_idx in range(total_bars):
        b_start_idx = bar_idx * bpb
        if b_start_idx >= len(beat_times) - 1:
            break
        b_end_idx = min(len(beat_times) - 1, b_start_idx + bpb)
        span_beats = b_end_idx - b_start_idx
        span_sec = float(beat_times[b_end_idx] - beat_times[b_start_idx])
        bar_bpm = float(np.clip((60.0 * span_beats) / max(span_sec, 1e-3), 20.0, 300.0))
        if last_emitted_bpm is None or abs(bar_bpm - last_emitted_bpm) >= 0.3:
            tempo_points.append(
                TempoPoint(
                    bar=bar_idx + 1,
                    beat=1.0,
                    time_sec=float(max(0.0, beat_times[b_start_idx] if bar_idx > 0 else 0.0)),
                    bpm=round(bar_bpm, 2),
                    time_sig=time_sig,
                )
            )
            last_emitted_bpm = bar_bpm

    if not tempo_points:
        tempo_points.append(
            TempoPoint(bar=1, beat=1.0, time_sec=0.0, bpm=round(median_bpm, 2), time_sig=time_sig)
        )

    grid = BeatGrid(
        beats=beats_arr,
        downbeats=down_arr,
        bar_starts=bar_starts,
        time_sig=time_sig,
        median_bpm=round(median_bpm, 2),
        tempo_stability=round(tempo_stability, 4),
        total_bars=total_bars,
        beat_times_sec=beat_times,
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
) -> list[tuple[str, SectionLabel, int, int]]:
    """Snap `allin1-mlx` segment timestamps to contiguous downbeat bar intervals `[start_bar, end_bar)`."""
    total_bars = max(2, grid.total_bars)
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


def extract_drum_stems(
    drum_wavs: dict[str, Path],
    grid: BeatGrid,
    section_spans_sec: Sequence[tuple[str, float, float]],
) -> tuple[list[dict], dict[str, dict[str, tuple[float, float, float]]]]:
    """Extract drum sub-stem RhythmicEvents, classifying closed vs open hi-hats (> 140 ms decay)."""
    sr = 44100
    role_map = {
        "kick": ("kick_1", StemRole.DRUM_KICK, 36),
        "snare": ("snare_1", StemRole.DRUM_SNARE, 38),
        "toms": ("toms_1", StemRole.DRUM_TOM_MID, 45),
        "cymbals": ("cymbals_1", StemRole.DRUM_CRASH, 49),
    }
    raw_stems: list[dict] = []
    raw_energy_map: dict[str, dict[str, tuple[float, float, float]]] = {}

    for sub_name, wav_path in sorted(drum_wavs.items()):
        if not wav_path.is_file():
            continue
        data, file_sr = sf.read(wav_path, dtype="float32")
        mono = np.mean(data, axis=1) if data.ndim > 1 else data
        if file_sr != sr:
            mono = librosa.resample(mono, orig_sr=file_sr, target_sr=sr)
        if float(np.max(np.abs(mono))) < 2e-3:
            continue

        onset_times = librosa.onset.onset_detect(
            y=mono,
            sr=sr,
            hop_length=256,
            backtrack=True,
            units="time",
            delta=0.06,
            wait=3,
        )
        if len(onset_times) == 0:
            continue

        # Measure peak RMS around each onset for velocity & accent normalization
        peaks = []
        decays_ms = []
        for idx, t_s in enumerate(onset_times):
            s0 = max(0, int((t_s - 0.005) * sr))
            s1 = min(len(mono), int((t_s + 0.045) * sr))
            rms_hit = float(np.sqrt(np.mean(np.square(mono[s0:s1])))) if s1 > s0 else 0.0
            peaks.append(rms_hit)
            next_t = float(onset_times[idx + 1]) if idx + 1 < len(onset_times) else None
            decays_ms.append(_measure_decay_ms(mono, sr, float(t_s), next_t))

        max_peak = max(max(peaks), 1e-5)

        if sub_name == "hihat":
            buckets: dict[StemRole, tuple[str, int, list[tuple[float, float, float]]]] = {
                StemRole.DRUM_CLOSED_HH: ("closed_hh_1", 42, []),
                StemRole.DRUM_OPEN_HH: ("open_hh_1", 46, []),
            }
            for t_s, pk, dec_ms in zip(onset_times, peaks, decays_ms):
                role = StemRole.DRUM_OPEN_HH if dec_ms > 140.0 else StemRole.DRUM_CLOSED_HH
                buckets[role][2].append((float(t_s), pk, dec_ms))

            for role, (stem_id, midi_note, hits) in buckets.items():
                if not hits:
                    continue
                events = _build_drum_events(hits, max_peak, grid)
                hit_times = [h[0] for h in hits]
                per_sec, overall_raw = _compute_stem_section_raw_features(
                    mono, sr, hit_times, section_spans_sec
                )
                raw_energy_map[stem_id] = per_sec
                raw_stems.append(
                    {
                        "id": stem_id,
                        "role": role,
                        "domain": StemDomain.PERCUSSIVE,
                        "register_low": midi_note,
                        "register_high": midi_note,
                        "events": events,
                        "overall_raw": overall_raw,
                    }
                )
        elif sub_name in role_map:
            stem_id, role, midi_note = role_map[sub_name]
            hits = list(zip((float(t) for t in onset_times), peaks, decays_ms))
            events = _build_drum_events(hits, max_peak, grid)
            per_sec, overall_raw = _compute_stem_section_raw_features(
                mono, sr, [float(t) for t in onset_times], section_spans_sec
            )
            raw_energy_map[stem_id] = per_sec
            raw_stems.append(
                {
                    "id": stem_id,
                    "role": role,
                    "domain": StemDomain.PERCUSSIVE,
                    "register_low": midi_note,
                    "register_high": midi_note,
                    "events": events,
                    "overall_raw": overall_raw,
                }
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
        bar, beat_pos, micro = grid.map_time(t_s)
        is_downbeat = abs(beat_pos - 1.0) < 0.08
        accent = min(1.0, max(0.05, 0.78 * rel_amp + (0.22 if is_downbeat else 0.0)))
        dur_beats = grid.duration_to_beats(t_s, t_s + max(0.05, dec_ms / 1000.0))
        events.append(
            RhythmicEvent(
                bar=bar,
                beat_pos=beat_pos,
                microtiming_ratio=micro,
                duration_beats=dur_beats,
                velocity=vel,
                accent_weight=round(accent, 4),
            )
        )
    return events


def extract_tonal_stems(
    tonal_wavs: dict[str, Path],
    grid: BeatGrid,
    section_spans_sec: Sequence[tuple[str, float, float]],
    bp_model: object,
) -> tuple[list[dict], dict[str, dict[str, tuple[float, float, float]]]]:
    """Run Basic Pitch ONNX transcription on isolated tonal stems into relative contour IR."""
    from basic_pitch.inference import predict as bp_predict

    role_map = {
        "bass": ("bass_1", StemRole.BASS, (28, 52)),
        "piano": ("keys_1", StemRole.HARMONY_KEYS, (48, 76)),
        "guitar": ("guitar_1", StemRole.HARMONY_GUITAR, (45, 76)),
        "vocals": ("vocals_1", StemRole.VOCAL_MELODY, (55, 84)),
        "other": ("other_1", StemRole.OTHER, (48, 80)),
    }

    sr = 44100
    raw_stems: list[dict] = []
    raw_energy_map: dict[str, dict[str, tuple[float, float, float]]] = {}

    for stem_key, wav_path in sorted(tonal_wavs.items()):
        if stem_key not in role_map or not wav_path.is_file():
            continue
        data, file_sr = sf.read(wav_path, dtype="float32")
        mono = np.mean(data, axis=1) if data.ndim > 1 else data
        if file_sr != sr:
            mono = librosa.resample(mono, orig_sr=file_sr, target_sr=sr)
        if float(np.max(np.abs(mono))) < 2e-3:
            continue

        stem_id, role, fallback_reg = role_map[stem_key]
        _, _, note_events = bp_predict(
            str(wav_path),
            model_or_model_path=bp_model,
            onset_threshold=0.45,
            frame_threshold=0.28,
            minimum_note_length=65.0,
        )

        sorted_notes = sorted(note_events, key=lambda n: (float(n[0]), int(n[2])))
        events: list[RhythmicEvent] = []
        onset_times_sec: list[float] = []

        if sorted_notes:
            pitches = [int(np.clip(n[2], 0, 127)) for n in sorted_notes]
            reg_lo = min(pitches)
            reg_hi = max(pitches)
            span = max(1, reg_hi - reg_lo)

            prev_pitch: int | None = None
            poly_group = 0
            last_group_time: float | None = None

            for start_s, end_s, pitch_raw, amp, _ in sorted_notes:
                t_start = float(max(0.0, start_s))
                t_end = float(max(t_start + 0.04, end_s))
                pitch = int(np.clip(pitch_raw, 0, 127))
                if last_group_time is None or (t_start - last_group_time) > 0.035:
                    if last_group_time is not None:
                        poly_group += 1
                    last_group_time = t_start

                contour = 0 if prev_pitch is None else int(np.clip(pitch - prev_pitch, -24, 24))
                prev_pitch = pitch
                reg_norm = float(np.clip((pitch - reg_lo) / span, 0.0, 1.0)) if reg_hi > reg_lo else 0.5

                bar, beat_pos, micro = grid.map_time(t_start)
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
                        microtiming_ratio=micro,
                        duration_beats=dur_beats,
                        velocity=vel,
                        accent_weight=round(accent, 4),
                        contour_step=contour,
                        pitch_register_norm=round(reg_norm, 4),
                        poly_group_id=poly_group,
                    )
                )
        else:
            # Fallback rhythmic envelope extraction when a tonal stem is purely percussive/textural
            onset_times = librosa.onset.onset_detect(
                y=mono, sr=sr, hop_length=256, backtrack=True, units="time", delta=0.08
            )
            if len(onset_times) == 0:
                continue
            reg_lo, reg_hi = fallback_reg
            for idx, t_s in enumerate(onset_times):
                t_start = float(t_s)
                bar, beat_pos, micro = grid.map_time(t_start)
                onset_times_sec.append(t_start)
                events.append(
                    RhythmicEvent(
                        bar=bar,
                        beat_pos=beat_pos,
                        microtiming_ratio=micro,
                        duration_beats=0.5,
                        velocity=84,
                        accent_weight=0.7 if abs(beat_pos - 1.0) < 0.08 else 0.45,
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
                "events": events,
                "overall_raw": overall_raw,
            }
        )

    return raw_stems, raw_energy_map


def extract_harmonic_grid(
    tonal_wavs: dict[str, Path],
    grid: BeatGrid,
) -> tuple[PitchClass, ScaleKind, list[ChordEvent]]:
    """Compute beat-synchronous chroma on non-drum stems to extract key, scale, and functional chords."""
    sr = 44100
    mix: np.ndarray | None = None
    for path in sorted(tonal_wavs.values()):
        if not path.is_file():
            continue
        data, file_sr = sf.read(path, dtype="float32")
        mono = np.mean(data, axis=1) if data.ndim > 1 else data
        if file_sr != sr:
            mono = librosa.resample(mono, orig_sr=file_sr, target_sr=sr)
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
    chroma = librosa.feature.chroma_cqt(y=mix, sr=sr, hop_length=hop)
    beat_frames = librosa.time_to_frames(grid.beat_times_sec, sr=sr, hop_length=hop)
    beat_frames = np.unique(np.clip(beat_frames, 0, chroma.shape[1] - 1))
    if len(beat_frames) < 2:
        sync_chroma = np.mean(chroma, axis=1, keepdims=True)
        beat_times = np.array([0.0])
    else:
        sync_chroma = librosa.util.sync(chroma, beat_frames, aggregate=np.median)
        beat_times = grid.beat_times_sec[: sync_chroma.shape[1]]

    # Global key + scale detection via weighted pitch-class profile correlation
    global_chroma = np.mean(chroma, axis=1)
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

    # Per-beat chord template matching, merged into clean chord spans
    detected_beats: list[tuple[float, int, ChordQuality, float]] = []
    for b_idx in range(sync_chroma.shape[1]):
        vec = sync_chroma[:, b_idx]
        norm = float(np.linalg.norm(vec))
        if norm < 1e-5:
            continue
        vec_u = vec / norm

        best_c_score = -1e9
        best_c_root = key_root
        best_c_q = ChordQuality.MIN if "minor" in best_scale.value else ChordQuality.MAJ
        for c_root in range(12):
            for qual, ivs in CHORD_TEMPLATES.items():
                tmpl = np.zeros(12, dtype=np.float64)
                for pos, iv in enumerate(ivs):
                    tmpl[(c_root + iv) % 12] = 1.3 if pos == 0 else 1.0
                tmpl /= np.linalg.norm(tmpl) + 1e-8
                sc = float(np.dot(vec_u, tmpl))
                # Mild bias toward diatonic roots
                if c_root in key_scale_pcs:
                    sc += 0.05
                if sc > best_c_score:
                    best_c_score = sc
                    best_c_root = c_root
                    best_c_q = qual

        # Tension metric: non-diatonicity + 7th/dim/aug/dom color + relative fifth/leading pull
        non_diatonic = 0.25 if best_c_root not in key_scale_pcs else 0.0
        quality_tension = {
            ChordQuality.MAJ: 0.15,
            ChordQuality.MIN: 0.22,
            ChordQuality.POWER: 0.20,
            ChordQuality.SUS2: 0.35,
            ChordQuality.SUS4: 0.42,
            ChordQuality.MAJ7: 0.40,
            ChordQuality.MIN7: 0.48,
            ChordQuality.DOM7: 0.72,
            ChordQuality.DIM: 0.85,
            ChordQuality.AUG: 0.88,
        }[best_c_q]
        tension = float(np.clip(quality_tension + non_diatonic, 0.0, 1.0))
        t_sec = float(beat_times[min(b_idx, len(beat_times) - 1)])
        detected_beats.append((t_sec, best_c_root, best_c_q, tension))

    if not detected_beats:
        return best_key, best_scale, []

    # Merge consecutive identical (root, quality) beats
    merged: list[tuple[float, float, int, ChordQuality, list[float]]] = []
    for i, (t_s, c_root, c_q, ten) in enumerate(detected_beats):
        t_end = (
            detected_beats[i + 1][0]
            if i + 1 < len(detected_beats)
            else t_s + (60.0 / grid.median_bpm)
        )
        if merged and merged[-1][2] == c_root and merged[-1][3] == c_q:
            prev = merged[-1]
            prev[4].append(ten)
            merged[-1] = (prev[0], t_end, prev[2], prev[3], prev[4])
        else:
            merged.append((t_s, t_end, c_root, c_q, [ten]))

    chord_events: list[ChordEvent] = []
    for t_s, t_end, c_root, c_q, tens in merged:
        bar, beat_pos, _ = grid.map_time(t_s)
        dur_beats = grid.duration_to_beats(t_s, t_end)
        # Resolve (degree 1..=7, accidental -1..=1) relative to detected key & scale
        if c_root in key_scale_pcs:
            degree = key_scale_pcs.index(c_root) + 1
            accidental = 0
        else:
            diffs = [((c_root - sc) + 6) % 12 - 6 for sc in key_scale_pcs]
            idx = int(np.argmin([abs(d) for d in diffs]))
            degree = idx + 1
            accidental = int(np.clip(diffs[idx], -1, 1))
        chord_events.append(
            ChordEvent(
                bar=bar,
                beat=beat_pos,
                duration_beats=dur_beats,
                degree=degree,
                accidental=accidental,
                quality=c_q,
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
                events=stem_dict["events"],
            )
        )

    return sorted(sections, key=lambda s: s.start_bar), sorted(stems, key=lambda s: s.id)
