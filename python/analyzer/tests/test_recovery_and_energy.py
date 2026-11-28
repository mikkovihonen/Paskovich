"""Regression tests for drum kick recovery, swing ratio, beat-grid repair, bass hygiene, and energy scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from groove_analyzer.drum_transcriber import PredictedDrumHit
import groove_analyzer.features as features_mod
from groove_analyzer.features import (
    BeatGrid,
    _absorb_bass_glitch_prefixes,
    _coalesce_bass_sustain_slices,
    _estimate_swing_ratio,
    _prune_bass_overtones,
    _split_fused_bass_notes,
    _suppress_cross_stem_bleed,
    build_beat_grid,
    extract_drum_stems_neural,
    extract_harmonic_grid,
    extract_tonal_stems,
    finalize_sections_and_stems,
)
from groove_analyzer.model_manager import DEFAULT_MODELS_DIR, verify_local_models
from groove_analyzer.models import EnergyTier, PitchClass, ScaleKind, SectionLabel, StemDomain, StemRole

SR = 44100


def _synth_kick(n_samples: int, sr: int = SR, f0: float = 58.0, amp: float = 0.55) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    pitch_drop = 2.0 * np.pi * (f0 * t + 110.0 * (1.0 - np.exp(-t / 0.015)) * 0.015)
    env = np.minimum(1.0, t / 0.002) * np.exp(-t / 0.065)
    return (amp * env * np.sin(pitch_drop)).astype(np.float32)


def _synth_snare(n_samples: int, sr: int = SR, amp: float = 0.55) -> np.ndarray:
    rng = np.random.default_rng(7)
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    noise = rng.standard_normal(n_samples).astype(np.float32)
    env = np.minimum(1.0, t / 0.001) * np.exp(-t / 0.08)
    tone = np.sin(2.0 * np.pi * 210.0 * t).astype(np.float32)
    # Remove sub-130 Hz content from pure snare so it has zero sub-bass kick signature
    return (amp * env * (0.75 * noise + 0.25 * tone)).astype(np.float32)


def _synth_bass_note(n_samples: int, sr: int, hz: float, amp: float = 0.42) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    env = np.minimum(1.0, t / 0.004) * np.exp(-t / max(0.25, n_samples / sr))
    sig = 0.72 * np.sin(2.0 * np.pi * hz * t) + 0.28 * np.sin(2.0 * np.pi * 2.0 * hz * t)
    return (amp * env * sig).astype(np.float32)


def _make_uniform_grid(bpm: float = 120.0, n_bars: int = 4) -> BeatGrid:
    dt = 60.0 / bpm
    beats = np.arange(0.0, (n_bars * 4 + 1) * dt, dt, dtype=np.float64)
    return BeatGrid(
        beats=beats,
        downbeats=beats[::4],
        bar_starts=beats[::4],
        time_sig=(4, 4),
        median_bpm=bpm,
        tempo_stability=1.0,
        total_bars=n_bars,
        beat_times_sec=beats,
    )


def test_extract_drum_stems_neural_recovers_masked_kicks_and_ignores_snare_only_rock(
    tmp_path: Path,
) -> None:
    dur = 4.2
    n_tot = int(dur * SR)
    grid = _make_uniform_grid(bpm=120.0, n_bars=2)
    spans = [("verse_1", 0.0, dur)]

    # 1. Four-on-the-floor dance fixture: kicks on beats 1,2,3,4 @ 0.5s; loud snares on 2,4 (1.0, 2.0, 3.0)
    kick_wav = np.zeros(n_tot, dtype=np.float32)
    snare_wav = np.zeros(n_tot, dtype=np.float32)
    k_hit = _synth_kick(int(0.18 * SR))
    s_hit = _synth_snare(int(0.16 * SR))
    for beat_i in range(8):
        idx = int(beat_i * 0.5 * SR)
        if idx + len(k_hit) < n_tot:
            kick_wav[idx : idx + len(k_hit)] += k_hit
        if beat_i % 2 == 1 and idx + len(s_hit) < n_tot:
            snare_wav[idx : idx + len(s_hit)] += s_hit
    mix_wav = kick_wav + snare_wav

    k_path = tmp_path / "kick.wav"
    s_path = tmp_path / "snare.wav"
    m_path = tmp_path / "drums_mix.wav"
    sf.write(k_path, kick_wav, SR, subtype="FLOAT")
    sf.write(s_path, snare_wav, SR, subtype="FLOAT")
    sf.write(m_path, mix_wav, SR, subtype="FLOAT")

    # Neural transcriber only caught downbeat/3 kicks (0.0, 1.0, 2.0, 3.0) and missed 0.5, 1.5, 2.5, 3.5
    neural_dance = {
        "drum_kick": [
            PredictedDrumHit("drum_kick", t_s, 110, 0.15, 0.90, 0.1)
            for t_s in (0.0, 1.0, 2.0, 3.0)
        ],
        "drum_snare": [
            PredictedDrumHit("drum_snare", t_s, 112, 0.14, 0.92, 0.1)
            for t_s in (0.5, 1.5, 2.5, 3.5)
        ],
    }
    stems_dance, _ = extract_drum_stems_neural(
        neural_dance, m_path, {"kick": k_path, "snare": s_path}, grid, spans
    )
    kick_st = next(s for s in stems_dance if s["id"] == "kick_1")
    kick_beats = sorted((ev.bar - 1) * 4 + (ev.beat_pos - 1.0 + ev.microtiming_ratio) for ev in kick_st["events"])
    assert any(abs(b - 1.0) <= 0.12 for b in kick_beats), f"beat 2 kick missed: {kick_beats}"
    assert any(abs(b - 3.0) <= 0.12 for b in kick_beats), f"beat 4 kick missed: {kick_beats}"
    assert len(kick_beats) >= 7, f"expected recovered 4-on-the-floor kicks, got {kick_beats}"

    # 2. Rock groove: kicks only on beats 1,3; snares-only on beats 2,4 (zero kick energy on 2,4)
    rock_kick = np.zeros(n_tot, dtype=np.float32)
    for beat_i in (0, 2, 4, 6):
        idx = int(beat_i * 0.5 * SR)
        rock_kick[idx : idx + len(k_hit)] += k_hit
    rock_mix = rock_kick + snare_wav
    rk_path = tmp_path / "rock_kick.wav"
    rm_path = tmp_path / "rock_mix.wav"
    sf.write(rk_path, rock_kick, SR, subtype="FLOAT")
    sf.write(rm_path, rock_mix, SR, subtype="FLOAT")

    stems_rock, _ = extract_drum_stems_neural(
        neural_dance, rm_path, {"kick": rk_path, "snare": s_path}, grid, spans
    )
    rock_kick_st = next(s for s in stems_rock if s["id"] == "kick_1")
    assert len(rock_kick_st["events"]) == 4, (
        f"rock snare backbeats must NOT create false kicks: {rock_kick_st['events']}"
    )


def test_extract_drum_stems_neural_preserves_confident_hit_when_substem_silent(tmp_path: Path) -> None:
    dur = 2.0
    n_tot = int(dur * SR)
    grid = _make_uniform_grid(bpm=120.0, n_bars=1)
    mix = np.zeros(n_tot, dtype=np.float32)
    clap_burst = _synth_snare(int(0.12 * SR), amp=0.5)
    idx = int(0.5 * SR)
    mix[idx : idx + len(clap_burst)] += clap_burst
    silent_snare = np.zeros(n_tot, dtype=np.float32)

    m_path = tmp_path / "mix.wav"
    s_path = tmp_path / "snare.wav"
    sf.write(m_path, mix, SR, subtype="FLOAT")
    sf.write(s_path, silent_snare, SR, subtype="FLOAT")

    stems, _ = extract_drum_stems_neural(
        {"drum_clap": [PredictedDrumHit("drum_clap", 0.5, 114, 0.12, 0.86, 0.1)]},
        m_path,
        {"snare": s_path},
        grid,
        [("verse_1", 0.0, dur)],
    )
    clap_st = next((s for s in stems if s["id"] == "clap_1"), None)
    assert clap_st is not None and len(clap_st["events"]) == 1


def test_estimate_swing_ratio_ignores_straight_16th_pickups() -> None:
    grid = _make_uniform_grid(bpm=120.0, n_bars=4)
    # Four-on-the-floor kick + 3.75 and 4.75 straight 16th-note pickups across 4 bars
    onsets: list[float] = []
    for bar in range(4):
        base = bar * 2.0
        onsets.extend([base + 0.0, base + 0.5, base + 1.0, base + 1.375, base + 1.5, base + 1.875])
    ratio = _estimate_swing_ratio(onsets, grid)
    assert ratio == 0.5, f"straight 16th pickups caused false swing_ratio={ratio}"


def test_build_beat_grid_splits_missed_downbeat_realigns_3_5_slip_and_rejects_2bar_glitch() -> None:
    # (a) Missed middle downbeat: beats [0, 0.5, ..., 3.5, 4.0] with downbeats [0.0, 4.0] + normal bars [4.0, 6.0, 8.0]
    beats_a = np.arange(0.0, 8.5, 0.5)
    downs_a = np.array([0.0, 4.0, 6.0, 8.0])
    grid_a, _ = build_beat_grid(beats_a, downs_a, 8.5)
    assert len(grid_a.beats) >= 16, f"missed downbeat dropped beats: len={len(grid_a.beats)}"
    assert len(grid_a.bar_starts) >= 4
    assert np.allclose(np.diff(grid_a.bar_starts[:4]), 2.0, atol=0.05)

    # (b) 3+5 downbeat slip in middle of 4-bar track: [0.0, 2.0, 3.5, 6.0, 8.0]
    beats_b = np.arange(0.0, 8.5, 0.5)
    downs_b = np.array([0.0, 2.0, 3.5, 6.0, 8.0])
    grid_b, _ = build_beat_grid(beats_b, downs_b, 8.5)
    assert grid_b.bar_bpbs is not None and all(b == 4 for b in grid_b.bar_bpbs[:4]), (
        f"3+5 slip should realign to 4+4: {grid_b.bar_bpbs}"
    )

    # (c) 2-bar DBN 3/4 glitch amidst 8 bars of 4/4 -> must stay steady 4/4
    beats_c = np.arange(0.0, 16.5, 0.5)
    # Bars 1-2: 4 beats each, bars 3-4: 3 beats each (2-bar glitch), bars 5-8: 4 beats each
    downs_c = np.array([0.0, 2.0, 4.0, 5.5, 7.0, 9.0, 11.0, 13.0, 15.0])
    grid_c, tp_c = build_beat_grid(beats_c, downs_c, 16.5)
    assert all(tp.time_sig == (4, 4) for tp in tp_c), f"2-bar glitch triggered meter switch: {tp_c}"


def test_bass_hygiene_passes_repeated_overtones_split_glitch_bleed_and_backtrack(tmp_path: Path) -> None:
    manifest = verify_local_models(DEFAULT_MODELS_DIR)
    from basic_pitch.inference import Model as BPModel

    bp_model = BPModel(manifest["basic_pitch"]["onnx"])

    # 1. Repeated 8th-note legato E1 bass line (t=0.5, 0.75, 1.0, 1.25) survives extract_tonal_stems
    dur = 3.0
    n_tot = int(dur * SR)
    rep_bass = np.zeros(n_tot, dtype=np.float32)
    for t_s in (0.50, 0.75, 1.00, 1.25):
        i0 = int(t_s * SR)
        nl = int(0.24 * SR)
        rep_bass[i0 : i0 + nl] += _synth_bass_note(nl, SR, 41.2034, amp=0.45)  # E1 (MIDI 28)
    rep_wav = tmp_path / "rep_bass.wav"
    sf.write(rep_wav, rep_bass, SR, subtype="FLOAT")
    grid_rep = _make_uniform_grid(bpm=120.0, n_bars=2)
    stems_rep, _ = extract_tonal_stems(
        {"bass": rep_wav}, grid_rep, [("verse_1", 0.0, dur)], bp_model
    )
    rep_st = next(s for s in stems_rep if s["id"] == "bass_1")
    assert len(rep_st["events"]) >= 4, (
        f"repeated legato same-pitch bass notes collapsed: {len(rep_st['events'])}"
    )

    # 2. _prune_bass_overtones keeps delayed upper-octave attack inside lower note's release
    notes_ov = [
        (0.0, 0.45, 36, 0.85, 0),
        (0.25, 0.45, 48, 0.65, 0),  # 250 ms after fundamental onset -> real octave jump
        (0.01, 0.40, 48, 0.40, 0),  # 10 ms simultaneous weaker overtone -> must drop
    ]
    pruned = _prune_bass_overtones(notes_ov)
    assert any(abs(n[0] - 0.25) < 1e-4 and n[2] == 48 for n in pruned)
    assert not any(abs(n[0] - 0.01) < 1e-4 and n[2] == 48 for n in pruned)

    # 3. _split_fused_bass_notes splits long (~1.5 beat) hold with internal octave jump in FCPE
    ts_fcpe = np.arange(0.0, 1.2, 0.01)
    hz_fcpe = np.where(ts_fcpe < 0.38, 65.41, np.where(ts_fcpe < 0.68, 130.81, 65.41))
    voiced_fcpe = np.ones_like(ts_fcpe, dtype=bool)
    fused = [(0.10, 0.90, 36, 0.85, 0)]
    split_res = _split_fused_bass_notes(
        fused, np.zeros(int(1.2 * SR), dtype=np.float32), SR, ts_fcpe, hz_fcpe, voiced_fcpe, 0.50
    )
    assert len(split_res) >= 3, f"expected 3 split pulses C2->C3->C2, got {split_res}"

    # 4. _absorb_bass_glitch_prefixes merges beat-aligned pitch-bend bleed glitch into following real note
    glitched = [
        (0.50, 0.57, 41, 0.45, -45),  # 70 ms glitch on beat 2, pb=-45c, 1 st away
        (0.58, 0.95, 40, 0.85, 0),    # real bass note landing late
    ]
    absorbed = _absorb_bass_glitch_prefixes(glitched, beat_dur_sec=0.50)
    assert len(absorbed) == 1
    assert abs(absorbed[0][0] - 0.50) < 1e-6 and absorbed[0][2] == 40 and absorbed[0][4] == 0

    # 5. _suppress_cross_stem_bleed preserves bass even when louder piano plays same pitch
    bass_sig = _synth_bass_note(int(0.5 * SR), SR, 130.81, amp=0.18)
    piano_sig = _synth_bass_note(int(0.5 * SR), SR, 130.81, amp=0.90)
    suppressed = _suppress_cross_stem_bleed(
        {
            "bass": (bass_sig, [(0.05, 0.45, 48, 0.6, 0)], True),
            "piano": (piano_sig, [(0.05, 0.45, 48, 0.9, 0)], True),
        },
        SR,
    )
    assert len(suppressed["bass"]) == 1, "doubled piano/guitar must not delete active bass note"

    # 6. Eroded beat 2/4 bass attack recovers back onto the beat via low_end_ref_path
    eroded_bass = np.zeros(n_tot, dtype=np.float32)
    ref_mix = np.zeros(n_tot, dtype=np.float32)
    for idx_b, t_b in enumerate((0.50, 1.00, 1.50, 2.00)):
        i0 = int(t_b * SR)
        nl = int(0.40 * SR)
        note_w = _synth_bass_note(nl, SR, 55.0, amp=0.48)  # A1
        ref_mix[i0 : i0 + nl] += note_w
        if idx_b % 2 == 1:
            # Wipe first 75 ms of beat 2/4 bass attack in separated stem (simulates htdemucs_ft drum erosion)
            er_w = note_w.copy()
            er_w[: int(0.075 * SR)] *= 0.02
            eroded_bass[i0 : i0 + nl] += er_w
        else:
            eroded_bass[i0 : i0 + nl] += note_w
    er_wav = tmp_path / "eroded_bass.wav"
    ref_wav = tmp_path / "low_ref.wav"
    sf.write(er_wav, eroded_bass, SR, subtype="FLOAT")
    sf.write(ref_wav, ref_mix, SR, subtype="FLOAT")
    stems_er, _ = extract_tonal_stems(
        {"bass": er_wav},
        grid_rep,
        [("verse_1", 0.0, dur)],
        bp_model,
        low_end_ref_path=ref_wav,
    )
    er_st = next(s for s in stems_er if s["id"] == "bass_1")
    er_times = sorted(
        ((ev.bar - 1) * 4 + (ev.beat_pos - 1.0 + ev.microtiming_ratio)) * 0.5
        for ev in er_st["events"]
    )
    assert any(abs(t - 1.00) <= 0.030 for t in er_times), f"eroded beat 2/4 t=1.00 missed: {er_times}"


def test_finalize_sections_and_stems_scores_prominent_kick_and_chorus_high_outro_low() -> None:
    sections_in = [
        ("chorus_1", SectionLabel.CHORUS, 1, 5),
        ("outro_1", SectionLabel.OUTRO, 5, 9),
    ]
    raw_stems = [
        {
            "id": "kick_1",
            "role": StemRole.DRUM_KICK,
            "domain": StemDomain.PERCUSSIVE,
            "register_low": 36,
            "register_high": 36,
            "events": [],
            "overall_raw": (0.22, 2.0, 1.5),
        },
        {
            "id": "bass_1",
            "role": StemRole.BASS,
            "domain": StemDomain.TONAL,
            "register_low": 33,
            "register_high": 45,
            "events": [],
            "overall_raw": (0.20, 2.2, 1.8),
        },
        {
            "id": "vocals_1",
            "role": StemRole.VOCAL_MELODY,
            "domain": StemDomain.TONAL,
            "register_low": 60,
            "register_high": 74,
            "events": [],
            "overall_raw": (0.24, 3.0, 2.5),
        },
        {
            "id": "keys_1",
            "role": StemRole.HARMONY_KEYS,
            "domain": StemDomain.TONAL,
            "register_low": 52,
            "register_high": 72,
            "events": [],
            "overall_raw": (0.16, 1.8, 1.6),
        },
    ]
    raw_energy_map = {
        "kick_1": {"chorus_1": (0.25, 2.0, 1.8), "outro_1": (0.0, 0.0, 0.0)},
        "bass_1": {"chorus_1": (0.23, 2.5, 2.0), "outro_1": (0.02, 0.2, 0.2)},
        "vocals_1": {"chorus_1": (0.26, 3.5, 3.0), "outro_1": (0.0, 0.0, 0.0)},
        "keys_1": {"chorus_1": (0.18, 2.0, 1.8), "outro_1": (0.03, 0.3, 0.3)},
    }
    # Add 10 sparse / near-zero percussive & background stems (as real 14-stem kit extracts produce)
    for idx in range(10):
        sid = f"sparse_{idx}"
        raw_stems.append(
            {
                "id": sid,
                "role": StemRole.DRUM_PERC if idx < 8 else StemRole.OTHER,
                "domain": StemDomain.PERCUSSIVE if idx < 8 else StemDomain.TONAL,
                "register_low": 42,
                "register_high": 42,
                "events": [],
                "overall_raw": (0.01, 0.1, 12.0 if idx == 0 else 0.2),  # idx=0 simulates bright hi-hat flux!
            }
        )
        raw_energy_map[sid] = {
            "chorus_1": (0.01, 0.1, 14.0 if idx == 0 else 0.2),
            "outro_1": (0.0, 0.0, 0.0),
        }

    secs, stems = finalize_sections_and_stems(raw_stems, raw_energy_map, sections_in)
    chorus = next(s for s in secs if s.id == "chorus_1")
    outro = next(s for s in secs if s.id == "outro_1")
    kick = next(s for s in stems if s.id == "kick_1")

    assert kick.energy_tier in (EnergyTier.HIGH, EnergyTier.PEAK), (
        f"prominent driving kick crushed to {kick.energy_tier} ({kick.overall_energy})"
    )
    assert chorus.energy_score >= 0.60 and chorus.energy_tier in (EnergyTier.HIGH, EnergyTier.PEAK), (
        f"chorus diluted to {chorus.energy_tier} ({chorus.energy_score})"
    )
    assert outro.energy_score < 0.30 and outro.energy_tier == EnergyTier.LOW, (
        f"quiet outro should be Low (<0.30), got {outro.energy_tier} ({outro.energy_score})"
    )


def _synth_triad_progression(
    chords: list[tuple[tuple[int, ...], int]],
    beat_dur: float = 0.5,
    sr: int = SR,
) -> tuple[np.ndarray, np.ndarray, BeatGrid, float]:
    n_bars = len(chords)
    dur = n_bars * 4 * beat_dur + 0.5
    n_tot = int(dur * sr)
    treble = np.zeros(n_tot, dtype=np.float32)
    bass = np.zeros(n_tot, dtype=np.float32)
    for bar_idx, (treble_midis, bass_midi) in enumerate(chords):
        t0 = bar_idx * 4 * beat_dur
        i0 = int(t0 * sr)
        nl = int((4 * beat_dur - 0.04) * sr)
        for m in treble_midis:
            hz = 440.0 * (2.0 ** ((m - 69) / 12.0))
            t = np.arange(nl, dtype=np.float32) / float(sr)
            env = np.minimum(1.0, t / 0.006) * np.exp(-t / 1.4)
            treble[i0 : i0 + nl] += (0.18 * env * (0.8 * np.sin(2.0 * np.pi * hz * t) + 0.2 * np.sin(4.0 * np.pi * hz * t))).astype(np.float32)
        b_hz = 440.0 * (2.0 ** ((bass_midi - 69) / 12.0))
        bass[i0 : i0 + nl] += _synth_bass_note(nl, sr, b_hz, amp=0.42)
    grid = _make_uniform_grid(bpm=60.0 / beat_dur, n_bars=n_bars)
    return treble, bass, grid, dur


def test_extract_harmonic_grid_disambiguates_c_minor_vs_bb_mixolydian(tmp_path: Path) -> None:
    # (a) C minor progression with heavy Bb and Ab chords: Cm -> Bb -> Ab -> Bb (2 cycles)
    cm_prog = [
        ((60, 63, 67), 36),  # Cm (C bass)
        ((58, 62, 65), 34),  # Bb (Bb bass)
        ((56, 60, 63), 32),  # Ab (Ab bass)
        ((58, 62, 65), 34),  # Bb (Bb bass)
    ] * 2
    tr_a, ba_a, grid_a, _ = _synth_triad_progression(cm_prog)
    tr_a_p = tmp_path / "cm_other.wav"
    ba_a_p = tmp_path / "cm_bass.wav"
    sf.write(tr_a_p, tr_a, SR, subtype="FLOAT")
    sf.write(ba_a_p, ba_a, SR, subtype="FLOAT")
    k_a, s_a, _ = extract_harmonic_grid({"bass": ba_a_p, "other": tr_a_p}, grid_a)
    assert k_a == PitchClass.C and s_a == ScaleKind.MINOR, f"C minor flipped to {k_a} {s_a}"

    # (b) Genuine Bb Mixolydian vamp anchored on Bb bass: Bb -> Ab -> Eb -> Bb (2 cycles)
    bb_mix_prog = [
        ((58, 62, 65), 34),  # Bb (Bb bass)
        ((56, 60, 63), 32),  # Ab (Ab bass)
        ((63, 67, 70), 39),  # Eb (Eb bass)
        ((58, 62, 65), 34),  # Bb (Bb bass)
    ] * 2
    tr_b, ba_b, grid_b, _ = _synth_triad_progression(bb_mix_prog)
    tr_b_p = tmp_path / "mix_other.wav"
    ba_b_p = tmp_path / "mix_bass.wav"
    sf.write(tr_b_p, tr_b, SR, subtype="FLOAT")
    sf.write(ba_b_p, ba_b, SR, subtype="FLOAT")
    k_b, s_b, _ = extract_harmonic_grid({"bass": ba_b_p, "other": tr_b_p}, grid_b)
    assert k_b == PitchClass.A_SHARP and s_b == ScaleKind.MIXOLYDIAN, (
        f"Bb Mixolydian vamp misclassified as {k_b} {s_b}"
    )


def test_bass_slivers_monophonic_collapse_and_octave_bleed_prefixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Octave-offset & low-confidence +-45c glitch prefix absorption
    octave_bleed = [
        (0.50, 0.565, 48, 0.42, -45),  # 65 ms octave-above (+12 st) bleed prefix
        (0.575, 0.95, 36, 0.85, 0),    # real C2 note
        (1.00, 1.060, 55, 0.25, 45),   # 60 ms low-confidence (<0.35) non-adjacent bleed prefix
        (1.070, 1.45, 38, 0.82, 0),    # real D2 note
    ]
    abs_res = _absorb_bass_glitch_prefixes(octave_bleed, beat_dur_sec=0.50)
    assert len(abs_res) == 2, f"expected 2 notes after bleed absorption, got {abs_res}"
    assert abs(abs_res[0][0] - 0.50) < 1e-6 and abs_res[0][2] == 36 and abs_res[0][4] == 0
    assert abs(abs_res[1][0] - 1.00) < 1e-6 and abs_res[1][2] == 38 and abs_res[1][4] == 0

    # 2. Micro-sliver same-pitch re-merge vs preserving genuine 16th-note repeats
    mono_dummy = np.zeros(int(3.5 * SR), dtype=np.float32)
    # Build two real 16th-note bursts at 2.00 and 2.125 so _bass_has_reattack_at sees reattack at 2.125
    for t_s in (0.50, 2.00, 2.125):
        i0 = int(t_s * SR)
        nl = int((0.40 if t_s < 1.0 else 0.115) * SR)
        mono_dummy[i0 : i0 + nl] += _synth_bass_note(nl, SR, 65.41, amp=0.5)
    # Also place sharp attack spike right at 0.56 inside sustain so _bass_has_reattack_at would normally fire,
    # proving sliver rule (< min(0.080, 0.15*beat_dur)) merges 0.50..0.555 with 0.565..0.90 anyway
    raw_slivers = [
        (0.50, 0.555, 36, 0.55, 0),   # 55 ms micro-sliver (< 75 ms at 120 BPM)
        (0.565, 0.90, 36, 0.85, 0),   # real sustain immediately following (gap 10 ms)
        (2.00, 2.115, 36, 0.82, 0),   # real 16th note (115 ms >= 75 ms)
        (2.125, 2.240, 36, 0.84, 0),  # real repeated 16th note (gap 10 ms)
    ]
    coalesced = _coalesce_bass_sustain_slices(raw_slivers, mono_dummy, SR, beat_dur_sec=0.50)
    assert len(coalesced) == 3, f"expected sliver merged and 16ths preserved, got {coalesced}"
    assert abs(coalesced[0][0] - 0.50) < 1e-6 and abs(coalesced[0][1] - 0.90) < 1e-6
    assert abs(coalesced[1][0] - 2.00) < 1e-6 and abs(coalesced[2][0] - 2.125) < 1e-6

    # 3. End-to-end extract_tonal_stems guarantees zero voice_index > 0 and monophonic collapse within 0.14*beat
    dur = 3.0
    audio = np.zeros(int(dur * SR), dtype=np.float32)
    for t_s, nl_s, m in ((0.50, 0.42, 36), (1.00, 0.40, 38), (2.00, 0.115, 36), (2.125, 0.115, 36)):
        i0 = int(t_s * SR)
        nl = int(nl_s * SR)
        audio[i0 : i0 + nl] += _synth_bass_note(nl, SR, 440.0 * (2.0 ** ((m - 69) / 12.0)), amp=0.5)
    bass_wav = tmp_path / "bass_mono_guard.wav"
    sf.write(bass_wav, audio, SR, subtype="FLOAT")
    grid = _make_uniform_grid(bpm=120.0, n_bars=2)

    fake_bp_notes = [
        (0.50, 0.545, 36, 0.45, 0),    # 45 ms sliver
        (0.560, 0.92, 36, 0.86, 0),    # within 0.14*beat (70 ms) + gap <= 25 ms
        (1.00, 1.055, 50, 0.40, -45),  # +12 st / -45c bleed prefix
        (1.065, 1.40, 38, 0.84, 0),    # real D2
        (2.00, 2.115, 36, 0.80, 0),    # genuine 16th hit #1
        (2.125, 2.240, 36, 0.82, 0),   # genuine 16th hit #2 (at 0.25 beat later)
    ]
    monkeypatch.setattr(features_mod, "_transcribe_bp_exact", lambda *_a, **_kw: list(fake_bp_notes))
    monkeypatch.setattr(
        features_mod,
        "_refine_monophonic_with_fcpe",
        lambda evs, *_a, **_kw: (evs, np.array([], dtype=np.float64), np.array([], dtype=np.float64), np.array([], dtype=bool)),
    )
    stems, _ = extract_tonal_stems({"bass": bass_wav}, grid, [("verse_1", 0.0, dur)], bp_model=object())
    bass_st = next(s for s in stems if s["id"] == "bass_1")
    assert all(ev.voice_index == 0 for ev in bass_st["events"]), f"bass emitted voice_index > 0: {bass_st['events']}"
    assert len(bass_st["events"]) == 4, f"expected 4 clean monophonic bass notes, got {len(bass_st['events'])}: {bass_st['events']}"


def test_finalize_sections_and_stems_choruses_reach_peak_with_clear_contrast() -> None:
    sections_in = [
        ("intro_1", SectionLabel.INTRO, 1, 5),
        ("verse_1", SectionLabel.VERSE, 5, 13),
        ("chorus_1", SectionLabel.CHORUS, 13, 21),
        ("outro_1", SectionLabel.OUTRO, 21, 25),
    ]
    raw_stems = [
        {"id": "kick_1", "role": StemRole.DRUM_KICK, "domain": StemDomain.PERCUSSIVE, "register_low": 36, "register_high": 36, "events": [], "overall_raw": (0.20, 2.0, 1.8)},
        {"id": "bass_1", "role": StemRole.BASS, "domain": StemDomain.TONAL, "register_low": 33, "register_high": 45, "events": [], "overall_raw": (0.18, 2.5, 1.9)},
        {"id": "vocals_1", "role": StemRole.VOCAL_MELODY, "domain": StemDomain.TONAL, "register_low": 60, "register_high": 74, "events": [], "overall_raw": (0.24, 3.0, 2.6)},
        {"id": "keys_1", "role": StemRole.HARMONY_KEYS, "domain": StemDomain.TONAL, "register_low": 52, "register_high": 72, "events": [], "overall_raw": (0.12, 1.9, 1.6)},
        {"id": "guitar_1", "role": StemRole.HARMONY_GUITAR, "domain": StemDomain.TONAL, "register_low": 50, "register_high": 70, "events": [], "overall_raw": (0.10, 2.1, 1.8)},
    ]
    raw_energy_map = {
        "kick_1": {"intro_1": (0.15, 1.5, 1.2), "verse_1": (0.19, 1.9, 1.7), "chorus_1": (0.23, 2.2, 2.0), "outro_1": (0.0, 0.0, 0.0)},
        "bass_1": {"intro_1": (0.14, 1.6, 1.2), "verse_1": (0.16, 2.1, 1.6), "chorus_1": (0.21, 2.8, 2.2), "outro_1": (0.02, 0.2, 0.2)},
        "vocals_1": {"intro_1": (0.0, 0.0, 0.0), "verse_1": (0.18, 2.2, 1.9), "chorus_1": (0.27, 3.4, 2.9), "outro_1": (0.0, 0.0, 0.0)},
        "keys_1": {"intro_1": (0.08, 1.0, 0.9), "verse_1": (0.09, 1.2, 1.1), "chorus_1": (0.14, 2.2, 1.9), "outro_1": (0.02, 0.2, 0.2)},
        "guitar_1": {"intro_1": (0.0, 0.0, 0.0), "verse_1": (0.07, 1.3, 1.1), "chorus_1": (0.13, 2.4, 2.1), "outro_1": (0.0, 0.0, 0.0)},
    }
    secs, _ = finalize_sections_and_stems(raw_stems, raw_energy_map, sections_in)
    by_id = {s.id: s for s in secs}
    assert by_id["chorus_1"].energy_score >= 0.85 and by_id["chorus_1"].energy_tier == EnergyTier.PEAK, (
        f"peak chorus failed to reach Peak (>=0.85): {by_id['chorus_1']}"
    )
    assert by_id["verse_1"].energy_score < 0.82 and by_id["verse_1"].energy_tier in (EnergyTier.MID, EnergyTier.HIGH), (
        f"verse bled into Peak: {by_id['verse_1']}"
    )
    assert by_id["chorus_1"].energy_score - by_id["verse_1"].energy_score >= 0.14
    assert by_id["intro_1"].energy_score < by_id["verse_1"].energy_score
    assert by_id["outro_1"].energy_tier == EnergyTier.LOW and by_id["outro_1"].energy_score < 0.30


def test_bass_prefix_guard_preserves_pickup_16th_and_blocks_chaining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 120 BPM -> beat_dur = 0.50s, bar 1 beat 4.75 = 1.875s, beat 4.915 = 1.9575s,
    # bar 2 beat 1.0 = 2.000s, bar 2 beat 1.05 = 2.025s.
    dur = 3.5
    grid = _make_uniform_grid(bpm=120.0, n_bars=2)

    def _run_bass_case(
        wav_name: str,
        fake_notes: list[tuple[float, float, int, float, object]],
        downbeat_t: float,
    ) -> list:
        audio = np.zeros(int(dur * SR), dtype=np.float32)
        # Sharp attack on 4.75 (octave up = C3) and bar 2 downbeat (C2)
        i_up = int(1.875 * SR)
        nl_up = int(0.10 * SR)
        audio[i_up : i_up + nl_up] += _synth_bass_note(nl_up, SR, 130.81, amp=0.40)
        i_dn = int(downbeat_t * SR)
        nl_dn = int(0.45 * SR)
        audio[i_dn : i_dn + nl_dn] += _synth_bass_note(nl_dn, SR, 65.41, amp=0.55)
        wav_p = tmp_path / wav_name
        sf.write(wav_p, audio, SR, subtype="FLOAT")
        monkeypatch.setattr(features_mod, "_transcribe_bp_exact", lambda *_a, **_kw: list(fake_notes))
        monkeypatch.setattr(
            features_mod,
            "_refine_monophonic_with_fcpe",
            lambda evs, *_a, **_kw: (
                evs,
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                np.array([], dtype=bool),
            ),
        )
        stems, _ = extract_tonal_stems({"bass": wav_p}, grid, [("verse_1", 0.0, dur)], bp_model=object())
        return next(s for s in stems if s["id"] == "bass_1")["events"]

    # Case 1: 4.75 upper-octave 16th (dur=0.20 beats=0.10s, pb=50c, conf=0.52) followed by 1.0 downbeat
    evs_a = _run_bass_case(
        "pickup_vs_downbeat.wav",
        [
            (1.875, 1.975, 48, 0.52, 50),
            (2.000, 2.450, 36, 0.85, 0),
        ],
        downbeat_t=2.000,
    )
    assert len(evs_a) == 2, f"4.75 16th pickup merged into downbeat: {evs_a}"
    assert evs_a[0].bar == 1 and abs(evs_a[0].beat_pos + evs_a[0].microtiming_ratio - 4.75) < 0.05
    assert evs_a[1].bar == 2 and abs(evs_a[1].beat_pos + evs_a[1].microtiming_ratio - 1.0) < 0.03

    # Case 2: 4.75 16th followed by early 4.915 +45c glitch and 1.05 downbeat -> absorbs glitch into 1.0 without touching 4.75
    evs_b = _run_bass_case(
        "pickup_glitch_chain_guard.wav",
        [
            (1.875, 1.975, 48, 0.52, 50),   # 4.75 16th pickup
            (1.9575, 1.995, 37, 0.28, 45),  # 4.915 +45c transient glitch
            (2.025, 2.450, 36, 0.86, 0),    # 1.05 downbeat (beat 5.05)
        ],
        downbeat_t=2.025,
    )
    assert len(evs_b) == 2, f"glitch chained 4.75 into downbeat or failed to absorb: {evs_b}"
    assert evs_b[0].bar == 1 and abs(evs_b[0].beat_pos + evs_b[0].microtiming_ratio - 4.75) < 0.05
    assert evs_b[1].bar == 2 and abs(evs_b[1].beat_pos - 1.0) < 0.03
    assert evs_b[1].bar == 2 and (evs_b[1].beat_pos + evs_b[1].microtiming_ratio) >= 1.0 - 0.01

    # Case 2b: Same sequence when glitch has conf >= 0.35 (0.42): handled by monophonic collapse without backward drag
    evs_c = _run_bass_case(
        "pickup_glitch_highconf_guard.wav",
        [
            (1.875, 1.975, 48, 0.52, 50),   # 4.75 16th pickup
            (1.9575, 1.995, 37, 0.42, 45),  # 4.915 +45c glitch (conf >= 0.35)
            (2.025, 2.450, 36, 0.86, 0),    # 1.05 downbeat (beat 5.05)
        ],
        downbeat_t=2.025,
    )
    assert len(evs_c) == 2, f"high-conf glitch chained 4.75 or survived: {evs_c}"
    assert evs_c[0].bar == 1 and abs(evs_c[0].beat_pos + evs_c[0].microtiming_ratio - 4.75) < 0.05
    assert evs_c[1].bar == 2 and (evs_c[1].beat_pos + evs_c[1].microtiming_ratio) >= 1.0 - 0.01
