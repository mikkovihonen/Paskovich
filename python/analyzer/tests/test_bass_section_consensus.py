"""Deterministic unit tests for two-pass bar- and section-aware bass consensus refinement."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import groove_analyzer.features as features_mod
from groove_analyzer.features import (
    BeatGrid,
    _refine_bass_with_section_consensus,
    extract_tonal_stems,
)
from groove_analyzer.models import SectionLabel

SR = 44100


def _midi_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _synth_bass_tone(
    n_samples: int,
    midi: int,
    *,
    amp: float = 0.45,
    f0_weight: float = 0.72,
    h2_weight: float = 0.28,
    sr: int = SR,
) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    hz = _midi_hz(midi)
    env = np.minimum(1.0, t / 0.004) * np.exp(-t / max(0.25, n_samples / float(sr)))
    sig = f0_weight * np.sin(2.0 * np.pi * hz * t) + h2_weight * np.sin(2.0 * np.pi * 2.0 * hz * t)
    return (amp * env * sig).astype(np.float32)


def _make_grid(bpm: float = 120.0, n_bars: int = 8) -> BeatGrid:
    dt = 60.0 / bpm
    beats = np.arange(0.0, (n_bars * 4 + 2) * dt, dt, dtype=np.float64)
    downbeats = beats[::4]
    return BeatGrid(
        beats=beats,
        downbeats=downbeats,
        bar_starts=downbeats,
        time_sig=(4, 4),
        median_bpm=bpm,
        tempo_stability=1.0,
        total_bars=n_bars,
        beat_times_sec=beats,
    )


def _render_notes(
    dur: float,
    spec: list[tuple[float, float, int, float, float]],
    *,
    f0_weight: float = 0.72,
    h2_weight: float = 0.28,
) -> np.ndarray:
    audio = np.zeros(int(dur * SR), dtype=np.float32)
    for t0, t1, midi, audio_amp, _ in spec:
        i0 = max(0, int(round(t0 * SR)))
        i1 = min(len(audio), int(round(t1 * SR)))
        if i1 > i0:
            audio[i0:i1] += _synth_bass_tone(
                i1 - i0, midi, amp=audio_amp, f0_weight=f0_weight, h2_weight=h2_weight
            )
    return audio


def _make_bp_activations(
    dur: float,
    pulses: list[tuple[float, int, float, float]],
    midi_offset: int = 21,
) -> dict[str, object]:
    hop_s = 256.0 / 22050.0
    times_s = np.arange(0.0, dur + hop_s, hop_s, dtype=np.float64)
    n_frames = len(times_s)
    onsets = np.zeros((n_frames, 88), dtype=np.float32)
    frames = np.zeros((n_frames, 88), dtype=np.float32)
    for t_p, midi, on_v, fr_v in pulses:
        idx = int(round(t_p / hop_s))
        c = midi - midi_offset
        if 0 <= c < 88:
            for k in range(max(0, idx - 1), min(n_frames, idx + 2)):
                onsets[k, c] = max(float(onsets[k, c]), on_v)
            for k in range(max(0, idx), min(n_frames, idx + 8)):
                frames[k, c] = max(float(frames[k, c]), fr_v)
    return {"onsets": onsets, "frames": frames, "times_s": times_s, "midi_offset": midi_offset}


def test_beatgrid_bar_beat_to_time_roundtrip() -> None:
    grid = _make_grid(bpm=120.0, n_bars=8)
    for bar in (1, 3, 6, 8):
        for bib in (0.0, 0.75, 1.0, 2.5, 3.25):
            t_s = grid.bar_beat_to_time(bar, bib)
            b_back, beat_pos, micro = grid.map_time(t_s)
            assert b_back == bar
            assert abs((beat_pos - 1.0 + micro) - bib) < 1e-4


def test_masked_hit_recovery_respects_chord_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 8-bar 4/4 section: Bars 1-4 C2/C3, Bars 5-8 Ab1/Ab2.
    # Bar 6 drops beat 2.0 in Pass 1 while bass_mono + relaxed BP activations contain Ab1 at Bar 6 beat 2.0.
    grid = _make_grid(bpm=120.0, n_bars=8)
    dur = 17.0
    sections = [("chorus_1", SectionLabel.CHORUS, 1, 9)]
    true_notes: list[tuple[float, float, int, float, float]] = []
    pass1_notes: list[tuple[float, float, int, float, object]] = []
    for bar in range(1, 9):
        low_m, high_m = (36, 48) if bar <= 4 else (32, 44)  # C2/C3 -> Ab1/Ab2
        for bib, pitch in ((0.0, low_m), (1.0, low_m), (2.0, high_m), (3.0, low_m)):
            t0 = grid.bar_beat_to_time(bar, bib)
            t1 = t0 + 0.38
            true_notes.append((t0, t1, pitch, 0.45, 0.0))
            if bar == 6 and abs(bib - 1.0) < 1e-6:
                continue  # Masked beat 2.0 in Bar 6
            pass1_notes.append((t0, t1, pitch, 0.80, 0))

    bass_audio = _render_notes(dur, true_notes)
    t_masked = grid.bar_beat_to_time(6, 1.0)
    bp_acts = _make_bp_activations(dur, [(t_masked, 32, 0.25, 0.28)])  # Ab1 (MIDI 32) below Pass-1 0.38 thresh

    wav_p = tmp_path / "bass_masked.wav"
    sf.write(wav_p, bass_audio, SR, subtype="FLOAT")
    monkeypatch.setattr(
        features_mod,
        "_transcribe_bp_exact",
        lambda *_a, **_kw: (list(pass1_notes), bp_acts),
    )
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

    stems, _ = extract_tonal_stems(
        {"bass": wav_p},
        grid,
        [("chorus_1", 0.0, 16.0)],
        bp_model=object(),
        snapped_sections=sections,
    )
    bass_evs = next(s for s in stems if s["id"] == "bass_1")["events"]
    bar6_beat2 = [ev for ev in bass_evs if ev.bar == 6 and abs(ev.beat_pos - 2.0) < 0.08]
    assert len(bar6_beat2) == 1, f"expected recovered Bar 6 beat 2.0 hit, got {bar6_beat2}"
    # Verify recovered note pitch is Ab1 (MIDI 32), NOT C2 (MIDI 36)
    recovered_t = grid.bar_beat_to_time(6, 1.0)
    direct_out = _refine_bass_with_section_consensus(
        pass1_notes, bass_audio, SR, grid, sections, bp_activations=bp_acts
    )
    rec = [n for n in direct_out if abs(n[0] - recovered_t) < 0.04]
    assert len(rec) == 1 and rec[0][2] == 32, f"expected Ab1 (32), got {rec}"


def test_acoustic_silence_veto_never_hallucinates_over_rest() -> None:
    grid = _make_grid(bpm=120.0, n_bars=8)
    dur = 17.0
    sections = [("chorus_1", SectionLabel.CHORUS, 1, 9)]
    audio_notes: list[tuple[float, float, int, float, float]] = []
    pass1_notes: list[tuple[float, float, int, float, object]] = []
    for bar in range(1, 9):
        for bib in (0.0, 1.0, 2.0, 3.0):
            t0 = grid.bar_beat_to_time(bar, bib)
            t1 = t0 + 0.38
            if bar == 7 and abs(bib - 1.0) < 1e-6:
                continue  # True stop-time silence on Bar 7 beat 2.0
            audio_notes.append((t0, t1, 36, 0.45, 0.0))
            pass1_notes.append((t0, t1, 36, 0.80, 0))

    bass_audio = _render_notes(dur, audio_notes)
    low_ref_audio = bass_audio.copy()
    t_rest = grid.bar_beat_to_time(7, 1.0)
    # Even if BP had spurious ghost onset activation, acoustic silence MUST veto insertion
    bp_acts = _make_bp_activations(dur, [(t_rest, 36, 0.25, 0.26)])
    out = _refine_bass_with_section_consensus(
        pass1_notes,
        bass_audio,
        SR,
        grid,
        sections,
        bp_activations=bp_acts,
        low_ref_mono=low_ref_audio,
    )
    bar7_beat2 = [n for n in out if abs(n[0] - t_rest) <= 0.11]
    assert not bar7_beat2, f"silence veto failed on Bar 7 beat 2.0: {bar7_beat2}"


def test_eroded_late_attack_pulled_while_consistent_syncopation_stays() -> None:
    grid = _make_grid(bpm=120.0, n_bars=8)
    dur = 17.0
    sections = [("verse_1", SectionLabel.VERSE, 1, 9)]

    # (a) Isolated +0.125 lag (beat 2.125) in Bar 6 while Bars 1..5, 7..8 hit 2.0 -> pulls to 2.0
    ref_notes: list[tuple[float, float, int, float, float]] = []
    pass1_late: list[tuple[float, float, int, float, object]] = []
    for bar in range(1, 9):
        for bib in (0.0, 1.0, 2.0, 3.0):
            t0_true = grid.bar_beat_to_time(bar, bib)
            ref_notes.append((t0_true, t0_true + 0.38, 36, 0.45, 0.0))
            det_bib = 1.125 if (bar == 6 and abs(bib - 1.0) < 1e-6) else bib
            t0_det = grid.bar_beat_to_time(bar, det_bib)
            pass1_late.append((t0_det, max(t0_det + 0.30, t0_true + 0.38), 36, 0.80, 0))

    low_ref = _render_notes(dur, ref_notes)
    bass_eroded = low_ref.copy()
    t6_b2 = grid.bar_beat_to_time(6, 1.0)
    # Erode initial 60 ms of Bar 6 beat 2.0 in isolated bass stem while keeping low_ref strong
    bass_eroded[int(t6_b2 * SR) : int((t6_b2 + 0.060) * SR)] *= 0.05

    out_a = _refine_bass_with_section_consensus(
        pass1_late, bass_eroded, SR, grid, sections, low_ref_mono=low_ref
    )
    bar6_b2 = [n for n in out_a if abs(n[0] - t6_b2) <= 0.10]
    assert len(bar6_b2) == 1 and abs(bar6_b2[0][0] - t6_b2) < 0.015, (
        f"isolated late attack failed to pull onto 2.0: {bar6_b2}"
    )

    # (b) Consistent 2.125 syncopation across 7 of 8 bars -> stays at 2.125
    sync_notes: list[tuple[float, float, int, float, object]] = []
    sync_audio_spec: list[tuple[float, float, int, float, float]] = []
    for bar in range(1, 9):
        b2 = 1.125 if bar <= 7 else 1.0
        for bib in (0.0, b2, 2.0, 3.0):
            t0 = grid.bar_beat_to_time(bar, bib)
            sync_audio_spec.append((t0, t0 + 0.34, 36, 0.45, 0.0))
            sync_notes.append((t0, t0 + 0.34, 36, 0.80, 0))
    sync_audio = _render_notes(dur, sync_audio_spec)
    out_b = _refine_bass_with_section_consensus(sync_notes, sync_audio, SR, grid, sections)
    bar2_hit = [n for n in out_b if abs(n[0] - grid.bar_beat_to_time(2, 1.125)) < 0.03]
    assert len(bar2_hit) == 1, f"consistent syncopation moved off 2.125: {bar2_hit}"


def test_isolated_octave_slip_corrected_down_with_subband_confirmation() -> None:
    grid = _make_grid(bpm=120.0, n_bars=8)
    dur = 17.0
    sections = [("chorus_1", SectionLabel.CHORUS, 1, 9)]
    audio_spec: list[tuple[float, float, int, float, float]] = []
    pass1_notes: list[tuple[float, float, int, float, object]] = []
    for bar in range(1, 9):
        # Alternating octave bass: beat 1=low (C2=36), beat 2=high (C3=48), beat 3=low (C2=36), beat 4=high (C3=48)
        for bib, true_p in ((0.0, 36), (1.0, 48), (2.0, 36), (3.0, 48)):
            t0 = grid.bar_beat_to_time(bar, bib)
            audio_spec.append((t0, t0 + 0.36, true_p, 0.45, 0.0))
            det_p = 48 if (bar == 4 and abs(bib - 2.0) < 1e-6) else true_p
            pass1_notes.append((t0, t0 + 0.36, det_p, 0.80, 0))

    # Realistic sub-bass energy with strong 2*f0 + genuine f0 (e_sub / (e_sub + e_2f0) ~ 0.18..0.28)
    bass_audio = _render_notes(dur, audio_spec, f0_weight=0.35, h2_weight=0.65)
    out = _refine_bass_with_section_consensus(pass1_notes, bass_audio, SR, grid, sections)
    t4_b3 = grid.bar_beat_to_time(4, 2.0)
    bar4_b3 = [n for n in out if abs(n[0] - t4_b3) < 0.03]
    assert len(bar4_b3) == 1 and bar4_b3[0][2] == 36, f"octave slip stayed at {bar4_b3}"


def test_walking_jazz_bass_skips_refinement_and_turnaround_fills_preserved() -> None:
    grid = _make_grid(bpm=120.0, n_bars=8)
    dur = 17.0
    sections = [("solo_1", SectionLabel.SOLO, 1, 9)]

    # 1. Varied non-repetitive walking jazz rhythms (Jaccard < 0.55) -> untouched
    jazz_patterns = [
        (0.0, 0.75, 1.5, 2.5, 3.25),
        (0.25, 1.0, 2.25, 3.0),
        (0.0, 1.25, 2.0, 3.5),
        (0.5, 1.5, 2.75, 3.25),
        (0.0, 1.0, 1.75, 2.5, 3.75),
        (0.25, 1.25, 2.0, 2.75),
        (0.0, 0.5, 1.5, 2.25, 3.0),
        (0.75, 1.5, 2.5, 3.5),
    ]
    jazz_spec: list[tuple[float, float, int, float, float]] = []
    jazz_p1: list[tuple[float, float, int, float, object]] = []
    for bar, pats in enumerate(jazz_patterns, start=1):
        for idx, bib in enumerate(pats):
            t0 = grid.bar_beat_to_time(bar, bib)
            p = 36 + ((bar + idx * 3) % 12)
            jazz_spec.append((t0, t0 + 0.28, p, 0.45, 0.0))
            jazz_p1.append((t0, t0 + 0.28, p, 0.78, 0))
    jazz_audio = _render_notes(dur, jazz_spec)
    out_jazz = _refine_bass_with_section_consensus(jazz_p1, jazz_audio, SR, grid, sections)
    assert [(round(x[0], 4), x[2]) for x in out_jazz] == [(round(x[0], 4), x[2]) for x in jazz_p1]

    # 2. Turnaround fill protection: Bar 8 extra 16th-note passing notes preserved intact
    fill_spec: list[tuple[float, float, int, float, float]] = []
    fill_p1: list[tuple[float, float, int, float, object]] = []
    for bar in range(1, 9):
        bibs = (0.0, 1.0, 2.0, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75) if bar == 8 else (0.0, 1.0, 2.0, 3.0)
        for idx, bib in enumerate(bibs):
            t0 = grid.bar_beat_to_time(bar, bib)
            p = 36 if bar < 8 else (36 + (idx % 5))
            d = 0.20 if bar == 8 else 0.36
            fill_spec.append((t0, t0 + d, p, 0.45, 0.0))
            fill_p1.append((t0, t0 + d, p, 0.80, 0))
    fill_audio = _render_notes(dur, fill_spec)
    out_fill = _refine_bass_with_section_consensus(fill_p1, fill_audio, SR, grid, sections)
    bar8_out = [n for n in out_fill if grid.bar_for_time(n[0]) == 8 and n[0] >= grid.bar_beat_to_time(8, 0.0) - 0.05]
    assert len(bar8_out) == 9, f"turnaround Bar 8 fill notes altered: {bar8_out}"


def test_two_bar_period_abab_recovers_even_bar_without_odd_pollution() -> None:
    grid = _make_grid(bpm=120.0, n_bars=8)
    dur = 17.0
    sections = [("verse_1", SectionLabel.VERSE, 1, 9)]
    # A (odd bars): slots {0, 4, 8, 12} -> 0.0, 1.0, 2.0, 3.0
    # B (even bars): slots {0, 6, 10, 14} -> 0.0, 1.5, 2.5, 3.5 (with Bar 6 missing slot 10 = beat 2.5)
    audio_spec: list[tuple[float, float, int, float, float]] = []
    pass1_notes: list[tuple[float, float, int, float, object]] = []
    for bar in range(1, 9):
        bibs = (0.0, 1.0, 2.0, 3.0) if (bar % 2 == 1) else (0.0, 1.5, 2.5, 3.5)
        for bib in bibs:
            t0 = grid.bar_beat_to_time(bar, bib)
            audio_spec.append((t0, t0 + 0.32, 36, 0.45, 0.0))
            if bar == 6 and abs(bib - 2.5) < 1e-6:
                continue  # Masked slot 10 in even Bar 6
            pass1_notes.append((t0, t0 + 0.32, 36, 0.80, 0))

    bass_audio = _render_notes(dur, audio_spec)
    t_missing = grid.bar_beat_to_time(6, 2.5)
    bp_acts = _make_bp_activations(dur, [(t_missing, 36, 0.24, 0.26)])
    out = _refine_bass_with_section_consensus(
        pass1_notes, bass_audio, SR, grid, sections, bp_activations=bp_acts
    )
    bar6_notes = [n for n in out if grid.bar_beat_to_time(6, 0.0) - 0.05 <= n[0] < grid.bar_beat_to_time(7, 0.0) - 0.05]
    bar6_beats = sorted(round(grid.time_to_abs_beat(n[0]) - (6 - 1) * 4, 2) for n in bar6_notes)
    assert bar6_beats == [0.0, 1.5, 2.5, 3.5], (
        f"expected even-bar B template [0.0, 1.5, 2.5, 3.5] without A pollution, got {bar6_beats}"
    )


def test_silence_veto_blocks_loud_kick_in_low_ref_when_bass_silent() -> None:
    grid = _make_grid(bpm=120.0, n_bars=8)
    dur = 17.0
    sections = [("chorus_1", SectionLabel.CHORUS, 1, 9)]
    audio_notes: list[tuple[float, float, int, float, float]] = []
    pass1_notes: list[tuple[float, float, int, float, object]] = []
    for bar in range(1, 9):
        for bib in (0.0, 1.0, 2.0, 3.0):
            t0 = grid.bar_beat_to_time(bar, bib)
            t1 = t0 + 0.38
            if bar == 7 and abs(bib - 1.0) < 1e-6:
                continue  # Bass is silent during stop-time rest on Bar 7 beat 2.0
            audio_notes.append((t0, t1, 36, 0.45, 0.0))
            pass1_notes.append((t0, t1, 36, 0.80, 0))

    bass_audio = _render_notes(dur, audio_notes)
    low_ref_audio = bass_audio.copy()
    # Inject a loud 60 Hz kick drum into low_ref (instrumental.wav) at Bar 7 beat 2.0
    t_rest = grid.bar_beat_to_time(7, 1.0)
    k_len = int(0.16 * SR)
    kt = np.arange(k_len, dtype=np.float32) / float(SR)
    kick_burst = (0.85 * np.minimum(1.0, kt / 0.002) * np.exp(-kt / 0.055) * np.sin(2.0 * np.pi * 60.0 * kt)).astype(np.float32)
    i0_k = int(t_rest * SR)
    low_ref_audio[i0_k : i0_k + k_len] += kick_burst

    bp_acts = _make_bp_activations(dur, [(t_rest, 36, 0.25, 0.26)])
    out = _refine_bass_with_section_consensus(
        pass1_notes,
        bass_audio,
        SR,
        grid,
        sections,
        bp_activations=bp_acts,
        low_ref_mono=low_ref_audio,
    )
    bar7_beat2 = [n for n in out if abs(n[0] - t_rest) <= 0.11]
    assert not bar7_beat2, f"kick in low_ref bypassed bass body silence veto: {bar7_beat2}"


def test_bar_boundary_anticipation_prevents_downbeat_duplicate() -> None:
    grid = _make_grid(bpm=120.0, n_bars=8)
    dur = 17.0
    sections = [("verse_1", SectionLabel.VERSE, 1, 9)]
    audio_spec: list[tuple[float, float, int, float, float]] = []
    pass1_notes: list[tuple[float, float, int, float, object]] = []
    for bar in range(1, 9):
        for bib in (0.0, 1.0, 2.0, 3.0):
            if bar == 6 and abs(bib - 0.0) < 1e-6:
                # Bar 5 has Beat 4.85 anticipation sustaining across Bar 6 Beat 1.0
                t_ant = grid.bar_beat_to_time(5, 3.85)
                audio_spec.append((t_ant, t_ant + 0.42, 36, 0.48, 0.0))
                pass1_notes.append((t_ant, t_ant + 0.42, 36, 0.82, 0))
                continue
            t0 = grid.bar_beat_to_time(bar, bib)
            audio_spec.append((t0, t0 + 0.36, 36, 0.45, 0.0))
            pass1_notes.append((t0, t0 + 0.36, 36, 0.80, 0))

    bass_audio = _render_notes(dur, audio_spec)
    t_b6_db = grid.bar_beat_to_time(6, 0.0)
    bp_acts = _make_bp_activations(dur, [(t_b6_db, 36, 0.25, 0.30)])
    out = _refine_bass_with_section_consensus(
        pass1_notes, bass_audio, SR, grid, sections, bp_activations=bp_acts
    )
    near_b6_db = [n for n in out if abs(n[0] - t_b6_db) <= 0.12]
    assert len(near_b6_db) == 1, f"expected single anticipated note near Bar 6 beat 1.0, got {near_b6_db}"
    assert abs(near_b6_db[0][0] - grid.bar_beat_to_time(5, 3.85)) < 0.02


def test_register_bounds_update_after_pass2_octave_correction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bars 1-7 alternate D2 (38) and D3 (50) -> Pass-1 minimum across the whole song is 38.
    # Bar 8 modulates down to C with beat 1=D2(38), beat 2=D3(50), beat 3=C3(48 slipped from C2=36), beat 4=D3(50).
    # Pass-2 Op C corrects Bar 8 beat 3 from 48 down to 36 (below Pass-1 min 38),
    # and extract_tonal_stems must report register_low == 36 with pitch_register_norm == 0.0.
    grid = _make_grid(bpm=120.0, n_bars=8)
    dur = 17.0
    sections = [("chorus_1", SectionLabel.CHORUS, 1, 9)]
    audio_spec: list[tuple[float, float, int, float, float]] = []
    pass1_notes: list[tuple[float, float, int, float, object]] = []
    for bar in range(1, 9):
        for bib, true_p in ((0.0, 38), (1.0, 50), (2.0, 36 if bar == 8 else 38), (3.0, 50)):
            t0 = grid.bar_beat_to_time(bar, bib)
            audio_spec.append((t0, t0 + 0.36, true_p, 0.45, 0.0))
            det_p = 48 if (bar == 8 and abs(bib - 2.0) < 1e-6) else true_p
            pass1_notes.append((t0, t0 + 0.36, det_p, 0.80, 0))

    bass_audio = _render_notes(dur, audio_spec, f0_weight=0.35, h2_weight=0.65)
    wav_p = tmp_path / "bass_reg_update.wav"
    sf.write(wav_p, bass_audio, SR, subtype="FLOAT")

    bp_acts = _make_bp_activations(dur, [])
    monkeypatch.setattr(
        features_mod,
        "_transcribe_bp_exact",
        lambda *_a, **_kw: (list(pass1_notes), bp_acts),
    )
    # Keep Pass-1 _deoctave_bass_notes / FCPE pass neutral so Pass-2 Op C performs the octave correction
    monkeypatch.setattr(features_mod, "_deoctave_bass_notes", lambda evs, *_a, **_kw: list(evs))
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

    stems, raw_energy = extract_tonal_stems(
        {"bass": wav_p},
        grid,
        [("chorus_1", 0.0, 16.0)],
        bp_model=object(),
        snapped_sections=sections,
    )
    bass_st = next(s for s in stems if s["id"] == "bass_1")
    assert bass_st["register_low"] == 36, f"stale register_low: {bass_st['register_low']}"
    bar8_b3 = next(ev for ev in bass_st["events"] if ev.bar == 8 and abs(ev.beat_pos - 3.0) < 0.05)
    assert bar8_b3.pitch_register_norm == 0.0, f"expected pitch_register_norm=0.0 at MIDI 36, got {bar8_b3.pitch_register_norm}"
    _, finalized_stems = features_mod.finalize_sections_and_stems(stems, raw_energy, sections)
    assert finalized_stems[0].register_midi_low == 36
