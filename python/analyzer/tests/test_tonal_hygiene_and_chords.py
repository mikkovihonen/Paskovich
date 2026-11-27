"""Phase 3 regression tests for sub-47 Hz bass FCPE/Goertzel, +9 dB bleed suppression, and frame-0 chord alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from groove_analyzer.features import (
    BeatGrid,
    build_beat_grid,
    extract_harmonic_grid,
    extract_tonal_stems,
)
from groove_analyzer.models import ChordQuality, PitchClass, ScaleKind
from groove_analyzer.model_manager import DEFAULT_MODELS_DIR, verify_local_models


def _synth_harmonic_note(
    n_samples: int, sr: int, hz: float, amp: float, harmonic_weights: tuple[float, ...]
) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32) / sr
    fade = np.minimum(1.0, t / 0.012) * np.minimum(1.0, (n_samples / sr - t) / 0.020)
    wave = sum(w * np.sin(2.0 * np.pi * (k + 1) * hz * t) for k, w in enumerate(harmonic_weights))
    return (amp * fade * wave).astype(np.float32)


def _reconstruct_stem_pitches(stem: dict) -> list[tuple[float, int]]:
    reg_lo = int(stem["register_low"])
    reg_hi = int(stem["register_high"])
    span = max(1, reg_hi - reg_lo)
    out: list[tuple[float, int]] = []
    for ev in stem["events"]:
        midi = reg_lo if reg_hi == reg_lo else int(round(reg_lo + ev.pitch_register_norm * span))
        t_sec = (ev.bar - 1) * 2.0 + (ev.beat_pos - 1.0 + ev.microtiming_ratio) * 0.5
        out.append((t_sec, midi))
    return sorted(out)


def test_sub_47hz_bass_transcribes_true_octave_with_torchfcpe_and_goertzel(tmp_path: Path) -> None:
    """E1/F1/G1 sub-47 Hz bass notes must transcribe as [28, 29, 31, 36] with zero octave flips."""
    manifest = verify_local_models(DEFAULT_MODELS_DIR)
    from basic_pitch.inference import Model as BPModel

    sr = 44100
    dur = 6.0
    audio = np.zeros(int(sr * dur), dtype=np.float32)
    notes_spec = [
        (0.5, 1.0, 41.2034, (0.9, 1.0, 0.35)),  # E1 (28), 2nd harmonic intentionally hot
        (2.0, 1.0, 43.6535, (0.8, 1.1, 0.40)),  # F1 (29), cabinet-style 2*f0 dominance
        (3.5, 1.0, 48.9994, (1.0, 0.7, 0.30)),  # G1 (31)
        (4.8, 0.9, 65.4064, (1.0, 0.6, 0.25)),  # C2 (36)
    ]
    for t0, ndur, hz, hw in notes_spec:
        i0 = int(t0 * sr)
        n = int(ndur * sr)
        audio[i0 : i0 + n] += _synth_harmonic_note(n, sr, hz, 0.35, hw)

    bass_wav = tmp_path / "bass.wav"
    sf.write(bass_wav, audio, sr, subtype="FLOAT")

    beats = np.arange(0.0, dur + 0.5, 0.5)
    grid = BeatGrid(
        beats=beats,
        downbeats=beats[::4],
        bar_starts=beats[::4],
        time_sig=(4, 4),
        median_bpm=120.0,
        tempo_stability=1.0,
        total_bars=3,
        beat_times_sec=beats,
    )
    bp_model = BPModel(manifest["basic_pitch"]["onnx"])
    stems, _ = extract_tonal_stems(
        {"bass": bass_wav},
        grid,
        [("verse_1", 0.0, dur)],
        bp_model,
        fcpe_pt_path=Path(manifest["fcpe"]["pt"]),
    )
    bass = next(s for s in stems if s["role"].value == "bass")
    pitches = [p for _, p in _reconstruct_stem_pitches(bass)]
    assert pitches == [28, 29, 31, 36], f"expected [28, 29, 31, 36], got {pitches}"
    assert bass["register_low"] == 28 and bass["register_high"] == 36


def test_cross_stem_9db_dominance_suppresses_bleed_preserves_unison(tmp_path: Path) -> None:
    """+9 dB dominance deletes -14 dB phantom bleed while preserving 0 dB unison doubling."""
    manifest = verify_local_models(DEFAULT_MODELS_DIR)
    from basic_pitch.inference import Model as BPModel

    sr = 44100
    dur = 6.0
    n_tot = int(sr * dur)
    guitar = np.zeros(n_tot, dtype=np.float32)
    piano = np.zeros(n_tot, dtype=np.float32)

    # Segment 1 [0.5..1.8]: Guitar plays C4 (261.63 Hz); Piano gets ONLY -14 dB bleed from Guitar
    i0, nl = int(0.5 * sr), int(1.3 * sr)
    c4_g = _synth_harmonic_note(nl, sr, 261.6256, 0.40, (1.0, 0.5, 0.2))
    guitar[i0 : i0 + nl] += c4_g
    piano[i0 : i0 + nl] += c4_g * float(10.0 ** (-14.0 / 20.0))

    # Segment 2 [2.5..3.8]: Both Guitar & Piano play true 0 dB unison E4 (329.63 Hz)
    i1, n2 = int(2.5 * sr), int(1.3 * sr)
    guitar[i1 : i1 + n2] += _synth_harmonic_note(n2, sr, 329.6276, 0.35, (1.0, 0.55, 0.25))
    piano[i1 : i1 + n2] += _synth_harmonic_note(n2, sr, 329.6276, 0.35, (1.0, 0.45, 0.15))

    # Segment 3 [4.5..5.6]: Guitar plays G4 (392.00 Hz), Piano plays G3 (196.00 Hz) independently
    i2, n3 = int(4.5 * sr), int(1.1 * sr)
    guitar[i2 : i2 + n3] += _synth_harmonic_note(n3, sr, 391.9954, 0.35, (1.0, 0.5, 0.2))
    piano[i2 : i2 + n3] += _synth_harmonic_note(n3, sr, 195.9977, 0.35, (1.0, 0.4, 0.15))

    guitar_wav = tmp_path / "guitar.wav"
    piano_wav = tmp_path / "piano.wav"
    sf.write(guitar_wav, guitar, sr, subtype="FLOAT")
    sf.write(piano_wav, piano, sr, subtype="FLOAT")

    beats = np.arange(0.0, dur + 0.5, 0.5)
    grid = BeatGrid(
        beats=beats,
        downbeats=beats[::4],
        bar_starts=beats[::4],
        time_sig=(4, 4),
        median_bpm=120.0,
        tempo_stability=1.0,
        total_bars=3,
        beat_times_sec=beats,
    )
    bp_model = BPModel(manifest["basic_pitch"]["onnx"])
    stems, _ = extract_tonal_stems(
        {"guitar": guitar_wav, "piano": piano_wav},
        grid,
        [("verse_1", 0.0, dur)],
        bp_model,
        fcpe_pt_path=Path(manifest["fcpe"]["pt"]),
    )
    guitar_st = next(s for s in stems if s["id"] == "guitar_1")
    piano_st = next(s for s in stems if s["id"] == "keys_1")

    g_notes = _reconstruct_stem_pitches(guitar_st)
    p_notes = _reconstruct_stem_pitches(piano_st)

    assert any(abs(t - 0.5) < 0.15 and 59 <= p <= 61 for t, p in g_notes), g_notes
    assert not any(t < 2.1 and 59 <= p <= 61 for t, p in p_notes), (
        f"expected -14 dB phantom C4 bleed suppressed on piano, got {p_notes}"
    )
    assert any(2.2 <= t <= 3.0 and 63 <= p <= 65 for t, p in g_notes), g_notes
    assert any(2.2 <= t <= 3.0 and 63 <= p <= 65 for t, p in p_notes), (
        f"expected 0 dB E4 unison preserved on piano, got {p_notes}"
    )
    assert any(t >= 4.2 and 54 <= p <= 56 for t, p in p_notes), p_notes


def test_harmonic_grid_frame0_alignment_and_chromatic_vocal_exclusion(tmp_path: Path) -> None:
    """Chords must switch on exact beat 1.0 even with >0 beat[0] frame offset & chromatic vocals."""
    sr = 44100
    dur = 8.5
    n_tot = int(sr * dur)
    guitar = np.zeros(n_tot, dtype=np.float32)
    bass = np.zeros(n_tot, dtype=np.float32)
    vocals = np.zeros(n_tot, dtype=np.float32)

    # Beat grid begins at t=0.50s (non-zero frame0 > 0) so old librosa.util.sync shifted early
    prog = [
        (0.5, 2.0, (261.63, 329.63, 392.00), 65.41),   # Bar 1: C
        (2.5, 2.0, (220.00, 261.63, 329.63), 55.00),   # Bar 2: Am
        (4.5, 2.0, (174.61, 220.00, 261.63), 43.65),   # Bar 3: F
        (6.5, 2.0, (196.00, 246.94, 293.66), 49.00),   # Bar 4: G
    ]
    for t0, ndur, triad_hz, bass_hz in prog:
        i0, nl = int(t0 * sr), int(ndur * sr)
        for hz in triad_hz:
            guitar[i0 : i0 + nl] += _synth_harmonic_note(nl, sr, hz, 0.14, (1.0, 0.35))
        bass[i0 : i0 + nl] += _synth_harmonic_note(nl, sr, bass_hz, 0.30, (1.0, 0.5))

    # Loud chromatic scalar melisma on vocals across non-diatonic PCs (C#, D#, F#, G#, A#)
    chrom_hz = [277.18, 311.13, 369.99, 415.30, 466.16]
    step_s = 0.25
    for idx, t0 in enumerate(np.arange(0.5, 8.25, step_s)):
        i0, nl = int(t0 * sr), int(0.22 * sr)
        hz = chrom_hz[idx % len(chrom_hz)]
        vocals[i0 : i0 + nl] += _synth_harmonic_note(nl, sr, hz, 0.55, (1.0, 0.7, 0.4))

    g_wav = tmp_path / "guitar.wav"
    b_wav = tmp_path / "bass.wav"
    v_wav = tmp_path / "vocals.wav"
    sf.write(g_wav, guitar, sr, subtype="FLOAT")
    sf.write(b_wav, bass, sr, subtype="FLOAT")
    sf.write(v_wav, vocals, sr, subtype="FLOAT")

    raw_beats = np.arange(0.5, 8.6, 0.5)
    grid, _ = build_beat_grid(raw_beats, raw_beats[::4], dur)
    key_root, scale_kind, chords = extract_harmonic_grid(
        {"guitar": g_wav, "bass": b_wav, "vocals": v_wav}, grid
    )
    assert key_root == PitchClass.C
    assert scale_kind == ScaleKind.MAJOR
    expected = [
        (1, 1, ChordQuality.MAJ),
        (2, 6, ChordQuality.MIN),
        (3, 4, ChordQuality.MAJ),
        (4, 5, ChordQuality.MAJ),
    ]
    assert len(chords) == 4, f"expected 4 bar-aligned chords C->Am->F->G, got {chords}"
    for ev, (exp_bar, exp_deg, exp_q) in zip(chords, expected):
        assert ev.bar == exp_bar, f"chord misaligned to bar {ev.bar}, expected {exp_bar}: {chords}"
        assert abs(ev.beat - 1.0) < 1e-4, f"expected chord start beat=1.0, got {ev.beat}: {ev}"
        assert ev.degree == exp_deg and ev.accidental == 0, ev
        assert ev.quality == exp_q, ev
