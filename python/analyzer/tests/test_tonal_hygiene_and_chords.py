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


def test_basic_pitch_sample_exact_clock_eliminates_chunk_sawtooth(tmp_path: Path) -> None:
    """Verify 46s multi-chunk tonal sequence shows <= 2.2 ms onset jitter (no 18 ms chunk sawtooth)."""
    manifest = verify_local_models(DEFAULT_MODELS_DIR)
    from basic_pitch.inference import Model as BPModel

    sr = 44100
    dur = 46.0
    n_tot = int(sr * dur)
    audio = np.zeros(n_tot, dtype=np.float32)
    gts = np.arange(0.5, 45.0, 1.0)
    for t0 in gts:
        s0 = int(round(t0 * sr))
        nl = int(0.32 * sr)
        tt = np.arange(nl, dtype=np.float32) / sr
        env = np.minimum(1.0, tt / 0.002) * np.exp(-tt / 0.16)
        audio[s0 : s0 + nl] += 0.35 * env * np.sin(2.0 * np.pi * 261.6256 * tt)

    wav = tmp_path / "guitar_46s.wav"
    sf.write(wav, np.stack([audio, audio], axis=1), sr, subtype="FLOAT")
    beats = np.arange(0.0, dur + 0.5, 0.5)
    grid = BeatGrid(
        beats=beats,
        downbeats=beats[::4],
        bar_starts=beats[::4],
        time_sig=(4, 4),
        median_bpm=120.0,
        tempo_stability=1.0,
        total_bars=int(dur // 2),
        beat_times_sec=beats,
    )
    bp_model = BPModel(manifest["basic_pitch"]["onnx"])
    stems, _ = extract_tonal_stems({"guitar": wav}, grid, [("verse_1", 0.0, dur)], bp_model)
    gtr = next(s for s in stems if s["id"] == "guitar_1")
    times = np.asarray(
        [((ev.bar - 1) * 4 + (ev.beat_pos - 1.0 + ev.microtiming_ratio)) * 0.5 for ev in gtr["events"]],
        dtype=np.float64,
    )
    assert len(times) >= 40
    errs_ms = np.asarray([(t - gts[np.argmin(np.abs(gts - t))]) * 1000.0 for t in times])
    std_ms = float(np.std(errs_ms))
    max_abs = float(np.max(np.abs(errs_ms)))
    assert std_ms <= 2.2, f"expected <= 2.2ms std (sawtooth eliminated), got {std_ms:.2f}ms"
    assert max_abs <= 6.5, f"expected <= 6.5ms max error across chunks, got {max_abs:.2f}ms"


def test_perceptual_backtrack_prewiener_and_staccato_safe_bleed_reseat(tmp_path: Path) -> None:
    """Verify pre-Wiener backtracking fixes eroded attacks, staccato plucks survive, and bleed spikes re-seat."""
    manifest = verify_local_models(DEFAULT_MODELS_DIR)
    from basic_pitch.inference import Model as BPModel

    sr = 44100
    dur = 6.5
    n_tot = int(sr * dur)
    comp = np.zeros(n_tot, dtype=np.float32)
    other = np.zeros(n_tot, dtype=np.float32)
    piano = np.zeros(n_tot, dtype=np.float32)
    guitar = np.zeros(n_tot, dtype=np.float32)

    # 1. `other` note at t=1.000s whose 0..32ms attack exists in pre-Wiener `comp` but was eroded in `other`
    for t_note in (1.0, 2.0):
        i0, nl = int(t_note * sr), int(0.55 * sr)
        tt = np.arange(nl, dtype=np.float32) / sr
        env = np.minimum(1.0, tt / 0.004) * np.exp(-tt / 0.35)
        w = (0.36 * env * (np.sin(2 * np.pi * 261.6256 * tt) + 0.4 * np.sin(2 * np.pi * 523.251 * tt))).astype(np.float32)
        comp[i0 : i0 + nl] += w
        w_eroded = w.copy()
        w_eroded[: int(0.032 * sr)] *= 0.04  # wipe first 32ms attack in separated `other`
        other[i0 : i0 + nl] += w_eroded

    # 2. `piano` at t=3.500s leaks -40ms bleed spike before real `guitar` body arrives at t=3.545s
    pi0, pnl = int(3.50 * sr), int(0.90 * sr)
    piano_c4 = _synth_harmonic_note(pnl, sr, 261.6256, 0.38, (1.0, 0.5, 0.2))
    piano[pi0 : pi0 + pnl] += piano_c4
    # Inject small early bleed spike on guitar at t=3.500..3.525 (-14 dB vs piano), then true guitar sustain from 3.545..4.40
    gi_bleed = int(0.025 * sr)
    guitar[pi0 : pi0 + gi_bleed] += piano_c4[:gi_bleed] * float(10.0 ** (-14.0 / 20.0))
    gi_real = int(3.545 * sr)
    gi_n = int(0.80 * sr)
    guitar[gi_real : gi_real + gi_n] += _synth_harmonic_note(gi_n, sr, 329.6276, 0.36, (1.0, 0.5, 0.2))
    # Plus add genuine E4 sustain at 3.545 overlapping bleed pitch E4 so bleed-domination test checks pitch E4 vs piano E4
    piano_e4 = _synth_harmonic_note(pnl, sr, 329.6276, 0.38, (1.0, 0.5, 0.2))
    piano[pi0 : pi0 + pnl] += piano_e4
    guitar[pi0 : pi0 + gi_bleed] += piano_e4[:gi_bleed] * float(10.0 ** (-14.0 / 20.0))

    # 3. Genuine short 42ms muted funk guitar scratch at t=5.000s (no other stem present -> must survive!)
    si0, snl = int(5.00 * sr), int(0.042 * sr)
    # Basic pitch minimum_note_length=55ms requires ~60ms energy tail -> use 62ms short staccato pluck
    snl = int(0.062 * sr)
    guitar[si0 : si0 + snl] += _synth_harmonic_note(snl, sr, 440.0, 0.42, (1.0, 0.6, 0.3))

    comp_wav = tmp_path / "comp.wav"
    other_wav = tmp_path / "other.wav"
    piano_wav = tmp_path / "piano.wav"
    guitar_wav = tmp_path / "guitar.wav"
    sf.write(comp_wav, comp, sr, subtype="FLOAT")
    sf.write(other_wav, other, sr, subtype="FLOAT")
    sf.write(piano_wav, piano, sr, subtype="FLOAT")
    sf.write(guitar_wav, guitar, sr, subtype="FLOAT")

    beats = np.arange(0.0, dur + 0.5, 0.5)
    grid = BeatGrid(
        beats=beats,
        downbeats=beats[::4],
        bar_starts=beats[::4],
        time_sig=(4, 4),
        median_bpm=120.0,
        tempo_stability=1.0,
        total_bars=4,
        beat_times_sec=beats,
    )
    bp_model = BPModel(manifest["basic_pitch"]["onnx"])
    stems, _ = extract_tonal_stems(
        {"other": other_wav, "piano": piano_wav, "guitar": guitar_wav},
        grid,
        [("verse_1", 0.0, dur)],
        bp_model,
        tonal_composite_path=comp_wav,
    )
    other_st = next(s for s in stems if s["id"] == "other_1")
    guitar_st = next(s for s in stems if s["id"] == "guitar_1")
    o_times = [((ev.bar - 1) * 4 + (ev.beat_pos - 1.0 + ev.microtiming_ratio)) * 0.5 for ev in other_st["events"]]
    g_notes = _reconstruct_stem_pitches(guitar_st)

    # Eroded `other` notes at 1.0s and 2.0s should recover cleanly via pre-Wiener `comp` within +-12 ms
    assert any(abs(t - 1.0) <= 0.012 for t in o_times), f"other t=1.0s not recovered: {o_times}"
    assert any(abs(t - 2.0) <= 0.012 for t in o_times), f"other t=2.0s not recovered: {o_times}"
    # True E4 guitar note near 3.545s should survive without triggering early on 3.500s bleed
    e4_times = [t for t, p in g_notes if 63 <= p <= 65]
    assert any(3.52 <= t <= 3.60 for t in e4_times), f"expected re-seated guitar E4 near 3.545s, got {g_notes}"
    # Genuine short A4 staccato pluck near 5.00s must survive
    assert any(abs(t - 5.0) <= 0.05 and 68 <= p <= 70 for t, p in g_notes), (
        f"expected short staccato guitar A4 preserved, got {g_notes}"
    )
