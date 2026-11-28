"""Phase A (Tier 1) tests: zero-model `other` decomposition & 6-stem drum residual `perc_1`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from groove_analyzer.drum_transcriber import PredictedDrumHit
from groove_analyzer.features import (
    BeatGrid,
    _decompose_other_stem,
    extract_drum_stems,
    extract_drum_stems_neural,
    extract_tonal_stems,
    finalize_sections_and_stems,
)
from groove_analyzer.model_manager import DEFAULT_MODELS_DIR, verify_local_models
from groove_analyzer.models import SectionLabel, StemRole

SR = 44100


def _make_grid(bpm: float = 120.0, n_bars: int = 4) -> BeatGrid:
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


def _midi_hz(midi: int) -> float:
    return float(440.0 * (2.0 ** ((midi - 69) / 12.0)))


def _synth_note(
    midi: int,
    dur_s: float,
    *,
    amp: float = 0.25,
    attack_s: float = 0.010,
    decay_tau: float = 0.80,
    sr: int = SR,
) -> np.ndarray:
    n = max(64, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    hz = _midi_hz(midi)
    atk = np.minimum(1.0, t / max(0.001, attack_s))
    rel_n = min(n, int(0.020 * sr))
    env = atk * np.exp(-t / max(0.02, decay_tau))
    if rel_n > 0:
        env[-rel_n:] *= np.linspace(1.0, 0.0, rel_n, dtype=np.float32)
    wave = (
        0.78 * np.sin(2.0 * np.pi * hz * t)
        + 0.16 * np.sin(2.0 * np.pi * 2.0 * hz * t)
        + 0.06 * np.sin(2.0 * np.pi * 3.0 * hz * t)
    )
    return (amp * env * wave).astype(np.float32)


def _place(buf: np.ndarray, sig: np.ndarray, t_sec: float) -> None:
    s0 = int(round(t_sec * SR))
    if s0 >= len(buf):
        return
    n = min(len(sig), len(buf) - s0)
    if n > 0:
        buf[s0 : s0 + n] += sig[:n]


def _synth_kick(n_samples: int, amp: float = 0.65) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32) / float(SR)
    phase = 2.0 * np.pi * (55.0 * t + 110.0 * (1.0 - np.exp(-t / 0.015)) * 0.015)
    env = np.minimum(1.0, t / 0.002) * np.exp(-t / 0.065)
    return (amp * env * np.sin(phase)).astype(np.float32)


def _synth_snare(n_samples: int, seed: int = 11, amp: float = 0.50) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float32) / float(SR)
    noise = rng.standard_normal(n_samples).astype(np.float32)
    tone = np.sin(2.0 * np.pi * 195.0 * t).astype(np.float32)
    env = np.minimum(1.0, t / 0.001) * np.exp(-t / 0.075)
    return (amp * env * (0.72 * noise + 0.28 * tone)).astype(np.float32)


def _synth_hh(n_samples: int, seed: int = 23, amp: float = 0.32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float32) / float(SR)
    raw = rng.standard_normal(n_samples).astype(np.float32)
    hp = np.diff(raw, prepend=raw[0])
    env = np.minimum(1.0, t / 0.001) * np.exp(-t / 0.022)
    return (amp * env * hp).astype(np.float32)


def _synth_tambourine(n_samples: int, seed: int = 99, amp: float = 0.42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float32) / float(SR)
    raw = rng.standard_normal(n_samples).astype(np.float32)
    bp = np.diff(raw, prepend=raw[0])
    jingle = (
        0.55 * np.sin(2.0 * np.pi * 4200.0 * t)
        + 0.45 * np.sin(2.0 * np.pi * 6800.0 * t)
    ).astype(np.float32)
    env = np.minimum(1.0, t / 0.002) * np.exp(-t / 0.055)
    return (amp * env * (0.65 * bp + 0.35 * jingle)).astype(np.float32)


def test_decompose_other_stem_splits_pad_lead_and_arp_with_distinct_energies(
    tmp_path: Path,
) -> None:
    manifest = verify_local_models(DEFAULT_MODELS_DIR)
    from basic_pitch.inference import Model as BPModel

    dur = 8.0  # 4 bars @ 120 BPM (beat = 0.5 s)
    audio = np.zeros(int(dur * SR), dtype=np.float32)
    grid = _make_grid(bpm=120.0, n_bars=4)
    spans = [("intro_1", 0.0, 4.0), ("chorus_1", 4.0, 8.0)]
    snapped = [("intro_1", SectionLabel.INTRO, 1, 3), ("chorus_1", SectionLabel.CHORUS, 3, 5)]

    # 1. Sustained 2.0-beat 3-voice pad chords (Cm -> Bb -> Ab -> Gm, bar 1 & 2 quieter, bar 3 & 4 louder)
    pad_prog = [
        (48, 51, 55),  # Cm
        (46, 50, 53),  # Bb
        (44, 48, 51),  # Ab
        (43, 46, 50),  # Gm
    ]
    for bar_i in range(4):
        pad_amp = 0.14 if bar_i < 2 else 0.22
        chord = pad_prog[bar_i]
        for beat_off in (0.0, 1.0):
            t_pad = bar_i * 2.0 + beat_off
            for p_pad in chord:
                _place(
                    audio,
                    _synth_note(p_pad, 0.90, amp=pad_amp, attack_s=0.045, decay_tau=1.8),
                    t_pad,
                )

    # 2. High monophonic lead melody C5-G5 playing primarily in Chorus (bars 3 & 4)
    lead_seq = [
        (4.25, 0.45, 72),  # C5
        (4.75, 0.42, 74),  # D5
        (5.25, 0.45, 76),  # E5
        (5.75, 0.45, 79),  # G5
        (6.25, 0.45, 76),  # E5
        (6.75, 0.42, 74),  # D5
        (7.25, 0.55, 72),  # C5
    ]
    for t_l, d_l, p_l in lead_seq:
        _place(audio, _synth_note(p_l, d_l, amp=0.34, attack_s=0.008, decay_tau=0.45), t_l)

    # 3. Short 16th-note staccato arps across bars 1 & 2 (plus bar 3 start)
    arp_pitches = [60, 64, 67, 64]
    for idx in range(28):
        t_a = idx * 0.125
        # Keep away from the exact pad chord transients if not needed, or overlap naturally
        _place(
            audio,
            _synth_note(arp_pitches[idx % 4], 0.085, amp=0.22, attack_s=0.003, decay_tau=0.06),
            t_a,
        )

    other_wav = tmp_path / "other.wav"
    sf.write(other_wav, audio, SR, subtype="FLOAT")

    bp_model = BPModel(manifest["basic_pitch"]["onnx"])
    stems, raw_energy = extract_tonal_stems(
        {"other": other_wav},
        grid,
        spans,
        bp_model,
        fcpe_pt_path=Path(manifest["fcpe"]["pt"]),
        snapped_sections=snapped,
    )
    by_id = {s["id"]: s for s in stems}
    assert {"pad_1", "lead_1", "other_1"} <= set(by_id.keys()), (
        f"expected pad_1 + lead_1 + other_1, got {list(by_id.keys())}"
    )
    assert by_id["pad_1"]["role"] == StemRole.HARMONY_PAD
    assert by_id["lead_1"]["role"] == StemRole.LEAD_MELODY
    assert by_id["other_1"]["role"] == StemRole.OTHER
    assert all(ev.voice_index == 0 for ev in by_id["lead_1"]["events"])

    _, final_stems = finalize_sections_and_stems(stems, raw_energy, snapped)
    energies = {s.id: s.overall_energy for s in final_stems}
    assert len({round(v, 4) for v in energies.values()}) >= 2, (
        f"sub-stems must have isolated distinct energy scores, got {energies}"
    )
    # Lead plays in chorus_1, arp plays mainly in intro_1 -> per-stem peak sections differ cleanly
    lead_final = next(s for s in final_stems if s.id == "lead_1")
    assert lead_final.peak_section_id == "chorus_1"


def test_decompose_other_stem_single_role_does_not_fragment(tmp_path: Path) -> None:
    manifest = verify_local_models(DEFAULT_MODELS_DIR)
    from basic_pitch.inference import Model as BPModel

    bp_model = BPModel(manifest["basic_pitch"]["onnx"])
    dur = 4.0
    grid = _make_grid(bpm=120.0, n_bars=2)
    spans = [("verse_1", 0.0, dur)]

    # (a) Pad-only other.wav -> must emit ONLY pad_1
    pad_only = np.zeros(int(dur * SR), dtype=np.float32)
    for t_p in (0.0, 1.0, 2.0, 3.0):
        for p in (55, 59, 62):
            _place(pad_only, _synth_note(p, 0.95, amp=0.22, attack_s=0.04, decay_tau=1.5), t_p)
    pad_wav = tmp_path / "pad_only.wav"
    sf.write(pad_wav, pad_only, SR, subtype="FLOAT")

    stems_pad, _ = extract_tonal_stems({"other": pad_wav}, grid, spans, bp_model)
    assert len(stems_pad) == 1, f"pad-only fragmented into {[s['id'] for s in stems_pad]}"
    assert stems_pad[0]["id"] == "pad_1" and stems_pad[0]["role"] == StemRole.HARMONY_PAD

    # (b) Arp-only other.wav -> must emit ONLY other_1 (must not fragment into lead_1)
    arp_only = np.zeros(int(dur * SR), dtype=np.float32)
    arp_seq = [60, 64, 67, 72] * 7
    for idx, p in enumerate(arp_seq):
        _place(
            arp_only,
            _synth_note(p, 0.09, amp=0.26, attack_s=0.003, decay_tau=0.07),
            idx * 0.125,
        )
    arp_wav = tmp_path / "arp_only.wav"
    sf.write(arp_wav, arp_only, SR, subtype="FLOAT")

    stems_arp, _ = extract_tonal_stems({"other": arp_wav}, grid, spans, bp_model)
    assert len(stems_arp) == 1, f"arp-only fragmented into {[s['id'] for s in stems_arp]}"
    assert stems_arp[0]["id"] == "other_1" and stems_arp[0]["role"] == StemRole.OTHER


def test_decompose_other_stem_vocal_inactivity_weighting() -> None:
    """Pure unit test of vocal inactivity boost vs vocal-unison bleed rejection."""
    grid = _make_grid(bpm=120.0, n_bars=4)
    mono = np.zeros(int(8.0 * SR), dtype=np.float32)

    # 4 notes matching vocals verbatim (unison bleed) + 4 independent instrumental solo notes when vocals are silent
    notes = [
        (0.0, 0.45, 72, 0.70, 0),
        (0.5, 0.95, 74, 0.70, 0),
        (1.0, 1.45, 76, 0.70, 0),
        (1.5, 1.95, 74, 0.70, 0),
        # Instrumental hook when vocals are inactive (bars 3-4)
        (4.0, 4.48, 74, 0.85, 0),
        (4.5, 4.98, 76, 0.85, 0),
        (5.0, 5.48, 79, 0.85, 0),
        (5.5, 5.98, 76, 0.85, 0),
        # Accompaniment stabs
        (0.0, 0.20, 48, 0.65, 0),
        (0.25, 0.45, 52, 0.65, 0),
        (0.50, 0.70, 55, 0.65, 0),
        (0.75, 0.95, 52, 0.65, 0),
    ]
    vocal_notes = [
        (0.0, 0.45, 72, 0.90, 0),
        (0.5, 0.95, 74, 0.90, 0),
        (1.0, 1.45, 76, 0.90, 0),
        (1.5, 1.95, 74, 0.90, 0),
    ]
    res = _decompose_other_stem(notes, mono, SR, grid, vocal_notes)
    assert "lead_1" in res
    lead_times = [round(n[0], 2) for n in res["lead_1"][1]]
    assert lead_times == [4.0, 4.5, 5.0, 5.5], f"expected solo hook kept and vocal shadow demoted, got {lead_times}"


def test_drum_residual_recovers_perc_1_and_rejects_clean_kit_artifacts(tmp_path: Path) -> None:
    dur = 4.2
    n_tot = int(dur * SR)
    grid = _make_grid(bpm=120.0, n_bars=2)
    spans = [("verse_1", 0.0, dur)]

    kick = np.zeros(n_tot, dtype=np.float32)
    snare = np.zeros(n_tot, dtype=np.float32)
    hihat = np.zeros(n_tot, dtype=np.float32)
    tamb = np.zeros(n_tot, dtype=np.float32)

    k_hit = _synth_kick(int(0.18 * SR))
    s_hit = _synth_snare(int(0.16 * SR))
    h_hit = _synth_hh(int(0.08 * SR))
    p_hit = _synth_tambourine(int(0.14 * SR))

    for bi in range(8):
        idx = int(bi * 0.5 * SR)
        if bi % 2 == 0:
            _place(kick, k_hit, bi * 0.5)
        else:
            _place(snare, s_hit, bi * 0.5)
        _place(hihat, h_hit, bi * 0.5)
        # Off-beat tambourine hits at .25s offsets not routed into kick/snare/hihat
        t_perc = bi * 0.5 + 0.25
        if t_perc < dur - 0.2:
            _place(tamb, p_hit, t_perc)

    mix_with_perc = kick + snare + hihat + tamb
    clean_mix = kick + snare + hihat

    k_p = tmp_path / "kick.wav"
    s_p = tmp_path / "snare.wav"
    h_p = tmp_path / "hihat.wav"
    m_perc_p = tmp_path / "drums_with_perc.wav"
    m_clean_p = tmp_path / "drums_clean.wav"
    sf.write(k_p, kick, SR, subtype="FLOAT")
    sf.write(s_p, snare, SR, subtype="FLOAT")
    sf.write(h_p, hihat, SR, subtype="FLOAT")
    sf.write(m_perc_p, mix_with_perc, SR, subtype="FLOAT")
    sf.write(m_clean_p, clean_mix + 0.008 * snare, SR, subtype="FLOAT")  # minor separation bleed only

    sub_wavs = {"kick": k_p, "snare": s_p, "hihat": h_p}
    neural_hits = {
        "drum_kick": [PredictedDrumHit("drum_kick", i * 1.0, 112, 0.15, 0.92, 0.1) for i in range(4)],
        "drum_snare": [PredictedDrumHit("drum_snare", 0.5 + i * 1.0, 110, 0.14, 0.90, 0.1) for i in range(4)],
        "drum_closed_hh": [PredictedDrumHit("drum_closed_hh", i * 0.5, 92, 0.06, 0.88, 0.05) for i in range(8)],
    }

    # 1. Neural extraction with tambourine residual emits perc_1 (MIDI 54)
    stems_neural, energy_neural = extract_drum_stems_neural(
        neural_hits, m_perc_p, sub_wavs, grid, spans
    )
    perc_n = next((s for s in stems_neural if s["id"] == "perc_1"), None)
    assert perc_n is not None, f"expected perc_1 recovered, got {[s['id'] for s in stems_neural]}"
    assert perc_n["role"] == StemRole.DRUM_PERC
    assert perc_n["register_low"] == 54 and perc_n["register_high"] == 54
    assert len(perc_n["events"]) >= 6
    assert energy_neural["perc_1"]["verse_1"][0] > 0.0

    # 2. Heuristic extraction with tambourine residual also emits perc_1
    stems_heur, _ = extract_drum_stems(sub_wavs, grid, spans, drums_mix_wav=m_perc_p)
    assert any(s["id"] == "perc_1" and s["role"] == StemRole.DRUM_PERC for s in stems_heur)

    # 3. Clean kit with only separation artifact residual must NOT emit perc_1
    stems_clean, _ = extract_drum_stems_neural(neural_hits, m_clean_p, sub_wavs, grid, spans)
    assert not any(s["id"] == "perc_1" for s in stems_clean), (
        "minor separation bleed artifact must not emit perc_1"
    )
