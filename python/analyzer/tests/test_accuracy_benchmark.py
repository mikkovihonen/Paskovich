"""Ground-truth MIR accuracy benchmark harness for stemming, transcription, beats, and chords.

Measures repeatability, cross-stem bleed hallucinations, BeatGrid downbeat alignment
across tempo drift/beat skips, and harmonic chord chatter/accuracy.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from groove_analyzer.features import (
    BeatGrid,
    build_beat_grid,
    extract_drum_stems,
    extract_harmonic_grid,
    extract_tonal_stems,
)
from groove_analyzer.model_manager import DEFAULT_MODELS_DIR, verify_local_models
from groove_analyzer.models import PitchClass, ScaleKind
from groove_analyzer.pipeline import run_analysis

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
SR = 44100


def _midi_hz(midi: int) -> float:
    return float(440.0 * (2.0 ** ((midi - 69) / 12.0)))


def _synth_kick(sr: int = SR, dur: float = 0.28) -> np.ndarray:
    t = np.arange(int(dur * sr), dtype=np.float64) / sr
    freq = 48.0 + 95.0 * np.exp(-t / 0.022)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    env = np.minimum(1.0, t / 0.002) * np.exp(-t / 0.085)
    return (0.75 * env * np.sin(phase)).astype(np.float32)


def _synth_snare(rng: np.random.Generator, sr: int = SR, dur: float = 0.22) -> np.ndarray:
    t = np.arange(int(dur * sr), dtype=np.float64) / sr
    body = 0.45 * np.sin(2.0 * np.pi * 188.0 * t) * np.exp(-t / 0.055)
    noise = 0.45 * rng.standard_normal(len(t)) * np.exp(-t / 0.075)
    env = np.minimum(1.0, t / 0.001)
    return (env * (body + noise)).astype(np.float32)


def _synth_closed_hh(rng: np.random.Generator, sr: int = SR, dur: float = 0.08) -> np.ndarray:
    t = np.arange(int(dur * sr), dtype=np.float64) / sr
    raw = rng.standard_normal(len(t))
    # Simple 1st-order difference pushes energy above 6 kHz cleanly without SciPy dep edge cases.
    hp = np.diff(raw, prepend=raw[0])
    env = np.minimum(1.0, t / 0.001) * np.exp(-t / 0.022)
    return (0.35 * env * hp).astype(np.float32)


def _synth_harmonic_note(
    midi: int,
    dur: float,
    *,
    cents: float = 0.0,
    amp: float = 0.35,
    sr: int = SR,
) -> np.ndarray:
    t = np.arange(max(64, int(dur * sr)), dtype=np.float64) / sr
    f0 = _midi_hz(midi) * (2.0 ** (cents / 1200.0))
    sig = (
        0.70 * np.sin(2.0 * np.pi * f0 * t)
        + 0.22 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
    )
    attack = np.minimum(1.0, t / 0.010)
    release_n = min(len(t), int(0.025 * sr))
    env = attack.copy()
    if release_n > 0:
        env[-release_n:] *= np.linspace(1.0, 0.0, release_n)
    return (amp * env * sig).astype(np.float32)


def _place(buf: np.ndarray, hit: np.ndarray, t_sec: float, gain: float = 1.0) -> None:
    s0 = int(round(t_sec * SR))
    if s0 >= len(buf):
        return
    n = min(len(hit), len(buf) - s0)
    if n > 0:
        buf[s0 : s0 + n] += gain * hit[:n]


def _make_clean_band_mix(tmp_dir: Path) -> tuple[Path, dict[str, list[float]]]:
    """Build 8-second 120 BPM mix with kick, snare, closed_hh, bass, arp_guitar (NO ride, NO toms)."""
    dur = 8.0
    n = int(dur * SR)
    rng = np.random.default_rng(12345)
    mix = np.zeros(n, dtype=np.float32)
    kick_wav = _synth_kick()
    snare_wav = _synth_snare(rng)
    hh_wav = _synth_closed_hh(rng)

    expected_times: dict[str, list[float]] = {"kick": [], "snare": [], "hh": [], "bass": []}
    beat_dur = 0.5
    for beat_idx in range(16):
        t0 = beat_idx * beat_dur
        if beat_idx % 2 == 0:
            _place(mix, kick_wav, t0)
            expected_times["kick"].append(t0)
        if beat_idx % 4 in (1, 3):
            _place(mix, snare_wav, t0)
            expected_times["snare"].append(t0)
        for sub in (0.0, 0.25):
            _place(mix, hh_wav, t0 + sub)
            expected_times["hh"].append(t0 + sub)
        bass_midi = 36 if (beat_idx // 4) % 2 == 0 else 43
        _place(mix, _synth_harmonic_note(bass_midi, 0.42, amp=0.38), t0)
        expected_times["bass"].append(t0)

    # Arpeggiated guitar pattern (single notes spaced by 0.25s)
    arp_notes = [60, 64, 67, 72] * 8
    for idx, midi in enumerate(arp_notes):
        _place(mix, _synth_harmonic_note(midi, 0.22, amp=0.22), idx * 0.25)

    out = tmp_dir / "clean_band_mix.wav"
    sf.write(out, np.stack([mix, mix], axis=1), SR, subtype="FLOAT")
    return out, expected_times


def compute_downbeat_f1(
    downbeats_true: list[float],
    grid: BeatGrid,
    tolerance_sec: float = 0.075,
) -> float:
    pred = list(float(t) for t in grid.bar_starts)
    if not pred or not downbeats_true:
        return 0.0
    matched = 0
    used = set()
    for t_true in downbeats_true:
        best_i = None
        best_d = tolerance_sec + 1.0
        for i, t_pred in enumerate(pred):
            if i in used:
                continue
            d = abs(t_pred - t_true)
            if d <= tolerance_sec and d < best_d:
                best_d = d
                best_i = i
        if best_i is not None:
            used.add(best_i)
            matched += 1
    prec = matched / len(pred)
    rec = matched / len(downbeats_true)
    return 0.0 if (prec + rec) == 0 else 2.0 * prec * rec / (prec + rec)


def test_benchmark_repeatability_and_baseline_metrics(tmp_path: Path) -> None:
    assert (DEFAULT_MODELS_DIR / "models_manifest.json").is_file()
    fixture = FIXTURES_DIR / "electronic_124bpm_loop.wav"
    assert fixture.is_file()

    # Phase 1 gate: deterministic repeatability for default htdemucs_ft and fast_mode=True.
    out_ft_1 = tmp_path / "ft1.json"
    out_ft_2 = tmp_path / "ft2.json"
    bp1 = run_analysis(fixture, out_ft_1, fast_mode=False)
    bp2 = run_analysis(fixture, out_ft_2, fast_mode=False)

    sha1 = hashlib.sha256(out_ft_1.read_bytes()).hexdigest()
    sha2 = hashlib.sha256(out_ft_2.read_bytes()).hexdigest()
    print(f"[bench] ft repeatability match={sha1 == sha2} sha1={sha1[:12]} sha2={sha2[:12]}")
    assert sha1 == sha2
    assert len(bp1.stems) >= 3
    assert len(bp2.stems) >= 3

    out_fast_1 = tmp_path / "fast1.json"
    out_fast_2 = tmp_path / "fast2.json"
    bp_f1 = run_analysis(fixture, out_fast_1, fast_mode=True)
    bp_f2 = run_analysis(fixture, out_fast_2, fast_mode=True)
    sha_f1 = hashlib.sha256(out_fast_1.read_bytes()).hexdigest()
    sha_f2 = hashlib.sha256(out_fast_2.read_bytes()).hexdigest()
    print(f"[bench] fast repeatability match={sha_f1 == sha_f2} sha1={sha_f1[:12]} sha2={sha_f2[:12]}")
    assert sha_f1 == sha_f2
    assert len(bp_f1.stems) >= 3
    assert len(bp_f2.stems) >= 3


def test_benchmark_beatgrid_and_bleed_and_chord_metrics(tmp_path: Path) -> None:
    manifest = verify_local_models(DEFAULT_MODELS_DIR)
    from basic_pitch.inference import Model as BPModel

    # 1. Measure downbeat alignment metric under a dropped-beat glitch in Beat This!
    # True 4/4 bars at 120 BPM (8 bars = 32 beats, downbeats at 0, 2, 4, ..., 14s),
    # with beat index 6 (t = 3.0s) dropped from `beats`.
    beats_true = [i * 0.5 for i in range(32)]
    downbeats_true = [i * 2.0 for i in range(8)]
    beats_with_skip = [b for idx, b in enumerate(beats_true) if idx != 6]
    grid, _ = build_beat_grid(beats_with_skip, downbeats_true, duration_sec=16.0)
    db_f1 = compute_downbeat_f1(downbeats_true, grid)
    print(f"[bench] dropped-beat downbeat_f1={db_f1:.3f}")
    assert db_f1 >= 0.95, f"expected all-downbeat alignment recovery >= 0.95, got {db_f1:.3f}"

    # 2. Clean 4-instrument synthetic mix benchmark (bleed suppression under default htdemucs_ft)
    mix_path, _ = _make_clean_band_mix(tmp_path)
    bp_mix = run_analysis(mix_path, tmp_path / "clean_band.json", fast_mode=False)
    bleed_roles = {s.role.value: len(s.events) for s in bp_mix.stems}
    print(f"[bench] synthetic clean_band stems={bleed_roles}")
    assert any(s.id == "kick_1" for s in bp_mix.stems)
    for forbidden in ("vocal_melody", "drum_tom_hi", "drum_tom_mid", "drum_tom_low", "drum_ride", "drum_crash"):
        assert forbidden not in bleed_roles, f"unexpected bleed stem emitted: {forbidden}={bleed_roles.get(forbidden)}"
    for required in ("drum_kick", "drum_snare", "drum_closed_hh", "bass"):
        assert required in bleed_roles, f"missing expected stem: {required}"

    # 3. Harmonic grid stability metric on detuned (-18 cents) triad+7th progression (C -> Am -> F -> G7)
    prog = [
        (60, 64, 67),       # C
        (57, 60, 64),       # Am
        (53, 57, 60),       # F
        (55, 59, 62, 65),   # G7
    ]
    n_harm = int(8.0 * SR)
    harm = np.zeros(n_harm, dtype=np.float32)
    bass_wav = np.zeros(n_harm, dtype=np.float32)
    for bar_i, chord_tones in enumerate(prog):
        t0 = bar_i * 2.0
        _place(bass_wav, _synth_harmonic_note(chord_tones[0] - 24, 1.9, cents=-18.0, amp=0.4), t0)
        for p in chord_tones:
            _place(harm, _synth_harmonic_note(p, 1.9, cents=-18.0, amp=0.22), t0)

    harm_p = tmp_path / "other.wav"
    bass_p = tmp_path / "bass.wav"
    sf.write(harm_p, np.stack([harm, harm], axis=1), SR, subtype="FLOAT")
    sf.write(bass_p, np.stack([bass_wav, bass_wav], axis=1), SR, subtype="FLOAT")
    beats_h = [i * 0.5 for i in range(16)]
    grid_h, _ = build_beat_grid(beats_h, beats_h[::4], 8.0)

    bp_model = BPModel(manifest["basic_pitch"]["onnx"])
    tonal_stems, _ = extract_tonal_stems(
        {"bass": bass_p, "other": harm_p},
        grid_h,
        [("verse_1", 0.0, 8.0)],
        bp_model,
    )
    bass_stem = next(s for s in tonal_stems if s["id"] == "bass_1")
    det_key, det_scale, chords = extract_harmonic_grid({"bass": bass_p, "other": harm_p}, grid_h)
    print(
        f"[bench] detuned prog: key={det_key.value} {det_scale.value} "
        f"chords={len(chords)} bass_reg=({bass_stem['register_low']}, {bass_stem['register_high']})"
    )
    assert det_key == PitchClass.C
    assert det_scale == ScaleKind.MAJOR
    assert 3 <= len(chords) <= 5
    assert len(bass_stem["events"]) >= 4
    assert bass_stem["robust_register_low"] >= 28 and bass_stem["robust_register_high"] <= 40

    # 4. Drum stem F0 classification baseline sanity on isolated clean kick vs ride silence
    silent_ride = tmp_path / "ride.wav"
    quiet_noise = (0.0025 * np.random.default_rng(7).standard_normal((SR * 2, 2))).astype(np.float32)
    sf.write(silent_ride, quiet_noise, SR, subtype="FLOAT")
    drum_stems, _ = extract_drum_stems({"ride": silent_ride}, grid_h, [("verse_1", 0.0, 2.0)])
    quiet_hits = sum(len(s["events"]) for s in drum_stems)
    print(f"[bench] quiet noise ride hits={quiet_hits}")
    assert quiet_hits == 0
