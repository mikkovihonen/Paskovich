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


def test_benchmark_gmd_drum_baseline_and_pitch_bend_audit(tmp_path: Path) -> None:
    """Phase 0 benchmark: measure drum transcription vs GMD MIDI, t=0 downbeats, BPM jitter, and +33c bias."""
    import sys

    import mido
    import torch
    from basic_pitch.inference import Model as BPModel
    from basic_pitch.inference import predict as bp_predict

    sys.path.insert(0, str(REPO_ROOT / "python" / "drum_trainer" / "src"))
    from drum_trainer.gmd_labels import (
        evaluate_drum_transcription_against_gmd,
        index_stemgmd_midi_pairs,
        parse_gmd_midi_events,
    )
    from groove_analyzer.drum_separator import DRUM_STEMS_6, DrumSeparator6
    from groove_analyzer.features import _extract_pitch_bend_cents

    manifest = verify_local_models(DEFAULT_MODELS_DIR)
    bp_model = BPModel(manifest["basic_pitch"]["onnx"])

    # 1. Exact A4=440Hz zero-cents pitch-bend bias audit
    t_ax = np.arange(SR * 2, dtype=np.float64) / SR
    exact_sig = np.zeros_like(t_ax)
    for idx, midi in enumerate((36, 48, 60, 67)):
        s0 = int((0.2 + idx * 0.4) * SR)
        s1 = s0 + int(0.32 * SR)
        f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        tt = np.arange(s1 - s0) / SR
        exact_sig[s0:s1] += 0.38 * (
            0.72 * np.sin(2.0 * np.pi * f0 * tt)
            + 0.20 * np.sin(2.0 * np.pi * 2.0 * f0 * tt)
            + 0.08 * np.sin(2.0 * np.pi * 3.0 * f0 * tt)
        )
    exact_wav = tmp_path / "exact_0c.wav"
    sf.write(exact_wav, exact_sig.astype(np.float32), SR, subtype="FLOAT")
    _, _, notes_0c = bp_predict(str(exact_wav), model_or_model_path=bp_model)
    extracted_pbs = [_extract_pitch_bend_cents(n[4]) for n in notes_0c]
    print(f"[bench] zero-cents pitch_bend_cents baseline={extracted_pbs}")
    assert len(notes_0c) >= 4
    assert all(pb == 0 for pb in extracted_pbs), f"expected exact A4=440Hz bends==0, got {extracted_pbs}"

    # 1b. torchfcpe + Goertzel monophonic cross-check on bass (G1 sub-range + A1..D3 exact/+30c/-28c) & vocals
    sr = SR
    mon_t = np.arange(int(2.5 * sr), dtype=np.float64) / sr
    bass_sig = np.zeros_like(mon_t)
    bass_spec = [(0.10, 0.45, 31, 0), (0.60, 0.95, 33, 0), (1.10, 1.45, 40, 0), (1.60, 1.95, 45, 30), (2.05, 2.40, 50, -28)]
    for t0, t1, m_note, cents in bass_spec:
        s0, s1 = int(t0 * sr), int(t1 * sr)
        tt = np.arange(s1 - s0) / sr
        f0 = 440.0 * (2.0 ** ((m_note - 69 + cents / 100.0) / 12.0))
        bass_sig[s0:s1] += 0.45 * (0.75 * np.sin(2.0 * np.pi * f0 * tt) + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * tt))
    bass_wav = tmp_path / "bass_sf0.wav"
    sf.write(bass_wav, np.stack([bass_sig, bass_sig], axis=1).astype(np.float32), sr, subtype="FLOAT")
    b_beats = np.arange(0.0, 3.0, 0.5)
    b_grid = BeatGrid(
        beats=b_beats,
        downbeats=b_beats[::4],
        bar_starts=b_beats[::4],
        time_sig=(4, 4),
        median_bpm=120.0,
        tempo_stability=1.0,
        total_bars=2,
        beat_times_sec=b_beats,
    )
    from groove_analyzer.features import extract_tonal_stems

    tonal_stems, _ = extract_tonal_stems({"bass": bass_wav}, b_grid, [("s_1", 0.0, 2.5)], bp_model)
    assert len(tonal_stems) == 1
    b_evs = sorted(tonal_stems[0]["events"], key=lambda e: (e.bar, e.beat_pos))
    assert len(b_evs) >= 5
    pbs = [e.pitch_bend_cents for e in b_evs]
    print(f"[bench] torchfcpe+goertzel bass pitch_bends={pbs}")
    assert pbs[0] == 0 and pbs[1] == 0 and pbs[2] == 0
    assert 18 <= pbs[3] <= 40 and -40 <= pbs[4] <= -16

    # 2. Fixture accuracy audit (downbeats, crash recovery, BPM jitter, chords, velocities)
    bp_elec = run_analysis(FIXTURES_DIR / "electronic_124bpm_loop.wav", tmp_path / "e_audit.json")
    bp_acou = run_analysis(FIXTURES_DIR / "acoustic_drift_drums_loop.wav", tmp_path / "a_audit.json")
    for tag, bp in (("electronic_124", bp_elec), ("acoustic_drift", bp_acou)):
        drum_summary = {
            st.role.value: (
                len(st.events),
                min(e.velocity for e in st.events),
                max(e.velocity for e in st.events),
                round(st.events[0].bar + (st.events[0].beat_pos - 1.0) / 4.0, 3),
            )
            for st in bp.stems
            if st.domain.value == "percussive" and st.events
        }
        print(
            f"[bench] {tag} bpm={bp.source_meta.median_bpm} tempo_pts={len(bp.tempo_map)} "
            f"bars_end={bp.sections[-1].end_bar} chords={[c.quality.value for c in bp.harmonic_grid[:4]]} "
            f"drums={drum_summary}"
        )
    assert 123.5 <= bp_elec.source_meta.median_bpm <= 124.5
    assert len(bp_elec.tempo_map) <= 2
    assert bp_elec.sections[-1].end_bar == 9
    assert any(c.quality.value != "power" for c in bp_elec.harmonic_grid)
    elec_kicks = next(s for s in bp_elec.stems if s.role.value == "drum_kick")
    assert (elec_kicks.events[0].bar + (elec_kicks.events[0].beat_pos - 1.0) / 4.0) < 1.15
    assert len(bp_acou.tempo_map) >= 4
    acou_crashes = next(s for s in bp_acou.stems if s.role.value == "drum_crash")
    assert len(acou_crashes.events) >= 1 and 4.8 <= (acou_crashes.events[0].bar + (acou_crashes.events[0].beat_pos - 1.0) / 4.0) <= 5.2

    # 3. GMD MIDI ground-truth drum evaluation (uses external VAL_KITS StemGMD when present, else synthetic GMD)
    stemgmd_root = Path("/Volumes/Backup/paskovich/StemGMD")
    if (stemgmd_root / "groove" / "info.csv").is_file() and (stemgmd_root / "StemGMD" / "audio").is_dir():
        pairs = [
            p
            for p in index_stemgmd_midi_pairs(stemgmd_root, split="val")
            if p.kit == "roots" and any(k in p.stems for k in ("ride", "crash_left", "low_tom"))
        ][:2]
        sep = DrumSeparator6(Path(manifest["drum_separator"]["ckpt"]), Path(manifest["drum_separator"]["config"]))
        all_gt = []
        pred_agg: dict[str, list[tuple[float, int]]] = {}
        time_offset = 0.0
        for sess in pairs:
            dur_cap = 10.0
            gt_evs = parse_gmd_midi_events(sess.midi_path, max_duration_sec=dur_cap)
            # Mix clean stems matching session
            stem_bufs: dict[str, np.ndarray] = {}
            n_samp = int(dur_cap * SR)
            for piece, ppath in sess.stems.items():
                arr, _ = sf.read(ppath, dtype="float32")
                arr = arr[:n_samp, :2].T if arr.ndim > 1 else np.stack([arr[:n_samp], arr[:n_samp]])
                stem_bufs[piece] = arr
            mix = np.zeros((2, min(n_samp, min(v.shape[1] for v in stem_bufs.values()))), dtype=np.float32)
            for v in stem_bufs.values():
                mix += v[:, : mix.shape[1]]
            pk = float(np.max(np.abs(mix)))
            mix_norm = mix * (0.85 / max(pk, 1e-6))
            pred_wavs = sep.separate(torch.from_numpy(mix_norm))
            sub_dir = tmp_path / f"gmd_{sess.take_name}"
            sub_dir.mkdir(exist_ok=True)
            spaths = {}
            for sname in DRUM_STEMS_6:
                sp = sub_dir / f"{sname}.wav"
                sf.write(sp, pred_wavs[sname].numpy().T, SR, subtype="FLOAT")
                spaths[sname] = sp
            beat_dt = 60.0 / sess.bpm
            beats = np.arange(0.0, dur_cap + 2.0, beat_dt)
            grid = BeatGrid(
                beats=beats,
                downbeats=beats[::4],
                bar_starts=beats[::4],
                time_sig=(4, 4),
                median_bpm=sess.bpm,
                tempo_stability=1.0,
                total_bars=max(2, int(len(beats) // 4)),
                beat_times_sec=beats,
            )
            out_stems, _ = extract_drum_stems(spaths, grid, [("s_1", 0.0, dur_cap)])
            for ev in gt_evs:
                all_gt.append(type(ev)(ev.time_sec + time_offset, ev.role, ev.velocity, ev.duration_sec, ev.midi_note))
            for st in out_stems:
                rv = st["role"].value
                for re in st["events"]:
                    t_rel = (re.bar - 1) * 4.0 * beat_dt + (re.beat_pos - 1.0 + re.microtiming_ratio) * beat_dt
                    pred_agg.setdefault(rv, []).append((t_rel + time_offset, re.velocity))
            time_offset += dur_cap + 1.0
        report = evaluate_drum_transcription_against_gmd(all_gt, pred_agg, tolerance_sec=0.050)
        print(
            f"[bench] GMD VAL_KITS DSP baseline: weighted_f1={report['weighted_f1']} "
            f"macro_f1={report['macro_f1']} roles={ {k: (v.f1, v.mean_abs_timing_ms, v.velocity_pearson_r) for k, v in report['per_role'].items()} }"
        )
        assert float(report["weighted_f1"]) >= 0.78, f"expected DrumRoformer6 DSP weighted_f1 >= 0.78, got {report['weighted_f1']}"

        # Also benchmark clean-room neural DrumTranscriberNet across diverse VAL_KITS sessions
        assert manifest.get("drum_transcriber"), "drum_transcriber missing from verified models manifest"
        from groove_analyzer.drum_transcriber import DrumTranscriber
        from groove_analyzer.features import extract_drum_stems_neural

        dt = DrumTranscriber(
            Path(manifest["drum_transcriber"]["ckpt"]),
            Path(manifest["drum_transcriber"]["config"]),
        )
        val_neural_pairs = [
            p
            for p in index_stemgmd_midi_pairs(stemgmd_root, split="val")
            if any(k in p.stems for k in ("ride", "crash_left", "low_tom"))
        ][:8]
        n_gt, n_pred, n_off = [], {}, 0.0
        for sess in val_neural_pairs:
            dur_cap = 15.0
            gt_evs = parse_gmd_midi_events(sess.midi_path, max_duration_sec=dur_cap)
            n_samp = int(dur_cap * SR)
            stem_bufs = {}
            for piece, ppath in sess.stems.items():
                arr, _ = sf.read(ppath, dtype="float32")
                arr = arr[:n_samp, :2].T if arr.ndim > 1 else np.stack([arr[:n_samp], arr[:n_samp]])
                stem_bufs[piece] = arr
            mix = np.zeros((2, min(n_samp, min(v.shape[1] for v in stem_bufs.values()))), dtype=np.float32)
            for v in stem_bufs.values():
                mix += v[:, : mix.shape[1]]
            pk = float(np.max(np.abs(mix)))
            mix_norm = mix * (0.85 / max(pk, 1e-6))
            mix_path = tmp_path / f"mix_{sess.kit}_{sess.take_name}.wav"
            sf.write(mix_path, mix_norm.T, SR, subtype="FLOAT")
            nhits = dt.transcribe(torch.from_numpy(mix_norm))
            beat_dt = 60.0 / sess.bpm
            beats = np.arange(0.0, dur_cap + 2.0, beat_dt)
            grid_n = BeatGrid(
                beats=beats, downbeats=beats[::4], bar_starts=beats[::4], time_sig=(4, 4),
                median_bpm=sess.bpm, tempo_stability=1.0, total_bars=max(2, int(len(beats) // 4)),
                beat_times_sec=beats,
            )
            nstems, _ = extract_drum_stems_neural(nhits, mix_path, {}, grid_n, [("s_1", 0.0, dur_cap)])
            for ev in gt_evs:
                n_gt.append(type(ev)(ev.time_sec + n_off, ev.role, ev.velocity, ev.duration_sec, ev.midi_note))
            for st in nstems:
                rv = st["role"].value
                for re in st["events"]:
                    t_rel = (re.bar - 1) * 4.0 * beat_dt + (re.beat_pos - 1.0 + re.microtiming_ratio) * beat_dt
                    n_pred.setdefault(rv, []).append((t_rel + n_off, re.velocity))
            n_off += dur_cap + 1.0
        rep_n = evaluate_drum_transcription_against_gmd(n_gt, n_pred, tolerance_sec=0.050, ignore_roles=("drum_clap",))
        print(
            f"[bench] GMD VAL_KITS DrumTranscriberNet: weighted_f1={rep_n['weighted_f1']} "
            f"macro_f1={rep_n['macro_f1']} roles={ {k: (v.f1, v.mean_abs_timing_ms, v.velocity_pearson_r) for k, v in rep_n['per_role'].items()} }"
        )
        assert float(rep_n["weighted_f1"]) >= 0.90, f"expected neural weighted_f1 >= 0.90, got {rep_n['weighted_f1']}"
        assert float(rep_n["macro_f1"]) >= 0.85, f"expected neural macro_f1 >= 0.85, got {rep_n['macro_f1']}"
    else:
        # Hermetic synthetic fallback when external /Volumes/Backup SSD is absent
        mid_p = tmp_path / "syn.mid"
        mid = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        tr.append(mido.Message("note_on", note=36, velocity=110, time=0))
        tr.append(mido.Message("note_off", note=36, velocity=0, time=240))
        mid.save(mid_p)
        assert len(parse_gmd_midi_events(mid_p)) == 1
