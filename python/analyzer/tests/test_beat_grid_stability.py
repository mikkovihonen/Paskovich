"""Phase 1 regression tests for Beat This! overlap-add, DBN, click-lock, rubato, pickup, and /8 meters."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from groove_analyzer.features import build_beat_grid
from groove_analyzer.model_manager import DEFAULT_MODELS_DIR, verify_local_models
from groove_analyzer.pipeline import _track_beats_beat_this


def _synth_drum_loop(dur: float, bpm: float, start_drum_bar: int = 0, sr: int = 44100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_samples = int(sr * dur)
    rng = np.random.default_rng(7)
    drums = np.zeros(n_samples, dtype=np.float32)
    beat_period = 60.0 / bpm
    gt_beats = np.arange(0.0, dur - 0.05, beat_period)
    pad_t = np.arange(n_samples, dtype=np.float32) / sr
    pad = (0.14 * np.sin(2.0 * np.pi * 220.0 * pad_t) + 0.08 * np.sin(2.0 * np.pi * 330.0 * pad_t)).astype(np.float32)
    for bi, bt in enumerate(gt_beats):
        if bi < start_drum_bar * 4:
            continue
        i0 = int(round(bt * sr))
        length = min(n_samples - i0, int(0.18 * sr))
        lt = np.arange(length, dtype=np.float32) / sr
        if bi % 4 in (0, 2):
            f_inst = 52.0 + 140.0 * np.exp(-lt / 0.018)
            drums[i0 : i0 + length] += 0.90 * np.sin(2.0 * np.pi * np.cumsum(f_inst) / sr) * np.exp(-lt / 0.06)
        else:
            drums[i0 : i0 + length] += (
                0.50 * np.sin(2.0 * np.pi * 180.0 * lt) * np.exp(-lt / 0.03)
                + 0.35 * rng.normal(0.0, 1.0, length).astype(np.float32) * np.exp(-lt / 0.025)
            )
    mix = (0.85 * drums + pad).astype(np.float32)
    return mix, drums, gt_beats


def test_65s_drum_machine_no_chunk_drift_or_catchup(tmp_path: Path) -> None:
    """Verify >60s 124 BPM drum machine locks click-steady with zero 29.76s catch-up anomalies."""
    manifest = verify_local_models(DEFAULT_MODELS_DIR)
    sr = 44100
    dur = 65.0
    n_samples = int(sr * dur)
    rng = np.random.default_rng(7)
    drums = np.zeros(n_samples, dtype=np.float32)
    beat_period = 60.0 / 124.0
    gt_beats = np.arange(0.0, dur - 0.05, beat_period)
    for bi, bt in enumerate(gt_beats):
        i0 = int(round(bt * sr))
        length = min(n_samples - i0, int(0.18 * sr))
        lt = np.arange(length, dtype=np.float32) / sr
        if bi % 4 == 0:
            f_inst = 52.0 + 140.0 * np.exp(-lt / 0.018)
            drums[i0 : i0 + length] += 0.90 * np.sin(2.0 * np.pi * np.cumsum(f_inst) / sr) * np.exp(-lt / 0.06)
        else:
            drums[i0 : i0 + length] += (
                0.50 * np.sin(2.0 * np.pi * 180.0 * lt) * np.exp(-lt / 0.03)
                + 0.35 * rng.normal(0.0, 1.0, length).astype(np.float32) * np.exp(-lt / 0.025)
            )
    # Inject a 2-bar quiet wash breakdown right past the legacy 29.76s boundary
    bd0 = int(round(16 * 4 * beat_period * sr))
    bd1 = int(round(18 * 4 * beat_period * sr))
    t_bd = np.arange(bd1 - bd0, dtype=np.float32) / sr
    mix = drums.copy()
    mix[bd0:bd1] = 0.06 * np.sin(2.0 * np.pi * 220.0 * t_bd)
    drums[bd0:bd1] = 0.0

    mix_p = tmp_path / "dm_124_65s_mix.wav"
    drums_p = tmp_path / "dm_124_65s_drums.wav"
    sf.write(mix_p, np.stack([mix, mix], axis=1), sr, subtype="FLOAT")
    sf.write(drums_p, np.stack([drums, drums], axis=1), sr, subtype="FLOAT")

    beats_s, downbeats_s = _track_beats_beat_this(mix_p, manifest, drums_wav_path=drums_p)
    grid, tempo_map = build_beat_grid(beats_s, downbeats_s, dur)

    assert abs(grid.median_bpm - 124.0) < 0.05, f"expected 124.0 BPM, got {grid.median_bpm}"
    assert len(tempo_map) == 1, f"expected steady click lock (1 tempo point), got {tempo_map}"
    assert grid.tempo_stability >= 0.90
    errs_ms = np.abs(grid.beat_times_sec - grid.beat_times_sec[0] - beat_period * np.arange(len(grid.beat_times_sec))) * 1000.0
    assert float(np.max(errs_ms)) <= 5.0, f"max steady beat drift {float(np.max(errs_ms)):.2f} ms > 5 ms"


def test_smooth_rubato_compound_6_8_and_pickup_bar() -> None:
    """Verify live rubato smoothing, 6/8 quarter-note BPM normalization, and partial pickup bar alignment."""
    # 1. Rubato curve (96 -> 128 -> 104 BPM) with a single-beat +/-22 ms glitch
    dt_bars = np.concatenate([
        np.full(16, 60.0 / 96.0),
        np.linspace(60.0 / 96.0, 60.0 / 128.0, 16),
        np.linspace(60.0 / 128.0, 60.0 / 104.0, 16),
    ])
    rub_beats = np.concatenate([[0.0], np.cumsum(dt_bars)])
    rub_glitch = rub_beats.copy()
    rub_glitch[20] += 0.022
    grid_rub, tmap_rub = build_beat_grid(rub_glitch, rub_beats[::4], float(rub_beats[-1] + 0.5))
    assert len(tmap_rub) >= 3
    adj_bpms = 60.0 / np.diff(grid_rub.beat_times_sec)
    max_step_bpm = float(np.max(np.abs(np.diff(adj_bpms))))
    assert max_step_bpm <= 6.0, f"expected smooth rubato curve, saw step jump {max_step_bpm:.2f} BPM"
    # Verify final integrated tempo_map time_sec matches TempoPoint BPM integrals within 5 ms
    cum_t = 0.0
    for idx in range(len(tmap_rub) - 1):
        bar_diff = tmap_rub[idx + 1].bar - tmap_rub[idx].bar
        cum_t += (bar_diff * 4.0 * 60.0) / tmap_rub[idx].bpm
        assert abs(cum_t - tmap_rub[idx + 1].time_sec) <= 0.005

    # 2. Compound 6/8 meter @ 90 dotted-quarter BPM (270 eighths/min -> 135 quarter-note DAW BPM)
    eighth_dt = 60.0 / 270.0
    beats_68 = [i * eighth_dt for i in range(48)]  # 8 bars of 6/8
    downs_68 = beats_68[::6]
    grid_68, tmap_68 = build_beat_grid(beats_68, downs_68, 48 * eighth_dt + 0.1)
    assert grid_68.time_sig == (6, 8)
    assert abs(grid_68.median_bpm - 135.0) <= 0.15, f"expected 135 quarter-BPM for 6/8@90, got {grid_68.median_bpm}"
    assert len(tmap_68) == 1
    assert tmap_68[0].time_sig == (6, 8)
    assert abs(tmap_68[0].bpm - 135.0) <= 0.15

    # 3. Partial pickup bar (2 pickup beats at 0.0s, 0.5s before Bar 1 downbeat at 1.0s)
    beats_pu = [0.0, 0.5] + [1.0 + i * 0.5 for i in range(16)]
    downs_pu = [1.0 + i * 2.0 for i in range(4)]
    grid_pu, tmap_pu = build_beat_grid(beats_pu, downs_pu, 9.5)
    assert grid_pu.bar_bpbs is not None and grid_pu.bar_bpbs[0] == 2 and grid_pu.bar_bpbs[1] == 4
    assert len(tmap_pu) >= 2
    assert tmap_pu[0].bar == 1 and tmap_pu[0].time_sig == (2, 4)
    assert tmap_pu[1].bar == 2 and tmap_pu[1].time_sig == (4, 4)


def test_drumless_intro_to_drop_continuity_and_t0_beat_recovery(tmp_path: Path) -> None:
    """Verify 2-pass drum anchoring hits t=0 and projects drop phase seamlessly across drumless intro."""
    manifest = verify_local_models(DEFAULT_MODELS_DIR)
    sr = 44100
    dur = 28.0
    mix, drums, gt_beats = _synth_drum_loop(dur, bpm=124.0, start_drum_bar=4, sr=sr)
    mix_p = tmp_path / "intro_drop_mix.wav"
    drums_p = tmp_path / "intro_drop_drums.wav"
    sf.write(mix_p, np.stack([mix, mix], axis=1), sr, subtype="FLOAT")
    sf.write(drums_p, np.stack([drums, drums], axis=1), sr, subtype="FLOAT")

    neural_hits = {
        "drum_kick": [
            SimpleNamespace(role="drum_kick", time_sec=float(bt), velocity=115, duration_sec=0.1, confidence=0.95, sustain_prob=0.1)
            for bi, bt in enumerate(gt_beats)
            if bi >= 16 and bi % 2 == 0
        ],
        "drum_snare": [
            SimpleNamespace(role="drum_snare", time_sec=float(bt), velocity=108, duration_sec=0.1, confidence=0.92, sustain_prob=0.1)
            for bi, bt in enumerate(gt_beats)
            if bi >= 16 and bi % 2 == 1
        ],
    }
    anchors_out: list[float] = []
    beats_s, downbeats_s = _track_beats_beat_this(
        mix_p,
        manifest,
        drums_wav_path=drums_p,
        neural_drum_hits=neural_hits,
        anchor_times_out=anchors_out,
    )
    grid, tempo_map = build_beat_grid(
        beats_s,
        downbeats_s,
        dur,
        drum_anchor_times=anchors_out,
    )
    assert abs(grid.median_bpm - 124.0) <= 0.05
    assert len(tempo_map) == 1
    assert abs(grid.beat_times_sec[0] - 0.0) <= 0.004, f"expected t=0 beat recovery, got {grid.beat_times_sec[0]:.4f}s"
    n_cmp = min(len(grid.beat_times_sec), len(gt_beats))
    errs_ms = np.abs(grid.beat_times_sec[:n_cmp] - gt_beats[:n_cmp]) * 1000.0
    assert float(np.median(errs_ms)) <= 3.0, f"expected <= 3ms median phase err, got {float(np.median(errs_ms)):.2f}ms"
    assert float(np.max(errs_ms)) <= 5.0, f"expected <= 5ms max intro-to-drop err, got {float(np.max(errs_ms)):.2f}ms"


def test_rubato_zero_dc_and_partial_outro_bar_no_tempo_spike() -> None:
    """Verify beat-0 outlier causes zero DC bias in rubato mode and partial tail bars do not spike BPM."""
    # 16 bars + 3-beat partial bar at 138 BPM with smooth +-2 BPM vibrato and -18 ms outlier on beat 0
    bpms = 138.0 + 2.0 * np.sin(np.linspace(0.0, 2.0 * np.pi, 67))
    dts = 60.0 / bpms
    gt_beats = np.concatenate([[0.0], np.cumsum(dts)])
    raw_beats = gt_beats.copy()
    raw_beats[0] += 0.018  # +18 ms outlier on beat 0 alone
    raw_beats[19] -= 0.016
    raw_downs = raw_beats[::4]
    dur = float(gt_beats[-1] + 0.12)

    grid, tempo_map = build_beat_grid(
        raw_beats,
        raw_downs,
        dur,
        drum_anchor_times=gt_beats,
    )
    max_tmap_bpm = max(tp.bpm for tp in tempo_map)
    assert max_tmap_bpm <= 145.0, f"partial final bar caused bogus BPM spike: {tempo_map}"
    errs_ms = (grid.beat_times_sec[: len(gt_beats)] - gt_beats) * 1000.0
    med_dc_ms = abs(float(np.median(errs_ms[1:-1])))
    assert med_dc_ms <= 4.0, f"expected near-zero median DC shift in rubato mode, got {med_dc_ms:.2f}ms"
