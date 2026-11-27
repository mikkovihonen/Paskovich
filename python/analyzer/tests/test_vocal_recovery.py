"""Phase 2 regression tests for MIT MelBandRoformer vocal isolation, vibrato glue, and attack backtracking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from groove_analyzer.features import BeatGrid, extract_tonal_stems
from groove_analyzer.model_manager import DEFAULT_MODELS_DIR, verify_local_models
from groove_analyzer.vocal_separator import separate_vocals_and_instrumental


def test_melbandroformer_vocal_separation_glues_vibrato_and_recovers_late_onsets(
    tmp_path: Path,
) -> None:
    """Verify full two-stage vocal isolation + FCPE + bandpass backtracking fixes late and split syllables."""
    manifest = verify_local_models(DEFAULT_MODELS_DIR)
    from basic_pitch.inference import Model as BPModel

    sr = 44100
    dur = 8.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(7)

    vnotes = [
        (1.000, 0.85, 0.085, 293.66),
        (2.250, 0.70, 0.060, 329.63),
        (3.500, 0.90, 0.110, 392.00),
        (5.000, 0.85, 0.075, 440.00),
    ]
    voc = np.zeros_like(t)
    for t0, ndur, rise, f0 in vnotes:
        i0, i1 = int(t0 * sr), int((t0 + ndur) * sr)
        nl = i1 - i0
        lt = np.arange(nl, dtype=np.float32) / sr
        env = np.minimum(1.0, lt / rise) * np.minimum(1.0, (ndur - lt) / 0.05)
        vib = 0.015 * np.minimum(1.0, lt / 0.10) * np.sin(2.0 * np.pi * 5.8 * lt)
        ph = 2.0 * np.pi * np.cumsum(f0 * (1.0 + vib)) / sr
        sig = (
            sum(
                (0.5 + 0.8 * np.exp(-0.5 * ((k * f0 - 680.0) / 200.0) ** 2))
                / (k**0.7)
                * np.sin(k * ph)
                for k in range(1, 10)
            )
            * env
        )
        cl = min(nl, int(0.03 * sr))
        sig[:cl] += rng.normal(0.0, 0.14, size=cl).astype(np.float32) * np.exp(-np.arange(cl) / (0.012 * sr))
        voc[i0:i1] += 0.30 * sig

    bass = 0.25 * (np.sin(2.0 * np.pi * 73.42 * t) + 0.5 * np.sin(2.0 * np.pi * 146.83 * t))
    drums = np.zeros_like(t)
    for b in np.arange(0.0, dur, 0.5):
        i0 = int(b * sr)
        length = min(len(t) - i0, int(0.22 * sr))
        lt = np.arange(length, dtype=np.float32) / sr
        drums[i0 : i0 + length] += (
            0.45 * np.sin(2.0 * np.pi * np.cumsum(55.0 + 110.0 * np.exp(-lt / 0.025)) / sr) * np.exp(-lt / 0.06)
        )
        if round(b * 2) % 2 == 1:
            drums[i0 : i0 + length] += 0.25 * rng.normal(0.0, 1.0, length).astype(np.float32) * np.exp(-lt / 0.04)

    chords = 0.15 * np.stack(
        [
            np.sin(2.0 * np.pi * 220.0 * t) + 0.8 * np.sin(2.0 * np.pi * 330.0 * (t + 0.002)),
            np.sin(2.0 * np.pi * 220.0 * (t + 0.003)) + 0.8 * np.sin(2.0 * np.pi * 330.0 * t),
        ],
        axis=1,
    )
    mix = chords + (voc + bass + drums)[:, None]
    mix_p = tmp_path / "full_mix.wav"
    voc_out = tmp_path / "vocals.wav"
    inst_out = tmp_path / "instrumental.wav"
    sf.write(mix_p, mix, sr, subtype="FLOAT")

    separate_vocals_and_instrumental(
        mix_p, voc_out, inst_out, Path(manifest["vocals_roformer"]["ckpt"])
    )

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
    tonal_stems, _ = extract_tonal_stems(
        {"vocals": voc_out},
        grid,
        [("verse_1", 0.0, 8.0)],
        bp_model,
        fcpe_pt_path=Path(manifest["fcpe"]["pt"]),
    )
    voc_stem = next(s for s in tonal_stems if s["role"].value == "vocal_melody")
    evs = sorted(voc_stem["events"], key=lambda e: (e.bar, e.beat_pos))
    assert len(evs) == 4, f"expected 4 un-shattered vocal phrases, got {len(evs)}: {evs}"

    extracted_starts_sec = [
        (ev.bar - 1) * 2.0 + (ev.beat_pos - 1.0 + ev.microtiming_ratio) * 0.5
        for ev in evs
    ]
    errs_ms = [(est - gt[0]) * 1000.0 for est, gt in zip(extracted_starts_sec, vnotes)]
    med_err = float(np.median(np.abs(errs_ms)))
    assert med_err <= 18.0, f"expected median |vocal onset err| <= 18 ms, got {errs_ms}"
    assert all(e >= -20.0 for e in errs_ms), f"unexpected premature backtrack trigger: {errs_ms}"
