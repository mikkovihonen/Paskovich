"""Clean-room DrumRoformer6 (MelBandRoformer) + StemGMD6Dataset verification tests."""

from __future__ import annotations

import math
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
import torch

from drum_trainer.dataset import StemGMD6Dataset, TRAIN_KITS, VAL_KITS
from drum_trainer.gmd_labels import (
    DRUM_ROLES_10,
    GmdDrumEvent,
    evaluate_drum_transcription_against_gmd,
    index_stemgmd_midi_pairs,
    parse_gmd_midi_events,
)
from drum_trainer.train import train_model
from groove_analyzer.drum_separator import (
    DRUM_STEMS_6,
    DrumRoformer6,
    DrumSeparator6,
    DrumSeparatorConfig,
    save_model_safetensors,
)


def _write_synthetic_hit(path: Path, freq_hz: float, dur_s: float = 0.25) -> None:
    sr = 44100
    t = np.arange(int(sr * dur_s), dtype=np.float32) / sr
    env = np.exp(-t * 14.0)
    sig = (np.sin(2.0 * math.pi * freq_hz * t) * env * 0.8).astype(np.float32)
    stereo = np.stack([sig, sig * 0.9], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, stereo, sr, subtype="PCM_16")


def test_drum_roformer_silent_stem_isolation_and_safetensors_roundtrip(tmp_path: Path) -> None:
    cfg = DrumSeparatorConfig(
        dim=32,
        depth=2,
        num_bands=16,
        heads=2,
        dim_head=16,
        chunk_samples=22050,
        chunk_overlap_samples=11025,
    )
    model = DrumRoformer6(cfg).eval()
    ckpt = tmp_path / "drum_test.safetensors"
    save_model_safetensors(model, ckpt)

    sep = DrumSeparator6(ckpt, device="cpu")
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr
    wav = torch.from_numpy(
        np.stack([0.4 * np.sin(2 * math.pi * 65.0 * t), 0.3 * np.sin(2 * math.pi * 8000.0 * t)])
    )
    out = sep.separate(wav)
    assert tuple(out.keys()) == DRUM_STEMS_6
    for stem, tensor in out.items():
        assert tensor.shape == (2, sr), f"unexpected shape for {stem}: {tensor.shape}"
        assert torch.isfinite(tensor).all()

    out2 = DrumSeparator6(ckpt, device="cpu").separate(wav)
    for stem in DRUM_STEMS_6:
        assert torch.allclose(out[stem], out2[stem], atol=1e-6), f"non-deterministic reload on {stem}"

    silent = torch.zeros((2, sr), dtype=torch.float32)
    silent_out = sep.separate(silent)
    for stem, tensor in silent_out.items():
        assert float(tensor.abs().max()) == 0.0, f"silent stem {stem} leaked non-zero signal"


def test_stemgmd_dataset_strict_kit_split_and_trainer_step(tmp_path: Path) -> None:
    hits_root = tmp_path / "StemGMD_single_hits"
    for kit, freq_base in ((TRAIN_KITS[0], 60.0), (VAL_KITS[0], 65.0)):
        for piece, mult in (
            ("kick", 1.0),
            ("snare", 4.0),
            ("hi_tom", 2.5),
            ("hihat_closed", 60.0),
            ("ride", 35.0),
            ("crash_left", 25.0),
        ):
            _write_synthetic_hit(hits_root / kit / f"{piece}-0.wav", freq_base * mult)

    train_ds = StemGMD6Dataset(tmp_path, split="train", segment_sec=0.8, samples_per_epoch=4, seed=7)
    val_ds = StemGMD6Dataset(tmp_path, split="val", segment_sec=0.8, samples_per_epoch=2, seed=8)
    assert set(train_ds.single_hits.keys()) == {TRAIN_KITS[0]}
    assert set(val_ds.single_hits.keys()) == {VAL_KITS[0]}

    mix, tgt = train_ds[0]
    assert mix.shape == (2, int(0.8 * 44100))
    assert tgt.shape == (6, 2, int(0.8 * 44100))

    ckpt = tmp_path / "trained.safetensors"
    report = train_model(
        tmp_path,
        ckpt,
        epochs=1,
        batch_size=2,
        train_samples=4,
        val_samples=2,
        segment_sec=0.8,
        dim=32,
        depth=2,
        num_bands=16,
        heads=2,
        dim_head=16,
        seed=11,
    )
    assert ckpt.is_file()
    assert ckpt.with_suffix(".json").is_file()
    assert len(report["sha256"]) == 64


def test_stemgmd_eval_session_tree_indexing_and_warm_start(tmp_path: Path) -> None:
    sess_root = tmp_path / "StemGMD" / "audio" / "drummer1" / "eval_session"
    for kit, freq_base in ((TRAIN_KITS[0], 60.0), (VAL_KITS[0], 70.0)):
        for piece, mult in (
            ("kick", 1.0),
            ("snare", 4.0),
            ("low_tom", 1.6),
            ("hi_tom", 2.8),
            ("hihat_closed", 55.0),
            ("ride", 35.0),
            ("crash_left", 25.0),
        ):
            _write_synthetic_hit(sess_root / kit / piece / "1_funk-groove1_120_beat_4-4.wav", freq_base * mult, dur_s=0.9)
            _write_synthetic_hit(sess_root / kit / piece / "2_rock-groove2_110_beat_4-4.wav", freq_base * mult * 1.05, dur_s=0.9)

    train_ds = StemGMD6Dataset(tmp_path, split="train", segment_sec=0.8, samples_per_epoch=4, seed=13)
    val_ds = StemGMD6Dataset(tmp_path, split="val", segment_sec=0.8, samples_per_epoch=2, seed=14)
    assert len(train_ds.sessions) == 2
    assert len(val_ds.sessions) == 2
    assert all(s.kit == TRAIN_KITS[0] for s in train_ds.sessions)
    assert all(s.kit == VAL_KITS[0] for s in val_ds.sessions)

    ckpt1 = tmp_path / "stage1.safetensors"
    ckpt2 = tmp_path / "stage2.safetensors"
    train_model(
        tmp_path,
        ckpt1,
        epochs=1,
        batch_size=2,
        train_samples=4,
        val_samples=2,
        segment_sec=0.8,
        dim=32,
        depth=2,
        num_bands=16,
        heads=2,
        dim_head=16,
        seed=21,
    )
    report2 = train_model(
        tmp_path,
        ckpt2,
        epochs=1,
        batch_size=2,
        train_samples=4,
        val_samples=2,
        segment_sec=0.8,
        dim=32,
        depth=2,
        num_bands=16,
        heads=2,
        dim_head=16,
        seed=22,
        init_ckpt=ckpt1,
        session_ratio=1.0,
    )
    assert ckpt2.is_file()
    assert len(report2["sha256"]) == 64


def test_gmd_labels_midi_parsing_chokes_and_eval(tmp_path: Path) -> None:
    groove_dir = tmp_path / "groove"
    sess_rel = Path("drummer1/eval_session")
    (groove_dir / sess_rel).mkdir(parents=True)

    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))  # 120 BPM = 0.5s/beat
    # Beat 1 (t=0.0): kick (36) + closed edge hh (22)
    track.append(mido.Message("note_on", note=36, velocity=110, time=0))
    track.append(mido.Message("note_on", note=22, velocity=78, time=0))
    # Beat 1.5 (t=0.25): open hh edge (26), held 0.6s until note_off, choked at beat 2.0 (t=0.50)
    track.append(mido.Message("note_on", note=26, velocity=92, time=240))
    track.append(mido.Message("note_off", note=36, velocity=0, time=0))
    track.append(mido.Message("note_off", note=22, velocity=0, time=0))
    # Beat 2.0 (t=0.50): snare rim (40) + closed hh bow (42) choking open hh!
    track.append(mido.Message("note_on", note=40, velocity=105, time=240))
    track.append(mido.Message("note_on", note=42, velocity=84, time=0))
    track.append(mido.Message("note_off", note=26, velocity=0, time=240))
    track.append(mido.Message("note_off", note=40, velocity=0, time=0))
    track.append(mido.Message("note_off", note=42, velocity=0, time=0))

    mid_file = groove_dir / sess_rel / "1_funk-groove1_120_beat_4-4.mid"
    mid.save(mid_file)
    (groove_dir / "info.csv").write_text(
        "drummer,session,id,style,bpm,beat_type,time_signature,midi_filename,audio_filename,duration,split\n"
        "drummer1,drummer1/eval_session,drummer1/eval_session/1,funk/groove1,120,beat,4-4,"
        "drummer1/eval_session/1_funk-groove1_120_beat_4-4.mid,x.wav,2.0,test\n",
        encoding="utf-8",
    )

    events = parse_gmd_midi_events(mid_file)
    assert [(e.role, e.time_sec, e.velocity) for e in events] == [
        ("drum_closed_hh", 0.0, 78),
        ("drum_kick", 0.0, 110),
        ("drum_open_hh", 0.25, 92),
        ("drum_closed_hh", 0.5, 84),
        ("drum_snare", 0.5, 105),
    ]
    open_ev = next(e for e in events if e.role == "drum_open_hh")
    assert open_ev.duration_sec <= 0.25, f"open hh must be choked cleanly before t=0.50: {open_ev}"

    # Verify split matching against VAL_KITS only
    for kit in (TRAIN_KITS[0], VAL_KITS[0]):
        for piece in ("kick", "snare", "hihat_closed", "hihat_open"):
            _write_synthetic_hit(
                tmp_path / "StemGMD" / "audio" / sess_rel / kit / piece / "1_funk-groove1_120_beat_4-4.wav",
                90.0,
                dur_s=0.6,
            )

    val_pairs = index_stemgmd_midi_pairs(tmp_path, split="val")
    assert len(val_pairs) == 1 and val_pairs[0].kit == VAL_KITS[0]

    # Verify evaluation metrics cleanly handle perfect match vs shifted hits
    metrics = evaluate_drum_transcription_against_gmd(
        events,
        {
            "drum_kick": [(0.005, 108)],
            "drum_snare": [(0.504, 100)],
            "drum_closed_hh": [(0.004, 75), (0.498, 86)],
            "drum_open_hh": [(0.253, 95)],
        },
        tolerance_sec=0.050,
    )
    assert metrics["weighted_f1"] == 1.0
    assert set(DRUM_ROLES_10) >= {"drum_kick", "drum_clap", "drum_ride", "drum_crash"}
    assert isinstance(events[0], GmdDrumEvent)


def test_drum_transcriber_conformer_safetensors_and_smoke_train(tmp_path: Path) -> None:
    import torch
    from drum_trainer.train_transcriber import train_transcriber
    from groove_analyzer.drum_transcriber import DrumTranscriber, DrumTranscriberConfig, DrumTranscriberNet

    # Verify offline synthetic StemGMD + single_hits end-to-end 1-epoch trainer & safetensors round-trip
    sh_dir = tmp_path / "StemGMD_single_hits"
    hit_specs = [
        ("kick", 55.0),
        ("snare", 190.0),
        ("low_tom", 78.0),
        ("mid_tom", 122.0),
        ("hi_tom", 175.0),
        ("hihat_closed", 6800.0),
        ("hihat_open", 7400.0),
        ("ride", 3800.0),
        ("crash_left", 4600.0),
    ]
    for kit in (TRAIN_KITS[0], "retro_rock", VAL_KITS[0]):
        for piece, freq in hit_specs:
            _write_synthetic_hit(sh_dir / kit / f"{piece}-0.wav", freq, dur_s=0.35)

    # Also test minimal eval_session + groove dir
    groove_dir = tmp_path / "groove"
    (groove_dir / "drummer1" / "eval_session").mkdir(parents=True)
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    for i in range(8):
        tr.append(mido.Message("note_on", note=36 if i % 2 == 0 else 38, velocity=100, time=0 if i == 0 else 480))
        tr.append(mido.Message("note_off", note=36 if i % 2 == 0 else 38, velocity=0, time=120))
    for kit in (TRAIN_KITS[0], VAL_KITS[0]):
        sess = tmp_path / "StemGMD" / "audio" / "drummer1" / "eval_session" / kit
        for piece, freq in (("kick", 55.0), ("snare", 190.0), ("hihat_closed", 6800.0)):
            _write_synthetic_hit(sess / piece / "t1.wav", freq, dur_s=6.0)
    mid.save(groove_dir / "drummer1" / "eval_session" / "t1.mid")
    (groove_dir / "info.csv").write_text(
        "drummer,session,id,style,bpm,beat_type,time_signature,midi_filename,audio_filename,duration,split\n"
        "drummer1,drummer1/eval_session,drummer1/eval_session/1,rock,120,beat,4-4,"
        "drummer1/eval_session/t1.mid,x.wav,6.0,test\n",
        encoding="utf-8",
    )

    out_ckpt = tmp_path / "transcriber.safetensors"
    summary = train_transcriber(
        tmp_path,
        out_ckpt,
        epochs=1,
        batch_size=2,
        samples_per_epoch=4,
        seed=7,
        val_eval_sessions=1,
    )
    assert out_ckpt.is_file() and out_ckpt.with_suffix(".json").is_file()
    assert len(summary["sha256"]) == 64

    wrapper = DrumTranscriber(out_ckpt)
    wav = torch.zeros((2, 44100 * 2), dtype=torch.float32)
    hits = wrapper.transcribe(wav)
    assert hits == {}
    net = DrumTranscriberNet(DrumTranscriberConfig())
    o, v, s = net(torch.randn(1, 2, 44100))
    assert o.shape[1] == 10 and v.shape == o.shape and s.shape == o.shape


def test_neural_drum_postprocessing_chokes_subframe_and_ir_mapping(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf
    from groove_analyzer.drum_transcriber import (
        DRUM_TRANSCRIBER_ROLES,
        DrumTranscriberConfig,
        pick_drum_hits_from_probs,
    )
    from groove_analyzer.features import BeatGrid, extract_drum_stems_neural
    from groove_analyzer.models import StemRole

    cfg = DrumTranscriberConfig()
    hop_s = cfg.hop_length / cfg.sample_rate
    t_len = 250
    probs = np.zeros((10, t_len), dtype=np.float32)
    vels = np.full((10, t_len), 0.80, dtype=np.float32)
    sust = np.zeros((10, t_len), dtype=np.float32)

    r_idx = {r: i for i, r in enumerate(DRUM_TRANSCRIBER_ROLES)}
    # Kick at t=0.0s (frame 0) and shifted fractional peak around frame 40.3
    probs[r_idx["drum_kick"], 0] = 0.92
    probs[r_idx["drum_kick"], 1] = 0.45
    probs[r_idx["drum_kick"], 39] = 0.35
    probs[r_idx["drum_kick"], 40] = 0.90
    probs[r_idx["drum_kick"], 41] = 0.65
    # Open hi-hat at frame 20 with sustained tail, choked by closed hi-hat at frame 80
    probs[r_idx["drum_open_hh"], 20] = 0.88
    sust[r_idx["drum_open_hh"], 20:55] = 0.90
    probs[r_idx["drum_closed_hh"], 20] = 0.60  # simultaneous weaker closed collision -> dropped
    probs[r_idx["drum_closed_hh"], 80] = 0.91
    # Clap at frame 120
    probs[r_idx["drum_clap"], 120] = 0.86

    # Verify dynamic sustain_head durations extend held crashes past 0.35s while keeping dry hits short
    probs[r_idx["drum_crash"], 100] = 0.89
    sust[r_idx["drum_crash"], 100:245] = 0.85

    hits = pick_drum_hits_from_probs(probs, vels, sust, cfg)
    kicks = hits["drum_kick"]
    assert len(kicks) == 2 and kicks[0].time_sec == 0.0
    assert 40.0 * hop_s < kicks[1].time_sec < 40.5 * hop_s
    assert kicks[0].velocity == 102  # round(0.80 * 127)
    assert kicks[0].duration_sec <= 0.085
    assert len(hits["drum_open_hh"]) == 1
    assert hits["drum_open_hh"][0].duration_sec < (80 - 20) * hop_s
    assert len(hits["drum_closed_hh"]) == 1 and hits["drum_closed_hh"][0].time_sec > hits["drum_open_hh"][0].time_sec
    assert len(hits["drum_clap"]) == 1
    assert hits["drum_crash"][0].duration_sec > 0.38

    # Verify extract_drum_stems_neural maps active roles & suppresses borderline hits on silent sub-stems
    mix_wav = tmp_path / "drums.wav"
    sig = 0.25 * np.sin(2.0 * np.pi * 60.0 * np.arange(44100 * 2) / 44100.0).astype(np.float32)
    sf.write(mix_wav, np.stack([sig, sig], axis=1), 44100, subtype="FLOAT")
    silent_sub = tmp_path / "ride_silent.wav"
    sf.write(silent_sub, np.zeros((44100 * 2, 2), dtype=np.float32), 44100, subtype="FLOAT")
    beats = np.arange(0.0, 2.5, 0.5)
    grid = BeatGrid(beats=beats, downbeats=beats[::4], bar_starts=beats[::4], time_sig=(4, 4), median_bpm=120.0, tempo_stability=1.0, total_bars=1, beat_times_sec=beats)
    from groove_analyzer.drum_transcriber import PredictedDrumHit
    hits_with_ghost = dict(hits)
    hits_with_ghost["drum_ride"] = [
        PredictedDrumHit(role="drum_ride", time_sec=0.10, velocity=70, duration_sec=0.25, confidence=0.48, sustain_prob=0.5)
    ]
    raw_stems, _ = extract_drum_stems_neural(
        hits_with_ghost, mix_wav, {"ride": silent_sub}, grid, [("s_1", 0.0, 2.0)]
    )
    roles = {s["role"] for s in raw_stems}
    assert roles == {
        StemRole.DRUM_KICK,
        StemRole.DRUM_OPEN_HH,
        StemRole.DRUM_CLOSED_HH,
        StemRole.DRUM_CLAP,
        StemRole.DRUM_CRASH,
    }
