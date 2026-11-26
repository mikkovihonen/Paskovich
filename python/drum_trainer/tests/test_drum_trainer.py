"""Clean-room DrumMaskNet6 + StemGMD6Dataset verification tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from drum_trainer.dataset import StemGMD6Dataset, TRAIN_KITS, VAL_KITS
from drum_trainer.train import train_model
from groove_analyzer.drum_separator import (
    DRUM_STEMS_6,
    DrumMaskNet6,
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


def test_drum_mask_net_energy_conservation_and_safetensors_roundtrip(tmp_path: Path) -> None:
    cfg = DrumSeparatorConfig(base_channels=16, chunk_frames=64, chunk_overlap_frames=32)
    model = DrumMaskNet6(cfg).eval()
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

    recon = sum(out.values())
    diff_rms = float((recon - wav).pow(2).mean().sqrt())
    assert diff_rms < 1e-4, f"Wiener stem sum reconstruction drifted: {diff_rms}"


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
        base_channels=8,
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
        base_channels=8,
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
        base_channels=8,
        seed=22,
        init_ckpt=ckpt1,
        session_ratio=1.0,
    )
    assert ckpt2.is_file()
    assert len(report2["sha256"]) == 64
