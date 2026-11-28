"""Tests for Phase C clean-room CC-BY 4.0 `other-trainer` (`Slakh2100` + `SPDMX`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from groove_analyzer.other_separator import OTHER_STEMS_5, OtherSeparator5
from other_trainer.dataset import (
    CCBYOtherDataset,
    assert_cc_by_compliant_root,
    midi_program_to_other_stem5,
)
from other_trainer.train import train_model


def _write_tone(path: Path, freq_hz: float, dur_s: float = 1.2) -> None:
    sr = 44100
    t = np.arange(int(sr * dur_s), dtype=np.float32) / sr
    wav = (0.3 * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    stereo = np.stack([wav, wav * 0.85], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, stereo, sr, subtype="PCM_16")


def test_midi_program_family_mapping_and_license_guard(tmp_path: Path) -> None:
    # Keys / Organ (GM 0..7, 16..23)
    assert midi_program_to_other_stem5(0) == "keys_organ"
    assert midi_program_to_other_stem5(18) == "keys_organ"
    # Strings / Pad (GM 40..51, 88..95)
    assert midi_program_to_other_stem5(48) == "strings_pad"
    assert midi_program_to_other_stem5(90) == "strings_pad"
    # Brass / Reed / Pipe (GM 56..79)
    assert midi_program_to_other_stem5(56) == "brass_winds"
    assert midi_program_to_other_stem5(65) == "brass_winds"
    assert midi_program_to_other_stem5(73) == "brass_winds"
    # Synth Lead (GM 80..87)
    assert midi_program_to_other_stem5(81) == "synth_lead"
    # Remaining tonal plucks / guitars / FX
    assert midi_program_to_other_stem5(27) == "other"
    # Excluded roles (drums & bass)
    assert midi_program_to_other_stem5(0, is_drum=True) is None
    assert midi_program_to_other_stem5(33) is None
    assert midi_program_to_other_stem5(38) is None

    # Non-commercial corpora rejected loudly
    with pytest.raises(ValueError, match="Forbidden non-commercial corpus"):
        assert_cc_by_compliant_root(tmp_path / "MoisesDB" / "stems")
    with pytest.raises(ValueError, match="Forbidden non-commercial corpus"):
        assert_cc_by_compliant_root(tmp_path / "musdb18hq")


def test_slakh_and_spdmx_dataset_and_trainer_end_to_end(tmp_path: Path) -> None:
    slakh_root = tmp_path / "Slakh2100"
    for split_dir, tr_name in (("train", "Track00001"), ("validation", "Track00002")):
        tdir = slakh_root / split_dir / tr_name
        _write_tone(tdir / "stems" / "S00.wav", 261.6)
        _write_tone(tdir / "stems" / "S01.wav", 440.0)
        _write_tone(tdir / "stems" / "S02.wav", 659.2)
        _write_tone(tdir / "stems" / "S03.wav", 196.0)
        _write_tone(tdir / "stems" / "S04.wav", 880.0)
        _write_tone(tdir / "stems" / "S05.wav", 55.0)  # bass (excluded)
        meta = {
            "stems": {
                "S00": {"is_drum": False, "program_num": 48, "inst_class": "Strings"},
                "S01": {"is_drum": False, "program_num": 61, "inst_class": "Brass"},
                "S02": {"is_drum": False, "program_num": 81, "inst_class": "Synth Lead"},
                "S03": {"is_drum": False, "program_num": 16, "inst_class": "Organ"},
                "S04": {"is_drum": False, "program_num": 27, "inst_class": "Guitar"},
                "S05": {"is_drum": False, "program_num": 33, "inst_class": "Bass"},
            }
        }
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "metadata.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")

    spdmx_root = tmp_path / "SPDMX"
    for split_dir, sname in (("train", "song_a"), ("val", "song_b")):
        sdir = spdmx_root / split_dir / sname
        _write_tone(sdir / "strings.wav", 293.7)
        _write_tone(sdir / "horn.wav", 493.9)
        (sdir / "metadata.json").write_text(
            json.dumps(
                {
                    "stems": {
                        "strings": {"program_num": 49, "is_drum": False},
                        "horn": {"program_num": 60, "is_drum": False},
                    }
                }
            ),
            encoding="utf-8",
        )

    train_ds = CCBYOtherDataset(
        slakh_root=slakh_root, spdmx_root=spdmx_root, split="train", segment_sec=0.8, samples_per_epoch=4, seed=7
    )
    val_ds = CCBYOtherDataset(
        slakh_root=slakh_root, spdmx_root=spdmx_root, split="val", segment_sec=0.8, samples_per_epoch=2, seed=8
    )
    assert len(train_ds.tracks) == 2
    assert len(val_ds.tracks) == 2
    assert {t.track_id for t in train_ds.tracks}.isdisjoint({t.track_id for t in val_ds.tracks})

    mix, tgt = train_ds[0]
    assert mix.shape == (2, int(0.8 * 44100))
    assert tgt.shape == (len(OTHER_STEMS_5), 2, int(0.8 * 44100))

    out_ckpt = tmp_path / "models" / "other_separator" / "other_separator_5s.safetensors"
    report = train_model(
        slakh_dir=slakh_root,
        spdmx_dir=spdmx_root,
        out_ckpt=out_ckpt,
        epochs=1,
        batch_size=2,
        train_samples=4,
        val_samples=2,
        segment_sec=0.8,
        dim=32,
        depth=1,
        num_bands=16,
        heads=2,
        dim_head=16,
        seed=17,
        device_override="cpu",
    )
    assert out_ckpt.is_file()
    assert out_ckpt.with_suffix(".json").is_file()
    assert len(report["sha256"]) == 64

    # Exported checkpoint loads cleanly in production inference wrapper
    sep = OtherSeparator5(out_ckpt, device="cpu")
    try:
        out_stems = sep.separate(mix)
        assert set(out_stems.keys()) == set(OTHER_STEMS_5)
    finally:
        sep.close()


def test_fetch_corpora_defaults_md5_and_archive_extraction(tmp_path: Path) -> None:
    import hashlib
    import tarfile
    from other_trainer.fetch_corpora import (
        DEFAULT_CORPORA_ROOT,
        DEFAULT_SLAKH_DIR,
        DEFAULT_SPDMX_DIR,
        check_spdmx_dir,
        extract_slakh_archive,
        verify_checksum,
    )

    assert DEFAULT_CORPORA_ROOT == Path("/Volumes/Backup/paskovich")
    assert DEFAULT_SLAKH_DIR == Path("/Volumes/Backup/paskovich/Slakh2100")
    assert DEFAULT_SPDMX_DIR == Path("/Volumes/Backup/paskovich/SPDMX")

    src_tree = tmp_path / "src_tar" / "slakh2100_flac_redux"
    _write_tone(src_tree / "train" / "Track00001" / "stems" / "S00.wav", 440.0, dur_s=0.6)
    _write_tone(src_tree / "validation" / "Track00002" / "stems" / "S00.wav", 330.0, dur_s=0.6)
    arc = tmp_path / "slakh2100_flac_redux.tar.gz"
    with tarfile.open(arc, "w:gz") as tf:
        tf.add(src_tree, arcname="slakh2100_flac_redux")

    md5_hex = hashlib.md5(arc.read_bytes()).hexdigest()
    assert verify_checksum(arc, f"md5:{md5_hex}")
    assert not verify_checksum(arc, "md5:00000000000000000000000000000000")

    dest_slakh = tmp_path / "dest" / "Slakh2100"
    extract_slakh_archive(arc, dest_slakh, keep_archive=True)
    assert (dest_slakh / "train" / "Track00001" / "stems" / "S00.wav").is_file()
    assert (dest_slakh / "validation" / "Track00002" / "stems" / "S00.wav").is_file()
    assert (dest_slakh / ".slakh_extracted").is_file()

    spdmx_arc = tmp_path / "spdmx_part1.tar.gz"
    spdmx_src = tmp_path / "src_spdmx"
    _write_tone(spdmx_src / "train" / "piece_0" / "strings.wav", 220.0, dur_s=0.6)
    with tarfile.open(spdmx_arc, "w:gz") as tf:
        tf.add(spdmx_src / "train", arcname="train")

    dest_spdmx = tmp_path / "dest" / "SPDMX"
    assert not check_spdmx_dir(dest_spdmx)
    assert check_spdmx_dir(dest_spdmx, archives=[spdmx_arc])
    assert (dest_spdmx / "train" / "piece_0" / "strings.wav").is_file()
