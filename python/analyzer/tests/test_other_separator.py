"""Phase C (Tier 3) tests for `OtherRoformer5`, `OtherSeparator5`, manifest SHA-256, and pipeline fallback."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from groove_analyzer.features import BeatGrid, extract_tonal_stems, finalize_sections_and_stems
from groove_analyzer.model_manager import verify_local_models
from groove_analyzer.models import SectionLabel, StemRole
from groove_analyzer.other_separator import (
    OTHER_STEMS_5,
    OtherRoformer5,
    OtherSeparator5,
    OtherSeparatorConfig,
    save_model_safetensors,
)
from groove_analyzer.pipeline import _separate_other_5s


def _make_grid(bpm: float = 120.0, n_bars: int = 2) -> BeatGrid:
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


def test_other_roformer_shape_alignment_flat_edge_ola_and_safetensors_roundtrip(tmp_path: Path) -> None:
    cfg = OtherSeparatorConfig(
        dim=32,
        depth=2,
        num_bands=16,
        heads=2,
        dim_head=16,
        chunk_samples=22050,
        chunk_overlap_samples=11025,
    )
    model = OtherRoformer5(cfg).eval()
    ckpt = tmp_path / "other_separator_5s.safetensors"
    saved_ckpt, saved_cfg = save_model_safetensors(model, ckpt)
    assert saved_ckpt.is_file()
    assert saved_cfg.is_file()

    sep = OtherSeparator5(ckpt, saved_cfg, device="cpu")
    try:
        sr = 44100
        # 1.4s duration exercises multiple overlapping chunks + partial tail padding
        n_multi = int(1.4 * sr)
        t = np.arange(n_multi, dtype=np.float32) / sr
        wav = torch.from_numpy(
            np.stack(
                [0.35 * np.sin(2.0 * math.pi * 220.0 * t), 0.30 * np.sin(2.0 * math.pi * 660.0 * t)]
            )
        )
        out = sep.separate(wav)
        assert tuple(out.keys()) == OTHER_STEMS_5
        for stem, tensor in out.items():
            assert tensor.shape == (2, n_multi), f"unexpected shape for {stem}: {tensor.shape}"
            assert torch.isfinite(tensor).all()

        # Determinism across fresh safetensors reload
        sep2 = OtherSeparator5(ckpt, saved_cfg, device="cpu")
        try:
            out2 = sep2.separate(wav)
            for stem in OTHER_STEMS_5:
                assert torch.allclose(out[stem], out2[stem], atol=1e-6), f"non-deterministic reload: {stem}"
        finally:
            sep2.close()

        # Verify flat-edge OLA preserves exact unity edge & interior samples without boundary droop
        class _UnitySplitter(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.unsqueeze(1).repeat(1, 5, 1, 1) * 0.2

        sep.model = _UnitySplitter()  # type: ignore[assignment]
        ola_out = sep.separate(wav)
        expected = wav * 0.2
        for stem in OTHER_STEMS_5:
            assert torch.allclose(ola_out[stem][..., :500], expected[..., :500], atol=1e-6)
            assert torch.allclose(ola_out[stem][..., -500:], expected[..., -500:], atol=1e-6)
            assert torch.allclose(ola_out[stem], expected, atol=1e-5)

        # Sub-chunk & silence handling
        sub_out = sep.separate(wav[:, :5000])
        assert all(v.shape == (2, 5000) for v in sub_out.values())
        silent_out = sep.separate(torch.zeros((2, sr), dtype=torch.float32))
        assert all(float(v.abs().max()) == 0.0 for v in silent_out.values())
    finally:
        sep.close()


def test_verify_local_models_optional_other_separator_sha256(tmp_path: Path) -> None:
    real_models_dir = Path.home() / "Library" / "Application Support" / "Paskovich" / "models"
    manifest_src = real_models_dir / "models_manifest.json"
    if not manifest_src.is_file():
        pytest.skip("Local models not installed")

    manifest_raw = json.loads(manifest_src.read_text(encoding="utf-8"))
    from groove_analyzer.instrument_tagger import sha256_file

    test_manifest = {}
    for k, v in manifest_raw.items():
        if k == "other_separator":
            continue
        if isinstance(v, dict):
            resolved = {}
            for fk, fv in v.items():
                if isinstance(fv, str) and not fk.endswith("_sha256"):
                    p = (real_models_dir / fv).resolve() if not Path(fv).is_absolute() else Path(fv)
                    resolved[fk] = str(p)
                else:
                    resolved[fk] = fv
            test_manifest[k] = resolved
        else:
            test_manifest[k] = v

    # 1. Absent optional other_separator passes cleanly
    manifest_path = tmp_path / "models_manifest.json"
    manifest_path.write_text(json.dumps(test_manifest), encoding="utf-8")
    ok_absent = verify_local_models(tmp_path)
    assert "other_separator" not in ok_absent

    # 2. Valid optional other_separator passes SHA-256 verification
    cfg = OtherSeparatorConfig(dim=32, depth=1, num_bands=16, heads=2, dim_head=16)
    ckpt, cfg_p = save_model_safetensors(
        OtherRoformer5(cfg),
        tmp_path / "other_separator" / "other_separator_5s.safetensors",
    )
    test_manifest["other_separator"] = {
        "ckpt": "other_separator/other_separator_5s.safetensors",
        "ckpt_sha256": sha256_file(ckpt),
        "config": "other_separator/other_separator_5s.json",
        "config_sha256": sha256_file(cfg_p),
    }
    manifest_path.write_text(json.dumps(test_manifest), encoding="utf-8")
    ok_present = verify_local_models(tmp_path)
    assert Path(ok_present["other_separator"]["ckpt"]) == ckpt.resolve()

    # 3. Corrupted safetensors fails loudly
    ckpt.write_bytes(b"corrupted-other-separator")
    with pytest.raises(RuntimeError, match="Corrupt or missing OtherRoformer5 checkpoint"):
        verify_local_models(tmp_path)


def test_separated_other_stems_mapping_vs_phase_a_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sr = 44100
    t = np.arange(sr * 4, dtype=np.float32) / sr
    grid = _make_grid(bpm=120.0, n_bars=2)
    section_spans = [("sec_1", 0.0, 4.0)]
    snapped_sections = [("sec_1", SectionLabel.CHORUS, 1, 3)]

    cfg = OtherSeparatorConfig(
        dim=32,
        depth=1,
        num_bands=16,
        heads=2,
        dim_head=16,
        chunk_samples=22050,
        chunk_overlap_samples=11025,
    )
    ckpt, cfg_p = save_model_safetensors(
        OtherRoformer5(cfg),
        tmp_path / "models" / "other_separator" / "other_separator_5s.safetensors",
    )
    other_mix = tmp_path / "other.wav"
    sf.write(other_mix, 0.3 * np.sin(2.0 * math.pi * 440.0 * t), sr)

    sep_out = _separate_other_5s(
        other_mix,
        tmp_path / "separated_other",
        {"other_separator": {"ckpt": str(ckpt), "config": str(cfg_p)}},
    )
    assert set(sep_out.keys()) == set(OTHER_STEMS_5)

    # Ensure each separated WAV has audible non-zero content so all 5 roles map cleanly
    for sname, spath in sep_out.items():
        freq = {"strings_pad": 261.6, "brass_winds": 392.0, "synth_lead": 659.2, "keys_organ": 329.6, "other": 523.2}[sname]
        sf.write(spath, 0.25 * np.sin(2.0 * math.pi * freq * t), sr)

    note_by_file = {
        "strings_pad.wav": [(0.0, 1.8, 60, 0.8, []), (0.0, 1.8, 64, 0.8, [])],
        "brass_winds.wav": [(0.0, 0.45, 67, 0.85, []), (0.5, 0.95, 69, 0.85, [])],
        "synth_lead.wav": [(1.0, 1.45, 76, 0.85, []), (1.5, 1.95, 79, 0.85, [])],
        "keys_organ.wav": [(0.0, 0.9, 55, 0.75, []), (1.0, 1.9, 59, 0.75, [])],
        "other.wav": [(0.25, 0.40, 72, 0.75, []), (0.75, 0.90, 74, 0.75, [])],
    }
    monkeypatch.setattr(
        "groove_analyzer.features._transcribe_bp_exact",
        lambda wav_path, *args, **kwargs: list(note_by_file.get(Path(wav_path).name, [])),
    )
    monkeypatch.setattr(
        "groove_analyzer.features._refine_monophonic_with_fcpe",
        lambda notes, *args, **kwargs: (list(notes), False, 0, 0),
    )

    raw_sep, en_sep = extract_tonal_stems(sep_out, grid, section_spans, object())
    _, stems_sep = finalize_sections_and_stems(raw_sep, en_sep, snapped_sections)
    by_id = {s.id: s for s in stems_sep}
    assert set(by_id.keys()) == {"pad_1", "brass_1", "lead_1", "keys_organ_1", "other_1"}
    assert (by_id["pad_1"].role, by_id["pad_1"].instrument_tag) == (StemRole.HARMONY_PAD, "Strings_Pad")
    assert (by_id["brass_1"].role, by_id["brass_1"].instrument_tag) == (StemRole.LEAD_MELODY, "Brass_Winds")
    assert (by_id["lead_1"].role, by_id["lead_1"].instrument_tag) == (StemRole.LEAD_MELODY, "Synth_Lead")
    assert (by_id["keys_organ_1"].role, by_id["keys_organ_1"].instrument_tag) == (StemRole.HARMONY_KEYS, "Keys_Organ")
    assert (by_id["other_1"].role, by_id["other_1"].instrument_tag) == (StemRole.OTHER, "Other")

    # Fallback check: when only unseparated `other.wav` is given, Phase A `_decompose_other_stem` runs normally
    mixed_notes = [
        (0.0, 1.6, 48, 0.80, []),
        (0.0, 1.6, 52, 0.80, []),
        (0.0, 1.6, 55, 0.80, []),
        (2.0, 3.6, 50, 0.80, []),
        (2.0, 3.6, 53, 0.80, []),
        (2.0, 3.6, 57, 0.80, []),
    ]
    monkeypatch.setattr(
        "groove_analyzer.features._transcribe_bp_exact",
        lambda *args, **kwargs: list(mixed_notes),
    )
    raw_fb, en_fb = extract_tonal_stems({"other": other_mix}, grid, section_spans, object())
    _, stems_fb = finalize_sections_and_stems(raw_fb, en_fb, snapped_sections)
    assert len(stems_fb) == 1
    assert stems_fb[0].id == "pad_1"
    assert stems_fb[0].role == StemRole.HARMONY_PAD
    assert stems_fb[0].instrument_tag is None
