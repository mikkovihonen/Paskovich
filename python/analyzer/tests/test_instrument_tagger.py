"""Tests for Phase B offline PaSST OpenMIC-2018 instrument tagger & pipeline integration."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from groove_analyzer.features import BeatGrid, extract_tonal_stems, finalize_sections_and_stems
from groove_analyzer.instrument_tagger import (
    OPENMIC_20_CLASSES,
    InstrumentTagger,
    InstrumentTaggerConfig,
    PaSSTOpenMIC,
    convert_passt_checkpoint_to_safetensors,
)
from groove_analyzer.model_manager import verify_local_models
from groove_analyzer.models import SectionLabel, StemRole


def _write_biased_compact_tagger(
    out_dir: Path,
    *,
    target_class: str,
    target_bias: float,
    other_bias: float = -4.0,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = PaSSTOpenMIC(embed_dim=32, depth=1, num_heads=4, num_classes=20, f_bins=12, t_max_frames=99)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # Give constant logit bias so deterministic sigmoid outputs exact confidence regardless of waveform timbre.
        cls_idx = OPENMIC_20_CLASSES.index(target_class)
        head_linear = model.head[1]
        assert isinstance(head_linear, torch.nn.Linear)
        head_linear.bias.fill_(other_bias)
        head_linear.bias[cls_idx] = target_bias

    st_path = out_dir / "passt_openmic_20.safetensors"
    cfg_path = out_dir / "passt_openmic_20.json"
    from safetensors.torch import save_file

    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(st_path))
    cfg_path.write_text(json.dumps(model.model_config_dict(), indent=2), encoding="utf-8")
    return st_path, cfg_path


def test_passt_checkpoint_conversion_roundtrip_strict_parity(tmp_path: Path) -> None:
    model = PaSSTOpenMIC()
    with torch.no_grad():
        model.cls_token.fill_(0.125)
        head_linear = model.head[1]
        assert isinstance(head_linear, torch.nn.Linear)
        head_linear.weight.zero_()
        head_linear.bias.fill_(-2.0)
        head_linear.bias[OPENMIC_20_CLASSES.index("trumpet")] = 2.0

    pt_path = tmp_path / "upstream.pt"
    torch.save({"state_dict": model.state_dict()}, pt_path)

    st_path = tmp_path / "out" / "passt_openmic_20.safetensors"
    cfg_path = tmp_path / "out" / "passt_openmic_20.json"
    digests = convert_passt_checkpoint_to_safetensors(pt_path, st_path, cfg_path)
    assert len(digests["safetensors_sha256"]) == 64
    assert len(digests["config_sha256"]) == 64

    tagger = InstrumentTagger(st_path, cfg_path, device="cpu")
    try:
        audio = 0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(32000 * 2, dtype=np.float32) / 32000.0)
        probs = tagger.predict_clip_probs(audio, 32000)
        assert probs["trumpet"] > 0.85
        assert probs["piano"] < 0.35
    finally:
        tagger.close()


def test_verify_local_models_enforces_instrument_tagger_sha256(tmp_path: Path) -> None:
    real_models_dir = Path.home() / "Library" / "Application Support" / "Paskovich" / "models"
    manifest_src = real_models_dir / "models_manifest.json"
    if not manifest_src.is_file():
        pytest.skip("Local models not installed")

    manifest_raw = json.loads(manifest_src.read_text(encoding="utf-8"))
    assert "instrument_tagger" in manifest_raw
    verified = verify_local_models(real_models_dir)
    assert Path(verified["instrument_tagger"]["safetensors"]).is_file()

    # Copy manifest + stub relative instrument_tagger into tmp_path while referencing absolute verified paths for heavy models.
    st_tmp, cfg_tmp = _write_biased_compact_tagger(tmp_path / "instrument_tagger", target_class="piano", target_bias=2.0)
    from groove_analyzer.instrument_tagger import sha256_file

    test_manifest = {}
    for k, v in manifest_raw.items():
        if k == "instrument_tagger":
            test_manifest[k] = {
                "safetensors": "instrument_tagger/passt_openmic_20.safetensors",
                "safetensors_sha256": sha256_file(st_tmp),
                "config": "instrument_tagger/passt_openmic_20.json",
                "config_sha256": sha256_file(cfg_tmp),
            }
        elif isinstance(v, dict):
            resolved = {}
            for fk, fv in v.items():
                if isinstance(fv, str) and not fk.endswith("_sha256") and fk != "dir":
                    p = (real_models_dir / fv).resolve() if not Path(fv).is_absolute() else Path(fv)
                    resolved[fk] = str(p)
                elif fk == "dir" and isinstance(fv, str):
                    p = (real_models_dir / fv).resolve() if not Path(fv).is_absolute() else Path(fv)
                    resolved[fk] = str(p)
                else:
                    resolved[fk] = fv
            test_manifest[k] = resolved
        else:
            test_manifest[k] = v

    (tmp_path / "models_manifest.json").write_text(json.dumps(test_manifest), encoding="utf-8")
    ok = verify_local_models(tmp_path)
    assert Path(ok["instrument_tagger"]["safetensors"]) == st_tmp.resolve()

    # Corrupt safetensors file -> verify_local_models must fail loudly.
    st_tmp.write_bytes(b"corrupted-weights")
    with pytest.raises(RuntimeError, match="Corrupt or missing PaSST instrument_tagger safetensors"):
        verify_local_models(tmp_path)


def test_section_only_solo_and_confidence_gate(tmp_path: Path) -> None:
    sr = 44100
    # 12s audio: 0..4s silent, 4..8s active horn solo, 8..12s silent
    t = np.arange(sr * 12, dtype=np.float32) / sr
    audio = np.zeros_like(t)
    mask = (t >= 4.0) & (t < 8.0)
    audio[mask] = 0.35 * np.sin(2.0 * np.pi * 440.0 * t[mask])

    st_hi, cfg_hi = _write_biased_compact_tagger(tmp_path / "hi", target_class="trumpet", target_bias=2.0)
    tagger_hi = InstrumentTagger(st_hi, cfg_hi, device="cpu")
    try:
        tag, conf, _ = tagger_hi.tag_stem_audio(
            audio,
            sr,
            section_spans_sec=[(0.0, 4.0), (4.0, 8.0), (8.0, 12.0)],
            stem_role="other",
            is_polyphonic=False,
        )
        assert tag == "Trumpet"
        assert conf >= 0.80
    finally:
        tagger_hi.close()

    # Bias gives sigmoid(-0.4) ~= 0.401 (< 0.55 threshold) -> must return None.
    st_lo, cfg_lo = _write_biased_compact_tagger(tmp_path / "lo", target_class="trumpet", target_bias=-0.4)
    tagger_lo = InstrumentTagger(
        st_lo, cfg_lo, config=InstrumentTaggerConfig(min_confidence=0.55), device="cpu"
    )
    try:
        tag_lo, conf_lo, _ = tagger_lo.tag_stem_audio(
            audio,
            sr,
            section_spans_sec=[(4.0, 8.0)],
            stem_role="other",
            is_polyphonic=False,
        )
        assert tag_lo is None
        assert conf_lo < 0.55
    finally:
        tagger_lo.close()


def test_other_monophonic_wind_promotes_to_lead_and_polyphonic_stays_polyphonic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sr = 44100
    dur = 4.0
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    audio = 0.25 * np.sin(2.0 * np.pi * 523.25 * t)
    other_wav = tmp_path / "other.wav"
    sf.write(other_wav, audio, sr)

    beats = np.arange(0.0, 9 * 0.5, 0.5, dtype=np.float64)
    grid = BeatGrid(
        beats=beats,
        downbeats=beats[::4],
        bar_starts=beats[::4],
        time_sig=(4, 4),
        median_bpm=120.0,
        tempo_stability=1.0,
        total_bars=2,
        beat_times_sec=beats,
    )
    section_spans = [("sec_1", 0.0, 4.0)]
    snapped_sections = [("sec_1", SectionLabel.CHORUS, 1, 3)]

    st_sax, cfg_sax = _write_biased_compact_tagger(tmp_path / "sax", target_class="saxophone", target_bias=2.2)
    tagger_sax = InstrumentTagger(st_sax, cfg_sax, device="cpu")

    # Case 1: Monophonic horn riff initially routed to `other_1` (pitch ostinato + jump) and tagged `Saxophone`
    # -> Phase B promotes `other_1` to `LEAD_MELODY` & triggers FCPE refinement.
    mono_notes = [
        (0.0, 0.25, 62, 0.85, []),
        (0.5, 0.75, 62, 0.85, []),
        (1.0, 1.25, 62, 0.85, []),
        (1.5, 1.75, 69, 0.85, []),
    ]
    fcpe_calls: list[StemRole] = []

    monkeypatch.setattr(
        "groove_analyzer.features._transcribe_bp_exact",
        lambda *args, **kwargs: list(mono_notes),
    )

    def _fake_fcpe(notes, _audio, _sr, role, fcpe_pt_path=None):
        fcpe_calls.append(role)
        return list(notes), False, 0, 0

    monkeypatch.setattr("groove_analyzer.features._refine_monophonic_with_fcpe", _fake_fcpe)

    try:
        raw_stems, raw_energy = extract_tonal_stems(
            {"other": other_wav},
            grid,
            section_spans,
            object(),
            instrument_tagger=tagger_sax,
        )
        assert len(raw_stems) == 1
        assert raw_stems[0]["id"] == "other_1"
        assert raw_stems[0]["role"] == StemRole.LEAD_MELODY
        assert raw_stems[0]["instrument_tag"] == "Saxophone"
        assert fcpe_calls == [StemRole.LEAD_MELODY]

        _, stems = finalize_sections_and_stems(raw_stems, raw_energy, snapped_sections)
        assert stems[0].role == StemRole.LEAD_MELODY
        assert stems[0].instrument_tag == "Saxophone"

        # Case 2: Polyphonic staccato chord hits in `other_1` must NOT collapse/promote to LEAD_MELODY even if tagged.
        fcpe_calls.clear()
        poly_notes = [
            (0.0, 0.18, 60, 0.8, []),
            (0.0, 0.18, 64, 0.8, []),
            (0.0, 0.18, 67, 0.8, []),
            (1.0, 1.18, 62, 0.8, []),
            (1.0, 1.18, 65, 0.8, []),
            (1.0, 1.18, 69, 0.8, []),
        ]
        monkeypatch.setattr(
            "groove_analyzer.features._transcribe_bp_exact",
            lambda *args, **kwargs: list(poly_notes),
        )
        raw_poly, _ = extract_tonal_stems(
            {"other": other_wav},
            grid,
            section_spans,
            object(),
            instrument_tagger=tagger_sax,
        )
        assert raw_poly[0]["role"] == StemRole.OTHER
        assert raw_poly[0]["instrument_tag"] == "Saxophone"
        assert fcpe_calls == []
    finally:
        tagger_sax.close()
        shutil.rmtree(tmp_path / "sax", ignore_errors=True)
