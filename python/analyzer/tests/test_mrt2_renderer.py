"""Phase 2 tests: MRT2 read-only base + writable overlay, 25 Hz quantization, and mock MLX renderer."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from groove_analyzer.instrument_tagger import sha256_file
from groove_analyzer.model_manager import DEFAULT_MODELS_DIR, mrt2_status, verify_local_models
from groove_analyzer.mrt2_renderer import (
    MRT2_FRAME_SAMPLES,
    MRT2_SAMPLE_RATE,
    build_frame_style_prompts,
    quantize_spec_to_frames,
    render_mrt2_spec,
    select_mrt2_tier,
)


def _copy_base_manifest_with_abs_paths(src_models_dir: Path, dst_models_dir: Path) -> dict:
    raw = json.loads((src_models_dir / "models_manifest.json").read_text(encoding="utf-8"))
    out: dict = {}
    for k, v in raw.items():
        if k in ("mrt2_small", "musiccoca", "spectrostream"):
            continue
        if isinstance(v, dict):
            mapped = {}
            for fk, fv in v.items():
                if isinstance(fv, str) and not fk.endswith("_sha256"):
                    p = (src_models_dir / fv).resolve() if not Path(fv).is_absolute() else Path(fv)
                    mapped[fk] = str(p)
                else:
                    mapped[fk] = fv
            out[k] = mapped
        else:
            out[k] = v
    return out


def test_readonly_base_manifest_plus_writable_addons_overlay(tmp_path: Path) -> None:
    if not (DEFAULT_MODELS_DIR / "models_manifest.json").is_file():
        pytest.skip("Local models not installed")

    base_dir = tmp_path / "readonly_base_models"
    addons_dir = tmp_path / "writable_addons"
    base_dir.mkdir(parents=True)
    addons_dir.mkdir(parents=True)

    manifest_dict = _copy_base_manifest_with_abs_paths(DEFAULT_MODELS_DIR, base_dir)

    # Stage bundled mrt2_small + shared musiccoca inside base_dir
    mc_dir = base_dir / "musiccoca"
    mc_dir.mkdir()
    mc_files = {}
    for fname in ("spm.model", "text_encoder.tflite", "mapper.tflite", "pretrained_vector_quantizer.tflite"):
        p = mc_dir / fname
        p.write_bytes(b"mock-" + fname.encode("utf-8"))
        mc_files[fname] = sha256_file(p)
    manifest_dict["musiccoca"] = {"dir": "musiccoca", "files": mc_files}

    small_dir = base_dir / "mrt2_small"
    small_dir.mkdir()
    small_mlxfn = small_dir / "mrt2_small.mlxfn"
    small_state = small_dir / "mrt2_small_state.safetensors"
    small_mlxfn.write_bytes(b"small-mlxfn-graph")
    small_state.write_bytes(b"small-state-tensors")
    manifest_dict["mrt2_small"] = {
        "mlxfn": "mrt2_small/mrt2_small.mlxfn",
        "mlxfn_sha256": sha256_file(small_mlxfn),
        "state": "mrt2_small/mrt2_small_state.safetensors",
        "state_sha256": sha256_file(small_state),
    }

    (base_dir / "models_manifest.json").write_text(json.dumps(manifest_dict, indent=2), encoding="utf-8")

    # Mark base_dir strictly read-only so verify_local_models proves it never mutates base_dir
    for p in base_dir.rglob("*"):
        os.chmod(p, 0o555 if p.is_dir() else 0o444)
    os.chmod(base_dir, 0o555)

    try:
        # 1. Without overlay: resolves mrt2_small
        st_small = mrt2_status(base_dir, addons_dir=addons_dir)
        assert st_small == {"has_small": True, "has_base": False, "active_tier": "mrt2_small"}
        verified_small = verify_local_models(base_dir, addons_dir=addons_dir)
        assert "mrt2_small" in verified_small
        assert "mrt2_base" not in verified_small
        tier, _, _, _ = select_mrt2_tier(verified_small)
        assert tier == "mrt2_small"

        # 2. Add writable mrt2_base overlay into addons_dir (never creating models_manifest.json)
        base_addon = addons_dir / "mrt2_base"
        base_addon.mkdir()
        b_mlxfn = base_addon / "mrt2_base.mlxfn"
        b_state = base_addon / "mrt2_base_state.safetensors"
        b_mlxfn.write_bytes(b"base-2.4b-mlxfn")
        b_state.write_bytes(b"base-2.4b-state")
        overlay_manifest = {
            "mrt2_base": {
                "mlxfn": "mrt2_base/mrt2_base.mlxfn",
                "mlxfn_sha256": sha256_file(b_mlxfn),
                "state": "mrt2_base/mrt2_base_state.safetensors",
                "state_sha256": sha256_file(b_state),
            }
        }
        (addons_dir / "mrt2_base_manifest.json").write_text(json.dumps(overlay_manifest), encoding="utf-8")
        assert not (addons_dir / "models_manifest.json").exists()

        st_base = mrt2_status(base_dir, addons_dir=addons_dir)
        assert st_base == {"has_small": True, "has_base": True, "active_tier": "mrt2_base"}

        verified_both = verify_local_models(base_dir, addons_dir=addons_dir)
        assert "mrt2_small" in verified_both
        assert "mrt2_base" in verified_both
        tier2, p_mlxfn, _, _ = select_mrt2_tier(verified_both)
        assert tier2 == "mrt2_base"
        assert p_mlxfn == b_mlxfn.resolve()

        # 3. Corrupted overlay fails SHA-256 verification cleanly
        b_mlxfn.write_bytes(b"tampered")
        with pytest.raises(RuntimeError, match="Corrupt or missing mrt2_base mlxfn"):
            verify_local_models(base_dir, addons_dir=addons_dir)
    finally:
        # Restore write permissions before tmp_path cleanup
        os.chmod(base_dir, 0o755)
        for p in sorted(base_dir.rglob("*"), reverse=True):
            os.chmod(p, 0o755 if p.is_dir() else 0o644)


def test_quantize_spec_25hz_notes_drums_and_section_style_switching(tmp_path: Path) -> None:
    spec = {
        "schema_version": "1.0.0",
        "arrangement_hash": "deadbeef",
        "duration_sec": 1.0,
        "bpm_hint": 120.0,
        "style_name": "italo_cinema",
        "style_prompt": "1970s Italian film score",
        "drum_mode": "full_neural",
        "follow_movements": True,
        "output_format": "wav",
        "seed": 1234,
        "tonal_notes": [
            # C4 sustained 0.00 -> 0.16s (frames 0..4): frame 0 = 2 (onset), frames 1..3 = 1 (sustain), frame 4 = 0
            {"start_sec": 0.0, "end_sec": 0.16, "pitch": 60, "velocity": 100, "role_label": "Harmony_Pad"},
            # C4 re-triggered right at 0.20s (frame 5) -> 0.28s (frame 7): frame 5 = 2, frame 6 = 1
            {"start_sec": 0.20, "end_sec": 0.28, "pitch": 60, "velocity": 96, "role_label": "Lead_Melody"},
        ],
        "drum_hits": [
            {"time_sec": 0.0, "pitch": 36, "velocity": 110, "accent_weight": 0.95, "is_primary_pulse": True},
            {"time_sec": 0.12, "pitch": 42, "velocity": 55, "accent_weight": 0.30, "is_primary_pulse": False},
            {"time_sec": 0.50, "pitch": 38, "velocity": 100, "accent_weight": 0.85, "is_primary_pulse": True},
        ],
        "sections": [
            {
                "start_sec": 0.0,
                "end_sec": 0.5,
                "label": "verse",
                "short_name": "Verse_1",
                "energy_score": 0.20,
                "energy_tier": "Low",
                "cue_tokens": ["Legato"],
            },
            {
                "start_sec": 0.5,
                "end_sec": 1.0,
                "label": "drop",
                "short_name": "Drop_1",
                "energy_score": 0.92,
                "energy_tier": "Peak",
                "cue_tokens": ["Staccato"],
            },
        ],
    }

    notes_grid, drums_rail, spans, cfg_drums = quantize_spec_to_frames(spec)
    assert notes_grid.shape == (25, 128)
    assert notes_grid[0, 60] == 2
    assert notes_grid[1, 60] == 1
    assert notes_grid[2, 60] == 1
    assert notes_grid[3, 60] == 1
    assert notes_grid[4, 60] == 0
    assert notes_grid[5, 60] == 2
    assert notes_grid[6, 60] == 1
    assert notes_grid[7, 60] == 0

    # full_neural marks primary pulses at frame 0 (0.0s) and frame 12/13 (0.50s), ignoring ghost hihat at 0.12s (frame 3)
    assert drums_rail.shape == (25,)
    assert drums_rail[0] == 1
    assert drums_rail[3] == 0
    assert drums_rail[12] == 1
    assert cfg_drums < 2.0

    # Section-aware prompts
    assert len(spans) == 2
    assert spans[0][0] == 0 and spans[0][1] == 13
    assert "sparse, intimate, quiet" in spans[0][2]
    assert "legato sustained phrasing" in spans[0][2]
    assert spans[1][0] == 13 and spans[1][1] == 25
    assert "full, intense, explosive, climactic" in spans[1][2]
    assert "crisp staccato articulation" in spans[1][2]

    # Drumless mode forces all drums to 0 with high suppression CFG
    drumless_spec = {**spec, "drum_mode": "drumless", "follow_movements": False}
    _, dl_rail, dl_spans, dl_cfg = quantize_spec_to_frames(drumless_spec)
    assert np.all(dl_rail == 0)
    assert dl_cfg >= 3.0
    assert dl_spans == [(0, 25, "1970s Italian film score")]

    # Empty drum_hits in full_neural mode sets -1 (unmasked)
    no_drums_spec = {**spec, "drum_hits": []}
    _, empty_rail, _, _ = quantize_spec_to_frames(no_drums_spec)
    assert np.all(empty_rail == -1)


def test_render_mrt2_spec_atomic_wav_via_mock_engine(tmp_path: Path) -> None:
    spec = {
        "schema_version": "1.0.0",
        "arrangement_hash": "cafebabe",
        "duration_sec": 0.4,
        "bpm_hint": 120.0,
        "style_name": "baroque",
        "style_prompt": "baroque chamber ensemble",
        "drum_mode": "full_neural",
        "follow_movements": True,
        "output_format": "wav",
        "seed": 77,
        "tonal_notes": [
            {"start_sec": 0.0, "end_sec": 0.2, "pitch": 64, "velocity": 90, "role_label": "Lead"}
        ],
        "drum_hits": [],
        "sections": [],
    }
    spec_json = tmp_path / "spec.json"
    spec_json.write_text(json.dumps(spec), encoding="utf-8")
    out_wav = tmp_path / "nested" / "song.wav"

    captured_calls: list[tuple[tuple[int, int], tuple[int, ...], list[tuple[int, int, str]], int]] = []
    stages: list[tuple[str, float]] = []

    class _MockEngine:
        tier = "mrt2_base"

        def embed_style_tokens(self, prompt: str, seed: int) -> list[int]:
            return [1] * 12

        def render_frames(
            self,
            notes_grid: np.ndarray,
            drums_rail: np.ndarray,
            style_spans: list[tuple[int, int, str]],
            *,
            cfg_notes: float,
            cfg_drums: float,
            cfg_musiccoca: float,
            seed: int,
            progress_cb=None,
        ) -> np.ndarray:
            captured_calls.append((notes_grid.shape, drums_rail.shape, style_spans, seed))
            n_frames = int(notes_grid.shape[0])
            t = np.arange(n_frames * MRT2_FRAME_SAMPLES, dtype=np.float32) / MRT2_SAMPLE_RATE
            mono = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
            if progress_cb is not None:
                progress_cb("render", 0.75, "mock render")
            return np.stack([mono, mono * 0.9], axis=1)

        def close(self) -> None:
            pass

    res_path = render_mrt2_spec(
        spec_json,
        out_wav,
        progress_cb=lambda st, pr, _msg: stages.append((st, pr)),
        engine=_MockEngine(),
    )
    assert res_path == out_wav.resolve()
    assert out_wav.is_file()
    info = sf.info(out_wav)
    assert info.samplerate == MRT2_SAMPLE_RATE
    assert info.channels == 2
    assert info.subtype == "PCM_24"
    assert info.frames == int(round(0.4 * MRT2_SAMPLE_RATE))

    assert len(captured_calls) == 1
    assert captured_calls[0][0] == (10, 128)
    assert captured_calls[0][1] == (10,)
    assert [s[0] for s in stages] == ["prepare", "load_mrt2", "render", "encode", "complete"]
    # Zero leftover temp files in destination folder
    assert [p.name for p in out_wav.parent.iterdir()] == ["song.wav"]


def test_render_mrt2_spec_atomic_flac_and_mp3_via_mock_engine(tmp_path: Path) -> None:
    class _MockEngine:
        tier = "mrt2_small"

        def embed_style_tokens(self, prompt: str, seed: int) -> list[int]:
            return [1] * 12

        def render_frames(
            self,
            notes_grid: np.ndarray,
            drums_rail: np.ndarray,
            style_spans: list[tuple[int, int, str]],
            *,
            cfg_notes: float,
            cfg_drums: float,
            cfg_musiccoca: float,
            seed: int,
            progress_cb=None,
        ) -> np.ndarray:
            n_frames = int(notes_grid.shape[0])
            t = np.arange(n_frames * MRT2_FRAME_SAMPLES, dtype=np.float32) / MRT2_SAMPLE_RATE
            mono = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
            return np.stack([mono, mono * 0.9], axis=1)

        def close(self) -> None:
            pass

    for fmt, expected_format, expected_subtype in (
        ("flac", "FLAC", "PCM_24"),
        ("mp3", "MP3", "MPEG_LAYER_III"),
    ):
        sub_dir = tmp_path / fmt
        sub_dir.mkdir()
        spec = {
            "schema_version": "1.0.0",
            "arrangement_hash": "cafebabe",
            "duration_sec": 0.4,
            "bpm_hint": 120.0,
            "style_name": "baroque",
            "style_prompt": "baroque chamber ensemble",
            "drum_mode": "full_neural",
            "follow_movements": True,
            "output_format": fmt,
            "seed": 77,
            "tonal_notes": [
                {"start_sec": 0.0, "end_sec": 0.2, "pitch": 64, "velocity": 90, "role_label": "Lead"}
            ],
            "drum_hits": [],
            "sections": [],
        }
        spec_json = sub_dir / f"spec_{fmt}.json"
        spec_json.write_text(json.dumps(spec), encoding="utf-8")
        out_file = sub_dir / f"song.{fmt}"

        res_path = render_mrt2_spec(spec_json, out_file, engine=_MockEngine())
        assert res_path == out_file.resolve()
        assert out_file.is_file()
        info = sf.info(out_file)
        assert info.samplerate == MRT2_SAMPLE_RATE
        assert info.channels == 2
        assert info.format == expected_format
        assert info.subtype == expected_subtype
        assert sorted(p.name for p in sub_dir.iterdir()) == [f"song.{fmt}", f"spec_{fmt}.json"]
