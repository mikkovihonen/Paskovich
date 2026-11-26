"""End-to-end offline ML pipeline tests on real electronic and acoustic-drift audio fixtures."""

from __future__ import annotations

import json
import os
import subprocess
import uuid
from pathlib import Path

import jsonschema
import numpy as np
import pytest
import soundfile as sf
import torch

from groove_analyzer.bs_roformer_adapter import _build_bs_roformer_from_config
from groove_analyzer.features import BeatGrid, extract_drum_stems
from groove_analyzer.model_manager import DEFAULT_MODELS_DIR
from groove_analyzer.models import SongBlueprint, StemDomain, StemRole
from groove_analyzer.pipeline import resolve_bundled_ffmpeg

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = REPO_ROOT / "schema" / "song_blueprint.schema.json"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


@pytest.mark.parametrize(
    ("fixture_name", "expect_tempo_drift"),
    [
        ("electronic_124bpm_loop.wav", False),
        ("acoustic_drift_drums_loop.wav", True),
    ],
)
def test_offline_analyze_cli_fixtures(
    tmp_path: Path,
    fixture_name: str,
    expect_tempo_drift: bool,
) -> None:
    manifest_path = DEFAULT_MODELS_DIR / "models_manifest.json"
    assert manifest_path.is_file(), (
        f"Missing offline models manifest at {manifest_path}; run fetch-models first"
    )

    audio_path = FIXTURES_DIR / fixture_name
    assert audio_path.is_file(), f"Missing fixture {audio_path}"

    out_json = tmp_path / f"{fixture_name}.blueprint.json"
    work_dir = tmp_path / f"work_{uuid.uuid4().hex}"

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    proc = subprocess.run(
        [
            "uv",
            "run",
            "--directory",
            str(REPO_ROOT / "python" / "analyzer"),
            "groove-analyzer",
            "analyze",
            str(audio_path),
            "--out",
            str(out_json),
            "--work-dir",
            str(work_dir),
            "--models-dir",
            str(DEFAULT_MODELS_DIR),
            "--progress-ndjson",
        ],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"groove-analyzer failed (rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    # Strictly one valid JSON progress object per stdout line
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) >= 6
    progresses = []
    for line in lines:
        obj = json.loads(line)
        assert {"stage", "progress", "message"} <= set(obj.keys())
        assert 0.0 <= float(obj["progress"]) <= 1.0
        progresses.append((obj["stage"], float(obj["progress"])))
    assert progresses[-1][0] == "complete" and progresses[-1][1] == 1.0

    # Schema + Pydantic validation
    raw_bp = json.loads(out_json.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(raw_bp)
    bp = SongBlueprint.model_validate(raw_bp)

    drum_stems = [s for s in bp.stems if s.domain == StemDomain.PERCUSSIVE]
    assert len(drum_stems) >= 3, f"expected >= 3 drum sub-stems, got {[s.role for s in drum_stems]}"
    assert all(len(s.events) > 0 for s in drum_stems)
    if expect_tempo_drift:
        roles = {s.role.value for s in drum_stems}
        assert roles & {"drum_closed_hh", "drum_open_hh"}, f"expected hi-hat stem in {roles}"
    assert len(bp.tempo_map) >= 1
    assert len(bp.sections) >= 1

    if expect_tempo_drift:
        bpms = [tp.bpm for tp in bp.tempo_map]
        assert len(bpms) >= 3 and (max(bpms) - min(bpms)) >= 2.0, (
            f"expected expressive tempo drift in tempo_map, got {bpms}"
        )

    # Verify Rust groove-ir accepts the emitted blueprint cleanly
    rust_proc = subprocess.run(
        ["cargo", "run", "-q", "-p", "groove-ir", "--example", "json_roundtrip"],
        cwd=REPO_ROOT,
        input=out_json.read_text(encoding="utf-8"),
        text=True,
        capture_output=True,
        check=False,
    )
    assert rust_proc.returncode == 0, f"Rust groove-ir rejected blueprint: {rust_proc.stderr}"


def test_bundled_ffmpeg_resolves_without_homebrew_and_roformer_adapter_constructs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ff = resolve_bundled_ffmpeg()
    assert ff.is_file()
    assert "/opt/homebrew/" not in str(ff)
    assert not str(ff).startswith("/usr/local/")

    # Even with stripped PATH, direct invocation of bundled ffmpeg decodes fixture WAV cleanly
    wav_out = tmp_path / "norm.wav"
    proc = subprocess.run(
        [
            str(ff),
            "-y",
            "-v",
            "error",
            "-i",
            str(FIXTURES_DIR / "electronic_124bpm_loop.wav"),
            "-ac",
            "2",
            "-ar",
            "44100",
            "-c:a",
            "pcm_f32le",
            str(wav_out),
        ],
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    audio, sr = sf.read(wav_out, dtype="float32")
    assert sr == 44100 and audio.ndim == 2 and audio.shape[1] == 2

    # Missing PASKOVICH_FFMPEG override fails loudly rather than silently using host PATH
    monkeypatch.setenv("PASKOVICH_FFMPEG", str(tmp_path / "nonexistent_ffmpeg"))
    monkeypatch.setattr("sys.executable", str(tmp_path / "bin" / "python"))
    with pytest.raises(FileNotFoundError):
        resolve_bundled_ffmpeg()

    # Verify lucidrains/BS-RoFormer MIT adapter constructs tiny stereo 2-stem model & runs forward pass
    tiny_model = _build_bs_roformer_from_config(
        {
            "dim": 32,
            "depth": 1,
            "stereo": True,
            "num_stems": 2,
            "time_transformer_depth": 1,
            "freq_transformer_depth": 1,
            "heads": 2,
            "dim_head": 16,
            "flash_attn": False,
        }
    ).eval()
    x = torch.randn(1, 2, 4096)
    with torch.no_grad():
        y = tiny_model(x)
    assert y.shape == (1, 2, 2, 4096)
    assert np.isfinite(y.numpy()).all()


def _synth_tom_track(hit_specs: list[tuple[float, float, float]], dur_sec: float = 4.0) -> np.ndarray:
    """Synthesize deterministic stereo tom track from `(time_sec, f0_hz, amp)` hits."""
    sr = 44100
    n = int(dur_sec * sr)
    buf = np.zeros(n, dtype=np.float32)
    t_hit = np.arange(int(0.40 * sr), dtype=np.float64) / sr
    for t_s, f0_hz, amp in hit_specs:
        s0 = int(round(t_s * sr))
        m = min(len(t_hit), n - s0)
        if m <= 0:
            continue
        th = t_hit[:m]
        # Slight downward pitch bend + stick transient click typical of real acoustic/electronic toms
        inst_freq = f0_hz * (1.0 + 0.14 * np.exp(-th / 0.018))
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / sr
        body = np.sin(phase) * np.exp(-th / 0.10)
        click = np.sin(2.0 * np.pi * 1650.0 * th) * np.exp(-th / 0.004) * 0.22
        env = np.minimum(1.0, th / 0.002) * np.minimum(1.0, np.arange(m, 0, -1, dtype=np.float64) / 1000.0)
        buf[s0 : s0 + m] += (amp * env * (body + click)).astype(np.float32)
    return np.stack([buf, buf], axis=1)


def _dummy_grid(bpm: float = 120.0, bars: int = 2) -> BeatGrid:
    beat_dur = 60.0 / bpm
    beats = np.arange(0.0, bars * 4 * beat_dur + 1e-4, beat_dur, dtype=np.float64)
    return BeatGrid(
        beats=beats,
        downbeats=beats[::4],
        bar_starts=np.arange(0, len(beats), 4, dtype=np.int64),
        time_sig=(4, 4),
        median_bpm=bpm,
        tempo_stability=0.99,
        total_bars=bars,
        beat_times_sec=beats,
    )


def test_post_separation_tom_classification_single_two_and_three_toms(tmp_path: Path) -> None:
    sr = 44100
    grid = _dummy_grid(120.0, bars=2)
    sections = [("verse_1", 0.0, 2.0), ("drop_1", 2.0, 4.0)]

    # 1. Single-tom groove with slight stick variance stays cleanly on one stem
    wav_one = tmp_path / "one_tom.wav"
    sf.write(
        wav_one,
        _synth_tom_track([(0.25, 110.0, 0.8), (1.0, 112.0, 0.5), (2.25, 109.0, 0.9), (3.0, 111.0, 0.6)]),
        sr,
    )
    stems_one, _ = extract_drum_stems({"toms": wav_one}, grid, sections)
    assert [s["role"] for s in stems_one] == [StemRole.DRUM_TOM_MID]
    assert len(stems_one[0]["events"]) == 4

    # 2. Classic two-tom rack (155 Hz) + floor (68 Hz) pattern splits into LOW + HI
    wav_two = tmp_path / "two_toms.wav"
    sf.write(
        wav_two,
        _synth_tom_track([(0.25, 155.0, 0.8), (0.75, 152.0, 0.7), (2.25, 68.0, 0.9), (2.75, 70.0, 0.85)]),
        sr,
    )
    stems_two, _ = extract_drum_stems({"toms": wav_two}, grid, sections)
    by_role_two = {s["role"]: s for s in stems_two}
    assert set(by_role_two.keys()) == {StemRole.DRUM_TOM_LOW, StemRole.DRUM_TOM_HI}
    assert by_role_two[StemRole.DRUM_TOM_HI]["events"][0].bar == 1
    assert by_role_two[StemRole.DRUM_TOM_LOW]["events"][0].bar == 2

    # 3. Three-tom descending fill across both rock and jazz tunings maps strictly low -> mid -> hi
    for hi_hz, mid_hz, lo_hz in [(165.0, 112.0, 72.0), (210.0, 148.0, 98.0)]:
        wav_three = tmp_path / f"three_toms_{int(lo_hz)}.wav"
        hits = [
            (0.25, hi_hz, 0.85),
            (0.75, hi_hz * 0.99, 0.65),
            (1.50, mid_hz, 0.85),
            (2.00, mid_hz * 1.01, 0.70),
            (2.75, lo_hz, 0.90),
            (3.25, lo_hz * 0.99, 0.80),
        ]
        sf.write(wav_three, _synth_tom_track(hits), sr)
        stems_three, energy_map = extract_drum_stems({"toms": wav_three}, grid, sections)
        by_role = {s["role"]: s for s in stems_three}
        assert set(by_role.keys()) == {
            StemRole.DRUM_TOM_LOW,
            StemRole.DRUM_TOM_MID,
            StemRole.DRUM_TOM_HI,
        }
        assert by_role[StemRole.DRUM_TOM_HI]["register_low"] == 48
        assert by_role[StemRole.DRUM_TOM_MID]["register_low"] == 45
        assert by_role[StemRole.DRUM_TOM_LOW]["register_low"] == 41
        # Verify chronological ordering: hi hits precede mid hits which precede low hits
        t_pos = lambda role: [e.bar + (e.beat_pos - 1.0) / 4.0 for e in by_role[role]["events"]]
        assert max(t_pos(StemRole.DRUM_TOM_HI)) < min(t_pos(StemRole.DRUM_TOM_MID))
        assert max(t_pos(StemRole.DRUM_TOM_MID)) < min(t_pos(StemRole.DRUM_TOM_LOW))
        assert all(len(s["events"]) == 2 for s in stems_three)
        assert {"tom_low_1", "tom_mid_1", "tom_hi_1"} <= set(energy_map.keys())
