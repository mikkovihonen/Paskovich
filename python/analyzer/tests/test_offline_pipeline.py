"""End-to-end offline ML pipeline tests on real electronic and acoustic-drift audio fixtures."""

from __future__ import annotations

import json
import os
import subprocess
import uuid
from pathlib import Path

import jsonschema
import pytest

from groove_analyzer.model_manager import DEFAULT_MODELS_DIR
from groove_analyzer.models import SongBlueprint, StemDomain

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
