"""Cross-language schema contract tests: Python Pydantic v2 <-> JSON Schema <-> Rust groove-ir."""

from __future__ import annotations

import copy
import json
import subprocess
from importlib import resources
from pathlib import Path

import jsonschema
import pytest
from pydantic import ValidationError

from groove_analyzer import (
    ArticulationMark,
    ChordEvent,
    ChordQuality,
    DirectionScopeBarRange,
    DirectionScopeSection,
    DirectionScopeWholeSong,
    DirectionTargetTrack,
    DirectionTargetTutti,
    DisciplineMode,
    DrumLayout,
    DynamicContour,
    DynamicLevel,
    EnergyTier,
    GenerationRecipe,
    MetricFeel,
    OctaveShift,
    PedalMode,
    PitchClass,
    PresenceRole,
    PrngAlgo,
    RhythmicEvent,
    ScaleKind,
    ScoreDirection,
    Section,
    SectionLabel,
    SimpliceMode,
    SongBlueprint,
    SourceMeta,
    Stem,
    StemDomain,
    StemRole,
    SubdivisionKind,
    TempoMode,
    TempoPoint,
    TimingFeel,
    TrackOverride,
    VoicingStyle,
    energy_tier_from_score,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = REPO_ROOT / "schema" / "song_blueprint.schema.json"
GOLDEN_PATH = REPO_ROOT / "tests" / "fixtures" / "golden_blueprint.json"


@pytest.fixture(scope="module")
def schema_validator() -> jsonschema.Draft202012Validator:
    schema_text = SCHEMA_PATH.read_text(encoding="utf-8")
    packaged_schema = resources.files("groove_analyzer").joinpath("data/song_blueprint.schema.json")
    assert packaged_schema.is_file(), "Packaged schema resource missing inside groove_analyzer/data"
    assert packaged_schema.read_text(encoding="utf-8") == schema_text, (
        "Packaged song_blueprint.schema.json drifted from authoritative schema/song_blueprint.schema.json"
    )
    schema = json.loads(schema_text)
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def _sample_blueprint() -> SongBlueprint:
    return SongBlueprint(
        source_meta=SourceMeta(
            filename="acoustic_drift_fixture.wav",
            sha256="a" * 64,
            duration_sec=12.5,
            sample_rate=44100,
            detected_key=PitchClass.D,
            detected_scale=ScaleKind.DORIAN,
            median_bpm=118.4,
            tempo_stability=0.74,
            integrated_lufs=None,
        ),
        tempo_map=[
            TempoPoint(bar=1, beat=1.0, time_sec=0.0, bpm=117.2, time_sig=(4, 4)),
            TempoPoint(bar=3, beat=1.0, time_sec=4.09, bpm=119.8, time_sig=(4, 4)),
        ],
        sections=[
            Section(
                id="verse_1",
                label=SectionLabel.VERSE,
                start_bar=1,
                end_bar=3,
                energy_score=0.42,
                energy_tier=energy_tier_from_score(0.42),
                per_stem_energy={"kick_1": 0.55, "bass_1": 0.45},
            ),
            Section(
                id="chorus_1",
                label=SectionLabel.CHORUS,
                start_bar=3,
                end_bar=5,
                energy_score=0.84,
                energy_tier=energy_tier_from_score(0.84),
                per_stem_energy={"kick_1": 0.90, "bass_1": 0.80},
            ),
        ],
        harmonic_grid=[
            ChordEvent(
                bar=1,
                beat=1.0,
                duration_beats=4.0,
                degree=1,
                accidental=0,
                quality=ChordQuality.MIN7B5,
                bass_degree=1,
                bass_accidental=0,
                confidence=0.92,
                tension=0.35,
            ),
            ChordEvent(
                bar=3,
                beat=1.0,
                duration_beats=4.0,
                degree=4,
                accidental=0,
                quality=ChordQuality.ADD9,
                bass_degree=None,
                bass_accidental=0,
                confidence=0.88,
                tension=0.72,
            ),
        ],
        stems=[
            Stem(
                id="kick_1",
                role=StemRole.DRUM_KICK,
                domain=StemDomain.PERCUSSIVE,
                overall_energy=0.73,
                energy_tier=energy_tier_from_score(0.73),
                peak_section_id="chorus_1",
                register_midi_low=36,
                register_midi_high=36,
                robust_register_low=36,
                robust_register_high=36,
                swing_ratio=0.5,
                events=[
                    RhythmicEvent(
                        bar=1,
                        beat_pos=1.0,
                        tick_in_bar=0,
                        subdivision_hint=SubdivisionKind.SIXTEENTH,
                        microtiming_ratio=-0.015,
                        duration_beats=0.25,
                        velocity=108,
                        accent_weight=0.95,
                        voice_index=0,
                        pitch_bend_cents=0,
                        confidence=0.95,
                    ),
                    RhythmicEvent(
                        bar=3,
                        beat_pos=1.0,
                        tick_in_bar=0,
                        subdivision_hint=SubdivisionKind.SIXTEENTH,
                        microtiming_ratio=0.02,
                        duration_beats=0.25,
                        velocity=120,
                        accent_weight=1.0,
                        voice_index=0,
                        pitch_bend_cents=0,
                        confidence=0.98,
                    ),
                ],
            ),
            Stem(
                id="bass_1",
                role=StemRole.BASS,
                domain=StemDomain.TONAL,
                overall_energy=0.63,
                energy_tier=energy_tier_from_score(0.63),
                peak_section_id="chorus_1",
                register_midi_low=28,
                register_midi_high=48,
                robust_register_low=30,
                robust_register_high=46,
                swing_ratio=0.54,
                events=[
                    RhythmicEvent(
                        bar=1,
                        beat_pos=1.0,
                        tick_in_bar=0,
                        subdivision_hint=SubdivisionKind.EIGHTH_TRIPLET,
                        microtiming_ratio=0.0,
                        duration_beats=1.5,
                        velocity=100,
                        accent_weight=0.9,
                        voice_index=0,
                        pitch_bend_cents=-18,
                        confidence=0.91,
                        contour_step=0,
                        pitch_register_norm=0.2,
                        poly_group_id=0,
                    )
                ],
            ),
        ],
        generation_recipe=GenerationRecipe(
            prng_algo=PrngAlgo.CHACHA8,
            seed=424242,
            seed_slot=7,
            target_track_count=8,
            drum_layout=DrumLayout.SPLIT_KIT,
            tempo_mode=TempoMode.SOURCE_TEMPO_MAP,
            target_bpm=118.4,
            target_key=PitchClass.E,
            target_scale=ScaleKind.MINOR,
            groove_fidelity=0.88,
            harmonic_divergence=0.45,
            melodic_mutation=0.72,
            discipline_mode=DisciplineMode.SLIGHTLY_PASKOVICH,
            hardware_profile="roland_mc707_8ch",
            custom_profile=None,
            track_overrides=[
                TrackOverride(track_index=0, midi_channel=1, muted=False, solo=True, custom_label="Kick"),
            ],
            directions=[
                ScoreDirection(
                    id="dir_1",
                    target=DirectionTargetTrack(stem_ids=["bass_1"], track_index=1),
                    scope=DirectionScopeSection(section_id="chorus_1"),
                    enabled=True,
                    articulation=ArticulationMark.PORTAMENTO,
                    dynamic_level=DynamicLevel.F,
                    simplice=SimpliceMode.TIE_REPEATS,
                ),
                ScoreDirection(
                    id="dir_2",
                    target=DirectionTargetTutti(),
                    scope=DirectionScopeBarRange(start_bar=1, end_bar=3),
                    enabled=True,
                    dynamic_contour=DynamicContour.CRESCENDO,
                    sustain_pedal=PedalMode.CON_PEDALE,
                    timing_feel=TimingFeel.STRAIGHT,
                    metric_feel=MetricFeel.HALF_TIME,
                    octave_shift=OctaveShift.OCTAVE_DOWN,
                    voicing=VoicingStyle.POWER_FIFTHS,
                    presence=PresenceRole.SPARSE,
                ),
                ScoreDirection(
                    id="dir_3",
                    target=DirectionTargetTutti(),
                    scope=DirectionScopeWholeSong(),
                    enabled=False,
                ),
            ],
        ),
    )


def _run_rust_roundtrip(payload_json: str) -> str:
    proc = subprocess.run(
        ["cargo", "run", "-q", "-p", "groove-ir", "--example", "json_roundtrip"],
        cwd=REPO_ROOT,
        input=payload_json,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"cargo json_roundtrip failed (rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return proc.stdout


def test_golden_fixture_matches_schema_and_pydantic(
    schema_validator: jsonschema.Draft202012Validator,
) -> None:
    raw = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    schema_validator.validate(raw)
    model = SongBlueprint.model_validate(raw)
    dumped = model.model_dump(mode="json")
    schema_validator.validate(dumped)
    assert dumped == raw


def test_bidirectional_python_rust_gbir_parity(
    schema_validator: jsonschema.Draft202012Validator,
) -> None:
    # Python -> JSON -> Schema -> Rust (JSON -> GBIR encode/decode -> JSON) -> Schema -> Python
    py_model = _sample_blueprint()
    py_json = py_model.model_dump_json()
    py_dict = json.loads(py_json)
    schema_validator.validate(py_dict)

    rust_out_json = _run_rust_roundtrip(py_json)
    rust_dict = json.loads(rust_out_json)
    schema_validator.validate(rust_dict)

    roundtripped_py = SongBlueprint.model_validate(rust_dict)
    assert roundtripped_py == py_model

    # Golden fixture -> Rust -> Python -> Rust parity
    golden_text = GOLDEN_PATH.read_text(encoding="utf-8")
    rust_golden = _run_rust_roundtrip(golden_text)
    golden_py = SongBlueprint.model_validate_json(rust_golden)
    schema_validator.validate(golden_py.model_dump(mode="json"))
    rust_golden_again = _run_rust_roundtrip(golden_py.model_dump_json())
    assert json.loads(rust_golden_again) == json.loads(rust_golden)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("schema_version", "1.0.0"),
        lambda d: d.__setitem__("unexpected_root_field", 123),
        lambda d: d["source_meta"].__setitem__("sha256", "not-a-sha"),
        lambda d: d["source_meta"].__setitem__("median_bpm", 400.0),
        lambda d: d["tempo_map"][0].__setitem__("time_sig", [4, 3]),
        lambda d: d["sections"][0].__setitem__("energy_tier", "peak"),
        lambda d: d["stems"][0]["events"][0].__setitem__("velocity", 0),
        lambda d: d["stems"][0]["events"][0].__setitem__("velocity", True),
        lambda d: d["generation_recipe"].__setitem__("target_track_count", 17),
        lambda d: d["generation_recipe"].__setitem__("drum_layout", "invalid_layout"),
        lambda d: d["generation_recipe"].__setitem__("discipline_mode", "chaos_mode"),
        lambda d: d["stems"][0].__setitem__("instrument_tag", "Bad Tag!"),
        lambda d: d["generation_recipe"].__setitem__(
            "directions",
            [
                {
                    "id": "bad_range",
                    "target": {"kind": "tutti"},
                    "scope": {"kind": "bar_range", "start_bar": 0, "end_bar": 2},
                }
            ],
        ),
        lambda d: d["generation_recipe"].__setitem__(
            "directions",
            [
                {
                    "id": "bad_empty_stems",
                    "target": {"kind": "track", "stem_ids": [], "track_index": 0},
                    "scope": {"kind": "whole_song"},
                }
            ],
        ),
        lambda d: d["generation_recipe"].__setitem__(
            "directions",
            [
                {
                    "id": "bad_art",
                    "target": {"kind": "tutti"},
                    "scope": {"kind": "whole_song"},
                    "articulation": "rubato_not_v1",
                }
            ],
        ),
    ],
)
def test_invalid_documents_rejected_by_schema_and_pydantic(
    schema_validator: jsonschema.Draft202012Validator,
    mutator: object,
) -> None:
    base = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    bad = copy.deepcopy(base)
    mutator(bad)  # type: ignore[operator]

    with pytest.raises(jsonschema.ValidationError):
        schema_validator.validate(bad)

    with pytest.raises(ValidationError):
        SongBlueprint.model_validate(bad)


def test_energy_tier_thresholds() -> None:
    assert energy_tier_from_score(0.0) == EnergyTier.LOW
    assert energy_tier_from_score(0.299) == EnergyTier.LOW
    assert energy_tier_from_score(0.30) == EnergyTier.MID
    assert energy_tier_from_score(0.599) == EnergyTier.MID
    assert energy_tier_from_score(0.60) == EnergyTier.HIGH
    assert energy_tier_from_score(0.819) == EnergyTier.HIGH
    assert energy_tier_from_score(0.82) == EnergyTier.PEAK
    assert energy_tier_from_score(1.0) == EnergyTier.PEAK


def test_bar_range_direction_rejects_non_positive_span_in_pydantic() -> None:
    with pytest.raises(ValidationError):
        DirectionScopeBarRange(start_bar=4, end_bar=4)


def test_instrument_tag_roundtrip_and_legacy_backcompat(
    schema_validator: jsonschema.Draft202012Validator,
) -> None:
    raw = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert "instrument_tag" not in raw["stems"][0]
    schema_validator.validate(raw)
    legacy_py = SongBlueprint.model_validate(raw)
    assert legacy_py.stems[0].instrument_tag is None
    assert "instrument_tag" not in legacy_py.model_dump(mode="json")["stems"][0]

    tagged = copy.deepcopy(raw)
    tagged["stems"][0]["instrument_tag"] = "Brass"
    schema_validator.validate(tagged)
    tagged_py = SongBlueprint.model_validate(tagged)
    assert tagged_py.stems[0].instrument_tag == "Brass"

    rust_out = json.loads(_run_rust_roundtrip(tagged_py.model_dump_json()))
    assert rust_out["stems"][0]["instrument_tag"] == "Brass"
    schema_validator.validate(rust_out)
