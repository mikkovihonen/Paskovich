"""Pydantic v2 models matching schema/song_blueprint.schema.json (Draft 2020-12)."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

SCHEMA_VERSION = "1.0.0"

FiniteFloat = Annotated[float, Field()]


class StrictIrModel(BaseModel):
    """Base model enforcing JSON Schema `additionalProperties: false` and finite floats."""

    model_config = ConfigDict(extra="forbid")

    @field_validator("*", mode="before")
    @classmethod
    def _reject_bool_for_numeric(cls, value: object, info: object) -> object:
        # Leave boolean fields alone; reject Python bool passed as int/float anywhere else.
        field_name = getattr(info, "field_name", None)
        if field_name is not None and field_name in cls.model_fields:
            ann = cls.model_fields[field_name].annotation
            if ann is bool or ann is StrictBool:
                return value
            if isinstance(value, bool):
                raise ValueError(f"{field_name} must be numeric, not bool")
        return value


class PitchClass(StrEnum):
    C = "C"
    C_SHARP = "C#"
    D = "D"
    D_SHARP = "D#"
    E = "E"
    F = "F"
    F_SHARP = "F#"
    G = "G"
    G_SHARP = "G#"
    A = "A"
    A_SHARP = "A#"
    B = "B"


class ScaleKind(StrEnum):
    MAJOR = "major"
    MINOR = "minor"
    DORIAN = "dorian"
    PHRYGIAN = "phrygian"
    LYDIAN = "lydian"
    MIXOLYDIAN = "mixolydian"
    LOCRIAN = "locrian"
    HARMONIC_MINOR = "harmonic_minor"
    MELODIC_MINOR = "melodic_minor"


class EnergyTier(StrEnum):
    LOW = "Low"
    MID = "Mid"
    HIGH = "High"
    PEAK = "Peak"


def energy_tier_from_score(score: float) -> EnergyTier:
    """Map normalized `[0.0, 1.0]` energy score to its `EnergyTier`."""
    if not math.isfinite(score):
        raise ValueError("energy_score must be finite")
    if score < 0.30:
        return EnergyTier.LOW
    if score < 0.60:
        return EnergyTier.MID
    if score < 0.82:
        return EnergyTier.HIGH
    return EnergyTier.PEAK


class SectionLabel(StrEnum):
    INTRO = "intro"
    VERSE = "verse"
    PRE_CHORUS = "pre_chorus"
    CHORUS = "chorus"
    DROP = "drop"
    BRIDGE = "bridge"
    BREAKDOWN = "breakdown"
    SOLO = "solo"
    OUTRO = "outro"
    OTHER = "other"


class ChordQuality(StrEnum):
    MAJ = "maj"
    MIN = "min"
    DIM = "dim"
    AUG = "aug"
    SUS2 = "sus2"
    SUS4 = "sus4"
    DOM7 = "dom7"
    MAJ7 = "maj7"
    MIN7 = "min7"
    POWER = "power"


class StemDomain(StrEnum):
    PERCUSSIVE = "percussive"
    TONAL = "tonal"


class StemRole(StrEnum):
    DRUM_KICK = "drum_kick"
    DRUM_SNARE = "drum_snare"
    DRUM_CLAP = "drum_clap"
    DRUM_CLOSED_HH = "drum_closed_hh"
    DRUM_OPEN_HH = "drum_open_hh"
    DRUM_TOM_LOW = "drum_tom_low"
    DRUM_TOM_MID = "drum_tom_mid"
    DRUM_TOM_HI = "drum_tom_hi"
    DRUM_CRASH = "drum_crash"
    DRUM_RIDE = "drum_ride"
    DRUM_PERC = "drum_perc"
    BASS = "bass"
    HARMONY_KEYS = "harmony_keys"
    HARMONY_GUITAR = "harmony_guitar"
    HARMONY_PAD = "harmony_pad"
    LEAD_MELODY = "lead_melody"
    VOCAL_MELODY = "vocal_melody"
    OTHER = "other"


class PrngAlgo(StrEnum):
    CHACHA8 = "chacha8"


class DrumLayout(StrEnum):
    CONSOLIDATED_GM = "consolidated_gm"
    CONSOLIDATED_MC707 = "consolidated_mc707"
    SPLIT_KIT = "split_kit"


class TempoMode(StrEnum):
    HOST_SYNC = "host_sync"
    SOURCE_TEMPO_MAP = "source_tempo_map"


class SourceMeta(StrictIrModel):
    filename: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    duration_sec: float = Field(gt=0.0, allow_inf_nan=False)
    sample_rate: StrictInt = Field(ge=8000)
    detected_key: PitchClass
    detected_scale: ScaleKind
    median_bpm: float = Field(ge=20.0, le=300.0, allow_inf_nan=False)
    tempo_stability: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    integrated_lufs: float | None = Field(default=None, allow_inf_nan=False)


class TempoPoint(StrictIrModel):
    bar: StrictInt = Field(ge=1)
    beat: float = Field(ge=1.0, allow_inf_nan=False)
    time_sec: float = Field(ge=0.0, allow_inf_nan=False)
    bpm: float = Field(ge=20.0, le=300.0, allow_inf_nan=False)
    time_sig: tuple[StrictInt, StrictInt]

    @field_validator("time_sig")
    @classmethod
    def _validate_time_sig(cls, value: tuple[int, int]) -> tuple[int, int]:
        num, den = value
        if not (1 <= num <= 16):
            raise ValueError("time_sig numerator must be in 1..=16")
        if den not in (2, 4, 8, 16):
            raise ValueError("time_sig denominator must be one of 2, 4, 8, 16")
        return value


class Section(StrictIrModel):
    id: str = Field(min_length=1)
    label: SectionLabel
    start_bar: StrictInt = Field(ge=1)
    end_bar: StrictInt = Field(ge=2)
    energy_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    energy_tier: EnergyTier
    per_stem_energy: dict[str, Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]]

    @model_validator(mode="after")
    def _validate_bar_span(self) -> Section:
        if self.end_bar <= self.start_bar:
            raise ValueError("section end_bar must be strictly greater than start_bar")
        for key in self.per_stem_energy:
            if not key:
                raise ValueError("per_stem_energy stem key must not be empty")
        return self


class ChordEvent(StrictIrModel):
    bar: StrictInt = Field(ge=1)
    beat: float = Field(ge=1.0, allow_inf_nan=False)
    duration_beats: float = Field(gt=0.0, allow_inf_nan=False)
    degree: StrictInt = Field(ge=1, le=7)
    accidental: StrictInt = Field(default=0, ge=-1, le=1)
    quality: ChordQuality
    tension: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class RhythmicEvent(StrictIrModel):
    bar: StrictInt = Field(ge=1)
    beat_pos: float = Field(ge=1.0, allow_inf_nan=False)
    microtiming_ratio: float = Field(ge=-0.5, le=0.5, allow_inf_nan=False)
    duration_beats: float = Field(gt=0.0, allow_inf_nan=False)
    velocity: StrictInt = Field(ge=1, le=127)
    accent_weight: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    contour_step: StrictInt | None = Field(default=None, ge=-24, le=24)
    pitch_register_norm: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    poly_group_id: StrictInt | None = Field(default=None, ge=0)


class Stem(StrictIrModel):
    id: str = Field(min_length=1)
    role: StemRole
    domain: StemDomain
    overall_energy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    energy_tier: EnergyTier
    peak_section_id: str = Field(min_length=1)
    register_midi_low: StrictInt = Field(ge=0, le=127)
    register_midi_high: StrictInt = Field(ge=0, le=127)
    events: list[RhythmicEvent]

    @model_validator(mode="after")
    def _validate_register_range(self) -> Stem:
        if self.register_midi_high < self.register_midi_low:
            raise ValueError("register_midi_high must be >= register_midi_low")
        return self


class TrackOverride(StrictIrModel):
    track_index: StrictInt = Field(ge=0, le=15)
    midi_channel: StrictInt = Field(ge=1, le=16)
    muted: StrictBool
    custom_label: str | None = None


class GenerationRecipe(StrictIrModel):
    prng_algo: Literal[PrngAlgo.CHACHA8] = PrngAlgo.CHACHA8
    seed: StrictInt = Field(ge=0)
    seed_slot: StrictInt = Field(ge=0, le=127)
    target_track_count: StrictInt = Field(ge=1, le=16)
    drum_layout: DrumLayout
    tempo_mode: TempoMode
    target_bpm: float = Field(ge=20.0, le=300.0, allow_inf_nan=False)
    target_key: PitchClass
    target_scale: ScaleKind
    groove_fidelity: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    harmonic_divergence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    melodic_mutation: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    hardware_profile: str = Field(min_length=1)
    track_overrides: list[TrackOverride] = Field(default_factory=list)


class GrooveBlueprintDocument(StrictIrModel):
    schema_version: Literal["1.0.0"] = Field(default=SCHEMA_VERSION, pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    source_meta: SourceMeta
    tempo_map: list[TempoPoint] = Field(min_length=1)
    sections: list[Section] = Field(min_length=1)
    harmonic_grid: list[ChordEvent]
    stems: list[Stem] = Field(min_length=1)
    generation_recipe: GenerationRecipe


SongBlueprint = GrooveBlueprintDocument
