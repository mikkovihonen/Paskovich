//! `Paskovich` Intermediate Representation (IR), schema validation,
//! hardware routing profile models, and `GBIR` binary codec.

pub mod codec;
pub mod model;
pub mod validation;

pub use codec::{
    GBIR_MAGIC, GBIR_VERSION, decode_gbir, encode_gbir, sha256_hex,
};
pub use model::{
    ArticulationMark, ChordEvent, ChordQuality, DirectionScope, DirectionTarget, DisciplineMode,
    DrumLayout, DynamicContour, DynamicLevel, EnergyTier, GenerationRecipe,
    HardwareChannelDefault, HardwareProfile, MetricFeel, OctaveShift, PedalMode,
    PersistedPluginState, PitchClass, PresenceRole, PrngAlgo, RhythmicEvent, SCHEMA_VERSION,
    ScaleKind, ScoreDirection, Section, SectionLabel, SimpliceMode, SongBlueprint, SourceMeta,
    Stem, StemDomain, StemRole, SubdivisionKind, TempoMode, TempoPoint, TimingFeel,
    TrackOverride, TrackRouteConfig, VoicingStyle,
};
pub use validation::IrError;
