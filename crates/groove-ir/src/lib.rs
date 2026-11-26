//! `Paskovich` Intermediate Representation (IR), schema validation,
//! hardware routing profile models, and `GBIR` binary codec.

pub mod codec;
pub mod model;
pub mod validation;

pub use codec::{
    GBIR_MAGIC, GBIR_VERSION, decode_gbir, encode_gbir, sha256_hex,
};
pub use model::{
    ChordEvent, ChordQuality, DrumLayout, EnergyTier, GenerationRecipe, HardwareChannelDefault,
    HardwareProfile, PersistedPluginState, PitchClass, PrngAlgo, RhythmicEvent, SCHEMA_VERSION,
    ScaleKind, Section, SectionLabel, SongBlueprint, SourceMeta, Stem, StemDomain, StemRole,
    TempoMode, TempoPoint, TrackOverride, TrackRouteConfig,
};
pub use validation::IrError;
