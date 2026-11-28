use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::codec::sha256_hex;
use crate::validation::IrError;

/// Canonical `SongBlueprint` JSON Schema version.
pub const SCHEMA_VERSION: &str = "2.0.0";

/// Twelve chromatic pitch classes using sharp spellings per `song_blueprint.schema.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PitchClass {
    #[serde(rename = "C")]
    C,
    #[serde(rename = "C#")]
    CSharp,
    #[serde(rename = "D")]
    D,
    #[serde(rename = "D#")]
    DSharp,
    #[serde(rename = "E")]
    E,
    #[serde(rename = "F")]
    F,
    #[serde(rename = "F#")]
    FSharp,
    #[serde(rename = "G")]
    G,
    #[serde(rename = "G#")]
    GSharp,
    #[serde(rename = "A")]
    A,
    #[serde(rename = "A#")]
    ASharp,
    #[serde(rename = "B")]
    B,
}

impl PitchClass {
    /// Semitone offset in `0..12` above C.
    #[must_use]
    pub const fn semitone(self) -> u8 {
        match self {
            Self::C => 0,
            Self::CSharp => 1,
            Self::D => 2,
            Self::DSharp => 3,
            Self::E => 4,
            Self::F => 5,
            Self::FSharp => 6,
            Self::G => 7,
            Self::GSharp => 8,
            Self::A => 9,
            Self::ASharp => 10,
            Self::B => 11,
        }
    }

    /// Construct from a chromatic semitone offset (wrapped modulo 12).
    #[must_use]
    pub const fn from_semitone(semitone: u8) -> Self {
        match semitone % 12 {
            0 => Self::C,
            1 => Self::CSharp,
            2 => Self::D,
            3 => Self::DSharp,
            4 => Self::E,
            5 => Self::F,
            6 => Self::FSharp,
            7 => Self::G,
            8 => Self::GSharp,
            9 => Self::A,
            10 => Self::ASharp,
            _ => Self::B,
        }
    }
}

impl fmt::Display for PitchClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::C => "C",
            Self::CSharp => "C#",
            Self::D => "D",
            Self::DSharp => "D#",
            Self::E => "E",
            Self::F => "F",
            Self::FSharp => "F#",
            Self::G => "G",
            Self::GSharp => "G#",
            Self::A => "A",
            Self::ASharp => "A#",
            Self::B => "B",
        };
        f.write_str(s)
    }
}

/// Supported musical scales in `song_blueprint.schema.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleKind {
    Major,
    Minor,
    Dorian,
    Phrygian,
    Lydian,
    Mixolydian,
    Locrian,
    HarmonicMinor,
    MelodicMinor,
}

impl ScaleKind {
    /// Seven-note interval pattern in semitones from root.
    #[must_use]
    pub const fn intervals(self) -> [u8; 7] {
        match self {
            Self::Major => [0, 2, 4, 5, 7, 9, 11],
            Self::Minor => [0, 2, 3, 5, 7, 8, 10],
            Self::Dorian => [0, 2, 3, 5, 7, 9, 10],
            Self::Phrygian => [0, 1, 3, 5, 7, 8, 10],
            Self::Lydian => [0, 2, 4, 6, 7, 9, 11],
            Self::Mixolydian => [0, 2, 4, 5, 7, 9, 10],
            Self::Locrian => [0, 1, 3, 5, 6, 8, 10],
            Self::HarmonicMinor => [0, 2, 3, 5, 7, 8, 11],
            Self::MelodicMinor => [0, 2, 3, 5, 7, 9, 11],
        }
    }
}

/// Normalized energy tier bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EnergyTier {
    Low,
    Mid,
    High,
    Peak,
}

impl EnergyTier {
    /// Map a `[0.0, 1.0]` energy score to its canonical `EnergyTier`.
    #[must_use]
    pub fn from_score(score: f64) -> Self {
        if score < 0.30 {
            Self::Low
        } else if score < 0.60 {
            Self::Mid
        } else if score < 0.82 {
            Self::High
        } else {
            Self::Peak
        }
    }
}

impl fmt::Display for EnergyTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Low => "Low",
            Self::Mid => "Mid",
            Self::High => "High",
            Self::Peak => "Peak",
        };
        f.write_str(s)
    }
}

/// Structural section label predicted by `allin1-mlx`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SectionLabel {
    Intro,
    Verse,
    PreChorus,
    Chorus,
    Drop,
    Bridge,
    Breakdown,
    Solo,
    Outro,
    Other,
}

impl SectionLabel {
    /// Title-cased label used in MIDI section markers (e.g., `Drop_1 [E:Peak]`).
    #[must_use]
    pub const fn display_title(self) -> &'static str {
        match self {
            Self::Intro => "Intro",
            Self::Verse => "Verse",
            Self::PreChorus => "PreChorus",
            Self::Chorus => "Chorus",
            Self::Drop => "Drop",
            Self::Bridge => "Bridge",
            Self::Breakdown => "Breakdown",
            Self::Solo => "Solo",
            Self::Outro => "Outro",
            Self::Other => "Other",
        }
    }
}

/// Harmonic chord quality in `harmonic_grid`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChordQuality {
    Maj,
    Min,
    Dim,
    Aug,
    Sus2,
    Sus4,
    Dom7,
    Maj7,
    Min7,
    #[serde(rename = "min7b5")]
    Min7b5,
    Dim7,
    Add9,
    #[serde(rename = "sus4_7")]
    Sus47,
    Power,
}

/// Rhythmic subdivision feel detected around an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SubdivisionKind {
    #[default]
    Sixteenth,
    EighthTriplet,
    ThirtySecond,
    Free,
}

/// Physical stem domain separating drum/percussion from tonal instruments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StemDomain {
    Percussive,
    Tonal,
}

/// Stem musical role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StemRole {
    DrumKick,
    DrumSnare,
    DrumClap,
    DrumClosedHh,
    DrumOpenHh,
    DrumTomLow,
    DrumTomMid,
    DrumTomHi,
    DrumCrash,
    DrumRide,
    DrumPerc,
    Bass,
    HarmonyKeys,
    HarmonyGuitar,
    HarmonyPad,
    LeadMelody,
    VocalMelody,
    Other,
}

impl StemRole {
    /// Expected domain (`percussive` vs `tonal`) for a stem role.
    #[must_use]
    pub const fn expected_domain(self) -> StemDomain {
        if self.is_drum() {
            StemDomain::Percussive
        } else {
            StemDomain::Tonal
        }
    }

    /// True if this role belongs to the drum/percussion family.
    #[must_use]
    pub const fn is_drum(self) -> bool {
        matches!(
            self,
            Self::DrumKick
                | Self::DrumSnare
                | Self::DrumClap
                | Self::DrumClosedHh
                | Self::DrumOpenHh
                | Self::DrumTomLow
                | Self::DrumTomMid
                | Self::DrumTomHi
                | Self::DrumCrash
                | Self::DrumRide
                | Self::DrumPerc
        )
    }
}

/// Deterministic PRNG algorithm identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
pub enum PrngAlgo {
    #[default]
    #[serde(rename = "chacha8")]
    ChaCha8,
}

/// Drum routing mode across output tracks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
pub enum DrumLayout {
    #[serde(rename = "consolidated_gm")]
    ConsolidatedGm,
    #[default]
    #[serde(rename = "consolidated_mc707")]
    ConsolidatedMc707,
    #[serde(rename = "split_kit")]
    SplitKit,
}

/// Playback tempo synchronization source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
pub enum TempoMode {
    #[default]
    #[serde(rename = "host_sync")]
    HostSync,
    #[serde(rename = "source_tempo_map")]
    SourceTempoMap,
}

/// Musical coherence and intelligent grid snapping discipline tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DisciplineMode {
    #[default]
    Conservatory,
    SlightlyPaskovich,
    TotalPaskovich,
}

/// Metadata describing the analyzed source audio file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceMeta {
    pub filename: String,
    pub sha256: String,
    pub duration_sec: f64,
    pub sample_rate: u32,
    pub detected_key: PitchClass,
    pub detected_scale: ScaleKind,
    pub median_bpm: f64,
    pub tempo_stability: f64,
    #[serde(default)]
    pub integrated_lufs: Option<f64>,
}

/// Beat/bar-indexed tempo and meter control point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TempoPoint {
    pub bar: u32,
    pub beat: f64,
    pub time_sec: f64,
    pub bpm: f64,
    pub time_sig: [u8; 2],
}

/// Structural song section with aggregate and per-stem energy metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Section {
    pub id: String,
    pub label: SectionLabel,
    pub start_bar: u32,
    pub end_bar: u32,
    pub energy_score: f64,
    pub energy_tier: EnergyTier,
    pub per_stem_energy: BTreeMap<String, f64>,
}

/// Functional chord grid event (relative to detected key/scale).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChordEvent {
    pub bar: u32,
    pub beat: f64,
    pub duration_beats: f64,
    pub degree: u8,
    pub accidental: i8,
    pub quality: ChordQuality,
    pub bass_degree: Option<u8>,
    pub bass_accidental: i8,
    pub confidence: f64,
    pub tension: f64,
}

/// Rhythm-locked event derived from a separated stem.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RhythmicEvent {
    pub bar: u32,
    pub beat_pos: f64,
    pub tick_in_bar: u32,
    pub subdivision_hint: SubdivisionKind,
    pub microtiming_ratio: f64,
    pub duration_beats: f64,
    pub velocity: u8,
    pub accent_weight: f64,
    pub voice_index: u8,
    pub pitch_bend_cents: i16,
    pub confidence: f64,
    pub contour_step: Option<i8>,
    pub pitch_register_norm: Option<f64>,
    pub poly_group_id: Option<u32>,
}

/// Analyzed musical stem with energy stats and rhythmic events.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stem {
    pub id: String,
    pub role: StemRole,
    pub domain: StemDomain,
    pub overall_energy: f64,
    pub energy_tier: EnergyTier,
    pub peak_section_id: String,
    pub register_midi_low: u8,
    pub register_midi_high: u8,
    pub robust_register_low: u8,
    pub robust_register_high: u8,
    pub swing_ratio: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instrument_tag: Option<String>,
    pub events: Vec<RhythmicEvent>,
}

/// Per-track routing, muting, and solo override stored inside `GenerationRecipe`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackOverride {
    pub track_index: u8,
    pub midi_channel: u8,
    pub muted: bool,
    pub solo: bool,
    #[serde(default)]
    pub custom_label: Option<String>,
}

const fn default_true() -> bool {
    true
}

/// Target performer(s) in the Orchestra Roster receiving a [`ScoreDirection`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DirectionTarget {
    Tutti,
    DrumSection,
    TonalSection,
    Track {
        /// Canonical sorted stem IDs identifying an unmerged/unsplit track row.
        stem_ids: Vec<String>,
        /// Track index at the time of assignment (refreshed when unaffected rows shift on resize).
        track_index: u8,
    },
}

impl DirectionTarget {
    /// Normalize any internal stem list into sorted deduplicated order for deterministic matching.
    pub fn normalize(&mut self) {
        if let Self::Track { stem_ids, .. } = self {
            stem_ids.sort();
            stem_ids.dedup();
        }
    }
}

/// Musical span where a [`ScoreDirection`] applies.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DirectionScope {
    WholeSong,
    Section { section_id: String },
    BarRange { start_bar: u32, end_bar: u32 },
}

/// Articulation and note gate shaping instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArticulationMark {
    Legato,
    Portamento,
    Tenuto,
    Marcato,
    Staccato,
    Staccatissimo,
    Choked,
}

/// Terraced musical dynamic marking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DynamicLevel {
    Pp,
    P,
    Mp,
    Mf,
    F,
    Ff,
    Sfz,
}

/// Time-varying velocity envelope across a scoped span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DynamicContour {
    Crescendo,
    Diminuendo,
    Swell,
}

/// Damper / sustain pedal directive (`CC 64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PedalMode {
    ConPedale,
    SenzaPedale,
}

/// Microtiming pocket offset directive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimingFeel {
    Straight,
    LaidBack,
    Pushed,
}

/// Rhythmic subdivision / pulse scaling feel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricFeel {
    HalfTime,
    DoubleTime,
}

/// Tonal register shift / unison doubling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OctaveShift {
    OctaveUp,
    OctaveDown,
    OctaveDoubling,
}

/// Chord voicing distribution for harmony parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoicingStyle {
    Close,
    OpenDrop2,
    PowerFifths,
}

/// Ensemble presence / activity balance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PresenceRole {
    Tacet,
    Sparse,
    Soli,
}

/// Note repeat consolidation ("fewer notes").
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimpliceMode {
    TieRepeats,
}

/// Composable musical performance instruction stored in [`GenerationRecipe`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreDirection {
    pub id: String,
    pub target: DirectionTarget,
    pub scope: DirectionScope,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub articulation: Option<ArticulationMark>,
    #[serde(default)]
    pub dynamic_level: Option<DynamicLevel>,
    #[serde(default)]
    pub dynamic_contour: Option<DynamicContour>,
    #[serde(default)]
    pub sustain_pedal: Option<PedalMode>,
    #[serde(default)]
    pub timing_feel: Option<TimingFeel>,
    #[serde(default)]
    pub metric_feel: Option<MetricFeel>,
    #[serde(default)]
    pub octave_shift: Option<OctaveShift>,
    #[serde(default)]
    pub voicing: Option<VoicingStyle>,
    #[serde(default)]
    pub presence: Option<PresenceRole>,
    #[serde(default)]
    pub simplice: Option<SimpliceMode>,
}

impl ScoreDirection {
    /// True if at least one musical instruction dimension is set on this rule.
    #[must_use]
    pub const fn has_any_directive(&self) -> bool {
        self.articulation.is_some()
            || self.dynamic_level.is_some()
            || self.dynamic_contour.is_some()
            || self.sustain_pedal.is_some()
            || self.timing_feel.is_some()
            || self.metric_feel.is_some()
            || self.octave_shift.is_some()
            || self.voicing.is_some()
            || self.presence.is_some()
            || self.simplice.is_some()
    }

    /// Normalize canonical ordering inside this direction (such as sorted target `stem_ids`).
    pub fn normalize(&mut self) {
        self.target.normalize();
    }
}

/// Deterministic MIDI synthesis parameters paired with a blueprint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationRecipe {
    pub prng_algo: PrngAlgo,
    pub seed: u64,
    pub seed_slot: u8,
    pub target_track_count: u8,
    pub drum_layout: DrumLayout,
    pub tempo_mode: TempoMode,
    pub target_bpm: f64,
    pub target_key: PitchClass,
    pub target_scale: ScaleKind,
    pub groove_fidelity: f64,
    pub harmonic_divergence: f64,
    pub melodic_mutation: f64,
    pub discipline_mode: DisciplineMode,
    pub hardware_profile: String,
    #[serde(default)]
    pub custom_profile: Option<HardwareProfile>,
    #[serde(default)]
    pub track_overrides: Vec<TrackOverride>,
    #[serde(default)]
    pub directions: Vec<ScoreDirection>,
}

impl Default for GenerationRecipe {
    fn default() -> Self {
        Self {
            prng_algo: PrngAlgo::ChaCha8,
            seed: 0x5EED_6B10,
            seed_slot: 0,
            target_track_count: 8,
            drum_layout: DrumLayout::ConsolidatedGm,
            tempo_mode: TempoMode::HostSync,
            target_bpm: 124.0,
            target_key: PitchClass::C,
            target_scale: ScaleKind::Minor,
            groove_fidelity: 0.90,
            harmonic_divergence: 0.65,
            melodic_mutation: 0.80,
            discipline_mode: DisciplineMode::SlightlyPaskovich,
            hardware_profile: "gm_standard_16ch".to_string(),
            custom_profile: None,
            track_overrides: Vec::new(),
            directions: Vec::new(),
        }
    }
}

impl GenerationRecipe {
    /// Quantize `[0.0, 1.0]` recipe controls to exact `1e-4` steps so host `f32` parameters and JSON match bit-for-bit.
    #[must_use]
    pub fn round_unit_control(v: f64) -> f64 {
        if v.is_finite() {
            (v.clamp(0.0, 1.0) * 10_000.0).round() / 10_000.0
        } else {
            v
        }
    }

    /// Quantize `target_bpm` to exact `1e-2` BPM steps.
    #[must_use]
    pub fn round_bpm(bpm: f64) -> f64 {
        if bpm.is_finite() {
            (bpm.clamp(20.0, 300.0) * 100.0).round() / 100.0
        } else {
            bpm
        }
    }

    /// Normalize float control precision, sort track overrides, and canonicalize score directions.
    pub fn canonicalize(&mut self) {
        self.groove_fidelity = Self::round_unit_control(self.groove_fidelity);
        self.harmonic_divergence = Self::round_unit_control(self.harmonic_divergence);
        self.melodic_mutation = Self::round_unit_control(self.melodic_mutation);
        self.target_bpm = Self::round_bpm(self.target_bpm);
        self.track_overrides.sort_by_key(|o| o.track_index);
        for dir in &mut self.directions {
            dir.normalize();
        }
    }

    /// Deterministic SHA-256 hex digest of the canonical JSON representation of this recipe.
    ///
    /// # Errors
    /// Returns [`IrError::Json`] if serialization fails.
    pub fn deterministic_hash(&self) -> Result<String, IrError> {
        let mut canonical = self.clone();
        canonical.canonicalize();
        let json = serde_json::to_vec(&canonical)?;
        Ok(sha256_hex(&json))
    }
}

/// Complete immutable ML-analyzed song blueprint paired with a deterministic recipe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SongBlueprint {
    pub schema_version: String,
    pub source_meta: SourceMeta,
    pub tempo_map: Vec<TempoPoint>,
    pub sections: Vec<Section>,
    pub harmonic_grid: Vec<ChordEvent>,
    pub stems: Vec<Stem>,
    pub generation_recipe: GenerationRecipe,
}

impl SongBlueprint {
    /// Parse and validate a `SongBlueprint` from JSON text.
    ///
    /// # Errors
    /// Returns an [`IrError`] if JSON deserialization or schema validation fails.
    pub fn from_json_str(json: &str) -> Result<Self, IrError> {
        let doc: Self = serde_json::from_str(json)?;
        doc.validate()?;
        Ok(doc)
    }

    /// Parse and validate a `SongBlueprint` from UTF-8 JSON bytes.
    ///
    /// # Errors
    /// Returns an [`IrError`] if JSON deserialization or schema validation fails.
    pub fn from_json_slice(bytes: &[u8]) -> Result<Self, IrError> {
        let doc: Self = serde_json::from_slice(bytes)?;
        doc.validate()?;
        Ok(doc)
    }

    /// Validate and serialize this `SongBlueprint` to compact JSON.
    ///
    /// # Errors
    /// Returns an [`IrError`] if validation or serialization fails.
    pub fn to_json_string(&self) -> Result<String, IrError> {
        self.validate()?;
        Ok(serde_json::to_string(self)?)
    }

    /// Validate and serialize this `SongBlueprint` to pretty-printed JSON.
    ///
    /// # Errors
    /// Returns an [`IrError`] if validation or serialization fails.
    pub fn to_json_string_pretty(&self) -> Result<String, IrError> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }
}

/// Runtime per-track routing configuration persisted alongside the plugin state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackRouteConfig {
    pub track_index: u8,
    pub midi_channel: u8,
    pub muted: bool,
    pub solo: bool,
    pub custom_label: Option<String>,
}

/// Complete DAW-embedded plugin state serialized into the `GBIR` binary envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct PersistedPluginState {
    pub blueprint: Option<SongBlueprint>,
    pub recipe: GenerationRecipe,
    pub track_routing: Vec<TrackRouteConfig>,
}

/// Default channel assignment entry in a hardware profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HardwareChannelDefault {
    pub track_index: u8,
    pub role_hint: String,
    pub midi_channel: u8,
    pub max_polyphony: u8,
}

/// Hardware synthesizer / groovebox routing & drum map profile (`profiles/*.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HardwareProfile {
    pub profile_id: String,
    pub display_name: String,
    pub default_track_count: u8,
    pub max_tracks: u8,
    pub send_midi_clock: bool,
    pub energy_cc: u8,
    pub drum_note_map: BTreeMap<StemRole, u8>,
    pub default_channels: Vec<HardwareChannelDefault>,
}

impl HardwareProfile {
    /// Load and parse a hardware profile from JSON text.
    ///
    /// # Errors
    /// Returns [`IrError::Json`] if parsing fails.
    pub fn from_json_str(json: &str) -> Result<Self, IrError> {
        Ok(serde_json::from_str(json)?)
    }

    /// Built-in Roland MC-707 8-track groovebox profile matching `profiles/roland_mc707.json`.
    ///
    /// # Panics
    /// Cannot panic; parses the compile-time embedded `profiles/roland_mc707.json`.
    #[must_use]
    pub fn roland_mc707() -> Self {
        const JSON: &str = include_str!("../../../profiles/roland_mc707.json");
        Self::from_json_str(JSON).expect("embedded roland_mc707.json must be valid")
    }

    /// Built-in General MIDI Standard 16-track profile (Drums on MIDI channel 10).
    #[must_use]
    pub fn gm_standard() -> Self {
        let mut drum_note_map = BTreeMap::new();
        drum_note_map.insert(StemRole::DrumKick, 36);
        drum_note_map.insert(StemRole::DrumSnare, 38);
        drum_note_map.insert(StemRole::DrumClap, 39);
        drum_note_map.insert(StemRole::DrumTomLow, 41);
        drum_note_map.insert(StemRole::DrumClosedHh, 42);
        drum_note_map.insert(StemRole::DrumTomMid, 45);
        drum_note_map.insert(StemRole::DrumOpenHh, 46);
        drum_note_map.insert(StemRole::DrumTomHi, 48);
        drum_note_map.insert(StemRole::DrumCrash, 49);
        drum_note_map.insert(StemRole::DrumRide, 51);
        drum_note_map.insert(StemRole::DrumPerc, 54);

        let default_channels = vec![
            HardwareChannelDefault {
                track_index: 0,
                role_hint: "drums_kit".to_string(),
                midi_channel: 10,
                max_polyphony: 12,
            },
            HardwareChannelDefault {
                track_index: 1,
                role_hint: "bass".to_string(),
                midi_channel: 1,
                max_polyphony: 1,
            },
            HardwareChannelDefault {
                track_index: 2,
                role_hint: "harmony_keys".to_string(),
                midi_channel: 2,
                max_polyphony: 6,
            },
            HardwareChannelDefault {
                track_index: 3,
                role_hint: "harmony_pad".to_string(),
                midi_channel: 3,
                max_polyphony: 6,
            },
            HardwareChannelDefault {
                track_index: 4,
                role_hint: "harmony_guitar".to_string(),
                midi_channel: 4,
                max_polyphony: 4,
            },
            HardwareChannelDefault {
                track_index: 5,
                role_hint: "lead_melody".to_string(),
                midi_channel: 5,
                max_polyphony: 2,
            },
            HardwareChannelDefault {
                track_index: 6,
                role_hint: "vocal_melody".to_string(),
                midi_channel: 6,
                max_polyphony: 2,
            },
            HardwareChannelDefault {
                track_index: 7,
                role_hint: "other".to_string(),
                midi_channel: 7,
                max_polyphony: 4,
            },
        ];

        Self {
            profile_id: "gm_standard_16ch".to_string(),
            display_name: "General MIDI Standard".to_string(),
            default_track_count: 8,
            max_tracks: 16,
            send_midi_clock: false,
            energy_cc: 74,
            drum_note_map,
            default_channels,
        }
    }
}
