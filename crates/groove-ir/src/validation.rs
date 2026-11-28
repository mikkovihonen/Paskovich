use thiserror::Error;

use crate::model::{
    ChordEvent, DirectionScope, DirectionTarget, GenerationRecipe, HardwareProfile,
    PersistedPluginState, RhythmicEvent, SCHEMA_VERSION, ScoreDirection, Section, SongBlueprint,
    SourceMeta, Stem, TempoPoint, TrackOverride, TrackRouteConfig,
};

/// Errors produced when validating, serializing, or decoding `Paskovich` IR.
#[derive(Debug, Error)]
pub enum IrError {
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("MessagePack encode error: {0}")]
    MsgPackEncode(#[from] rmp_serde::encode::Error),

    #[error("MessagePack decode error: {0}")]
    MsgPackDecode(#[from] rmp_serde::decode::Error),

    #[error("I/O or compression error: {0}")]
    Io(#[from] std::io::Error),

    #[error("{0}")]
    InvalidHeader(String),

    #[error("unsupported GBIR format version: {0}")]
    UnsupportedVersion(u16),

    #[error("decompressed GBIR payload exceeded {0} bytes")]
    PayloadTooLarge(usize),

    #[error("validation failed at {field}: {reason}")]
    Validation { field: String, reason: String },
}

fn fail(field: impl Into<String>, reason: impl Into<String>) -> IrError {
    IrError::Validation {
        field: field.into(),
        reason: reason.into(),
    }
}

fn check_finite(field: &str, v: f64) -> Result<(), IrError> {
    if !v.is_finite() {
        return Err(fail(field, "must be finite"));
    }
    Ok(())
}

fn check_range_inclusive(field: &str, v: f64, min: f64, max: f64) -> Result<(), IrError> {
    check_finite(field, v)?;
    if !(min..=max).contains(&v) {
        return Err(fail(field, format!("value {v} out of range [{min}, {max}]")));
    }
    Ok(())
}

fn check_sha256(field: &str, s: &str) -> Result<(), IrError> {
    if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(fail(
            field,
            "must be a 64-character lowercase hexadecimal SHA-256 digest",
        ));
    }
    Ok(())
}

impl SourceMeta {
    /// Validate `source_meta` against `song_blueprint.schema.json` constraints.
    ///
    /// # Errors
    /// Returns [`IrError::Validation`] if any constraint is violated.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.filename.is_empty() {
            return Err(fail("source_meta.filename", "must not be empty"));
        }
        check_sha256("source_meta.sha256", &self.sha256)?;
        check_finite("source_meta.duration_sec", self.duration_sec)?;
        if self.duration_sec <= 0.0 {
            return Err(fail("source_meta.duration_sec", "must be > 0"));
        }
        if self.sample_rate < 8000 {
            return Err(fail("source_meta.sample_rate", "must be >= 8000"));
        }
        check_range_inclusive("source_meta.median_bpm", self.median_bpm, 20.0, 300.0)?;
        check_range_inclusive("source_meta.tempo_stability", self.tempo_stability, 0.0, 1.0)?;
        if let Some(lufs) = self.integrated_lufs {
            check_finite("source_meta.integrated_lufs", lufs)?;
        }
        Ok(())
    }
}

impl TempoPoint {
    /// Validate a `tempo_map` entry.
    ///
    /// # Errors
    /// Returns [`IrError::Validation`] if any field is out of range.
    pub fn validate(&self, idx: usize) -> Result<(), IrError> {
        if self.bar < 1 {
            return Err(fail(format!("tempo_map[{idx}].bar"), "must be >= 1"));
        }
        check_finite(&format!("tempo_map[{idx}].beat"), self.beat)?;
        if self.beat < 1.0 {
            return Err(fail(format!("tempo_map[{idx}].beat"), "must be >= 1.0"));
        }
        check_finite(&format!("tempo_map[{idx}].time_sec"), self.time_sec)?;
        if self.time_sec < 0.0 {
            return Err(fail(format!("tempo_map[{idx}].time_sec"), "must be >= 0.0"));
        }
        check_range_inclusive(&format!("tempo_map[{idx}].bpm"), self.bpm, 20.0, 300.0)?;
        let [num, den] = self.time_sig;
        if !(1..=16).contains(&num) {
            return Err(fail(
                format!("tempo_map[{idx}].time_sig[0]"),
                "numerator must be in 1..=16",
            ));
        }
        if !matches!(den, 2 | 4 | 8 | 16) {
            return Err(fail(
                format!("tempo_map[{idx}].time_sig[1]"),
                "denominator must be one of 2, 4, 8, 16",
            ));
        }
        Ok(())
    }
}

impl Section {
    /// Validate a `sections` entry.
    ///
    /// # Errors
    /// Returns [`IrError::Validation`] if any field is out of range.
    pub fn validate(&self, idx: usize) -> Result<(), IrError> {
        if self.id.is_empty() {
            return Err(fail(format!("sections[{idx}].id"), "must not be empty"));
        }
        if self.start_bar < 1 {
            return Err(fail(format!("sections[{idx}].start_bar"), "must be >= 1"));
        }
        if self.end_bar < 2 || self.end_bar <= self.start_bar {
            return Err(fail(
                format!("sections[{idx}].end_bar"),
                "must be >= 2 and strictly greater than start_bar",
            ));
        }
        check_range_inclusive(
            &format!("sections[{idx}].energy_score"),
            self.energy_score,
            0.0,
            1.0,
        )?;
        for (stem_id, &energy) in &self.per_stem_energy {
            if stem_id.is_empty() {
                return Err(fail(
                    format!("sections[{idx}].per_stem_energy"),
                    "stem key must not be empty",
                ));
            }
            check_range_inclusive(
                &format!("sections[{idx}].per_stem_energy.{stem_id}"),
                energy,
                0.0,
                1.0,
            )?;
        }
        Ok(())
    }
}

impl ChordEvent {
    /// Validate a `harmonic_grid` entry.
    ///
    /// # Errors
    /// Returns [`IrError::Validation`] if any field is out of range.
    pub fn validate(&self, idx: usize) -> Result<(), IrError> {
        if self.bar < 1 {
            return Err(fail(format!("harmonic_grid[{idx}].bar"), "must be >= 1"));
        }
        check_finite(&format!("harmonic_grid[{idx}].beat"), self.beat)?;
        if self.beat < 1.0 {
            return Err(fail(
                format!("harmonic_grid[{idx}].beat"),
                "must be >= 1.0",
            ));
        }
        check_finite(
            &format!("harmonic_grid[{idx}].duration_beats"),
            self.duration_beats,
        )?;
        if self.duration_beats <= 0.0 {
            return Err(fail(
                format!("harmonic_grid[{idx}].duration_beats"),
                "must be > 0.0",
            ));
        }
        if !(1..=7).contains(&self.degree) {
            return Err(fail(
                format!("harmonic_grid[{idx}].degree"),
                "must be in 1..=7",
            ));
        }
        if !(-1..=1).contains(&self.accidental) {
            return Err(fail(
                format!("harmonic_grid[{idx}].accidental"),
                "must be in -1..=1",
            ));
        }
        if let Some(bd) = self.bass_degree
            && !(1..=7).contains(&bd)
        {
            return Err(fail(
                format!("harmonic_grid[{idx}].bass_degree"),
                "must be in 1..=7",
            ));
        }
        if !(-1..=1).contains(&self.bass_accidental) {
            return Err(fail(
                format!("harmonic_grid[{idx}].bass_accidental"),
                "must be in -1..=1",
            ));
        }
        check_range_inclusive(
            &format!("harmonic_grid[{idx}].confidence"),
            self.confidence,
            0.0,
            1.0,
        )?;
        check_range_inclusive(
            &format!("harmonic_grid[{idx}].tension"),
            self.tension,
            0.0,
            1.0,
        )?;
        Ok(())
    }
}

impl RhythmicEvent {
    /// Validate a stem event.
    ///
    /// # Errors
    /// Returns [`IrError::Validation`] if any field is out of range.
    pub fn validate(&self, stem_idx: usize, event_idx: usize) -> Result<(), IrError> {
        let prefix = format!("stems[{stem_idx}].events[{event_idx}]");
        if self.bar < 1 {
            return Err(fail(format!("{prefix}.bar"), "must be >= 1"));
        }
        check_finite(&format!("{prefix}.beat_pos"), self.beat_pos)?;
        if self.beat_pos < 1.0 {
            return Err(fail(format!("{prefix}.beat_pos"), "must be >= 1.0"));
        }
        if self.tick_in_bar > 15_360 {
            return Err(fail(
                format!("{prefix}.tick_in_bar"),
                "must be in 0..=15360",
            ));
        }
        check_range_inclusive(
            &format!("{prefix}.microtiming_ratio"),
            self.microtiming_ratio,
            -0.5,
            0.5,
        )?;
        check_finite(&format!("{prefix}.duration_beats"), self.duration_beats)?;
        if self.duration_beats <= 0.0 {
            return Err(fail(format!("{prefix}.duration_beats"), "must be > 0.0"));
        }
        if !(1..=127).contains(&self.velocity) {
            return Err(fail(format!("{prefix}.velocity"), "must be in 1..=127"));
        }
        check_range_inclusive(
            &format!("{prefix}.accent_weight"),
            self.accent_weight,
            0.0,
            1.0,
        )?;
        if self.voice_index > 15 {
            return Err(fail(
                format!("{prefix}.voice_index"),
                "must be in 0..=15",
            ));
        }
        if !(-200..=200).contains(&self.pitch_bend_cents) {
            return Err(fail(
                format!("{prefix}.pitch_bend_cents"),
                "must be in -200..=200",
            ));
        }
        check_range_inclusive(
            &format!("{prefix}.confidence"),
            self.confidence,
            0.0,
            1.0,
        )?;
        if let Some(step) = self.contour_step
            && !(-24..=24).contains(&step)
        {
            return Err(fail(
                format!("{prefix}.contour_step"),
                "must be in -24..=24",
            ));
        }
        if let Some(norm) = self.pitch_register_norm {
            check_range_inclusive(&format!("{prefix}.pitch_register_norm"), norm, 0.0, 1.0)?;
        }
        Ok(())
    }
}

impl Stem {
    /// Validate a stem and all of its rhythmic events.
    ///
    /// # Errors
    /// Returns [`IrError::Validation`] if any field or event is out of range.
    pub fn validate(&self, idx: usize) -> Result<(), IrError> {
        let prefix = format!("stems[{idx}]");
        if self.id.is_empty() {
            return Err(fail(format!("{prefix}.id"), "must not be empty"));
        }
        check_range_inclusive(
            &format!("{prefix}.overall_energy"),
            self.overall_energy,
            0.0,
            1.0,
        )?;
        if self.peak_section_id.is_empty() {
            return Err(fail(
                format!("{prefix}.peak_section_id"),
                "must not be empty",
            ));
        }
        if self.register_midi_low > 127 {
            return Err(fail(
                format!("{prefix}.register_midi_low"),
                "must be in 0..=127",
            ));
        }
        if self.register_midi_high > 127 || self.register_midi_high < self.register_midi_low {
            return Err(fail(
                format!("{prefix}.register_midi_high"),
                "must be in register_midi_low..=127",
            ));
        }
        if self.robust_register_low > 127 || self.robust_register_low < self.register_midi_low {
            return Err(fail(
                format!("{prefix}.robust_register_low"),
                "must be in register_midi_low..=127",
            ));
        }
        if self.robust_register_high > 127
            || self.robust_register_high < self.robust_register_low
            || self.robust_register_high > self.register_midi_high
        {
            return Err(fail(
                format!("{prefix}.robust_register_high"),
                "must be in robust_register_low..=register_midi_high",
            ));
        }
        check_range_inclusive(&format!("{prefix}.swing_ratio"), self.swing_ratio, 0.33, 0.75)?;
        if let Some(tag) = &self.instrument_tag
            && (tag.is_empty()
                || tag.len() > 32
                || !tag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'))
        {
            return Err(fail(
                format!("{prefix}.instrument_tag"),
                "must match ^[A-Za-z0-9_]{1,32}$",
            ));
        }
        for (ev_idx, event) in self.events.iter().enumerate() {
            event.validate(idx, ev_idx)?;
        }
        Ok(())
    }
}

impl TrackOverride {
    /// Validate a per-track override.
    ///
    /// # Errors
    /// Returns [`IrError::Validation`] if indices or channels are out of range.
    pub fn validate(&self, idx: usize) -> Result<(), IrError> {
        if self.track_index > 15 {
            return Err(fail(
                format!("generation_recipe.track_overrides[{idx}].track_index"),
                "must be in 0..=15",
            ));
        }
        if !(1..=16).contains(&self.midi_channel) {
            return Err(fail(
                format!("generation_recipe.track_overrides[{idx}].midi_channel"),
                "must be in 1..=16",
            ));
        }
        Ok(())
    }
}

impl ScoreDirection {
    /// Validate a [`ScoreDirection`] rule inside `GenerationRecipe.directions`.
    ///
    /// # Errors
    /// Returns [`IrError::Validation`] if ID, target stem/track fields, or scope bounds are invalid.
    pub fn validate(&self, idx: usize) -> Result<(), IrError> {
        let prefix = format!("generation_recipe.directions[{idx}]");
        if self.id.is_empty() {
            return Err(fail(format!("{prefix}.id"), "must not be empty"));
        }
        if let DirectionTarget::Track {
            stem_ids,
            track_index,
        } = &self.target
        {
            if stem_ids.is_empty() {
                return Err(fail(
                    format!("{prefix}.target.stem_ids"),
                    "must contain at least 1 stem id",
                ));
            }
            for (stem_idx, stem_id) in stem_ids.iter().enumerate() {
                if stem_id.is_empty() {
                    return Err(fail(
                        format!("{prefix}.target.stem_ids[{stem_idx}]"),
                        "must not be empty",
                    ));
                }
            }
            if *track_index > 15 {
                return Err(fail(
                    format!("{prefix}.target.track_index"),
                    "must be in 0..=15",
                ));
            }
        }
        match &self.scope {
            DirectionScope::WholeSong => {}
            DirectionScope::Section { section_id } => {
                if section_id.is_empty() {
                    return Err(fail(
                        format!("{prefix}.scope.section_id"),
                        "must not be empty",
                    ));
                }
            }
            DirectionScope::BarRange { start_bar, end_bar } => {
                if *start_bar < 1 {
                    return Err(fail(
                        format!("{prefix}.scope.start_bar"),
                        "must be >= 1",
                    ));
                }
                if *end_bar < 2 || *end_bar <= *start_bar {
                    return Err(fail(
                        format!("{prefix}.scope.end_bar"),
                        "must be >= 2 and strictly greater than start_bar",
                    ));
                }
            }
        }
        Ok(())
    }
}

impl HardwareProfile {
    /// Validate a [`HardwareProfile`] used in `GenerationRecipe.custom_profile`.
    ///
    /// # Errors
    /// Returns [`IrError::Validation`] if IDs, bounds, channels, or MIDI notes are out of range.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.profile_id.is_empty() {
            return Err(fail("custom_profile.profile_id", "must not be empty"));
        }
        if self.display_name.is_empty() {
            return Err(fail("custom_profile.display_name", "must not be empty"));
        }
        if !(1..=16).contains(&self.default_track_count) {
            return Err(fail(
                "custom_profile.default_track_count",
                "must be in 1..=16",
            ));
        }
        if !(1..=16).contains(&self.max_tracks) {
            return Err(fail("custom_profile.max_tracks", "must be in 1..=16"));
        }
        if self.default_track_count > self.max_tracks {
            return Err(fail(
                "custom_profile.default_track_count",
                "must not exceed max_tracks",
            ));
        }
        if self.energy_cc > 127 {
            return Err(fail("custom_profile.energy_cc", "must be in 0..=127"));
        }
        for (role, &note) in &self.drum_note_map {
            if note > 127 {
                return Err(fail(
                    format!("custom_profile.drum_note_map.{role:?}"),
                    "MIDI note must be in 0..=127",
                ));
            }
        }
        if self.default_channels.is_empty() {
            return Err(fail(
                "custom_profile.default_channels",
                "must contain at least 1 entry",
            ));
        }
        for (idx, ch) in self.default_channels.iter().enumerate() {
            let p = format!("custom_profile.default_channels[{idx}]");
            if ch.track_index > 15 {
                return Err(fail(format!("{p}.track_index"), "must be in 0..=15"));
            }
            if ch.role_hint.is_empty() {
                return Err(fail(format!("{p}.role_hint"), "must not be empty"));
            }
            if !(1..=16).contains(&ch.midi_channel) {
                return Err(fail(format!("{p}.midi_channel"), "must be in 1..=16"));
            }
            if !(1..=32).contains(&ch.max_polyphony) {
                return Err(fail(format!("{p}.max_polyphony"), "must be in 1..=32"));
            }
        }
        Ok(())
    }
}

impl GenerationRecipe {
    /// Validate a `GenerationRecipe`.
    ///
    /// # Errors
    /// Returns [`IrError::Validation`] if any field is out of range.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.seed_slot > 127 {
            return Err(fail("generation_recipe.seed_slot", "must be in 0..=127"));
        }
        if !(1..=16).contains(&self.target_track_count) {
            return Err(fail(
                "generation_recipe.target_track_count",
                "must be in 1..=16",
            ));
        }
        check_range_inclusive(
            "generation_recipe.target_bpm",
            self.target_bpm,
            20.0,
            300.0,
        )?;
        check_range_inclusive(
            "generation_recipe.groove_fidelity",
            self.groove_fidelity,
            0.0,
            1.0,
        )?;
        check_range_inclusive(
            "generation_recipe.harmonic_divergence",
            self.harmonic_divergence,
            0.0,
            1.0,
        )?;
        check_range_inclusive(
            "generation_recipe.melodic_mutation",
            self.melodic_mutation,
            0.0,
            1.0,
        )?;
        if self.hardware_profile.is_empty() {
            return Err(fail(
                "generation_recipe.hardware_profile",
                "must not be empty",
            ));
        }
        if let Some(custom) = &self.custom_profile {
            custom.validate()?;
        }
        for (idx, ov) in self.track_overrides.iter().enumerate() {
            ov.validate(idx)?;
        }
        for (idx, dir) in self.directions.iter().enumerate() {
            dir.validate(idx)?;
        }
        Ok(())
    }
}

impl SongBlueprint {
    /// Validate the complete `SongBlueprint` against all schema constraints.
    ///
    /// # Errors
    /// Returns [`IrError::Validation`] if any field fails validation.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(fail(
                "schema_version",
                format!("expected '{SCHEMA_VERSION}', got '{}'", self.schema_version),
            ));
        }
        self.source_meta.validate()?;
        if self.tempo_map.is_empty() {
            return Err(fail("tempo_map", "must contain at least 1 entry"));
        }
        for (idx, tp) in self.tempo_map.iter().enumerate() {
            tp.validate(idx)?;
        }
        if self.sections.is_empty() {
            return Err(fail("sections", "must contain at least 1 section"));
        }
        for (idx, sec) in self.sections.iter().enumerate() {
            sec.validate(idx)?;
        }
        for (idx, chord) in self.harmonic_grid.iter().enumerate() {
            chord.validate(idx)?;
        }
        if self.stems.is_empty() {
            return Err(fail("stems", "must contain at least 1 stem"));
        }
        for (idx, stem) in self.stems.iter().enumerate() {
            stem.validate(idx)?;
        }
        self.generation_recipe.validate()?;
        Ok(())
    }
}

impl TrackRouteConfig {
    /// Validate a track route entry.
    ///
    /// # Errors
    /// Returns [`IrError::Validation`] if `track_index` or `midi_channel` is invalid.
    pub fn validate(&self, idx: usize) -> Result<(), IrError> {
        if self.track_index > 15 {
            return Err(fail(
                format!("track_routing[{idx}].track_index"),
                "must be in 0..=15",
            ));
        }
        if !(1..=16).contains(&self.midi_channel) {
            return Err(fail(
                format!("track_routing[{idx}].midi_channel"),
                "must be in 1..=16",
            ));
        }
        Ok(())
    }
}

impl PersistedPluginState {
    /// Validate the complete persisted plugin state.
    ///
    /// # Errors
    /// Returns [`IrError::Validation`] if the blueprint, recipe, or track routing is invalid.
    pub fn validate(&self) -> Result<(), IrError> {
        if let Some(bp) = &self.blueprint {
            bp.validate()?;
        }
        self.recipe.validate()?;
        for (idx, tr) in self.track_routing.iter().enumerate() {
            tr.validate(idx)?;
        }
        Ok(())
    }
}
