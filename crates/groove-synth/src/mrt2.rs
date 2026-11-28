//! Deterministic serialization contract mapping a live [`CompiledArrangement`]
//! directly into Magenta `RealTime` 2 (`MRT2`) frame-conditioning rails.

use groove_ir::SectionLabel;
use serde::{Deserialize, Serialize};

use crate::types::{CompiledArrangement, CompiledCc};

/// Target percussion handling inside `mrt2_renderer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Mrt2DrumMode {
    /// Quantize primary drum pulses onto MRT2's `drm` conditioning rail (`drm = 1`).
    #[default]
    FullNeural,
    /// Suppress drum synthesis (`drm = 0` everywhere with high drum-suppression CFG).
    Drumless,
}

/// Output audio encoding format supported by `groove-analyzer render-mrt2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Mrt2OutputFormat {
    #[default]
    Wav,
    Flac,
    Mp3,
}

impl Mrt2OutputFormat {
    /// Canonical lowercase file extension without leading dot.
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Mp3 => "mp3",
        }
    }
}

/// Live UI / caller options controlling Magenta `RealTime` 2 export rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mrt2ExportOptions {
    pub style_name: String,
    pub style_prompt: String,
    pub drum_mode: Mrt2DrumMode,
    pub follow_movements: bool,
    pub output_format: Mrt2OutputFormat,
    pub seed: u64,
}

impl Default for Mrt2ExportOptions {
    fn default() -> Self {
        Self {
            style_name: "1970s_italian_film_score".to_string(),
            style_prompt:
                "warm 1970s Italian cinema soundtrack, lush strings, analog synth, expressive bass"
                    .to_string(),
            drum_mode: Mrt2DrumMode::FullNeural,
            follow_movements: true,
            output_format: Mrt2OutputFormat::Wav,
            seed: 0x5EED_6B10,
        }
    }
}

/// Strict tonal-only MIDI note event (never includes `is_drum` tracks).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mrt2NoteEvent {
    pub start_sec: f64,
    pub end_sec: f64,
    pub pitch: u8,
    pub velocity: u8,
    pub role_label: String,
}

/// Percussion onset pulse for MRT2's 25 Hz `drm` rail.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mrt2DrumHit {
    pub time_sec: f64,
    pub pitch: u8,
    pub velocity: u8,
    pub accent_weight: f64,
    pub is_primary_pulse: bool,
}

/// Section timing & dynamic metadata used for movement-aware style conditioning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mrt2SectionSpec {
    pub start_sec: f64,
    pub end_sec: f64,
    pub label: String,
    pub short_name: String,
    pub energy_score: f64,
    pub energy_tier: String,
    pub cue_tokens: Vec<String>,
}

/// Complete deterministic JSON payload passed to `groove-analyzer render-mrt2`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mrt2RenderSpec {
    pub schema_version: String,
    pub arrangement_hash: String,
    pub duration_sec: f64,
    pub bpm_hint: f64,
    pub style_name: String,
    pub style_prompt: String,
    pub drum_mode: Mrt2DrumMode,
    pub follow_movements: bool,
    pub output_format: Mrt2OutputFormat,
    pub seed: u64,
    pub tonal_notes: Vec<Mrt2NoteEvent>,
    pub drum_hits: Vec<Mrt2DrumHit>,
    pub sections: Vec<Mrt2SectionSpec>,
}

fn section_label_wire_str(label: SectionLabel) -> &'static str {
    match label {
        SectionLabel::Intro => "intro",
        SectionLabel::Verse => "verse",
        SectionLabel::PreChorus => "pre_chorus",
        SectionLabel::Chorus => "chorus",
        SectionLabel::Drop => "drop",
        SectionLabel::Bridge => "bridge",
        SectionLabel::Breakdown => "breakdown",
        SectionLabel::Solo => "solo",
        SectionLabel::Outro => "outro",
        SectionLabel::Other => "other",
    }
}

fn extract_cc64_sustain_spans(ccs: &[CompiledCc], total_ticks: u64) -> Vec<(u64, u64)> {
    let mut pedal_ccs: Vec<CompiledCc> = ccs.iter().copied().filter(|c| c.cc == 64).collect();
    // Order lift (`value < 64`) before press (`value >= 64`) when sharing the exact same tick.
    pedal_ccs.sort_by(|a, b| {
        a.tick
            .cmp(&b.tick)
            .then_with(|| (a.value >= 64).cmp(&(b.value >= 64)))
    });

    let mut spans = Vec::new();
    let mut active_start: Option<u64> = None;
    for ev in pedal_ccs {
        if ev.value >= 64 {
            if active_start.is_none() {
                active_start = Some(ev.tick);
            }
        } else if let Some(s) = active_start.take()
            && ev.tick > s
        {
            spans.push((s, ev.tick));
        }
    }
    if let Some(s) = active_start
        && total_ticks > s
    {
        spans.push((s, total_ticks));
    }
    spans
}

const fn is_primary_drum_pitch(pitch: u8) -> bool {
    matches!(pitch, 36 | 38 | 39 | 41 | 45 | 48)
}

#[allow(clippy::cast_precision_loss)]
fn collect_tonal_track_notes(
    arrangement: &CompiledArrangement,
    track: &crate::types::CompiledTrack,
    out: &mut Vec<Mrt2NoteEvent>,
) {
    let pedal_spans = extract_cc64_sustain_spans(&track.control_changes, arrangement.total_ticks);

    // Per-pitch onset index so Con Pedale never overlaps a re-triggered identical pitch.
    let mut starts_by_pitch: [Vec<u64>; 128] = std::array::from_fn(|_| Vec::new());
    for note in &track.notes {
        starts_by_pitch[usize::from(note.pitch & 0x7F)].push(note.start_tick);
    }
    for vec in &mut starts_by_pitch {
        vec.sort_unstable();
    }

    for note in &track.notes {
        let mut eff_end_tick = note.end_tick.max(note.start_tick);
        for &(down, lift) in &pedal_spans {
            if down <= eff_end_tick && eff_end_tick <= lift {
                eff_end_tick = eff_end_tick.max(lift);
            }
        }
        let pitch_starts = &starts_by_pitch[usize::from(note.pitch & 0x7F)];
        let next_pos = pitch_starts.partition_point(|&st| st <= note.start_tick);
        if let Some(&next_start) = pitch_starts.get(next_pos) {
            let cap = next_start.saturating_sub(1).max(note.end_tick);
            eff_end_tick = eff_end_tick.min(cap);
        }

        let start_sec = arrangement.source_sec_at_tick(note.start_tick as f64);
        let end_sec = arrangement
            .source_sec_at_tick(eff_end_tick as f64)
            .max(start_sec);

        out.push(Mrt2NoteEvent {
            start_sec,
            end_sec,
            pitch: note.pitch,
            velocity: note.velocity,
            role_label: track.role_label.clone(),
        });
    }
}

impl Mrt2RenderSpec {
    /// Build an [`Mrt2RenderSpec`] directly from a live [`CompiledArrangement`] so every
    /// DAW control (`Pocket`, `Heresy`, `Hubris`, `ScoreDirection`s, `TempoMode`, Mute/Solo)
    /// carries 1:1 into offline neural rendering.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn from_arrangement(
        arrangement: &CompiledArrangement,
        options: &Mrt2ExportOptions,
    ) -> Self {
        let duration_sec = arrangement
            .source_sec_at_tick(arrangement.total_ticks as f64)
            .max(0.0);
        let bpm_hint = arrangement
            .tempo_events
            .first()
            .map_or(120.0, |t| t.bpm.clamp(20.0, 300.0));

        let mut tonal_notes = Vec::new();
        let mut drum_hits = Vec::new();

        for track in &arrangement.tracks {
            if track.muted {
                continue;
            }
            if track.is_drum {
                for note in &track.notes {
                    let time_sec = arrangement.source_sec_at_tick(note.start_tick as f64);
                    let is_primary_pulse = is_primary_drum_pitch(note.pitch)
                        || (note.accent_weight >= 0.72 && note.velocity >= 85);
                    drum_hits.push(Mrt2DrumHit {
                        time_sec,
                        pitch: note.pitch,
                        velocity: note.velocity,
                        accent_weight: note.accent_weight,
                        is_primary_pulse,
                    });
                }
            } else {
                collect_tonal_track_notes(arrangement, track, &mut tonal_notes);
            }
        }

        tonal_notes.sort_by(|a, b| {
            a.start_sec
                .total_cmp(&b.start_sec)
                .then_with(|| a.pitch.cmp(&b.pitch))
                .then_with(|| a.end_sec.total_cmp(&b.end_sec))
                .then_with(|| a.role_label.cmp(&b.role_label))
        });

        drum_hits.sort_by(|a, b| {
            a.time_sec
                .total_cmp(&b.time_sec)
                .then_with(|| a.pitch.cmp(&b.pitch))
                .then_with(|| a.velocity.cmp(&b.velocity))
        });

        let mut sections: Vec<Mrt2SectionSpec> = arrangement
            .section_markers
            .iter()
            .map(|sec| {
                let start_sec = arrangement.source_sec_at_tick(sec.start_tick as f64);
                let end_sec = arrangement
                    .source_sec_at_tick(sec.end_tick as f64)
                    .max(start_sec);
                Mrt2SectionSpec {
                    start_sec,
                    end_sec,
                    label: section_label_wire_str(sec.label).to_string(),
                    short_name: sec.short_name.clone(),
                    energy_score: sec.energy_score,
                    energy_tier: sec.energy_tier.to_string(),
                    cue_tokens: sec.cue_tokens.clone(),
                }
            })
            .collect();

        sections.sort_by(|a, b| {
            a.start_sec
                .total_cmp(&b.start_sec)
                .then_with(|| a.short_name.cmp(&b.short_name))
        });

        Self {
            schema_version: "1.0.0".to_string(),
            arrangement_hash: arrangement.content_hash(),
            duration_sec,
            bpm_hint,
            style_name: options.style_name.clone(),
            style_prompt: options.style_prompt.clone(),
            drum_mode: options.drum_mode,
            follow_movements: options.follow_movements,
            output_format: options.output_format,
            seed: options.seed,
            tonal_notes,
            drum_hits,
            sections,
        }
    }
}
