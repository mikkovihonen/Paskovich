use groove_ir::{EnergyTier, SectionLabel, TempoMode, sha256_hex};

/// Standard MIDI resolution (960 ticks per quarter note).
pub const PPQN: u16 = 960;

/// Tempo and time signature control point at an absolute MIDI tick.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledTempoPoint {
    pub tick: u64,
    pub bpm: f64,
    pub time_sig: [u8; 2],
}

/// Section marker compiled for Conductor Track 0 and GUI timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledSectionMarker {
    pub start_tick: u64,
    pub end_tick: u64,
    pub section_id: String,
    pub short_name: String,
    pub marker_text: String,
    pub label: SectionLabel,
    pub energy_score: f64,
    pub energy_tier: EnergyTier,
}

/// Single non-overlapping note on a compiled output track.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledNote {
    pub start_tick: u64,
    pub end_tick: u64,
    pub pitch: u8,
    pub velocity: u8,
    pub accent_weight: f64,
}

/// Compiled MIDI output track after reduction, resynthesis, and hygiene enforcement.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledTrack {
    pub track_index: u8,
    /// 1-based MIDI channel (`1..=16`).
    pub midi_channel: u8,
    pub role_label: String,
    pub midi_track_name: String,
    pub is_drum: bool,
    pub overall_energy: f64,
    pub energy_tier: EnergyTier,
    pub peak_section_label: String,
    pub max_polyphony: u8,
    pub muted: bool,
    pub source_stem_ids: Vec<String>,
    pub notes: Vec<CompiledNote>,
}

/// Real-time / timeline MIDI event kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MidiEventKind {
    NoteOff { note: u8, velocity: u8 },
    EnergyCc { cc: u8, value: u8 },
    NoteOn { note: u8, velocity: u8 },
}

/// Pre-sorted tick-indexed MIDI event for lock-free audio-thread playback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduledMidiEvent {
    pub tick: u64,
    pub track_index: u8,
    /// 0-based MIDI channel (`0..=15`).
    pub channel: u8,
    pub kind: MidiEventKind,
}

/// Immutable compiled arrangement produced on a background task and swapped lock-free.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledArrangement {
    pub ppqn: u16,
    pub total_ticks: u64,
    pub energy_cc: u8,
    pub tempo_mode: TempoMode,
    pub tempo_events: Vec<CompiledTempoPoint>,
    pub section_markers: Vec<CompiledSectionMarker>,
    pub tracks: Vec<CompiledTrack>,
    pub timeline_events: Vec<ScheduledMidiEvent>,
}

impl CompiledArrangement {
    /// Binary-search slice of scheduled events with `tick` in `[start_tick, end_tick)`.
    /// Allocation-free and O(log N) for real-time audio-thread use.
    #[must_use]
    pub fn events_in_tick_range(&self, start_tick: u64, end_tick: u64) -> &[ScheduledMidiEvent] {
        if start_tick >= end_tick || self.timeline_events.is_empty() {
            return &[];
        }
        let lo = self
            .timeline_events
            .partition_point(|ev| ev.tick < start_tick);
        let hi = self.timeline_events.partition_point(|ev| ev.tick < end_tick);
        &self.timeline_events[lo..hi]
    }

    /// Look up `(start_tick, end_tick)` for a section by its `section_id`.
    #[must_use]
    pub fn section_bounds(&self, section_id: &str) -> Option<(u64, u64)> {
        self.section_markers
            .iter()
            .find(|s| s.section_id == section_id)
            .map(|s| (s.start_tick, s.end_tick))
    }

    /// Deterministic SHA-256 hex digest over all compiled tracks, markers, tempo, and events.
    #[must_use]
    pub fn content_hash(&self) -> String {
        let mut buf = Vec::with_capacity(4096);
        buf.extend_from_slice(&self.ppqn.to_le_bytes());
        buf.extend_from_slice(&self.total_ticks.to_le_bytes());
        buf.push(self.energy_cc);
        for tp in &self.tempo_events {
            buf.extend_from_slice(&tp.tick.to_le_bytes());
            buf.extend_from_slice(&tp.bpm.to_bits().to_le_bytes());
            buf.extend_from_slice(&tp.time_sig);
        }
        for sec in &self.section_markers {
            buf.extend_from_slice(&sec.start_tick.to_le_bytes());
            buf.extend_from_slice(&sec.end_tick.to_le_bytes());
            buf.extend_from_slice(sec.marker_text.as_bytes());
        }
        for tr in &self.tracks {
            buf.push(tr.track_index);
            buf.push(tr.midi_channel);
            buf.push(u8::from(tr.muted));
            buf.extend_from_slice(tr.midi_track_name.as_bytes());
            for n in &tr.notes {
                buf.extend_from_slice(&n.start_tick.to_le_bytes());
                buf.extend_from_slice(&n.end_tick.to_le_bytes());
                buf.push(n.pitch);
                buf.push(n.velocity);
            }
        }
        for ev in &self.timeline_events {
            buf.extend_from_slice(&ev.tick.to_le_bytes());
            buf.push(ev.track_index);
            buf.push(ev.channel);
            match ev.kind {
                MidiEventKind::NoteOff { note, velocity } => {
                    buf.push(0);
                    buf.push(note);
                    buf.push(velocity);
                }
                MidiEventKind::EnergyCc { cc, value } => {
                    buf.push(1);
                    buf.push(cc);
                    buf.push(value);
                }
                MidiEventKind::NoteOn { note, velocity } => {
                    buf.push(2);
                    buf.push(note);
                    buf.push(velocity);
                }
            }
        }
        sha256_hex(&buf)
    }
}
