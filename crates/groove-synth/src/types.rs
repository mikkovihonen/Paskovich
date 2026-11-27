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
    pub cue_tokens: Vec<String>,
    pub has_explicit_tutti: bool,
    pub detail_lines: Vec<String>,
}

/// Precomputed summary of active [`groove_ir::ScoreDirection`] instructions for one `(Section x Track)` clip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledClipCues {
    pub section_id: String,
    pub track_index: u8,
    pub is_tacet: bool,
    pub has_explicit_override: bool,
    pub has_inherited_rule: bool,
    pub badge_tokens: Vec<String>,
    pub detail_lines: Vec<String>,
    pub midi_cue_text: Option<String>,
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

/// Tick-indexed MIDI Control Change event attached to a compiled track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CompiledCc {
    pub tick: u64,
    pub cc: u8,
    pub value: u8,
}

/// Tick-indexed 14-bit Pitch Bend event (`0..=16383`, center `8192`) attached to a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CompiledPitchBend {
    pub tick: u64,
    pub value: u16,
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
    pub control_changes: Vec<CompiledCc>,
    pub pitch_bends: Vec<CompiledPitchBend>,
    pub clip_cues: Vec<CompiledClipCues>,
}

/// Real-time / timeline MIDI event kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MidiEventKind {
    NoteOff { note: u8, velocity: u8 },
    PitchBend { value: u16 },
    ControlChange { cc: u8, value: u8 },
    NoteOn { note: u8, velocity: u8 },
}

impl Ord for MidiEventKind {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let rank = |k: &Self| match k {
            Self::NoteOff { .. } => 0u8,
            Self::ControlChange { value: 0, .. } => 1u8, // Flush off/pedal release before enabling CC
            Self::PitchBend { .. } => 2u8,               // Bend pitch before NoteOn triggers
            Self::ControlChange { .. } => 3u8,
            Self::NoteOn { .. } => 4u8,
        };
        rank(self).cmp(&rank(other)).then_with(|| match (self, other) {
            (
                Self::NoteOff { note: n1, velocity: v1 },
                Self::NoteOff { note: n2, velocity: v2 },
            ) => n1.cmp(n2).then_with(|| v1.cmp(v2)),
            (Self::PitchBend { value: v1 }, Self::PitchBend { value: v2 }) => v1.cmp(v2),
            (
                Self::ControlChange { cc: c1, value: v1 },
                Self::ControlChange { cc: c2, value: v2 },
            ) => c1.cmp(c2).then_with(|| v1.cmp(v2)),
            (
                Self::NoteOn { note: n1, velocity: v1 },
                Self::NoteOn { note: n2, velocity: v2 },
            ) => n1.cmp(n2).then_with(|| v1.cmp(v2)),
            _ => std::cmp::Ordering::Equal,
        })
    }
}

impl PartialOrd for MidiEventKind {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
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
    /// Precomputed monotonic `(cumulative_sec, tick_fp)` piecewise-linear segments from `tempo_events`.
    pub tempo_curve: Vec<(f64, f64)>,
    pub section_markers: Vec<CompiledSectionMarker>,
    pub tracks: Vec<CompiledTrack>,
    pub timeline_events: Vec<ScheduledMidiEvent>,
}

impl CompiledArrangement {
    /// Convert elapsed seconds (`sec >= 0.0`) to continuous arrangement ticks via `tempo_curve` (allocation-free).
    #[must_use]
    pub fn source_tick_at_sec(&self, sec: f64) -> f64 {
        if sec <= 0.0 || !sec.is_finite() {
            return 0.0;
        }
        if self.tempo_curve.len() < 2 {
            let bpm = self.tempo_events.first().map_or(120.0, |t| t.bpm.clamp(20.0, 300.0));
            return sec * (bpm / 60.0) * f64::from(self.ppqn.max(PPQN));
        }
        let idx = self.tempo_curve.partition_point(|&(s, _)| s <= sec);
        if idx == 0 {
            return 0.0;
        }
        if idx >= self.tempo_curve.len() {
            let (s_last, t_last) = self.tempo_curve[self.tempo_curve.len() - 1];
            let bpm = self
                .tempo_events
                .last()
                .map_or(120.0, |t| t.bpm.clamp(20.0, 300.0));
            return t_last + (sec - s_last) * (bpm / 60.0) * f64::from(self.ppqn.max(PPQN));
        }
        let (s0, t0) = self.tempo_curve[idx - 1];
        let (s1, t1) = self.tempo_curve[idx];
        let ds = (s1 - s0).max(1e-9);
        let frac = ((sec - s0) / ds).clamp(0.0, 1.0);
        t0 + frac * (t1 - t0)
    }

    /// Convert continuous arrangement ticks (`tick_fp >= 0.0`) to elapsed seconds via `tempo_curve` (allocation-free).
    #[must_use]
    pub fn source_sec_at_tick(&self, tick_fp: f64) -> f64 {
        if tick_fp <= 0.0 || !tick_fp.is_finite() {
            return 0.0;
        }
        if self.tempo_curve.len() < 2 {
            let bpm = self.tempo_events.first().map_or(120.0, |t| t.bpm.clamp(20.0, 300.0));
            return tick_fp / ((bpm / 60.0) * f64::from(self.ppqn.max(PPQN)));
        }
        let idx = self.tempo_curve.partition_point(|&(_, t)| t <= tick_fp);
        if idx == 0 {
            return 0.0;
        }
        if idx >= self.tempo_curve.len() {
            let (s_last, t_last) = self.tempo_curve[self.tempo_curve.len() - 1];
            let bpm = self
                .tempo_events
                .last()
                .map_or(120.0, |t| t.bpm.clamp(20.0, 300.0));
            return s_last + (tick_fp - t_last) / ((bpm / 60.0) * f64::from(self.ppqn.max(PPQN)));
        }
        let (s0, t0) = self.tempo_curve[idx - 1];
        let (s1, t1) = self.tempo_curve[idx];
        let dt = (t1 - t0).max(1e-9);
        let frac = ((tick_fp - t0) / dt).clamp(0.0, 1.0);
        s0 + frac * (s1 - s0)
    }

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
        buf.push(match self.tempo_mode {
            TempoMode::HostSync => 0,
            TempoMode::SourceTempoMap => 1,
        });
        buf.extend_from_slice(&(self.tempo_events.len() as u64).to_le_bytes());
        for tp in &self.tempo_events {
            buf.extend_from_slice(&tp.tick.to_le_bytes());
            buf.extend_from_slice(&tp.bpm.to_bits().to_le_bytes());
            buf.extend_from_slice(&tp.time_sig);
        }
        buf.extend_from_slice(&(self.section_markers.len() as u64).to_le_bytes());
        for sec in &self.section_markers {
            buf.extend_from_slice(&sec.start_tick.to_le_bytes());
            buf.extend_from_slice(&sec.end_tick.to_le_bytes());
            buf.extend_from_slice(&(sec.marker_text.len() as u64).to_le_bytes());
            buf.extend_from_slice(sec.marker_text.as_bytes());
            buf.extend_from_slice(&(sec.cue_tokens.len() as u64).to_le_bytes());
            for tok in &sec.cue_tokens {
                buf.extend_from_slice(&(tok.len() as u64).to_le_bytes());
                buf.extend_from_slice(tok.as_bytes());
            }
        }
        buf.extend_from_slice(&(self.tracks.len() as u64).to_le_bytes());
        for tr in &self.tracks {
            buf.push(tr.track_index);
            buf.push(tr.midi_channel);
            buf.push(u8::from(tr.muted));
            buf.extend_from_slice(&(tr.midi_track_name.len() as u64).to_le_bytes());
            buf.extend_from_slice(tr.midi_track_name.as_bytes());
            buf.extend_from_slice(&(tr.notes.len() as u64).to_le_bytes());
            for n in &tr.notes {
                buf.extend_from_slice(&n.start_tick.to_le_bytes());
                buf.extend_from_slice(&n.end_tick.to_le_bytes());
                buf.push(n.pitch);
                buf.push(n.velocity);
            }
            buf.extend_from_slice(&(tr.control_changes.len() as u64).to_le_bytes());
            for cc in &tr.control_changes {
                buf.extend_from_slice(&cc.tick.to_le_bytes());
                buf.push(cc.cc);
                buf.push(cc.value);
            }
            buf.extend_from_slice(&(tr.pitch_bends.len() as u64).to_le_bytes());
            for pb in &tr.pitch_bends {
                buf.extend_from_slice(&pb.tick.to_le_bytes());
                buf.extend_from_slice(&pb.value.to_le_bytes());
            }
            buf.extend_from_slice(&(tr.clip_cues.len() as u64).to_le_bytes());
            for cue in &tr.clip_cues {
                if let Some(ref txt) = cue.midi_cue_text {
                    buf.push(1);
                    buf.extend_from_slice(&(cue.section_id.len() as u64).to_le_bytes());
                    buf.extend_from_slice(cue.section_id.as_bytes());
                    buf.extend_from_slice(&(txt.len() as u64).to_le_bytes());
                    buf.extend_from_slice(txt.as_bytes());
                } else {
                    buf.push(0);
                }
            }
        }
        buf.extend_from_slice(&(self.timeline_events.len() as u64).to_le_bytes());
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
                MidiEventKind::PitchBend { value } => {
                    buf.push(3);
                    buf.extend_from_slice(&value.to_le_bytes());
                }
                MidiEventKind::ControlChange { cc, value } => {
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
