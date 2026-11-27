use std::collections::BTreeMap;
use std::path::Path;

use groove_ir::sha256_hex;
use groove_synth::{CompiledArrangement, CompiledTrack, PPQN};
use midly::num::{u4, u7, u14, u15, u24, u28};
use midly::{
    Format, Header, MetaMessage, MidiMessage, PitchBend, Smf, Timing, Track, TrackEvent,
    TrackEventKind,
};
use thiserror::Error;

/// Scope for Standard MIDI File export (drag-and-drop or Save As).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportScope {
    /// Complete arrangement (Conductor Track 0 + all reduced tracks).
    FullSong,
    /// Single reduced track (`track_index` is 0-based).
    SingleTrack { track_index: u8 },
    /// Single song section sliced cleanly to `[0, section_len]`, optionally filtered to one track.
    SectionClip {
        section_id: String,
        track_index: Option<u8>,
    },
}

/// Errors produced when building or validating an SMF file.
#[derive(Debug, Error)]
pub enum MidiExportError {
    #[error("track index {0} not found in compiled arrangement")]
    UnknownTrack(u8),

    #[error("section '{0}' not found in compiled arrangement")]
    UnknownSection(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("SMF serialization error: {0}")]
    SmfEncode(String),

    #[error("SMF validation failed: {0}")]
    SmfInvalid(String),
}

/// Summary produced by [`validate_smf_bytes`] after parsing and checking MIDI hygiene.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmfInspection {
    pub ppqn: u16,
    pub track_count: usize,
    pub tempo_event_count: usize,
    pub time_sig_count: usize,
    pub marker_texts: Vec<String>,
    pub track_names: Vec<String>,
    pub note_on_count: usize,
    pub note_off_count: usize,
    pub cc_count: usize,
    pub cue_texts: Vec<String>,
}

fn bpm_to_mpqn(bpm: f64) -> u24 {
    let clamped = bpm.clamp(20.0, 300.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let micros = (60_000_000.0 / clamped).round().clamp(1.0, 16_777_215.0) as u32;
    u24::new(micros)
}

fn to_u28(tick: u64) -> u28 {
    let clamped = tick.min(u64::from(u28::max_value().as_int()));
    #[allow(clippy::cast_possible_truncation)]
    u28::new(clamped as u32)
}

#[derive(Debug, Clone)]
struct AbsMeta<'a> {
    tick: u64,
    order: u8,
    msg: MetaMessage<'a>,
}

#[derive(Debug, Clone, Copy)]
struct AbsTrackItem<'a> {
    tick: u64,
    order: u8,
    key1: u8,
    key2: u8,
    kind: TrackEventKind<'a>,
}

fn build_conductor_track<'a>(
    arrangement: &'a CompiledArrangement,
    window_start: u64,
    window_end: u64,
    name_buf: &'a mut String,
) -> Track<'a> {
    *name_buf = "00_Conductor".to_string();
    let mut abs: Vec<AbsMeta<'a>> = vec![AbsMeta {
        tick: 0,
        order: 0,
        msg: MetaMessage::TrackName(name_buf.as_bytes()),
    }];

    // Emit active tempo/time_sig at window_start (shifted to tick 0), plus changes inside window
    if let Some(initial) = arrangement
        .tempo_events
        .iter()
        .rfind(|tp| tp.tick <= window_start)
        .or_else(|| arrangement.tempo_events.first())
    {
        let den_pow = initial.time_sig[1].max(1).trailing_zeros();
        #[allow(clippy::cast_possible_truncation)]
        let den_exp = den_pow as u8;
        abs.push(AbsMeta {
            tick: 0,
            order: 1,
            msg: MetaMessage::TimeSignature(initial.time_sig[0], den_exp, 24, 8),
        });
        abs.push(AbsMeta {
            tick: 0,
            order: 2,
            msg: MetaMessage::Tempo(bpm_to_mpqn(initial.bpm)),
        });
    }

    for tp in &arrangement.tempo_events {
        if tp.tick > window_start && tp.tick < window_end {
            let rel_tick = tp.tick - window_start;
            let den_pow = tp.time_sig[1].max(1).trailing_zeros();
            #[allow(clippy::cast_possible_truncation)]
            let den_exp = den_pow as u8;
            abs.push(AbsMeta {
                tick: rel_tick,
                order: 1,
                msg: MetaMessage::TimeSignature(tp.time_sig[0], den_exp, 24, 8),
            });
            abs.push(AbsMeta {
                tick: rel_tick,
                order: 2,
                msg: MetaMessage::Tempo(bpm_to_mpqn(tp.bpm)),
            });
        }
    }

    for marker in &arrangement.section_markers {
        if marker.start_tick >= window_start && marker.start_tick < window_end {
            abs.push(AbsMeta {
                tick: marker.start_tick - window_start,
                order: 3,
                msg: MetaMessage::Marker(marker.marker_text.as_bytes()),
            });
        }
    }

    abs.sort_by(|a, b| a.tick.cmp(&b.tick).then_with(|| a.order.cmp(&b.order)));

    let mut track = Vec::with_capacity(abs.len() + 1);
    let mut prev_tick = 0u64;
    for item in abs {
        let delta = item.tick.saturating_sub(prev_tick);
        prev_tick = item.tick;
        track.push(TrackEvent {
            delta: to_u28(delta),
            kind: TrackEventKind::Meta(item.msg),
        });
    }

    let end_tick = window_end.saturating_sub(window_start).max(prev_tick);
    track.push(TrackEvent {
        delta: to_u28(end_tick.saturating_sub(prev_tick)),
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });
    track
}

fn push_cue_texts_and_ccs<'a>(
    arrangement: &'a CompiledArrangement,
    compiled: &'a CompiledTrack,
    channel: u4,
    window_start: u64,
    window_end: u64,
    items: &mut Vec<AbsTrackItem<'a>>,
) {
    for cue in &compiled.clip_cues {
        let Some(ref text) = cue.midi_cue_text else {
            continue;
        };
        let Some((sec_start, sec_end)) = arrangement.section_bounds(&cue.section_id) else {
            continue;
        };
        if sec_start < window_end && sec_end > window_start {
            let rel_tick = sec_start.max(window_start).saturating_sub(window_start);
            items.push(AbsTrackItem {
                tick: rel_tick,
                order: 2,
                key1: 0,
                key2: 0,
                kind: TrackEventKind::Meta(MetaMessage::Text(text.as_bytes())),
            });
        }
    }

    let mut pedal_down = false;
    let mut porta_down = false;
    let mut expr_modified = false;
    for cc in &compiled.control_changes {
        if cc.tick >= window_start && cc.tick < window_end {
            let rel_tick = cc.tick - window_start;
            if cc.cc == 64 {
                pedal_down = cc.value > 0;
            } else if cc.cc == 65 {
                porta_down = cc.value > 0;
            } else if cc.cc == 11 {
                expr_modified = cc.value < 127;
            }
            items.push(AbsTrackItem {
                tick: rel_tick,
                order: if cc.value == 0 { 1 } else { 3 },
                key1: cc.cc,
                key2: cc.value,
                kind: TrackEventKind::Midi {
                    channel,
                    message: MidiMessage::Controller {
                        controller: u7::new(cc.cc.min(127)),
                        value: u7::new(cc.value.min(127)),
                    },
                },
            });
        }
    }

    let tail_tick = window_end.saturating_sub(window_start).saturating_sub(1);
    for (active, cc_num, reset_val) in [
        (pedal_down, 64u8, 0u8),
        (porta_down, 65u8, 0u8),
        (expr_modified, 11u8, 127u8),
    ] {
        if active {
            items.push(AbsTrackItem {
                tick: tail_tick,
                order: 1,
                key1: cc_num,
                key2: reset_val,
                kind: TrackEventKind::Midi {
                    channel,
                    message: MidiMessage::Controller {
                        controller: u7::new(cc_num),
                        value: u7::new(reset_val),
                    },
                },
            });
        }
    }
    push_pitch_bends(compiled, channel, window_start, window_end, items);
}

fn push_pitch_bends<'a>(
    compiled: &'a CompiledTrack,
    channel: u4,
    window_start: u64,
    window_end: u64,
    items: &mut Vec<AbsTrackItem<'a>>,
) {
    let mut active_bend = 8192u16;
    for pb in &compiled.pitch_bends {
        if pb.tick >= window_start && pb.tick < window_end {
            let rel_tick = pb.tick - window_start;
            let raw = pb.value.min(16_383);
            active_bend = raw;
            items.push(AbsTrackItem {
                tick: rel_tick,
                order: 2,
                #[allow(clippy::cast_possible_truncation)]
                key1: (raw >> 7) as u8,
                #[allow(clippy::cast_possible_truncation)]
                key2: (raw & 0x7F) as u8,
                kind: TrackEventKind::Midi {
                    channel,
                    message: MidiMessage::PitchBend {
                        bend: PitchBend(u14::new(raw)),
                    },
                },
            });
        }
    }

    if active_bend != 8192 {
        let tail_tick = window_end.saturating_sub(window_start).saturating_sub(1);
        items.push(AbsTrackItem {
            tick: tail_tick,
            order: 1,
            key1: 64,
            key2: 0,
            kind: TrackEventKind::Midi {
                channel,
                message: MidiMessage::PitchBend {
                    bend: PitchBend(u14::new(8192)),
                },
            },
        });
    }
}

fn build_instrument_track<'a>(
    arrangement: &'a CompiledArrangement,
    compiled: &'a CompiledTrack,
    window_start: u64,
    window_end: u64,
    suppress_if_muted: bool,
) -> Track<'a> {
    let channel = u4::new(compiled.midi_channel.saturating_sub(1).min(15));
    let mut track = Vec::new();
    track.push(TrackEvent {
        delta: u28::new(0),
        kind: TrackEventKind::Meta(MetaMessage::TrackName(compiled.midi_track_name.as_bytes())),
    });

    let mut items: Vec<AbsTrackItem<'a>> = Vec::new();
    if !(suppress_if_muted && compiled.muted) {
        push_cue_texts_and_ccs(
            arrangement,
            compiled,
            channel,
            window_start,
            window_end,
            &mut items,
        );

        for note in &compiled.notes {
            if note.start_tick >= window_start && note.start_tick < window_end {
                let rel_start = note.start_tick - window_start;
                let clipped_end = note.end_tick.min(window_end);
                let rel_end = clipped_end.saturating_sub(window_start);
                if rel_end <= rel_start {
                    continue;
                }
                let pitch = note.pitch.min(127);
                let vel = note.velocity.clamp(1, 127);
                let key = u7::new(pitch);
                items.push(AbsTrackItem {
                    tick: rel_start,
                    order: 4,
                    key1: pitch,
                    key2: vel,
                    kind: TrackEventKind::Midi {
                        channel,
                        message: MidiMessage::NoteOn {
                            key,
                            vel: u7::new(vel),
                        },
                    },
                });
                items.push(AbsTrackItem {
                    tick: rel_end,
                    order: 0,
                    key1: pitch,
                    key2: 0,
                    kind: TrackEventKind::Midi {
                        channel,
                        message: MidiMessage::NoteOff {
                            key,
                            vel: u7::new(0),
                        },
                    },
                });
            }
        }
    }

    items.sort_by(|a, b| {
        a.tick
            .cmp(&b.tick)
            .then_with(|| a.order.cmp(&b.order))
            .then_with(|| a.key1.cmp(&b.key1))
            .then_with(|| a.key2.cmp(&b.key2))
    });

    let mut prev_tick = 0u64;
    for ev in items {
        let delta = ev.tick.saturating_sub(prev_tick);
        prev_tick = ev.tick;
        track.push(TrackEvent {
            delta: to_u28(delta),
            kind: ev.kind,
        });
    }

    let window_len = window_end.saturating_sub(window_start).max(prev_tick);
    track.push(TrackEvent {
        delta: to_u28(window_len.saturating_sub(prev_tick)),
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });

    track
}

/// Deterministically serialize a [`CompiledArrangement`] (or track/section subset) to SMF Type 1 bytes.
///
/// # Errors
/// Returns [`MidiExportError`] if the requested track/section does not exist or SMF encoding fails.
pub fn export_smf_bytes(
    arrangement: &CompiledArrangement,
    scope: &ExportScope,
) -> Result<Vec<u8>, MidiExportError> {
    let (window_start, window_end, selected_tracks, suppress_muted) = match scope {
        ExportScope::FullSong => (
            0u64,
            arrangement.total_ticks.max(1),
            arrangement.tracks.iter().collect::<Vec<_>>(),
            true,
        ),
        ExportScope::SingleTrack { track_index } => {
            let tr = arrangement
                .tracks
                .iter()
                .find(|t| t.track_index == *track_index)
                .ok_or(MidiExportError::UnknownTrack(*track_index))?;
            (0u64, arrangement.total_ticks.max(1), vec![tr], false)
        }
        ExportScope::SectionClip {
            section_id,
            track_index,
        } => {
            let (s_start, s_end) = arrangement
                .section_bounds(section_id)
                .ok_or_else(|| MidiExportError::UnknownSection(section_id.clone()))?;
            let tracks = if let Some(idx) = track_index {
                let tr = arrangement
                    .tracks
                    .iter()
                    .find(|t| t.track_index == *idx)
                    .ok_or(MidiExportError::UnknownTrack(*idx))?;
                vec![tr]
            } else {
                arrangement.tracks.iter().collect::<Vec<_>>()
            };
            (s_start, s_end.max(s_start + 1), tracks, track_index.is_none())
        }
    };

    let mut conductor_name = String::new();
    let mut smf = Smf::new(Header::new(
        Format::Parallel,
        Timing::Metrical(u15::new(arrangement.ppqn.max(PPQN))),
    ));
    smf.tracks.push(build_conductor_track(
        arrangement,
        window_start,
        window_end,
        &mut conductor_name,
    ));

    for tr in selected_tracks {
        smf.tracks.push(build_instrument_track(
            arrangement,
            tr,
            window_start,
            window_end,
            suppress_muted,
        ));
    }

    let mut out = Vec::with_capacity(4096);
    smf.write(&mut out)
        .map_err(|e| MidiExportError::SmfEncode(e.to_string()))?;
    Ok(out)
}

/// Write an SMF Type 1 `.mid` file to `path` (creating parent directories if needed).
///
/// # Errors
/// Returns [`MidiExportError`] if export or file I/O fails.
pub fn write_smf_file(
    path: &Path,
    arrangement: &CompiledArrangement,
    scope: &ExportScope,
) -> Result<(), MidiExportError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = export_smf_bytes(arrangement, scope)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Lowercase SHA-256 hex digest of an SMF byte slice.
#[must_use]
pub fn smf_sha256(bytes: &[u8]) -> String {
    sha256_hex(bytes)
}

fn validate_instrument_track(
    idx: usize,
    tr: &[TrackEvent<'_>],
) -> Result<(String, usize, usize, usize, Vec<String>), MidiExportError> {
    let mut abs_tick = 0u64;
    let mut active_notes: BTreeMap<(u8, u8), u64> = BTreeMap::new();
    let mut found_name = None;
    let mut note_on_count = 0usize;
    let mut note_off_count = 0usize;
    let mut cc_count = 0usize;
    let mut cue_texts = Vec::new();

    for ev in tr {
        abs_tick = abs_tick.saturating_add(u64::from(ev.delta.as_int()));
        match ev.kind {
            TrackEventKind::Meta(MetaMessage::TrackName(bytes)) => {
                found_name = Some(String::from_utf8_lossy(bytes).into_owned());
            }
            TrackEventKind::Meta(MetaMessage::Text(bytes)) => {
                cue_texts.push(String::from_utf8_lossy(bytes).into_owned());
            }
            TrackEventKind::Midi { channel, message } => {
                let ch = channel.as_int();
                match message {
                    MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => {
                        let k = (ch, key.as_int());
                        if let Some(prev_start) = active_notes.get(&k) {
                            return Err(MidiExportError::SmfInvalid(format!(
                                "track {idx} overlapping NoteOn on ch={} pitch={} (prev_start={}, cur_tick={})",
                                ch + 1,
                                key.as_int(),
                                prev_start,
                                abs_tick
                            )));
                        }
                        active_notes.insert(k, abs_tick);
                        note_on_count += 1;
                    }
                    MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. } => {
                        let k = (ch, key.as_int());
                        if active_notes.remove(&k).is_none() {
                            return Err(MidiExportError::SmfInvalid(format!(
                                "track {idx} NoteOff without active NoteOn on ch={} pitch={}",
                                ch + 1,
                                key.as_int()
                            )));
                        }
                        note_off_count += 1;
                    }
                    MidiMessage::Controller { .. } => {
                        cc_count += 1;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    if !active_notes.is_empty() {
        return Err(MidiExportError::SmfInvalid(format!(
            "track {idx} has {} unclosed notes at EndOfTrack",
            active_notes.len()
        )));
    }

    let name = found_name.ok_or_else(|| {
        MidiExportError::SmfInvalid(format!("track {idx} missing TrackName (0xFF 0x03)"))
    })?;
    Ok((name, note_on_count, note_off_count, cc_count, cue_texts))
}

/// Parse an SMF byte buffer and verify structural, energy-tag, and non-overlapping note invariants.
///
/// # Errors
/// Returns [`MidiExportError::SmfInvalid`] if parsing or any SMF invariant fails.
pub fn validate_smf_bytes(bytes: &[u8]) -> Result<SmfInspection, MidiExportError> {
    let smf = Smf::parse(bytes).map_err(|e| MidiExportError::SmfInvalid(e.to_string()))?;
    if smf.header.format != Format::Parallel {
        return Err(MidiExportError::SmfInvalid(
            "expected SMF Type 1 (Format::Parallel)".to_string(),
        ));
    }
    let ppqn = match smf.header.timing {
        Timing::Metrical(t) => t.as_int(),
        Timing::Timecode(_, _) => {
            return Err(MidiExportError::SmfInvalid(
                "expected Metrical PPQN timing".to_string(),
            ));
        }
    };
    if smf.tracks.len() < 2 {
        return Err(MidiExportError::SmfInvalid(
            "expected Conductor Track 0 plus at least 1 instrument track".to_string(),
        ));
    }

    let mut tempo_event_count = 0usize;
    let mut time_sig_count = 0usize;
    let mut marker_texts = Vec::new();
    for ev in &smf.tracks[0] {
        if let TrackEventKind::Meta(meta) = ev.kind {
            match meta {
                MetaMessage::Tempo(_) => tempo_event_count += 1,
                MetaMessage::TimeSignature(_, _, _, _) => time_sig_count += 1,
                MetaMessage::Marker(bytes) => {
                    marker_texts.push(String::from_utf8_lossy(bytes).into_owned());
                }
                _ => {}
            }
        }
    }
    if tempo_event_count == 0 || time_sig_count == 0 {
        return Err(MidiExportError::SmfInvalid(
            "Track 0 must contain Tempo and TimeSignature meta events".to_string(),
        ));
    }
    if marker_texts.is_empty() {
        return Err(MidiExportError::SmfInvalid(
            "Track 0 must contain at least one section Marker (0xFF 0x06)".to_string(),
        ));
    }

    let mut track_names = Vec::new();
    let mut note_on_count = 0usize;
    let mut note_off_count = 0usize;
    let mut cc_count = 0usize;
    let mut cue_texts = Vec::new();

    for (idx, tr) in smf.tracks.iter().enumerate().skip(1) {
        let (name, ons, offs, ccs, cues) = validate_instrument_track(idx, tr)?;
        track_names.push(name);
        note_on_count += ons;
        note_off_count += offs;
        cc_count += ccs;
        cue_texts.extend(cues);
    }

    Ok(SmfInspection {
        ppqn,
        track_count: smf.tracks.len(),
        tempo_event_count,
        time_sig_count,
        marker_texts,
        track_names,
        note_on_count,
        note_off_count,
        cc_count,
        cue_texts,
    })
}
