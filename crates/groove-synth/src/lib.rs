//! Deterministic rhythm-locked contour resynthesis, priority-preserving track
//! count reduction, and track/section energy labeling for `GrooveBlueprint`.

pub mod error;
pub mod harmony;
pub mod reducer;
pub mod resynth;
pub mod timing;
pub mod types;

use groove_ir::{SongBlueprint, TrackRouteConfig};

pub use error::SynthError;
pub use harmony::ResolvedChord;
pub use reducer::{reduce_tracks, resolve_hardware_profile};
pub use timing::derive_seed_u64;
pub use types::{
    CompiledArrangement, CompiledNote, CompiledSectionMarker, CompiledTempoPoint, CompiledTrack,
    MidiEventKind, PPQN, ScheduledMidiEvent,
};

/// Deterministically compile a [`SongBlueprint`] (plus runtime [`TrackRouteConfig`] overrides)
/// into an immutable [`CompiledArrangement`] ready for both SMF Type 1 export and real-time playback.
///
/// # Errors
/// Returns [`SynthError`] if the blueprint fails schema validation or lacks tempo/stem data.
pub fn compile_arrangement(
    blueprint: &SongBlueprint,
    track_routing: &[TrackRouteConfig],
) -> Result<CompiledArrangement, SynthError> {
    blueprint.validate()?;
    if blueprint.stems.is_empty() {
        return Err(SynthError::NoStems);
    }

    let timing = timing::TimingMap::build(blueprint)?;
    let tempo_events = timing::build_tempo_events(blueprint, &timing);
    let (section_markers, id_to_short) = timing::build_section_markers(blueprint, &timing);
    let chords = harmony::build_harmonic_progression(blueprint, &timing, &section_markers);
    let profile = resolve_hardware_profile(blueprint);
    let plans = reduce_tracks(
        blueprint,
        &section_markers,
        &id_to_short,
        &profile,
        track_routing,
    );

    let mut tracks = Vec::with_capacity(plans.len());
    let mut timeline_events = Vec::new();
    let mut max_tick = timing.total_ticks;

    for plan in &plans {
        let notes = resynth::synthesize_track_notes(
            plan,
            blueprint,
            &timing,
            &section_markers,
            &chords,
            &profile,
        );

        let channel_zero = plan.midi_channel.saturating_sub(1).min(15);
        if !plan.muted {
            for marker in &section_markers {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let energy_val = (marker.energy_score * 127.0).round().clamp(0.0, 127.0) as u8;
                timeline_events.push(ScheduledMidiEvent {
                    tick: marker.start_tick,
                    track_index: plan.track_index,
                    channel: channel_zero,
                    kind: MidiEventKind::EnergyCc {
                        cc: profile.energy_cc,
                        value: energy_val,
                    },
                });
            }
            for note in &notes {
                max_tick = max_tick.max(note.end_tick);
                timeline_events.push(ScheduledMidiEvent {
                    tick: note.start_tick,
                    track_index: plan.track_index,
                    channel: channel_zero,
                    kind: MidiEventKind::NoteOn {
                        note: note.pitch,
                        velocity: note.velocity,
                    },
                });
                timeline_events.push(ScheduledMidiEvent {
                    tick: note.end_tick,
                    track_index: plan.track_index,
                    channel: channel_zero,
                    kind: MidiEventKind::NoteOff {
                        note: note.pitch,
                        velocity: 0,
                    },
                });
            }
        }

        tracks.push(CompiledTrack {
            track_index: plan.track_index,
            midi_channel: plan.midi_channel,
            role_label: plan.role_label.clone(),
            midi_track_name: plan.midi_track_name.clone(),
            is_drum: plan.is_drum,
            overall_energy: plan.overall_energy,
            energy_tier: plan.energy_tier,
            peak_section_label: plan.peak_section_label.clone(),
            max_polyphony: plan.max_polyphony,
            muted: plan.muted,
            source_stem_ids: plan.stems.iter().map(|s| s.id.clone()).collect(),
            notes,
        });
    }

    // Sort deterministically: tick ASC, NoteOff < EnergyCc < NoteOn, track_index ASC, channel ASC
    timeline_events.sort_by(|a, b| {
        a.tick
            .cmp(&b.tick)
            .then_with(|| a.kind.cmp(&b.kind))
            .then_with(|| a.track_index.cmp(&b.track_index))
            .then_with(|| a.channel.cmp(&b.channel))
    });

    Ok(CompiledArrangement {
        ppqn: PPQN,
        total_ticks: max_tick,
        energy_cc: profile.energy_cc,
        tempo_mode: blueprint.generation_recipe.tempo_mode,
        tempo_events,
        section_markers,
        tracks,
        timeline_events,
    })
}
