//! Deterministic ensemble-aware modal resynthesis, motif rearranging, priority-preserving track
//! count reduction, and track/section energy labeling for `Paskovich`.

pub mod directions;
pub mod ensemble;
pub mod error;
pub mod grid_snap;
pub mod harmony;
pub mod modal;
pub mod mrt2;
pub mod rearranger;
pub mod reducer;
pub mod resynth;
pub mod timing;
pub mod types;

use std::collections::BTreeMap;

use groove_ir::{SongBlueprint, StemRole, TrackRouteConfig};

pub use directions::{
    InstructionTable, ResolvedDirective, TrackDirectionContext, articulation_label,
    dynamic_level_label, prune_directions_against_active_stems, prune_directions_against_plans,
    prune_directions_for_blueprint, sorted_plan_stem_ids,
};
pub use error::SynthError;
pub use harmony::{PhraseSlotRole, ResolvedChord};
pub use modal::{ChordToneSet, ModalProfile, ToneRole};
pub use mrt2::{
    Mrt2DrumHit, Mrt2DrumMode, Mrt2ExportOptions, Mrt2NoteEvent, Mrt2OutputFormat, Mrt2RenderSpec,
    Mrt2SectionSpec,
};
pub use reducer::{reduce_tracks, resolve_hardware_profile};
pub use timing::derive_seed_u64;
pub use types::{
    CompiledArrangement, CompiledCc, CompiledClipCues, CompiledNote, CompiledPitchBend,
    CompiledSectionMarker, CompiledTempoPoint, CompiledTrack, MidiEventKind, PPQN,
    ScheduledMidiEvent,
};

fn build_track_control_changes(
    section_markers: &[CompiledSectionMarker],
    energy_cc: u8,
    dir_ctx: &TrackDirectionContext,
    chords: &[ResolvedChord],
    tempo_events: &[CompiledTempoPoint],
) -> Vec<CompiledCc> {
    let mut control_changes = Vec::new();
    for marker in section_markers {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let energy_val = (marker.energy_score * 127.0).round().clamp(0.0, 127.0) as u8;
        control_changes.push(CompiledCc {
            tick: marker.start_tick,
            cc: energy_cc,
            value: energy_val,
        });
    }
    control_changes.extend(dir_ctx.build_direction_ccs(chords, tempo_events));
    control_changes.sort_by(|a, b| {
        a.tick
            .cmp(&b.tick)
            .then_with(|| (a.value > 0).cmp(&(b.value > 0)))
            .then_with(|| a.cc.cmp(&b.cc))
            .then_with(|| a.value.cmp(&b.value))
    });
    control_changes.dedup();
    control_changes
}

fn push_track_timeline_events(
    plan: &reducer::ReducedTrackPlan<'_>,
    control_changes: &[CompiledCc],
    pitch_bends: &[CompiledPitchBend],
    notes: &[CompiledNote],
    timeline_events: &mut Vec<ScheduledMidiEvent>,
    max_tick: &mut u64,
) {
    if plan.muted {
        return;
    }
    let channel_zero = plan.midi_channel.saturating_sub(1).min(15);
    for cc in control_changes {
        timeline_events.push(ScheduledMidiEvent {
            tick: cc.tick,
            track_index: plan.track_index,
            channel: channel_zero,
            kind: MidiEventKind::ControlChange {
                cc: cc.cc,
                value: cc.value,
            },
        });
    }
    for pb in pitch_bends {
        *max_tick = (*max_tick).max(pb.tick);
        timeline_events.push(ScheduledMidiEvent {
            tick: pb.tick,
            track_index: plan.track_index,
            channel: channel_zero,
            kind: MidiEventKind::PitchBend { value: pb.value },
        });
    }
    for note in notes {
        *max_tick = (*max_tick).max(note.end_tick);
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

struct TrackBuildEnv<'a> {
    timing: &'a timing::TimingMap,
    section_markers: &'a [CompiledSectionMarker],
    chords: &'a [ResolvedChord],
    tempo_events: &'a [CompiledTempoPoint],
    profile: &'a groove_ir::HardwareProfile,
}

fn build_compiled_tracks(
    build_env: &TrackBuildEnv<'_>,
    plans: &[reducer::ReducedTrackPlan<'_>],
    dir_contexts: &[TrackDirectionContext],
    raw_by_track: Vec<Vec<resynth::RawNote>>,
) -> (Vec<CompiledTrack>, Vec<ScheduledMidiEvent>, u64) {
    let open_hh = build_env.profile.drum_note_map.get(&StemRole::DrumOpenHh).copied();
    let closed_hh = build_env
        .profile
        .drum_note_map
        .get(&StemRole::DrumClosedHh)
        .copied();

    let mut tracks = Vec::with_capacity(plans.len());
    let mut timeline_events = Vec::new();
    let mut max_tick = build_env.timing.total_ticks;

    for ((plan, dir_ctx), raw_notes) in plans.iter().zip(dir_contexts.iter()).zip(raw_by_track) {
        let (notes, pitch_bends) = resynth::finalize_track_hygiene(
            raw_notes,
            plan.is_drum,
            plan.max_polyphony,
            build_env.timing,
            dir_ctx,
            open_hh,
            closed_hh,
        );
        let control_changes = build_track_control_changes(
            build_env.section_markers,
            build_env.profile.energy_cc,
            dir_ctx,
            build_env.chords,
            build_env.tempo_events,
        );
        let clip_cues = dir_ctx.summarize_clips(build_env.section_markers);

        let track = CompiledTrack {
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
            control_changes,
            pitch_bends,
            clip_cues,
        };
        push_track_timeline_events(
            plan,
            &track.control_changes,
            &track.pitch_bends,
            &track.notes,
            &mut timeline_events,
            &mut max_tick,
        );
        tracks.push(track);
    }

    (tracks, timeline_events, max_tick)
}

/// Deterministically compile a [`SongBlueprint`] (plus runtime [`TrackRouteConfig`] overrides)
/// into an immutable [`CompiledArrangement`] using mode-native harmony, measure/part motif rearranging,
/// and a coordinated ensemble pitch blackboard.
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
    let (mut section_markers, id_to_short) = timing::build_section_markers(blueprint, &timing);
    let chords = harmony::build_harmonic_progression(blueprint, &timing, &section_markers);
    let profile = resolve_hardware_profile(blueprint);
    let plans = reduce_tracks(
        blueprint,
        &section_markers,
        &id_to_short,
        &profile,
        track_routing,
    );

    let ensemble_grid = grid_snap::EnsembleGridContext::build(blueprint, &timing);
    let dir_table = directions::InstructionTable::build(blueprint, &timing, &section_markers);
    dir_table.populate_section_headers(&mut section_markers);
    let global_soli_spans = dir_table.collect_global_soli_spans(&plans);
    let dir_contexts: Vec<TrackDirectionContext> = plans
        .iter()
        .map(|plan| dir_table.track_context(plan, &global_soli_spans))
        .collect();

    let recipe = &blueprint.generation_recipe;
    let mut snapped_by_stem = BTreeMap::new();
    for (plan, dir_ctx) in plans.iter().zip(dir_contexts.iter()) {
        for &stem in &plan.stems {
            let preprocessed = resynth::preprocess_stem_events(
                stem,
                &timing,
                recipe.groove_fidelity,
                recipe.discipline_mode,
                dir_ctx,
            );
            let snapped =
                ensemble_grid.snap_stem_events(stem, preprocessed, blueprint, &timing, dir_ctx);
            snapped_by_stem.insert(stem.id.clone(), (stem, snapped, dir_ctx));
        }
    }

    let rearranger = rearranger::RearrangerPlan::build(blueprint, &timing, snapped_by_stem);
    let raw_by_track = ensemble::synthesize_ensemble_raw(
        &plans,
        &dir_contexts,
        ensemble::EnsembleEnv {
            blueprint,
            timing: &timing,
            sections: &section_markers,
            chords: &chords,
            profile_drum_map: &profile.drum_note_map,
            rearranger: &rearranger,
            modal: ModalProfile::for_scale(recipe.target_scale),
        },
    );

    let (tracks, mut timeline_events, max_tick) = build_compiled_tracks(
        &TrackBuildEnv {
            timing: &timing,
            section_markers: &section_markers,
            chords: &chords,
            tempo_events: &tempo_events,
            profile: &profile,
        },
        &plans,
        &dir_contexts,
        raw_by_track,
    );

    // Sort deterministically: tick ASC, NoteOff < CC(0) < PitchBend < CC(>0) < NoteOn, track_index ASC, channel ASC
    timeline_events.sort_by(|a, b| {
        a.tick
            .cmp(&b.tick)
            .then_with(|| a.kind.cmp(&b.kind))
            .then_with(|| a.track_index.cmp(&b.track_index))
            .then_with(|| a.channel.cmp(&b.channel))
    });

    let tempo_curve = timing::build_tempo_curve(&tempo_events, max_tick);

    Ok(CompiledArrangement {
        ppqn: PPQN,
        total_ticks: max_tick,
        energy_cc: profile.energy_cc,
        tempo_mode: recipe.tempo_mode,
        tempo_events,
        tempo_curve,
        section_markers,
        tracks,
        timeline_events,
    })
}
