use std::collections::BTreeMap;
use std::time::Duration;

use groove_ir::SongBlueprint;
use groove_plugin::{PaskovichPlugin, GrooveParams, GrooveParamsParamId as P, Plugin};
use truce::core::PluginRuntime;
use truce::prelude::*;
use truce_test::{
    BlockRunner, assert_au_type_codes_ascii, assert_corrupt_state_no_crash,
    assert_fourcc_roundtrip, assert_has_editor, assert_no_audio_alloc,
    assert_no_duplicate_param_ids, assert_param_count_matches, assert_realtime_clean,
    assert_state_round_trip, assert_valid_info, driver,
};

fn golden_blueprint() -> SongBlueprint {
    const JSON: &str = include_str!("../../../tests/fixtures/golden_blueprint.json");
    SongBlueprint::from_json_str(JSON).expect("golden_blueprint.json must parse and validate")
}

fn event_signature(events: &[Event]) -> Vec<(u32, u8, u8, u8, u8)> {
    events
        .iter()
        .filter_map(|e| match e.body {
            EventBody::NoteOn {
                channel,
                note,
                velocity,
                ..
            } => Some((e.sample_offset, 1, channel, note, velocity)),
            EventBody::NoteOff {
                channel,
                note,
                velocity,
                ..
            } => Some((e.sample_offset, 0, channel, note, velocity)),
            EventBody::ControlChange {
                channel,
                cc,
                value,
                ..
            } => Some((e.sample_offset, 2, channel, cc, value)),
            _ => None,
        })
        .collect()
}

#[test]
fn plugin_metadata_params_bus_and_editor_valid() {
    assert_valid_info::<Plugin>();
    assert_au_type_codes_ascii::<Plugin>();
    assert_fourcc_roundtrip::<Plugin>();
    assert_param_count_matches::<Plugin>();
    assert_no_duplicate_param_ids::<Plugin>();
    assert_state_round_trip::<Plugin>();
    assert_corrupt_state_no_crash::<Plugin>();
    assert_has_editor::<Plugin>();

    let layouts = Plugin::bus_layouts();
    assert_eq!(layouts.len(), 1);
    assert_eq!(layouts[0].total_input_channels(), 0);
    assert_eq!(layouts[0].total_output_channels(), 0);

    let info = Plugin::info();
    assert!(info.emits_midi);
    assert!(info.accepts_midi_in);
    assert_eq!(info.midi_output_ports, 2);
}

#[test]
fn driver_emits_deterministic_midi_and_identical_after_state_round_trip() {
    let bp = golden_blueprint();

    let first = driver!(Plugin)
        .sample_rate(48_000.0)
        .block_size(512)
        .bpm(124.0)
        .playing(true)
        .duration(Duration::from_secs(4))
        .capture_audio(false)
        .capture_output_events(true)
        .setup(move |plugin, _| {
            plugin
                .params()
                .load_blueprint_and_compile(bp, Vec::new(), true)
                .expect("golden blueprint should compile");
        })
        .run();

    let sig_first = event_signature(&first.output_events);
    let note_on_count = sig_first.iter().filter(|e| e.1 == 1).count();
    let note_off_count = sig_first.iter().filter(|e| e.1 == 0).count();
    let cc_count = sig_first.iter().filter(|e| e.1 == 2).count();
    assert!(note_on_count >= 4, "expected MIDI NoteOn events, got {note_on_count}");
    assert!(note_off_count >= 3, "expected MIDI NoteOff events, got {note_off_count}");
    assert!(cc_count >= 1, "expected MIDI Energy CC 74 events, got {cc_count}");

    // Snapshot full `.pluginstate` (Params + compressed GBIR extra blob) and restore into fresh instance.
    let saved_blob = truce::core::state::snapshot_plugin(&first.plugin);

    let second = driver!(Plugin)
        .sample_rate(48_000.0)
        .block_size(512)
        .bpm(124.0)
        .playing(true)
        .duration(Duration::from_secs(4))
        .capture_audio(false)
        .capture_output_events(true)
        .state_blob(saved_blob)
        .run();

    let sig_second = event_signature(&second.output_events);
    assert_eq!(
        sig_first, sig_second,
        "MIDI output events differed after snapshot_plugin -> restore_plugin round-trip"
    );
}

#[test]
fn output_mode_routing_controls_host_event_emission() {
    let bp = golden_blueprint();

    // OutputMode = 1 -> HostOnly (emits host events)
    let host_only = driver!(Plugin)
        .sample_rate(48_000.0)
        .block_size(512)
        .bpm(124.0)
        .playing(true)
        .duration(Duration::from_secs(2))
        .capture_audio(false)
        .capture_output_events(true)
        .setup({
            let bp = bp.clone();
            move |plugin, _| {
                plugin
                    .params()
                    .load_blueprint_and_compile(bp, Vec::new(), true)
                    .unwrap();
            }
        })
        .set_param(P::OutputMode, 0.5)
        .run();
    assert!(!host_only.output_events.is_empty());

    // OutputMode = 2 -> CoreMidiOnly (suppresses host EventList output)
    let coremidi_only = driver!(Plugin)
        .sample_rate(48_000.0)
        .block_size(512)
        .bpm(124.0)
        .playing(true)
        .duration(Duration::from_secs(2))
        .capture_audio(false)
        .capture_output_events(true)
        .setup(move |plugin, _| {
            plugin
                .params()
                .load_blueprint_and_compile(bp, Vec::new(), true)
                .unwrap();
        })
        .set_param(P::OutputMode, 1.0)
        .run();
    assert!(
        coremidi_only.output_events.is_empty(),
        "CoreMidiOnly mode must not emit events to host output_events"
    );
}

fn track_held_notes(held_notes: &mut BTreeMap<(u8, u8), usize>, out_events: &[Event]) {
    for ev in out_events {
        match ev.body {
            EventBody::NoteOn { channel, note, .. } => {
                *held_notes.entry((channel, note)).or_insert(0) += 1;
            }
            EventBody::NoteOff { channel, note, .. } => {
                if let Some(cnt) = held_notes.get_mut(&(channel, note)) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        held_notes.remove(&(channel, note));
                    }
                }
            }
            _ => {}
        }
    }
}

#[test]
fn transport_seek_loop_jump_and_stop_prevent_hanging_notes() {
    let bp = golden_blueprint();
    let params = GrooveParams::default();
    params
        .load_blueprint_and_compile(bp, Vec::new(), true)
        .unwrap();

    let mut runner = BlockRunner::<PaskovichPlugin, f32>::new(&params)
        .sample_rate(48_000.0)
        .outputs(0, 1024);

    let empty_events = EventList::with_capacity(0);
    let mut held_notes: BTreeMap<(u8, u8), usize> = BTreeMap::new();

    // Advance from beat 0.0 -> ~0.40 beats while notes turn on (bass note lasts 0.75 beats!).
    let block_beats = (1024.0 / 48_000.0) * (124.0 / 60.0);
    for idx in 0..8usize {
        runner = runner.transport(TransportInfo {
            playing: true,
            tempo: 124.0,
            position_beats: f64::from(u32::try_from(idx).unwrap_or(0)) * block_beats,
            ..Default::default()
        });
        let out = runner.run(&params, &[], &empty_events);
        track_held_notes(&mut held_notes, &out.events);
    }
    assert!(
        !held_notes.is_empty(),
        "expected active held notes before transport loop jump"
    );

    // Execute sudden loop jump backward to beat 0.0: held notes MUST receive sample-0 NoteOffs cleanly!
    runner = runner.transport(TransportInfo {
        playing: true,
        tempo: 124.0,
        position_beats: 0.0,
        ..Default::default()
    });
    let loop_jump = runner.run(&params, &[], &empty_events);
    let jump_note_offs: Vec<_> = loop_jump
        .events
        .iter()
        .filter(|e| matches!(e.body, EventBody::NoteOff { .. }))
        .collect();
    assert!(
        !jump_note_offs.is_empty(),
        "loop jump must emit NoteOffs to clear active notes"
    );
    track_held_notes(&mut held_notes, &loop_jump.events);

    // Stop transport cleanly -> held_notes must drop to zero.
    runner = runner.transport(TransportInfo {
        playing: false,
        tempo: 124.0,
        position_beats: 0.0,
        ..Default::default()
    });
    let stop_block = runner.run(&params, &[], &empty_events);
    track_held_notes(&mut held_notes, &stop_block.events);
    assert!(
        held_notes.is_empty(),
        "expected zero hanging notes after transport stop, found: {held_notes:?}"
    );
}

#[test]
fn rt_paranoid_zero_alloc_dealloc_lock_in_steady_state_automation_jumps_and_load_state() {
    let bp = golden_blueprint();

    // 1. Steady-state playback + live parameter automation spawning BackgroundTask + swap/retire.
    let res = assert_realtime_clean(|| {
        assert_no_audio_alloc(|| {
            driver!(Plugin)
                .sample_rate(48_000.0)
                .block_size(512)
                .bpm(124.0)
                .playing(true)
                .duration(Duration::from_millis(500))
                .capture_audio(false)
                .capture_output_events(true)
                .setup({
                    let bp = bp.clone();
                    move |plugin, _| {
                        plugin
                            .params()
                            .load_blueprint_and_compile(bp, Vec::new(), true)
                            .unwrap();
                    }
                })
                .script(|s| {
                    s.wait_ms(40);
                    s.set_param(P::GrooveFidelity, 0.35);
                    s.wait_ms(60);
                    s.set_param(P::TargetTrackCount, 0.20); // reduces track count mid-playback
                    s.wait_ms(60);
                    s.set_param(P::SeedSlot, 0.25);
                    s.wait_ms(60);
                    s.set_param(P::DisciplineMode, 1.0); // switch Conservatory -> TotalPaskovich
                    s.wait_ms(60);
                    s.set_param(P::DisciplineMode, 0.5); // switch TotalPaskovich -> SlightlyPaskovich
                    s.wait_ms(60);
                    s.set_param(P::TempoMode, 1.0); // switch HostSync -> SourceTempoMap
                })
                .run()
        })
    });
    assert!(!res.output_events.is_empty());

    // 2. Restore via `state_blob` (`load_state` + `state_changed`) then run under RT-paranoid audit.
    let blob = truce::core::state::snapshot_plugin(&res.plugin);
    let restored = assert_realtime_clean(|| {
        driver!(Plugin)
            .sample_rate(48_000.0)
            .block_size(512)
            .bpm(124.0)
            .playing(true)
            .duration(Duration::from_millis(300))
            .capture_audio(false)
            .capture_output_events(true)
            .state_blob(blob)
            .run()
    });
    assert!(!restored.output_events.is_empty());

    // 3. Transport seek / loop jump & stop inside RT-paranoid `RtSection` with preallocated buffers.
    assert_realtime_clean(|| {
        let params = GrooveParams::default();
        params
            .load_blueprint_and_compile(bp, Vec::new(), true)
            .unwrap();
        let empty = EventList::with_capacity(0);
        let mut out_events = EventList::with_capacity(1024);
        let mut state = PaskovichPlugin::init(
            &params,
            &truce::core::tasks::InitContext::new(None),
        );

        for pos in [0.0, 0.25, 0.5, 4.0, 0.0, 1.0] {
            out_events.clear();
            let transport = TransportInfo {
                playing: true,
                tempo: 124.0,
                position_beats: pos,
                ..Default::default()
            };
            // SAFETY: zero audio channels matches `BusLayout::new()` for `aumi` MIDI FX.
            let mut buffer = unsafe { AudioBuffer::from_slices(&[], &mut [], 512) };
            let mut ctx = ProcessContext::new(&transport, 48_000.0, 512, &mut out_events);
            let _rt = truce::core::RtSection::enter();
            let _ = PaskovichPlugin::process(
                &mut state,
                &params,
                &mut buffer,
                &empty,
                &mut ctx,
            );
        }
        out_events.clear();
        let stop_transport = TransportInfo {
            playing: false,
            tempo: 124.0,
            position_beats: 1.0,
            ..Default::default()
        };
        let mut buffer = unsafe { AudioBuffer::from_slices(&[], &mut [], 512) };
        let mut ctx = ProcessContext::new(&stop_transport, 48_000.0, 512, &mut out_events);
        let _rt = truce::core::RtSection::enter();
        let _ = PaskovichPlugin::process(
            &mut state,
            &params,
            &mut buffer,
            &empty,
            &mut ctx,
        );
    });
}

#[test]
fn directions_pedal_and_portamento_flush_cleanly_on_transport_stop_rt_clean() {
    let mut bp = golden_blueprint();
    bp.generation_recipe.directions = vec![
        groove_ir::ScoreDirection {
            id: "d_pad_ped".to_string(),
            target: groove_ir::DirectionTarget::Track {
                stem_ids: vec!["pad_1".to_string()],
                track_index: 2,
            },
            scope: groove_ir::DirectionScope::WholeSong,
            enabled: true,
            articulation: Some(groove_ir::ArticulationMark::Legato),
            dynamic_level: None,
            dynamic_contour: None,
            sustain_pedal: Some(groove_ir::PedalMode::ConPedale),
            timing_feel: None,
            metric_feel: None,
            octave_shift: None,
            voicing: None,
            presence: None,
            simplice: None,
        },
        groove_ir::ScoreDirection {
            id: "d_bass_porta".to_string(),
            target: groove_ir::DirectionTarget::Track {
                stem_ids: vec!["bass_1".to_string()],
                track_index: 1,
            },
            scope: groove_ir::DirectionScope::WholeSong,
            enabled: true,
            articulation: Some(groove_ir::ArticulationMark::Portamento),
            dynamic_level: None,
            dynamic_contour: None,
            sustain_pedal: None,
            timing_feel: None,
            metric_feel: None,
            octave_shift: None,
            voicing: None,
            presence: None,
            simplice: Some(groove_ir::SimpliceMode::TieRepeats),
        },
    ];

    assert_realtime_clean(|| {
        let params = GrooveParams::default();
        params
            .load_blueprint_and_compile(bp, Vec::new(), true)
            .unwrap();
        let empty = EventList::with_capacity(0);
        let mut out_events = EventList::with_capacity(1024);
        let mut state = PaskovichPlugin::init(
            &params,
            &truce::core::tasks::InitContext::new(None),
        );

        let transport = TransportInfo {
            playing: true,
            tempo: 124.0,
            position_beats: 0.0,
            ..Default::default()
        };
        let mut buffer = unsafe { AudioBuffer::from_slices(&[], &mut [], 512) };
        let mut ctx = ProcessContext::new(&transport, 48_000.0, 512, &mut out_events);
        {
            let _rt = truce::core::RtSection::enter();
            let _ = PaskovichPlugin::process(&mut state, &params, &mut buffer, &empty, &mut ctx);
        }
        assert!(out_events.iter().any(|e| matches!(
            e.body,
            EventBody::ControlChange { cc: 64, value: 127, .. }
                | EventBody::ControlChange { cc: 65, value: 127, .. }
        )));

        out_events.clear();
        let stop = TransportInfo {
            playing: false,
            tempo: 124.0,
            position_beats: 0.1,
            ..Default::default()
        };
        let mut buffer = unsafe { AudioBuffer::from_slices(&[], &mut [], 512) };
        let mut ctx = ProcessContext::new(&stop, 48_000.0, 512, &mut out_events);
        {
            let _rt = truce::core::RtSection::enter();
            let _ = PaskovichPlugin::process(&mut state, &params, &mut buffer, &empty, &mut ctx);
        }
        assert!(
            out_events.iter().any(|e| matches!(
                e.body,
                EventBody::ControlChange { cc: 64, value: 0, .. }
            )),
            "transport stop must reset active sustain pedal CC 64 = 0"
        );
        assert!(
            out_events.iter().any(|e| matches!(
                e.body,
                EventBody::ControlChange { cc: 65, value: 0, .. }
            )),
            "transport stop must reset active portamento CC 65 = 0"
        );
    });
}

fn build_source_tempo_pitch_bend_bp() -> SongBlueprint {
    let mut bp = golden_blueprint();
    bp.tempo_map.truncate(1);
    bp.tempo_map[0] = groove_ir::TempoPoint {
        bar: 1,
        beat: 1.0,
        time_sec: 0.0,
        bpm: 90.0,
        time_sig: [4, 4],
    };
    bp.source_meta.median_bpm = 90.0;
    bp.generation_recipe.tempo_mode = groove_ir::TempoMode::SourceTempoMap;

    {
        let lead_stem = bp
            .stems
            .iter_mut()
            .find(|s| s.domain == groove_ir::StemDomain::Tonal)
            .expect("golden blueprint has tonal stem");
        lead_stem.role = groove_ir::StemRole::LeadMelody;
        lead_stem.events.truncate(2);
        lead_stem.events[0] = groove_ir::RhythmicEvent {
            bar: 1,
            beat_pos: 1.0,
            tick_in_bar: 0,
            subdivision_hint: groove_ir::SubdivisionKind::Sixteenth,
            microtiming_ratio: 0.0,
            duration_beats: 0.45,
            velocity: 110,
            accent_weight: 0.95,
            voice_index: 0,
            pitch_bend_cents: -50,
            confidence: 0.95,
            contour_step: Some(0),
            pitch_register_norm: Some(0.5),
            poly_group_id: Some(0),
        };
        let second = groove_ir::RhythmicEvent {
            bar: 1,
            beat_pos: 1.610_417,
            tick_in_bar: 586,
            subdivision_hint: groove_ir::SubdivisionKind::Sixteenth,
            microtiming_ratio: 0.0,
            duration_beats: 2.0,
            velocity: 112,
            accent_weight: 0.90,
            voice_index: 0,
            pitch_bend_cents: -45,
            confidence: 0.95,
            contour_step: Some(2),
            pitch_register_norm: Some(0.6),
            poly_group_id: Some(1),
        };
        if lead_stem.events.len() > 1 {
            lead_stem.events[1] = second;
        } else {
            lead_stem.events.push(second);
        }
    }

    bp.generation_recipe.directions = vec![groove_ir::ScoreDirection {
        id: "d_tonal_cresc".to_string(),
        target: groove_ir::DirectionTarget::TonalSection,
        scope: groove_ir::DirectionScope::WholeSong,
        enabled: true,
        articulation: None,
        dynamic_level: None,
        dynamic_contour: Some(groove_ir::DynamicContour::Crescendo),
        sustain_pedal: None,
        timing_feel: None,
        metric_feel: None,
        octave_shift: None,
        voicing: None,
        presence: None,
        simplice: None,
    }];
    bp
}

fn run_rt_block(
    state: &mut groove_plugin::GrooveDspState,
    params: &GrooveParams,
    empty: &EventList,
    out_events: &mut EventList,
    tempo: f64,
    position_beats: f64,
    playing: bool,
) {
    out_events.clear();
    let transport = TransportInfo {
        playing,
        tempo,
        position_beats,
        ..Default::default()
    };
    let mut buffer = unsafe { AudioBuffer::from_slices(&[], &mut [], 1024) };
    let mut ctx = ProcessContext::new(&transport, 48_000.0, 1024, out_events);
    let _rt = truce::core::RtSection::enter();
    let _ = PaskovichPlugin::process(state, params, &mut buffer, empty, &mut ctx);
}

#[test]
fn source_tempo_map_seek_and_pitch_bend_stop_flush_rt_clean() {
    let bp = build_source_tempo_pitch_bend_bp();

    assert_realtime_clean(|| {
        let params = GrooveParams::default();
        params.load_blueprint_and_compile(bp, Vec::new(), true).unwrap();
        let empty = EventList::with_capacity(0);
        let mut out_events = EventList::with_capacity(1024);
        let mut state = PaskovichPlugin::init(&params, &truce::core::tasks::InitContext::new(None));

        let host_bpm = 150.0;
        let block_beats_host = (1024.0 / 48_000.0) * (host_bpm / 60.0);
        let mut saw_non_center_pb = false;
        let mut saw_crescendo_cc11 = false;

        for idx in 0..8usize {
            let pos = f64::from(u32::try_from(idx).unwrap_or(0)) * block_beats_host;
            run_rt_block(&mut state, &params, &empty, &mut out_events, host_bpm, pos, true);
            for ev in out_events.iter() {
                match ev.body {
                    EventBody::PitchBend { value, .. } if value < 8192 => saw_non_center_pb = true,
                    EventBody::ControlChange { cc: 11, value, .. } if value < 127 => saw_crescendo_cc11 = true,
                    _ => {}
                }
            }
        }
        assert!(saw_non_center_pb, "expected PitchBend < 8192 during playback");
        assert!(saw_crescendo_cc11, "expected CC 11 < 127 crescendo during playback");

        // Jump host playhead to beat 1.0 @ 150 BPM (0.4s -> source beat 0.6 @ 90 BPM = tick 576..606).
        let (mut saw_seek_flush_pb, mut saw_seek_flush_cc11, mut saw_source_mapped_pb) = (false, false, false);
        for step in 0..6usize {
            let pos = 1.0 + f64::from(u32::try_from(step).unwrap_or(0)) * block_beats_host;
            run_rt_block(&mut state, &params, &empty, &mut out_events, host_bpm, pos, true);
            for ev in out_events.iter() {
                match ev.body {
                    EventBody::PitchBend { value: 8192, .. } if step == 0 => saw_seek_flush_pb = true,
                    EventBody::ControlChange { cc: 11, value: 127, .. } if step == 0 => saw_seek_flush_cc11 = true,
                    EventBody::PitchBend { value, .. } if value < 8192 => saw_source_mapped_pb = true,
                    _ => {}
                }
            }
        }
        assert!(saw_seek_flush_pb, "forward seek must flush active PitchBend = 8192");
        assert!(saw_seek_flush_cc11, "forward seek must flush active Expression CC 11 = 127");
        assert!(saw_source_mapped_pb, "SourceTempoMap jump to 0.4s must align to source beat 0.6 (tick 586)");

        run_rt_block(&mut state, &params, &empty, &mut out_events, host_bpm, 1.35, false);
        assert!(
            out_events.iter().any(|e| matches!(e.body, EventBody::PitchBend { value: 8192, .. })),
            "transport stop must reset active PitchBend to center 8192"
        );
        assert!(
            out_events.iter().any(|e| matches!(e.body, EventBody::ControlChange { cc: 11, value: 127, .. })),
            "transport stop must reset active Expression CC 11 = 127"
        );
    });
}

#[test]
fn discipline_mode_automation_updates_recipe_and_persists_across_state_roundtrip() {
    let mut bp = golden_blueprint();
    bp.generation_recipe.harmonic_divergence = 0.70;
    bp.generation_recipe.melodic_mutation = 0.75;
    bp.generation_recipe.discipline_mode = groove_ir::DisciplineMode::Conservatory;

    let res_cons = assert_realtime_clean(|| {
        driver!(Plugin)
            .sample_rate(48_000.0)
            .block_size(512)
            .bpm(124.0)
            .playing(true)
            .duration(Duration::from_secs(4))
            .capture_audio(false)
            .capture_output_events(true)
            .set_param(P::HarmonicDivergence, 0.85)
            .set_param(P::MelodicMutation, 0.85)
            .set_param(P::DisciplineMode, 0.0)
            .setup({
                let bp = bp.clone();
                move |plugin, _| {
                    plugin
                        .params()
                        .load_blueprint_and_compile(bp, Vec::new(), false)
                        .unwrap();
                }
            })
            .run()
    });
    let sig_cons = event_signature(&res_cons.output_events);

    let res_raw = assert_realtime_clean(|| {
        driver!(Plugin)
            .sample_rate(48_000.0)
            .block_size(512)
            .bpm(124.0)
            .playing(true)
            .duration(Duration::from_secs(4))
            .capture_audio(false)
            .capture_output_events(true)
            .set_param(P::HarmonicDivergence, 0.85)
            .set_param(P::MelodicMutation, 0.85)
            .set_param(P::DisciplineMode, 1.0)
            .setup({
                let bp = bp.clone();
                move |plugin, _| {
                    // Preserve live host param override (TotalPaskovich) across blueprint load
                    plugin
                        .params()
                        .load_blueprint_and_compile(bp, Vec::new(), false)
                        .unwrap();
                }
            })
            .run()
    });
    assert_eq!(
        groove_ir::DisciplineMode::from(res_raw.plugin.params().discipline_mode.value()),
        groove_ir::DisciplineMode::TotalPaskovich
    );
    let recipe_after = res_raw
        .plugin
        .params()
        .apply_params_to_recipe(&bp.generation_recipe);
    assert_eq!(
        recipe_after.discipline_mode,
        groove_ir::DisciplineMode::TotalPaskovich
    );

    let saved = truce::core::state::snapshot_plugin(&res_raw.plugin);
    let restored = assert_realtime_clean(|| {
        driver!(Plugin)
            .sample_rate(48_000.0)
            .block_size(512)
            .bpm(124.0)
            .playing(true)
            .duration(Duration::from_secs(4))
            .capture_audio(false)
            .capture_output_events(true)
            .state_blob(saved)
            .run()
    });
    assert_eq!(
        groove_ir::DisciplineMode::from(restored.plugin.params().discipline_mode.value()),
        groove_ir::DisciplineMode::TotalPaskovich
    );
    let sig_a = event_signature(&res_raw.output_events);
    let sig_b = event_signature(&restored.output_events);
    assert!(!sig_a.is_empty());
    assert_ne!(
        sig_cons, sig_a,
        "Conservatory and TotalPaskovich must emit different MIDI streams under high divergence/mutation"
    );
    assert_eq!(
        sig_a, sig_b,
        "DisciplineMode = TotalPaskovich must persist identically across state save/reload"
    );
}
