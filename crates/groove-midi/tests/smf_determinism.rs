use std::path::PathBuf;

use groove_ir::{
    ArticulationMark, ChordEvent, ChordQuality, DirectionScope, DirectionTarget, DisciplineMode,
    DynamicContour, DynamicLevel, PedalMode, PersistedPluginState, RhythmicEvent, SCHEMA_VERSION,
    ScoreDirection, SimpliceMode, SongBlueprint, StemDomain, StemRole, SubdivisionKind, TempoMode,
    TempoPoint, decode_gbir, encode_gbir,
};
use groove_midi::{ExportScope, export_smf_bytes, smf_sha256, validate_smf_bytes};
use groove_synth::compile_arrangement;
use midly::{MidiMessage, Smf, TrackEventKind};

fn golden_blueprint() -> SongBlueprint {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("tests/fixtures/golden_blueprint.json");
    let json = std::fs::read_to_string(path).expect("read golden fixture");
    SongBlueprint::from_json_str(&json).expect("parse golden fixture")
}

#[test]
fn determinism_10_runs_and_gbir_reload_produce_identical_sha256() {
    let bp = golden_blueprint();
    let mut hashes = Vec::with_capacity(10);
    let mut first_bytes = Vec::new();

    for run in 0..10 {
        let arr = compile_arrangement(&bp, &[]).expect("compile");
        let bytes = export_smf_bytes(&arr, &ExportScope::FullSong).expect("export SMF");
        let hash = smf_sha256(&bytes);
        if run == 0 {
            first_bytes = bytes;
        } else {
            assert_eq!(bytes, first_bytes, "byte mismatch on run {run}");
        }
        hashes.push(hash);
    }

    for h in &hashes[1..] {
        assert_eq!(h, &hashes[0]);
    }

    // Round-trip through GBIR persisted DAW state blob and verify identical SMF digest
    let state = PersistedPluginState {
        recipe: bp.generation_recipe.clone(),
        blueprint: Some(bp),
        track_routing: Vec::new(),
    };
    let gbir = encode_gbir(&state).expect("encode gbir");
    let reloaded = decode_gbir(&gbir).expect("decode gbir");
    let reloaded_bp = reloaded.blueprint.expect("reloaded blueprint");
    let reloaded_arr = compile_arrangement(&reloaded_bp, &reloaded.track_routing).expect("recompile");
    let reloaded_bytes =
        export_smf_bytes(&reloaded_arr, &ExportScope::FullSong).expect("export reloaded SMF");
    assert_eq!(reloaded_bytes, first_bytes);
    assert_eq!(smf_sha256(&reloaded_bytes), hashes[0]);

    eprintln!("Phase 1 golden FullSong SMF SHA-256 (10 runs + GBIR reload): {}", hashes[0]);
}

#[test]
fn smf_full_song_single_track_and_section_clips_pass_validation() {
    let mut bp = golden_blueprint();
    bp.generation_recipe.tempo_mode = TempoMode::SourceTempoMap;
    bp.tempo_map[0].bpm = 123.5;
    bp.tempo_map[1].bpm = 125.2;

    let arr = compile_arrangement(&bp, &[]).expect("compile");

    // Full song
    let full_bytes = export_smf_bytes(&arr, &ExportScope::FullSong).expect("export full");
    let full_info = validate_smf_bytes(&full_bytes).expect("validate full SMF");
    assert_eq!(full_info.ppqn, 960);
    assert_eq!(full_info.track_count, arr.tracks.len() + 1);
    assert_eq!(full_info.tempo_event_count, 2);
    assert_eq!(full_info.marker_texts, vec!["Verse_1 [E:Mid]", "Drop_1 [E:Peak]"]);
    assert_eq!(full_info.note_on_count, full_info.note_off_count);
    assert!(full_info.note_on_count > 0);
    for name in &full_info.track_names {
        assert!(name.contains("[E:") && name.contains("| Peak@"), "bad name: {name}");
    }

    // Single track
    let single_bytes = export_smf_bytes(&arr, &ExportScope::SingleTrack { track_index: 1 })
        .expect("export single track");
    let single_info = validate_smf_bytes(&single_bytes).expect("validate single track SMF");
    assert_eq!(single_info.track_count, 2);
    assert!(single_info.track_names[0].starts_with("02_Bass"));
    assert_eq!(single_info.note_on_count, single_info.note_off_count);

    // Section clip
    let clip_bytes = export_smf_bytes(
        &arr,
        &ExportScope::SectionClip {
            section_id: "drop_1".to_string(),
            track_index: None,
        },
    )
    .expect("export drop clip");
    let clip_info = validate_smf_bytes(&clip_bytes).expect("validate drop clip SMF");
    assert_eq!(clip_info.marker_texts, vec!["Drop_1 [E:Peak]"]);
    assert_eq!(clip_info.note_on_count, clip_info.note_off_count);
    assert!(clip_info.note_on_count > 0);
}

#[test]
fn smf_exports_embed_direction_ccs_and_cue_texts_with_zero_pitch_overlaps() {
    let mut bp = golden_blueprint();
    let arr0 = compile_arrangement(&bp, &[]).expect("baseline");
    let bass_tr = arr0.tracks.iter().find(|t| t.role_label == "Bass").unwrap();
    let pad_tr = arr0
        .tracks
        .iter()
        .find(|t| t.role_label == "Harmony_Pad")
        .unwrap();

    bp.generation_recipe.directions = vec![
        ScoreDirection {
            id: "d_bass_porta".to_string(),
            target: DirectionTarget::Track {
                stem_ids: bass_tr.source_stem_ids.clone(),
                track_index: bass_tr.track_index,
            },
            scope: DirectionScope::WholeSong,
            enabled: true,
            articulation: Some(ArticulationMark::Portamento),
            dynamic_level: Some(DynamicLevel::Ff),
            dynamic_contour: None,
            sustain_pedal: None,
            timing_feel: None,
            metric_feel: None,
            octave_shift: None,
            voicing: None,
            presence: None,
            simplice: Some(SimpliceMode::TieRepeats),
        },
        ScoreDirection {
            id: "d_pad_ped".to_string(),
            target: DirectionTarget::Track {
                stem_ids: pad_tr.source_stem_ids.clone(),
                track_index: pad_tr.track_index,
            },
            scope: DirectionScope::Section {
                section_id: "verse_1".to_string(),
            },
            enabled: true,
            articulation: Some(ArticulationMark::Legato),
            dynamic_level: None,
            dynamic_contour: None,
            sustain_pedal: Some(PedalMode::ConPedale),
            timing_feel: None,
            metric_feel: None,
            octave_shift: None,
            voicing: None,
            presence: None,
            simplice: None,
        },
    ];

    let arr = compile_arrangement(&bp, &[]).expect("compile with directions");
    let full_bytes = export_smf_bytes(&arr, &ExportScope::FullSong).expect("export full");
    let info = validate_smf_bytes(&full_bytes).expect("valid SMF with directions");
    assert!(info.cc_count >= 4, "expected Energy + Pedal/Portamento CCs in SMF, got {}", info.cc_count);
    assert!(
        info.cue_texts.iter().any(|t| t.starts_with("Cue: ") && t.contains("Portamento")),
        "expected Cue text meta in SMF, got {:?}",
        info.cue_texts
    );

    let clip_bytes = export_smf_bytes(
        &arr,
        &ExportScope::SectionClip {
            section_id: "verse_1".to_string(),
            track_index: Some(pad_tr.track_index),
        },
    )
    .expect("export verse pad clip");
    let clip_info = validate_smf_bytes(&clip_bytes).expect("valid pad clip");
    assert!(clip_info.cue_texts.iter().any(|t| t.contains("Legato") && t.contains("Pedal")));
}

fn build_pitch_bend_crescendo_bp() -> (SongBlueprint, u8) {
    let mut bp = golden_blueprint();
    let tonal_id = {
        let tonal = bp
            .stems
            .iter_mut()
            .find(|s| s.domain == StemDomain::Tonal && !s.events.is_empty())
            .expect("golden blueprint has tonal stem");
        tonal.role = StemRole::LeadMelody;
        tonal.events.truncate(2);
        tonal.events[0] = RhythmicEvent {
            bar: 1,
            beat_pos: 1.0,
            tick_in_bar: 0,
            subdivision_hint: SubdivisionKind::Sixteenth,
            microtiming_ratio: 0.0,
            duration_beats: 1.5,
            velocity: 108,
            accent_weight: 0.9,
            voice_index: 0,
            pitch_bend_cents: -50,
            confidence: 0.95,
            contour_step: Some(0),
            pitch_register_norm: Some(0.55),
            poly_group_id: Some(0),
        };
        if tonal.events.len() > 1 {
            tonal.events[1].bar = 1;
            tonal.events[1].beat_pos = 3.0;
            tonal.events[1].tick_in_bar = 1920;
            tonal.events[1].pitch_bend_cents = 0;
        }
        tonal.id.clone()
    };

    bp.tempo_map.truncate(1);
    bp.tempo_map[0] = TempoPoint {
        bar: 1,
        beat: 1.0,
        time_sec: 0.0,
        bpm: 120.0,
        time_sig: [4, 4],
    };
    bp.harmonic_grid.retain(|c| c.bar == 1);
    if bp.harmonic_grid.is_empty() {
        bp.harmonic_grid.push(ChordEvent {
            bar: 1,
            beat: 1.0,
            duration_beats: 4.0,
            degree: 1,
            accidental: 0,
            quality: ChordQuality::Maj,
            bass_degree: None,
            bass_accidental: 0,
            confidence: 0.95,
            tension: 0.25,
        });
    }
    bp.source_meta.duration_sec = 2.0;
    bp.source_meta.median_bpm = 120.0;
    bp.sections.truncate(1);
    bp.sections[0].id = "verse_1".to_string();
    bp.sections[0].start_bar = 1;
    bp.sections[0].end_bar = 2;
    bp.schema_version = SCHEMA_VERSION.to_string();
    bp.generation_recipe.directions = vec![ScoreDirection {
        id: "d_cresc".to_string(),
        target: DirectionTarget::Track {
            stem_ids: vec![tonal_id],
            track_index: 0,
        },
        scope: DirectionScope::Section {
            section_id: "verse_1".to_string(),
        },
        enabled: true,
        articulation: Some(ArticulationMark::Portamento),
        dynamic_level: None,
        dynamic_contour: Some(DynamicContour::Crescendo),
        sustain_pedal: Some(PedalMode::ConPedale),
        timing_feel: None,
        metric_feel: None,
        octave_shift: None,
        voicing: None,
        presence: None,
        simplice: None,
    }];

    let probe = compile_arrangement(&bp, &[]).expect("probe compile");
    let lead_track_idx = probe
        .tracks
        .iter()
        .find(|t| t.role_label == "Lead_Melody")
        .expect("Lead_Melody track")
        .track_index;
    if let DirectionTarget::Track { track_index, .. } = &mut bp.generation_recipe.directions[0].target {
        *track_index = lead_track_idx;
    }
    (bp, lead_track_idx)
}

#[test]
fn smf_export_encodes_pitch_bends_cc11_and_clip_tail_resets() {
    let (bp, lead_track_idx) = build_pitch_bend_crescendo_bp();
    let arr = compile_arrangement(&bp, &[]).expect("compile with pitch bends + cc11");
    let full_bytes = export_smf_bytes(&arr, &ExportScope::FullSong).expect("export full");
    let _ = validate_smf_bytes(&full_bytes).expect("valid SMF");

    let smf = Smf::parse(&full_bytes).expect("parse SMF");
    let mut pb_values = Vec::new();
    let mut cc11_values = Vec::new();
    let mut cc64_values = Vec::new();
    let mut cc65_values = Vec::new();
    for tr in smf.tracks.iter().skip(1) {
        for ev in tr {
            if let TrackEventKind::Midi { message, .. } = ev.kind {
                match message {
                    MidiMessage::PitchBend { bend } => pb_values.push(bend.0.as_int()),
                    MidiMessage::Controller { controller, value } => match controller.as_int() {
                        11 => cc11_values.push(value.as_int()),
                        64 => cc64_values.push(value.as_int()),
                        65 => cc65_values.push(value.as_int()),
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
    }

    assert!(
        pb_values.iter().any(|&v| v < 8192) && pb_values.last().copied() == Some(8192),
        "SMF must encode non-center PitchBend followed by 8192 reset, got {pb_values:?}"
    );
    assert!(
        cc11_values.len() >= 4 && cc11_values.last().copied() == Some(127),
        "SMF must encode CC11 crescendo curve ending with 127 reset, got {cc11_values:?}"
    );
    assert_eq!(cc64_values.last().copied(), Some(0));
    assert_eq!(cc65_values.last().copied(), Some(0));

    let clip_bytes = export_smf_bytes(
        &arr,
        &ExportScope::SectionClip {
            section_id: "verse_1".to_string(),
            track_index: Some(lead_track_idx),
        },
    )
    .expect("export section clip");
    let _ = validate_smf_bytes(&clip_bytes).expect("valid section clip");
}

#[test]
fn smf_determinism_and_gbir_reload_across_all_discipline_modes() {
    let mut digests = Vec::new();
    for mode in [
        DisciplineMode::Conservatory,
        DisciplineMode::SlightlyPaskovich,
        DisciplineMode::TotalPaskovich,
    ] {
        let mut bp = golden_blueprint();
        bp.generation_recipe.harmonic_divergence = 0.65;
        bp.generation_recipe.melodic_mutation = 0.70;
        bp.generation_recipe.discipline_mode = mode;

        let arr1 = compile_arrangement(&bp, &[]).expect("compile 1");
        let arr2 = compile_arrangement(&bp, &[]).expect("compile 2");
        let bytes1 = export_smf_bytes(&arr1, &ExportScope::FullSong).expect("smf 1");
        let bytes2 = export_smf_bytes(&arr2, &ExportScope::FullSong).expect("smf 2");
        assert_eq!(bytes1, bytes2);

        let state = PersistedPluginState {
            recipe: bp.generation_recipe.clone(),
            blueprint: Some(bp),
            track_routing: Vec::new(),
        };
        let blob = encode_gbir(&state).expect("encode gbir");
        let restored = decode_gbir(&blob).expect("decode gbir");
        let restored_bp = restored.blueprint.expect("bp");
        assert_eq!(restored_bp.generation_recipe.discipline_mode, mode);
        let arr3 = compile_arrangement(&restored_bp, &[]).expect("compile restored");
        let bytes3 = export_smf_bytes(&arr3, &ExportScope::FullSong).expect("smf restored");
        assert_eq!(bytes1, bytes3);
        digests.push(smf_sha256(&bytes1));
    }
    let uniq: std::collections::BTreeSet<String> = digests.into_iter().collect();
    assert_eq!(uniq.len(), 3, "each DisciplineMode must emit distinct deterministic SMF bytes");
}
