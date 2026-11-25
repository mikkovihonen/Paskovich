use std::path::PathBuf;

use groove_ir::{PersistedPluginState, SongBlueprint, TempoMode, decode_gbir, encode_gbir};
use groove_midi::{ExportScope, export_smf_bytes, smf_sha256, validate_smf_bytes};
use groove_synth::compile_arrangement;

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
