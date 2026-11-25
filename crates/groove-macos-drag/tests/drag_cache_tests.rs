use std::fs;
use std::path::Path;

use groove_ir::{DrumLayout, SongBlueprint};
use groove_midi::{ExportScope, smf_sha256, validate_smf_bytes};
use groove_synth::compile_arrangement;
use groove_macos_drag::{
    drag_cache_dir, is_outbound_drag_active, is_supported_audio_path, materialize_drag_midi_in_dir,
    scope_filename_tag, set_outbound_drag_active_for_test, should_accept_dropped_audio_path,
};

fn golden_blueprint() -> SongBlueprint {
    const JSON: &str = include_str!("../../../tests/fixtures/golden_blueprint.json");
    SongBlueprint::from_json_str(JSON).expect("golden_blueprint.json valid")
}

#[test]
fn drag_cache_path_uses_macos_caches_and_materializes_valid_smf_files() {
    let dir = drag_cache_dir();
    let s = dir.to_string_lossy();
    assert!(
        s.ends_with("Library/Caches/io.local.grooveblueprint/drag"),
        "unexpected drag cache dir: {s}"
    );

    let mut bp = golden_blueprint();
    bp.generation_recipe.drum_layout = DrumLayout::ConsolidatedMc707;
    let arr = compile_arrangement(&bp, &[]).expect("compile golden arrangement");
    let recipe_hash = bp.generation_recipe.deterministic_hash().unwrap();

    let tmp_dir = std::env::temp_dir().join(format!("gb-drag-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);

    let full_path =
        materialize_drag_midi_in_dir(&tmp_dir, &arr, &recipe_hash, &ExportScope::FullSong)
            .expect("materialize full song");
    assert!(full_path.is_file());
    let full_bytes = fs::read(&full_path).unwrap();
    validate_smf_bytes(&full_bytes).expect("materialized full SMF must validate");

    let track_path = materialize_drag_midi_in_dir(
        &tmp_dir,
        &arr,
        &recipe_hash,
        &ExportScope::SingleTrack { track_index: 0 },
    )
    .expect("materialize single track");
    assert!(track_path.is_file());
    assert_eq!(scope_filename_tag(&ExportScope::FullSong), "full");
    assert_eq!(
        scope_filename_tag(&ExportScope::SingleTrack { track_index: 0 }),
        "track_01"
    );

    let section_path = materialize_drag_midi_in_dir(
        &tmp_dir,
        &arr,
        &recipe_hash,
        &ExportScope::SectionClip {
            section_id: "drop_1".to_string(),
            track_index: Some(0),
        },
    )
    .expect("materialize section clip");
    assert!(section_path.is_file());
    let sec_bytes = fs::read(&section_path).unwrap();
    validate_smf_bytes(&sec_bytes).expect("materialized section clip SMF must validate");

    // Repeated materialization produces byte-identical files.
    let full_path_2 =
        materialize_drag_midi_in_dir(&tmp_dir, &arr, &recipe_hash, &ExportScope::FullSong)
            .expect("re-materialize full song");
    assert_eq!(
        smf_sha256(&full_bytes),
        smf_sha256(&fs::read(&full_path_2).unwrap())
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn self_drop_suppression_blocks_audio_drop_while_outbound_midi_drag_active() {
    let wav = Path::new("/tmp/test_song.wav");
    let mid = Path::new("/tmp/test_clip.mid");
    assert!(is_supported_audio_path(wav));
    assert!(!is_supported_audio_path(mid));

    set_outbound_drag_active_for_test(false);
    assert!(!is_outbound_drag_active());
    assert!(should_accept_dropped_audio_path(wav));

    set_outbound_drag_active_for_test(true);
    assert!(is_outbound_drag_active());
    assert!(
        !should_accept_dropped_audio_path(wav),
        "must suppress audio drop handling on plugin NSView while outbound MIDI drag is active"
    );

    set_outbound_drag_active_for_test(false);
}
