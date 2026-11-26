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
        s.ends_with("Library/Caches/io.local.paskovich/drag"),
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

#[cfg(target_os = "macos")]
mod appkit_pasteboard_tests {
    use std::fs;
    use std::path::Path;

    use groove_macos_drag::{DragError, begin_midi_file_drag, extract_audio_path_from_pasteboard};
    use objc2::runtime::ProtocolObject;
    use objc2_app_kit::{NSPasteboard, NSPasteboardWriting};
    use objc2_foundation::{NSArray, NSString, NSURL};

    fn make_file_url_array(paths: &[&Path]) -> objc2::rc::Retained<NSArray<ProtocolObject<dyn NSPasteboardWriting>>> {
        let urls: Vec<_> = paths
            .iter()
            .map(|path| NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy())))
            .collect();
        let refs: Vec<&ProtocolObject<dyn NSPasteboardWriting>> = urls
            .iter()
            .map(|url| ProtocolObject::from_ref(&**url))
            .collect();
        NSArray::from_slice(&refs)
    }

    #[test]
    fn appkit_pasteboard_file_url_extraction_and_drag_error_checks() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "paskovich_appkit_pb_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("create temp dir");

        let txt_path = tmp_dir.join("notes.txt");
        let wav_path = tmp_dir.join("groove.wav");
        let aiff_path = tmp_dir.join("stem.aiff");
        let missing_mid = tmp_dir.join("does_not_exist.mid");
        fs::write(&txt_path, b"not audio").expect("write txt");
        fs::write(&wav_path, b"RIFF0000WAVE").expect("write wav");
        fs::write(&aiff_path, b"FORM0000AIFF").expect("write aiff");

        let pasteboard = NSPasteboard::pasteboardWithUniqueName();

        // 1. Single supported `.wav` file URL extracts properly.
        pasteboard.clearContents();
        let single_wav = make_file_url_array(&[&wav_path]);
        assert!(pasteboard.writeObjects(&single_wav));
        let extracted_wav =
            extract_audio_path_from_pasteboard(&pasteboard).expect("extract single wav URL");
        assert_eq!(
            fs::canonicalize(&extracted_wav).unwrap_or(extracted_wav),
            fs::canonicalize(&wav_path).unwrap_or_else(|_| wav_path.clone())
        );

        // 2. Multi-item pasteboard skips `.txt` and selects `.aiff`.
        pasteboard.clearContents();
        let multi_items = make_file_url_array(&[&txt_path, &aiff_path]);
        assert!(pasteboard.writeObjects(&multi_items));
        let extracted_aiff = extract_audio_path_from_pasteboard(&pasteboard)
            .expect("extract supported aiff after skipping txt");
        assert_eq!(
            fs::canonicalize(&extracted_aiff).unwrap_or(extracted_aiff),
            fs::canonicalize(&aiff_path).unwrap_or_else(|_| aiff_path.clone())
        );

        // 3. Unsupported-only pasteboard rejects cleanly.
        pasteboard.clearContents();
        let unsupported_only = make_file_url_array(&[&txt_path]);
        assert!(pasteboard.writeObjects(&unsupported_only));
        assert_eq!(extract_audio_path_from_pasteboard(&pasteboard), None);

        // 4. Drag error checks without touching live NSView or system pasteboard.
        assert!(matches!(
            begin_midi_file_drag(std::ptr::null_mut(), &wav_path),
            Err(DragError::NoTargetView | DragError::NotMainThread)
        ));
        assert!(matches!(
            begin_midi_file_drag(std::ptr::null_mut(), &missing_mid),
            Err(DragError::MissingMidiFile(_)
                | DragError::NoTargetView
                | DragError::NotMainThread)
        ));

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
