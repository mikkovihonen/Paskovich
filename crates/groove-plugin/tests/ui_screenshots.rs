use std::fs;

use groove_ir::SongBlueprint;
use groove_midi::DEFAULT_VIRTUAL_PORT_NAME;
use groove_plugin::editor::{
    coremidi_status_error, format_analysis_error, knob_dynamic_sublabel, knob_tooltip,
    maestro_stage_message, resolve_status_line,
};
use groove_plugin::{GrooveParamsParamId as P, Plugin};
use truce::core::PluginRuntime as _;
use truce::prelude::*;
use truce_test::{assert_editor_lifecycle, assert_has_editor, screenshot};

fn golden_blueprint() -> SongBlueprint {
    const JSON: &str = include_str!("../../../tests/fixtures/golden_blueprint.json");
    SongBlueprint::from_json_str(JSON).expect("golden_blueprint.json valid")
}

#[test]
fn ui_workflow_profile_switch_track_routing_and_pasko_json_roundtrip() {
    let mut plugin = Plugin::create();
    plugin.init();
    let params = plugin.params();

    params
        .load_blueprint_and_compile(golden_blueprint(), Vec::new(), true)
        .expect("load golden blueprint");

    // 1. Apply GM Standard then back to Roland MC-707 profile.
    params
        .apply_hardware_profile("gm_standard_16ch")
        .expect("switch to gm profile");
    assert_eq!(params.target_track_count.value_i32(), 8);
    params
        .apply_hardware_profile("roland_mc707_8ch")
        .expect("switch back to mc707 profile");

    // 2. Edit Track 0 mute & MIDI channel -> Solo Track 1.
    params
        .edit_track_route(0, 10, |r| {
            r.muted = true;
            r.midi_channel = 11;
        })
        .expect("edit track 0");
    let arr1 = params.latest_arrangement().expect("arrangement present");
    assert!(arr1.tracks[0].muted);
    assert_eq!(arr1.tracks[0].midi_channel, 11);

    params
        .edit_track_route(1, 1, |r| r.solo = true)
        .expect("solo track 1");
    let arr2 = params.latest_arrangement().expect("arrangement present");
    assert!(arr2.tracks[0].muted);
    assert!(!arr2.tracks[1].muted);

    // 3. `.pasko.json` Save & Load roundtrip preserves structure cleanly.
    let tmp_pasko =
        std::env::temp_dir().join(format!("paskovich-ui-test-{}.pasko.json", std::process::id()));
    params
        .save_blueprint_json(&tmp_pasko)
        .expect("save .pasko.json");

    let mut plugin2 = Plugin::create();
    plugin2.init();
    plugin2
        .params()
        .load_blueprint_json(&tmp_pasko)
        .expect("load .pasko.json");
    let reloaded = plugin2.params().latest_arrangement().unwrap();
    assert_eq!(reloaded.tracks.len(), arr2.tracks.len());
    assert!(!reloaded.tracks[1].muted, "soloed track 1 must stay unmuted after .pasko.json reload");
    if reloaded.tracks.len() > 2 {
        assert!(reloaded.tracks[2].muted, "solo=true on track 1 must mute non-solo track 2 after .pasko.json reload");
    }

    let _ = fs::remove_file(&tmp_pasko);
}

#[test]
fn paskovich_brand_stage_copy_and_error_mapping() {
    assert_eq!(DEFAULT_VIRTUAL_PORT_NAME, "Paskovich Out");
    assert_eq!(
        maestro_stage_message("verify_models", ""),
        "Inspecting your questionable source material..."
    );
    assert_eq!(
        maestro_stage_message("ingest", ""),
        "Inspecting your questionable source material..."
    );
    assert_eq!(
        maestro_stage_message("demix", ""),
        "Separating the wheat from your mixdown..."
    );
    assert_eq!(
        maestro_stage_message("drums", ""),
        "Isolating percussion before the Maestro loses patience..."
    );
    assert_eq!(
        maestro_stage_message("beats", ""),
        "Measuring how badly the drummer drifted..."
    );
    assert_eq!(
        maestro_stage_message("structure", ""),
        "Cataloguing movements and questionable drop decisions..."
    );
    assert_eq!(
        maestro_stage_message("features", ""),
        "Discarding your melodies. Keeping only the skeleton..."
    );
    assert_eq!(
        maestro_stage_message("complete", ""),
        "Applying superior Paskovich counterpoint..."
    );
}

#[test]
fn mrt2_and_neural_orchestra_stage_copy_mapping() {
    assert_eq!(
        maestro_stage_message("prepare", ""),
        "Preparing the orchestra for an ill-advised genre change..."
    );
    assert_eq!(
        maestro_stage_message("load_mrt2", ""),
        "Summoning reluctant session musicians from unified memory..."
    );
    assert_eq!(
        maestro_stage_message("render", ""),
        "Rendering 48 kHz hubris..."
    );
    assert_eq!(
        maestro_stage_message("encode", ""),
        "Mastering the damage to disk..."
    );
    assert_eq!(
        maestro_stage_message("download", ""),
        "Summoning the full MRT2 Base orchestra from HuggingFace..."
    );
    assert_eq!(
        maestro_stage_message("complete", "Reincarnation complete. Saved to song.wav."),
        "Reincarnation complete. Saved to song.wav."
    );
}

#[test]
fn paskovich_stage_fallback_and_error_mapping() {
    assert_eq!(
        maestro_stage_message("unknown_stage", "Custom fallback"),
        "Custom fallback"
    );
    assert_eq!(
        maestro_stage_message("unknown_stage", ""),
        "Inspecting your questionable source material..."
    );
    assert_eq!(
        format_analysis_error("ffmpeg ingest failed: Invalid data found"),
        "Even Paskovich has standards. Submit valid WAV, FLAC, AIFF, or MP3."
    );
    assert_eq!(
        format_analysis_error("SILENT_AUDIO: decoded audio contains no audible signal"),
        "Silence cannot be improved upon. Provide actual noise."
    );
    assert_eq!(
        format_analysis_error("worker process terminated unexpectedly"),
        "The Maestro walked out of the rehearsal hall. Try again."
    );
    assert_eq!(
        coremidi_status_error("coremidi-unavailable"),
        Some("No instrument is listening. The Maestro refuses to perform for an empty room.")
    );
    assert_eq!(
        coremidi_status_error("coremidi-virtual-error"),
        Some("No instrument is listening. The Maestro refuses to perform for an empty room.")
    );
    assert_eq!(coremidi_status_error("Paskovich Out"), None);
}

#[test]
fn paskovich_knob_tooltips_and_status_lines() {

    assert_eq!(knob_tooltip(P::GrooveFidelity), "How tightly you cling to the beat while everything else falls apart.");
    assert_eq!(knob_tooltip(P::HarmonicDivergence), "Wrong chords, played with unwavering conviction.");
    assert_eq!(knob_tooltip(P::MelodicMutation), "Forgot the melody entirely; decided to improvise.");
    assert_eq!(
        knob_tooltip(P::DisciplineMode),
        "How tightly the Maestro suppresses jazz drift, microtiming slop, and pitch glitches."
    );

    assert_eq!(knob_dynamic_sublabel(P::GrooveFidelity, 0.10), "Quantized to Death");
    assert_eq!(knob_dynamic_sublabel(P::GrooveFidelity, 0.25), "Borrowed Swing");
    assert_eq!(knob_dynamic_sublabel(P::GrooveFidelity, 0.75), "Borrowed Swing");
    assert_eq!(knob_dynamic_sublabel(P::GrooveFidelity, 0.90), "Stolen Intact");

    assert_eq!(knob_dynamic_sublabel(P::HarmonicDivergence, 0.20), "Suspiciously Loyal");
    assert_eq!(knob_dynamic_sublabel(P::HarmonicDivergence, 0.50), "1998 Nokia Ringtone");
    assert_eq!(knob_dynamic_sublabel(P::HarmonicDivergence, 0.85), "Full Paskovich");

    assert_eq!(knob_dynamic_sublabel(P::MelodicMutation, 0.15), "Polite Sketch");
    assert_eq!(knob_dynamic_sublabel(P::MelodicMutation, 0.50), "Creative Misreading");
    assert_eq!(knob_dynamic_sublabel(P::MelodicMutation, 0.80), "Unrecognizable");

    assert_eq!(knob_dynamic_sublabel(P::DisciplineMode, 0.0), "Strict Theory & Tight Quantize");
    assert_eq!(knob_dynamic_sublabel(P::DisciplineMode, 0.5), "Light Extensions & Live Feel");
    assert_eq!(knob_dynamic_sublabel(P::DisciplineMode, 1.0), "Unfiltered Paskovich Mayhem");

    assert_eq!(
        resolve_status_line(false, None, "Paskovich Out", true),
        "The Maestro awaits. Drop an audio file to ruin, or open a saved score."
    );
    assert_eq!(
        resolve_status_line(true, Some(8), "Paskovich Out", true),
        "The damage is complete. Drag a movement or claim the full score."
    );
    assert_eq!(
        resolve_status_line(true, Some(1), "Paskovich Out", true),
        "Monophonic arrangement ready. Send PASKO to 16400."
    );
    assert_eq!(
        resolve_status_line(true, Some(4), "coremidi-unavailable", true),
        "No instrument is listening. The Maestro refuses to perform for an empty room."
    );
}

#[test]
fn editor_lifecycle_and_headless_screenshots_match_baselines() {
    assert_has_editor::<Plugin>();
    assert_editor_lifecycle::<Plugin>();

    screenshot!(Plugin, "screenshots/empty.png")
        .tolerance(128)
        .pixel_threshold(2)
        .run();
    screenshot!(Plugin, "screenshots/loaded_blueprint.png")
        .state_file("test_states/loaded_blueprint.pluginstate")
        .tolerance(128)
        .pixel_threshold(2)
        .run();
    screenshot!(Plugin, "screenshots/mc707_8track.png")
        .state_file("test_states/mc707_8track.pluginstate")
        .tolerance(128)
        .pixel_threshold(2)
        .run();
    screenshot!(Plugin, "screenshots/monophonic_1track.png")
        .state_file("test_states/monophonic_1track.pluginstate")
        .tolerance(128)
        .pixel_threshold(2)
        .run();
}
