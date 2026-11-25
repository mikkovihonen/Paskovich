use std::fs;

use groove_ir::SongBlueprint;
use groove_plugin::Plugin;
use truce::core::PluginRuntime as _;
use truce::prelude::*;
use truce_test::{assert_editor_lifecycle, assert_has_editor, screenshot};

fn golden_blueprint() -> SongBlueprint {
    const JSON: &str = include_str!("../../../tests/fixtures/golden_blueprint.json");
    SongBlueprint::from_json_str(JSON).expect("golden_blueprint.json valid")
}

#[test]
fn ui_workflow_profile_switch_track_routing_and_groove_json_roundtrip() {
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

    // 3. `.groove.json` Save & Load roundtrip preserves song structure cleanly.
    let tmp = std::env::temp_dir().join(format!("gb-ui-test-{}.groove.json", std::process::id()));
    params.save_blueprint_json(&tmp).expect("save .groove.json");
    let mut plugin2 = Plugin::create();
    plugin2.init();
    plugin2
        .params()
        .load_blueprint_json(&tmp)
        .expect("load .groove.json");
    assert_eq!(
        plugin2.params().latest_arrangement().unwrap().tracks.len(),
        arr2.tracks.len()
    );
    let _ = fs::remove_file(&tmp);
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
}
