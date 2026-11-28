use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use egui::Pos2;
use groove_ir::{
    ArticulationMark, ChordEvent, ChordQuality, DirectionScope, DirectionTarget, DisciplineMode,
    DrumLayout, EnergyTier, GenerationRecipe, PitchClass, PrngAlgo, RhythmicEvent, SCHEMA_VERSION,
    ScaleKind, Section, SectionLabel, SimpliceMode, SongBlueprint, SourceMeta, Stem, StemRole,
    TempoMode, TempoPoint, VoicingStyle,
};
use groove_midi::{ExportScope, export_smf_bytes, validate_smf_bytes};
use groove_plugin::editor::{DialogHooks, GrooveUi, concert_hall_noir_visuals};
use groove_plugin::{GrooveParams, OutputModeParam, Plugin};
use truce::core::PluginRuntime as _;
use truce::core::editor::{ClosureBridge, PluginContext};
use truce::core::state::snapshot_plugin;
use truce::prelude::*;
use truce_test::driver;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("paskovich_ui_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn golden_blueprint() -> SongBlueprint {
    const JSON: &str = include_str!("../../../tests/fixtures/golden_blueprint.json");
    SongBlueprint::from_json_str(JSON).expect("golden_blueprint.json valid")
}

struct TestHostHarness {
    ctx: egui::Context,
    plugin_ctx: PluginContext<GrooveParams>,
    ui: GrooveUi,
    automated_ids: Arc<Mutex<Vec<(u32, f64)>>>,
    last_shapes: Vec<egui::epaint::ClippedShape>,
    viewport_size: egui::Vec2,
    time_sec: f64,
}

impl TestHostHarness {
    fn new(params: Arc<GrooveParams>, dialogs: DialogHooks) -> Self {
        let ctx = egui::Context::default();
        ctx.set_visuals(concert_hall_noir_visuals());

        let automated_ids = Arc::new(Mutex::new(Vec::new()));
        let p_set = Arc::clone(&params);
        let log_set = Arc::clone(&automated_ids);
        let p_get = Arc::clone(&params);
        let p_plain = Arc::clone(&params);
        let p_fmt = Arc::clone(&params);

        let bridge: Arc<dyn truce::core::editor::EditorBridge> = Arc::new(ClosureBridge {
            begin_edit: Box::new(|_| {}),
            set_param: Box::new(move |id, norm| {
                p_set.set_normalized(id, norm);
                if let Ok(mut guard) = log_set.lock() {
                    guard.push((id, norm));
                }
            }),
            end_edit: Box::new(|_| {}),
            request_resize: Box::new(|_, _| true),
            get_param: Box::new(move |id| p_get.get_normalized(id).unwrap_or(0.0)),
            get_param_plain: Box::new(move |id| p_plain.get_plain(id).unwrap_or(0.0)),
            format_param: Box::new(move |id| {
                let plain = p_fmt.get_plain(id).unwrap_or(0.0);
                p_fmt.format_value(id, plain).unwrap_or_default()
            }),
            get_meter: Box::new(|_| 0.0),
            get_state: Box::new(Vec::new),
            set_state: Box::new(|_| {}),
            transport: Box::new(|| None),
        });

        let plugin_ctx = PluginContext::new(bridge, params);
        let mut harness = Self {
            ctx,
            plugin_ctx,
            ui: GrooveUi::new_for_test(dialogs),
            automated_ids,
            last_shapes: Vec::new(),
            viewport_size: egui::vec2(1040.0, 680.0),
            time_sec: 0.0,
        };
        harness.step(Vec::new());
        harness
    }

    fn set_viewport(&mut self, w: f32, h: f32) {
        self.viewport_size = egui::vec2(w, h);
        self.step(Vec::new());
    }

    fn step(&mut self, events: Vec<egui::Event>) {
        self.time_sec += 1.0 / 60.0;
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, self.viewport_size)),
            time: Some(self.time_sec),
            focused: true,
            events,
            ..Default::default()
        };
        let output = self.ctx.run_ui(raw_input, |ui| {
            use truce_egui::EditorUi as _;
            self.ui.ui(ui, &self.plugin_ctx);
        });
        self.last_shapes = output.shapes;
    }

    fn text_rects(&self, exact_or_prefix: &str, exact: bool) -> Vec<egui::Rect> {
        let mut out = Vec::new();
        collect_text_rects(&self.last_shapes, exact_or_prefix, exact, &mut out);
        out.sort_by(|a, b| a.min.y.total_cmp(&b.min.y).then_with(|| a.min.x.total_cmp(&b.min.x)));
        out
    }

    fn text_centers(&self, exact_or_prefix: &str, exact: bool) -> Vec<Pos2> {
        self.text_rects(exact_or_prefix, exact)
            .into_iter()
            .map(|r| r.center())
            .collect()
    }

    fn click_pos(&mut self, pos: Pos2) {
        self.step(vec![egui::Event::PointerMoved(pos)]);
        self.step(vec![egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }]);
        self.step(vec![egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }]);
        self.step(Vec::new());
    }

    fn click_text_nth(&mut self, label: &str, exact: bool, idx: usize) {
        let hits = self.text_centers(label, exact);
        assert!(
            idx < hits.len(),
            "missing rendered UI text `{label}` (exact={exact}, idx={idx}, found={})",
            hits.len()
        );
        self.click_pos(hits[idx]);
    }

    fn right_click_pos(&mut self, pos: Pos2) {
        self.step(vec![egui::Event::PointerMoved(pos)]);
        self.step(vec![egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Secondary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }]);
        self.step(vec![egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Secondary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }]);
        self.step(Vec::new());
    }

    fn wheel_at(&mut self, pos: Pos2, delta: egui::Vec2, modifiers: egui::Modifiers) {
        self.step(vec![egui::Event::PointerMoved(pos)]);
        self.step(vec![egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta,
            modifiers,
            phase: egui::TouchPhase::Move,
        }]);
        self.step(Vec::new());
    }

    fn drag_pos(&mut self, from: Pos2, to: Pos2) {
        self.step(vec![egui::Event::PointerMoved(from)]);
        self.step(vec![egui::Event::PointerButton {
            pos: from,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }]);
        let mid = from.lerp(to, 0.5);
        self.step(vec![egui::Event::PointerMoved(mid)]);
        self.step(vec![egui::Event::PointerMoved(to)]);
        self.step(vec![egui::Event::PointerButton {
            pos: to,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }]);
        self.step(Vec::new());
    }
}

fn scan_shape(
    shape: &egui::epaint::Shape,
    clip: egui::Rect,
    needle: &str,
    exact: bool,
    out: &mut Vec<egui::Rect>,
) {
    match shape {
        egui::epaint::Shape::Text(ts) => {
            let txt = ts.galley.text();
            let matched = if exact {
                txt == needle
            } else {
                txt.contains(needle)
            };
            let rect = egui::Rect::from_min_size(ts.pos, ts.galley.size());
            if matched && clip.intersects(rect) {
                out.push(rect);
            }
        }
        egui::epaint::Shape::Vec(children) => {
            for ch in children {
                scan_shape(ch, clip, needle, exact, out);
            }
        }
        _ => {}
    }
}

fn collect_text_rects(
    shapes: &[egui::epaint::ClippedShape],
    needle: &str,
    exact: bool,
    out: &mut Vec<egui::Rect>,
) {
    for cs in shapes {
        scan_shape(&cs.shape, cs.clip_rect, needle, exact, out);
    }
}

#[test]
fn open_score_button_loads_valid_pasko_json_and_rejects_invalid_json() {
    let tmp = temp_test_dir("open_score");
    let bad_path = tmp.join("broken.pasko.json");
    let valid_path = tmp.join("valid.pasko.json");
    let archived_path = tmp.join("archived.pasko.json");
    fs::write(&bad_path, "{ not valid json").expect("write bad json");

    let mut bp = golden_blueprint();
    bp.generation_recipe.hardware_profile = "custom".to_string();
    bp.generation_recipe.target_track_count = 6;
    bp.generation_recipe.track_overrides = vec![groove_ir::TrackOverride {
        track_index: 0,
        midi_channel: 12,
        muted: false,
        solo: false,
        custom_label: Some("CustomDrums".to_string()),
    }];
    fs::write(
        &valid_path,
        bp.to_json_string_pretty().expect("serialize blueprint"),
    )
    .expect("write valid pasko");

    let score_queue = Arc::new(Mutex::new(vec![Some(bad_path), Some(valid_path)]));
    let q_clone = Arc::clone(&score_queue);
    let save_target = archived_path.clone();

    let params = Plugin::create().params_arc();
    let mut h = TestHostHarness::new(
        Arc::clone(&params),
        DialogHooks::from_sync(
            || None,
            move || {
                let mut g = q_clone.lock().expect("lock queue");
                if g.is_empty() { None } else { g.remove(0) }
            },
            move || Some(save_target.clone()),
        ),
    );

    // 1. Clicking Open Score... with invalid JSON sets readable rejection banner cleanly.
    h.click_text_nth("PASKOVICH", true, 0);
    h.click_text_nth("Open Score...", true, 0);
    assert!(
        h.ui.status_override()
            .is_some_and(|s| s.starts_with("Score rejected:")),
        "expected Score rejected banner, got {:?}",
        h.ui.status_override()
    );
    assert!(params.ui_snapshot().is_none());

    // 2. Clicking Open Score... with valid .pasko.json clears status, compiles custom routing, and syncs host params.
    h.click_text_nth("PASKOVICH", true, 0);
    h.click_text_nth("Open Score...", true, 0);
    assert_eq!(h.ui.status_override(), None);
    let snap = params
        .ui_snapshot()
        .expect("snapshot loaded via Open Score... menu item");
    assert_eq!(snap.recipe.hardware_profile, "custom");
    let arr = snap.arrangement.expect("compiled arrangement");
    assert_eq!(arr.tracks[0].midi_channel, 12);
    assert_eq!(arr.tracks[0].role_label, "CustomDrums");
    assert!(!h.automated_ids.lock().expect("lock auto").is_empty());

    // 3. Clicking Archive Score... writes roundtrip-valid .pasko.json back to disk.
    h.click_text_nth("PASKOVICH", true, 0);
    h.click_text_nth("Archive Score...", true, 0);
    assert!(archived_path.is_file());
    let reloaded =
        SongBlueprint::from_json_str(&fs::read_to_string(&archived_path).expect("read archive"))
            .expect("archived score valid");
    assert_eq!(reloaded.generation_recipe.hardware_profile, "custom");
    assert_eq!(reloaded.generation_recipe.track_overrides[0].midi_channel, 12);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn feed_the_maestro_button_rejects_bad_file_starts_and_cancels_analysis() {
    let tmp = temp_test_dir("feed_maestro");
    let bad_audio = tmp.join("bad.txt");
    fs::write(&bad_audio, b"not audio").expect("write bad audio");
    let real_wav = workspace_root().join("tests/fixtures/electronic_124bpm_loop.wav");
    assert!(real_wav.is_file());

    let audio_queue = Arc::new(Mutex::new(vec![Some(bad_audio), Some(real_wav)]));
    let q_clone = Arc::clone(&audio_queue);

    let params = Plugin::create().params_arc();
    let mut h = TestHostHarness::new(
        Arc::clone(&params),
        DialogHooks::from_sync(
            move || {
                let mut g = q_clone.lock().expect("lock queue");
                if g.is_empty() { None } else { g.remove(0) }
            },
            || None,
            || None,
        ),
    );

    // 1. Clicking Feed the Maestro... with unsupported extension shows Paskovich rejection copy.
    h.click_text_nth("PASKOVICH", true, 0);
    h.click_text_nth("Feed the Maestro...", true, 0);
    assert_eq!(
        h.ui.status_override(),
        Some("Even Paskovich has standards. Submit valid WAV, FLAC, AIFF, or MP3.")
    );
    assert!(!h.ui.is_analyzing());

    // 2. Clicking Feed the Maestro... with valid WAV spawns analyzer job & renders Cancel control.
    h.click_text_nth("PASKOVICH", true, 0);
    h.click_text_nth("Feed the Maestro...", true, 0);
    assert!(h.ui.is_analyzing(), "expected analyzer job running");
    h.set_viewport(620.0, 560.0);
    let min_bounds = egui::Rect::from_min_size(Pos2::ZERO, egui::vec2(620.0, 560.0));
    assert_rect_within_bounds(&h, "Cancel", true, min_bounds);
    assert_rect_within_bounds(&h, "Silence!", true, min_bounds);

    // 3. Clicking Cancel terminates the job cleanly and resets state.
    h.click_text_nth("Cancel", true, 0);
    let cancel_deadline = Instant::now() + Duration::from_secs(5);
    while h.ui.is_analyzing() {
        assert!(Instant::now() < cancel_deadline, "Cancel timed out");
        h.step(Vec::new());
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(
        h.ui.status_override(),
        Some("The Maestro walked out of the rehearsal hall. Try again.")
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn custom_routing_ensemble_dropdown_and_track_rack_controls_update_midi_and_persist() {
    let params = Plugin::create().params_arc();
    let mut h = TestHostHarness::new(Arc::clone(&params), DialogHooks::default());

    // 1. Custom Routing MUST work even before loading any blueprint or audio.
    assert_eq!(params.active_hardware_profile(), "gm_standard_16ch");
    h.click_text_nth("Ensemble", false, 0);
    assert!(!h.text_centers("Percussion Seating:", false).is_empty());
    h.click_text_nth("Ensemble:", false, 0);
    h.click_text_nth("Custom Routing", true, 0);
    assert_eq!(params.active_hardware_profile(), "custom");

    // Verify MIDI menu exposes MIDI Out, Signal Routing, and Conductor Clock submenus cleanly.
    h.click_text_nth("MIDI", false, 0);
    for sub in ["MIDI Out:", "Signal Routing:", "Conductor Clock:"] {
        assert!(
            !h.text_centers(sub, false).is_empty(),
            "expected `{sub}` submenu inside MIDI dropdown"
        );
    }

    // 2. Loading freshly analyzed audio must preserve pre-selected Custom ensemble profile.
    params
        .load_analyzed_blueprint(golden_blueprint())
        .expect("load analyzed blueprint");
    h.step(Vec::new());
    assert_eq!(params.active_hardware_profile(), "custom");
    h.click_text_nth("Ensemble", false, 0);
    assert!(!h.text_centers("Ensemble: Custom", true).is_empty());
    h.click_text_nth("Ensemble", false, 0);

    // 3. Edit Track 0 channel (Ch 10 -> Ch 11) directly through egui ComboBox click.
    assert_eq!(params.latest_arrangement().unwrap().tracks[0].midi_channel, 10);
    assert_eq!(params.latest_arrangement().unwrap().tracks[1].midi_channel, 1);
    h.click_text_nth("Ch 10", true, 0);
    h.click_text_nth("Ch 11", true, 0);
    let arr_after_ch = params.latest_arrangement().expect("arrangement after ch edit");
    assert_eq!(arr_after_ch.tracks[0].midi_channel, 11);
    assert_eq!(
        arr_after_ch.tracks[1].midi_channel, 1,
        "non-edited tracks must retain existing channels when custom routing is active"
    );

    // 4. Switch Ensemble to Roland MC-707 (ch 1 drums) then back to Custom Routing,
    //    then toggle Mute on Track 1 via Track Rack button click.
    h.click_text_nth("Ensemble", false, 0);
    h.click_text_nth("Ensemble: Custom", true, 0);
    h.click_text_nth("Roland MC-707 (8ch)", true, 0);
    assert_eq!(params.active_hardware_profile(), "roland_mc707_8ch");
    h.step(Vec::new());
    assert_eq!(params.latest_arrangement().unwrap().tracks[0].midi_channel, 1);

    // Switch to GM Standard (ch 10 drums) -> verifies GM Standard selection.
    h.click_text_nth("Ensemble", false, 0);
    h.click_text_nth("Ensemble: Roland MC-707 (8ch)", true, 0);
    h.click_text_nth("GM Standard (16ch)", true, 0);
    assert_eq!(params.active_hardware_profile(), "gm_standard_16ch");
    h.step(Vec::new());
    assert_eq!(params.latest_arrangement().unwrap().tracks[0].midi_channel, 10);

    // Re-pick Custom Routing & change Track 0 -> Ch 14, mute Track 1 -> verifies UI click path.
    h.click_text_nth("Ensemble", false, 0);
    h.click_text_nth("Ensemble: GM Standard (16ch)", true, 0);
    h.click_text_nth("Custom Routing", true, 0);
    assert_eq!(params.active_hardware_profile(), "custom");
    h.step(Vec::new());

    h.click_text_nth("Ch 10", true, 0);
    h.click_text_nth("Ch 14", true, 0);
    // Click Mute (`M`) on Track 1 (Bass)
    h.click_text_nth("M", true, 1);

    let custom_arr = params.latest_arrangement().expect("custom arrangement");
    assert_eq!(custom_arr.tracks[0].midi_channel, 14);
    assert!(!custom_arr.tracks[0].muted);
    assert!(custom_arr.tracks[1].muted);

    // 5. Verify Solo (`S`) button isolates Track 0 cleanly, then un-solo.
    h.click_text_nth("S", true, 0);
    let solo_arr = params.latest_arrangement().expect("solo arrangement");
    assert!(!solo_arr.tracks[0].muted);
    assert!(solo_arr.tracks[2].muted);
    h.click_text_nth("S", true, 0);

    // 6. Updating musical parameters preserves Custom Routing profile + overrides.
    params
        .update_recipe_and_recompile(|r, _| r.groove_fidelity = 0.72)
        .expect("recompile with custom routing intact");
    assert_custom_routing_smf_and_host_playback(&params);
}

fn assert_custom_routing_smf_and_host_playback(params: &GrooveParams) {
    let custom_snap = params.ui_snapshot().expect("snapshot");
    assert_eq!(custom_snap.recipe.hardware_profile, "custom");
    let final_arr = custom_snap.arrangement.expect("arrangement");
    assert_eq!(final_arr.tracks[0].midi_channel, 14);
    assert!(final_arr.tracks[1].muted);

    let full_smf = export_smf_bytes(&final_arr, &ExportScope::FullSong).expect("export smf");
    let _ = validate_smf_bytes(&full_smf).expect("validate smf");
    let mid_parsed = midly::Smf::parse(&full_smf).expect("parse smf");
    // Conductor track 0 + track 0 (Ch 14 -> zero-based 13) + muted track 1 (0 note events)
    let mut track0_channels = BTreeSet::new();
    for ev in &mid_parsed.tracks[1] {
        if let midly::TrackEventKind::Midi { channel, .. } = ev.kind {
            track0_channels.insert(channel.as_int());
        }
    }
    assert_eq!(track0_channels, BTreeSet::from([13u8]));
    let track1_notes = mid_parsed.tracks[2]
        .iter()
        .filter(|e| matches!(e.kind, midly::TrackEventKind::Midi { .. }))
        .count();
    assert_eq!(track1_notes, 0, "muted track must emit zero MIDI notes in SMF");

    // Verify DAW playback + GBIR snapshot save/restore preserves Custom Routing (0-based channel 13 for Ch 14).
    let mut host_plugin = Plugin::create();
    host_plugin.init();
    let p_state_src = host_plugin.params();
    p_state_src
        .load_blueprint_and_compile(golden_blueprint(), Vec::new(), true)
        .expect("init bp");
    p_state_src
        .edit_track_route(0, 1, |r| r.midi_channel = 14)
        .expect("route track 0 -> Ch 14");
    p_state_src
        .edit_track_route(1, 2, |r| r.muted = true)
        .expect("mute track 1");
    let blob = snapshot_plugin(&host_plugin);

    let live = driver!(Plugin)
        .sample_rate(48_000.0)
        .block_size(512)
        .bpm(124.0)
        .playing(true)
        .duration(Duration::from_secs(4))
        .capture_audio(false)
        .capture_output_events(true)
        .state_blob(blob)
        .set_param(groove_plugin::GrooveParamsParamId::OutputMode, 0.5)
        .run();

    let note_channels: BTreeMap<u8, usize> =
        live.output_events.iter().fold(BTreeMap::new(), |mut acc, ev| {
            if let EventBody::NoteOn { channel, .. } = ev.body {
                *acc.entry(channel).or_insert(0) += 1;
            }
            acc
        });
    assert!(
        note_channels.get(&13).copied().unwrap_or(0) > 0,
        "custom routed Ch 14 (0-based 13) must emit NoteOn events, got {note_channels:?}"
    );
    assert_eq!(
        note_channels.get(&1).copied().unwrap_or(0),
        0,
        "muted Track 1 (Ch 2 -> 0-based 1) must stay silent, got {note_channels:?}"
    );
    assert_eq!(live.plugin.params().active_hardware_profile(), "custom");
    assert_eq!(
        live.plugin.params().output_mode.value() as u8,
        OutputModeParam::HostOnly as u8
    );
}

#[test]
fn async_dialog_guard_blocks_duplicate_open_and_applies_completion_on_next_frame() {
    let tmp = temp_test_dir("async_dialog");
    let valid_path = tmp.join("async_valid.pasko.json");
    let mut bp = golden_blueprint();
    bp.generation_recipe.hardware_profile = "custom".to_string();
    bp.generation_recipe.track_overrides = vec![groove_ir::TrackOverride {
        track_index: 0,
        midi_channel: 11,
        muted: false,
        solo: false,
        custom_label: Some("AsyncRack".to_string()),
    }];
    fs::write(
        &valid_path,
        bp.to_json_string_pretty().expect("serialize bp"),
    )
    .expect("write bp");

    let open_calls = Arc::new(Mutex::new(0usize));
    let pending_cb: Arc<Mutex<Option<groove_plugin::editor::DialogCallback>>> =
        Arc::new(Mutex::new(None));
    let open_calls_hook = Arc::clone(&open_calls);
    let pending_cb_hook = Arc::clone(&pending_cb);

    let params = Plugin::create().params_arc();
    let mut h = TestHostHarness::new(
        Arc::clone(&params),
        DialogHooks {
            pick_audio: Box::new(|done| done(None)),
            pick_score: Box::new(move |done| {
                *open_calls_hook.lock().expect("lock calls") += 1;
                *pending_cb_hook.lock().expect("lock cb") = Some(done);
            }),
            save_score: Box::new(|done| done(None)),
            ..DialogHooks::default()
        },
    );

    // 1. First click starts dialog; second click while dialog is open must be ignored.
    h.click_text_nth("PASKOVICH", true, 0);
    h.click_text_nth("Open Score...", true, 0);
    h.click_text_nth("PASKOVICH", true, 0);
    h.click_text_nth("Open Score...", true, 0);
    assert_eq!(*open_calls.lock().expect("calls"), 1);
    assert!(params.ui_snapshot().is_none());

    // 2. Completing callback from outside on_frame applies on next frame and releases the guard.
    let cb = pending_cb
        .lock()
        .expect("lock cb")
        .take()
        .expect("pending callback");
    cb(Some(valid_path));
    h.step(Vec::new());
    let snap = params.ui_snapshot().expect("loaded async score");
    assert_eq!(snap.recipe.hardware_profile, "custom");
    assert_eq!(snap.arrangement.expect("arr").tracks[0].midi_channel, 11);

    // 3. Subsequent click works again once previous dialog completed.
    h.click_text_nth("PASKOVICH", true, 0);
    h.click_text_nth("Open Score...", true, 0);
    assert_eq!(*open_calls.lock().expect("calls"), 2);
    if let Some(cb2) = pending_cb.lock().expect("lock cb2").take() {
        cb2(None);
    }

    let _ = fs::remove_dir_all(&tmp);
}

fn stem_energy_section(
    id: &str,
    label: SectionLabel,
    start_bar: u32,
    end_bar: u32,
    energy_score: f64,
    stems: &[(&str, StemRole, f64, u8, u8)],
    scale: f64,
) -> Section {
    let per_stem_energy = stems
        .iter()
        .map(|(stem_id, _, e, _, _)| ((*stem_id).to_string(), e * scale))
        .collect();
    Section {
        id: id.to_string(),
        label,
        start_bar,
        end_bar,
        energy_score,
        energy_tier: EnergyTier::from_score(energy_score),
        per_stem_energy,
    }
}

fn twelve_stem_harmonic_grid() -> Vec<ChordEvent> {
    let specs = [
        (1, 8.0, 1, ChordQuality::Min7, 0.25),
        (3, 8.0, 5, ChordQuality::Dom7, 0.72),
        (5, 16.0, 6, ChordQuality::Maj7, 0.88),
        (9, 8.0, 1, ChordQuality::Min, 0.20),
    ];
    specs
        .into_iter()
        .map(|(bar, duration_beats, degree, quality, tension)| ChordEvent {
            bar,
            beat: 1.0,
            duration_beats,
            degree,
            accidental: 0,
            quality,
            bass_degree: None,
            bass_accidental: 0,
            confidence: 0.95,
            tension,
        })
        .collect()
}

fn build_test_stem(idx: usize, id: &str, role: StemRole, energy: f64, lo: u8, hi: u8) -> Stem {
    let beat_offset = f64::from(u8::try_from(idx % 4).unwrap_or(0)) * 0.5;
    let events = [1u32, 3, 5, 9]
        .into_iter()
        .map(|bar| {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let tick_in_bar = (beat_offset * 960.0).round() as u32;
            RhythmicEvent {
                bar,
                beat_pos: 1.0 + beat_offset,
                tick_in_bar,
                subdivision_hint: groove_ir::SubdivisionKind::Sixteenth,
                microtiming_ratio: 0.0,
                duration_beats: 0.5,
                velocity: 96,
                accent_weight: 0.7,
                voice_index: 0,
                pitch_bend_cents: 0,
                confidence: 0.95,
                contour_step: Some(1),
                pitch_register_norm: Some(0.5),
                poly_group_id: Some(0),
            }
        })
        .collect();
    Stem {
        id: id.to_string(),
        role,
        domain: role.expected_domain(),
        overall_energy: energy,
        energy_tier: EnergyTier::from_score(energy),
        peak_section_id: "drop_1".to_string(),
        register_midi_low: lo,
        register_midi_high: hi,
        robust_register_low: lo,
        robust_register_high: hi,
        swing_ratio: 0.5,
        instrument_tag: None,
        events,
    }
}

fn twelve_stem_blueprint() -> SongBlueprint {
    let roles = [
        ("kick_1", StemRole::DrumKick, 0.85, 36, 36),
        ("bass_1", StemRole::Bass, 0.78, 36, 55),
        ("keys_1", StemRole::HarmonyKeys, 0.64, 48, 74),
        ("pad_1", StemRole::HarmonyPad, 0.50, 48, 76),
        ("guitar_1", StemRole::HarmonyGuitar, 0.58, 50, 76),
        ("lead_1", StemRole::LeadMelody, 0.82, 60, 84),
        ("vocal_1", StemRole::VocalMelody, 0.70, 58, 82),
        ("other_1", StemRole::Other, 0.45, 52, 72),
        ("other_2", StemRole::Other, 0.44, 54, 74),
        ("other_3", StemRole::Other, 0.43, 55, 76),
        ("other_4", StemRole::Other, 0.42, 57, 78),
        ("other_5", StemRole::Other, 0.41, 59, 80),
    ];
    let sections = vec![
        stem_energy_section("verse_1", SectionLabel::Verse, 1, 3, 0.35, &roles, 0.4),
        stem_energy_section("pre_1", SectionLabel::PreChorus, 3, 5, 0.65, &roles, 0.7),
        stem_energy_section("drop_1", SectionLabel::Drop, 5, 9, 0.92, &roles, 1.0),
        stem_energy_section("outro_1", SectionLabel::Outro, 9, 11, 0.30, &roles, 0.35),
    ];
    let stems = roles
        .into_iter()
        .enumerate()
        .map(|(idx, (id, role, e, lo, hi))| build_test_stem(idx, id, role, e, lo, hi))
        .collect();

    SongBlueprint {
        schema_version: SCHEMA_VERSION.to_string(),
        source_meta: SourceMeta {
            filename: "twelve_stem_suite.wav".to_string(),
            sha256: "d".repeat(64),
            duration_sec: 20.0,
            sample_rate: 44_100,
            detected_key: PitchClass::FSharp,
            detected_scale: ScaleKind::Minor,
            median_bpm: 120.0,
            tempo_stability: 0.99,
            integrated_lufs: Some(-10.0),
        },
        tempo_map: vec![TempoPoint {
            bar: 1,
            beat: 1.0,
            time_sec: 0.0,
            bpm: 120.0,
            time_sig: [4, 4],
        }],
        sections,
        harmonic_grid: twelve_stem_harmonic_grid(),
        stems,
        generation_recipe: GenerationRecipe {
            prng_algo: PrngAlgo::ChaCha8,
            seed: 0x0012_1212,
            seed_slot: 0,
            target_track_count: 12,
            drum_layout: DrumLayout::ConsolidatedMc707,
            tempo_mode: TempoMode::HostSync,
            target_bpm: 120.0,
            target_key: PitchClass::FSharp,
            target_scale: ScaleKind::Minor,
            groove_fidelity: 0.90,
            harmonic_divergence: 0.50,
            melodic_mutation: 0.60,
            discipline_mode: DisciplineMode::Conservatory,
            hardware_profile: "custom".to_string(),
            custom_profile: None,
            track_overrides: Vec::new(),
            directions: Vec::new(),
        },
    }
}

fn assert_portamento_smf_track(arr: &groove_synth::CompiledArrangement, track_idx: usize) {
    let smf_bytes = export_smf_bytes(arr, &ExportScope::FullSong).expect("export full smf");
    let parsed = midly::Smf::parse(&smf_bytes).expect("parse full smf");
    let smf_track = &parsed.tracks[track_idx];
    let has_cc65 = smf_track.iter().any(|e| {
        matches!(
            e.kind,
            midly::TrackEventKind::Midi {
                message: midly::MidiMessage::Controller { controller, value },
                ..
            } if controller.as_int() == 65 && value.as_int() == 127
        )
    });
    assert!(has_cc65, "SMF track must emit CC 65=127 for Portamento");
    let has_dir_text = smf_track.iter().any(|e| match e.kind {
        midly::TrackEventKind::Meta(midly::MetaMessage::Text(txt)) => {
            String::from_utf8_lossy(txt).contains("Porta")
        }
        _ => false,
    });
    assert!(has_dir_text, "SMF track must embed Meta Text `Porta`");
}

#[test]
fn score_directions_roster_controls_modal_context_menu_smf_and_resize() {
    let tmp = temp_test_dir("score_dirs");
    let archived_path = tmp.join("directed_score.pasko.json");
    let archive_target = archived_path.clone();

    let params = Plugin::create().params_arc();
    params
        .load_analyzed_blueprint(golden_blueprint())
        .expect("load golden blueprint");

    let mut h = TestHostHarness::new(
        Arc::clone(&params),
        DialogHooks::from_sync(|| None, || None, move || Some(archive_target.clone())),
    );
    assert!(!h.text_centers("Score Cues...", true).is_empty());
    assert!(
        h.text_centers("Art: Auto", true).is_empty(),
        "roster rows must not render Art: Auto dropdown"
    );

    // 1. Whole-song articulation via Orchestra Roster `+ Cue` modal (track 1 = Bass -> Portamento).
    h.click_text_nth("+ Cue", true, 1);
    h.step(Vec::new());
    h.click_text_nth("Auto", true, 0);
    h.click_text_nth("Portamento", true, 0);
    h.click_text_nth("Apply Cue", true, 0);
    let snap = params.ui_snapshot().expect("snapshot after Portamento");
    assert_eq!(snap.recipe.directions.len(), 1);
    assert_eq!(
        snap.recipe.directions[0].target,
        DirectionTarget::Track {
            stem_ids: vec!["bass_1".to_string()],
            track_index: 1,
        }
    );
    assert_eq!(snap.recipe.directions[0].scope, DirectionScope::WholeSong);
    assert_eq!(
        snap.recipe.directions[0].articulation,
        Some(ArticulationMark::Portamento)
    );
    assert!(!h.text_centers("Score Cues (1)", true).is_empty());
    assert!(!h.text_centers("Cue (1)", true).is_empty());

    // Verify exported SMF embeds CC 65 (Portamento) + MetaMessage::Text direction cue on Bass track.
    let arr = snap.arrangement.expect("arrangement with portamento");
    assert_portamento_smf_track(&arr, 2);

    // 2. Right-click matrix clip `Lead_Melody (2)` in Drop_1 -> apply Simplice (Tie Repeats).
    let lead_clip_pos = h.text_centers("Lead_Melody (2)", true)[0];
    h.right_click_pos(lead_clip_pos);
    assert!(
        !h.text_centers("Simplice (Tie Repeats)", true).is_empty(),
        "right-click context menu must expose Simplice (Tie Repeats)"
    );
    h.click_text_nth("Simplice (Tie Repeats)", true, 0);
    let snap_simp = params.ui_snapshot().expect("snapshot after Simplice");
    assert!(snap_simp.recipe.directions.iter().any(|d| {
        d.scope
            == DirectionScope::Section {
                section_id: "drop_1".to_string(),
            }
            && d.target
                == DirectionTarget::Track {
                    stem_ids: vec!["lead_1".to_string()],
                    track_index: 3,
                }
            && d.simplice == Some(SimpliceMode::TieRepeats)
    }));
    assert!(
        !h.text_centers("Simplice", true).is_empty(),
        "matrix clip must render `Simplice` badge pill"
    );

    // 3. Left-click matrix clip `Harmony_Pad (3)` in Verse_1 -> edit in Conductor's Score modal & Apply.
    let pad_clip_pos = h.text_centers("Harmony_Pad (3)", true)[0];
    h.click_pos(pad_clip_pos);
    h.step(Vec::new());
    assert!(
        !h.text_centers("CONDUCTOR'S SCORE DIRECTIONS", true)
            .is_empty(),
        "clicking clip must open Conductor's Score modal"
    );
    h.click_text_nth("Simplice (Tie Rapid Repeats)", true, 0);
    h.click_text_nth("Apply Cue", true, 0);
    assert!(
        h.text_centers("CONDUCTOR'S SCORE DIRECTIONS", true)
            .is_empty(),
        "Apply Cue must close Conductor's Score modal"
    );
    let snap_modal = params.ui_snapshot().expect("snapshot after modal apply");
    assert_eq!(snap_modal.recipe.directions.len(), 3);
    assert_right_click_voicing(&mut h, &params);
    assert_archive_open_and_resize_pruning(&mut h, &params, &archived_path);

    let _ = fs::remove_dir_all(&tmp);
}

fn assert_right_click_voicing(h: &mut TestHostHarness, params: &Arc<GrooveParams>) {
    let pad_clip_pos = h.text_centers("Harmony_Pad (", false)[0];
    h.right_click_pos(pad_clip_pos);
    h.click_text_nth("Voicing", true, 0);
    h.step(Vec::new());
    h.click_text_nth("Power 5ths", true, 0);
    let snap = params.ui_snapshot().expect("snapshot after Voicing edit");
    assert_eq!(snap.recipe.directions.len(), 3);
    assert!(
        snap.recipe
            .directions
            .iter()
            .any(|d| d.voicing == Some(VoicingStyle::PowerFifths)),
        "right-click Voicing -> Power 5ths must update clip rule"
    );
}

fn assert_archive_open_and_resize_pruning(
    h: &mut TestHostHarness,
    params: &Arc<GrooveParams>,
    archived_path: &std::path::Path,
) {
    let snap_modal = params.ui_snapshot().expect("snapshot after modal apply");

    // 4. Archive Score... -> reload via Open Score... in a fresh Plugin harness -> byte-identical SMF.
    h.click_text_nth("PASKOVICH", true, 0);
    h.click_text_nth("Archive Score...", true, 0);
    assert!(archived_path.is_file());
    let reloaded_json = fs::read_to_string(archived_path).expect("read archived score");
    let reloaded_bp = SongBlueprint::from_json_str(&reloaded_json).expect("valid archived score");
    assert_eq!(reloaded_bp.generation_recipe.directions.len(), 3);

    let before_bytes = export_smf_bytes(
        &snap_modal.arrangement.expect("arr before"),
        &ExportScope::FullSong,
    )
    .expect("smf before");

    let open_path = archived_path.to_path_buf();
    let params2 = Plugin::create().params_arc();
    let mut h2 = TestHostHarness::new(
        Arc::clone(&params2),
        DialogHooks::from_sync(|| None, move || Some(open_path.clone()), || None),
    );
    h2.click_text_nth("PASKOVICH", true, 0);
    h2.click_text_nth("Open Score...", true, 0);
    let snap2 = params2.ui_snapshot().expect("reloaded snapshot");
    assert_eq!(snap2.recipe.directions, snap_modal.recipe.directions);
    let after_bytes = export_smf_bytes(
        &snap2.arrangement.expect("arr after"),
        &ExportScope::FullSong,
    )
    .expect("smf after");
    assert_eq!(before_bytes, after_bytes);

    // 5. Orchestra Resize (8 -> 3 merges pad_1 + lead_1 while leaving bass_1 untouched):
    //    Bass keeps Portamento; merged Harmony_Pad + Lead_Melody directions are permanently pruned.
    let resized_arr = params
        .update_recipe_and_recompile(|r, _| r.target_track_count = 3)
        .expect("resize 8 -> 3");
    assert_eq!(resized_arr.tracks.len(), 3);
    let snap_resized = params.ui_snapshot().expect("snapshot after resize");
    assert_eq!(snap_resized.recipe.directions.len(), 1);
    assert_eq!(
        snap_resized.recipe.directions[0].articulation,
        Some(ArticulationMark::Portamento)
    );
    let restored_arr = params
        .update_recipe_and_recompile(|r, _| r.target_track_count = 8)
        .expect("resize 3 -> 8");
    assert_eq!(restored_arr.tracks.len(), 4);
    assert_eq!(
        params.ui_snapshot().expect("snap").recipe.directions.len(),
        1,
        "lost directions on merged tracks must stay pruned after resizing back up"
    );
}

#[test]
fn movements_matrix_zoom_scroll_all_16_tracks_and_clip_drag() {
    let params = Plugin::create().params_arc();
    params
        .load_blueprint_and_compile(twelve_stem_blueprint(), Vec::new(), true)
        .expect("load 12-stem blueprint");

    let mut h = TestHostHarness::new(Arc::clone(&params), DialogHooks::default());
    let arr = params.latest_arrangement().expect("12-track arrangement");
    assert_eq!(arr.tracks.len(), 12);
    let last_track_clip_prefix = format!("{} (", arr.tracks[11].role_label);

    // 1. Vertical scroll in Movements & Dynamics reveals tracks beyond row 8 (no .min(8) cap).
    let top_clip_pos = h.text_centers("Drums_Kit (", false)[0];
    h.wheel_at(
        top_clip_pos,
        egui::vec2(0.0, -450.0),
        egui::Modifiers::NONE,
    );
    assert!(
        !h.text_centers(&last_track_clip_prefix, false).is_empty(),
        "vertical scrolling must reveal track 12 `{last_track_clip_prefix}` inside matrix"
    );

    // 2. Zoom controls (`+` / `Fit`) widen headers/clips & horizontal scroll shifts Drop_1 left.
    assert!(!h.text_centers("1.0x", true).is_empty());
    let pre_x0 = h.text_centers("PreChorus_1", true)[0].x;
    let drop_x0 = h.text_centers("Drop_1", true)[0].x;
    h.click_text_nth("+", true, 0);
    h.click_text_nth("+", true, 0);
    assert!(
        h.text_centers("1.0x", true).is_empty(),
        "clicking + must update timeline zoom above 1.0x"
    );
    let pre_x_zoomed = h.text_centers("PreChorus_1", true)[0].x;
    let drop_x_zoomed = h.text_centers("Drop_1", true)[0].x;
    assert!(
        (drop_x_zoomed - pre_x_zoomed) > (drop_x0 - pre_x0) + 10.0,
        "zooming in must widen horizontal distance between PreChorus_1 and Drop_1"
    );

    let matrix_mid = h.text_centers("Drop_1", true)[0] + egui::vec2(0.0, 40.0);
    h.wheel_at(matrix_mid, egui::vec2(-260.0, 0.0), egui::Modifiers::NONE);
    let drop_x_scrolled = h.text_centers("Drop_1", true)[0].x;
    assert!(
        drop_x_scrolled < drop_x_zoomed - 5.0,
        "horizontal scroll must move zoomed timeline left ({drop_x_scrolled} vs {drop_x_zoomed})"
    );

    h.click_text_nth("Fit", true, 0);
    assert!(
        !h.text_centers("1.0x", true).is_empty(),
        "Fit must reset zoom back to 1.0x"
    );
    assert!(!h.text_centers("Outro_1", true).is_empty());

    assert_zoom_gestures_and_minus(&mut h, &last_track_clip_prefix);

    // 3. Dragging a scrolled-to clip initiates `.mid` drag (not swallowed by ScrollArea).
    assert_eq!(h.ui.status_override(), None);
    let drag_start = h.text_centers(&last_track_clip_prefix, false)[0];
    h.drag_pos(drag_start, drag_start + egui::vec2(26.0, 0.0));
    assert!(
        h.ui.status_override().is_some(),
        "dragging a clip must reach trigger_drag_midi instead of ScrollArea drag"
    );
}

fn assert_zoom_gestures_and_minus(h: &mut TestHostHarness, last_track_clip_prefix: &str) {
    assert!((h.ui.timeline_zoom() - 1.0).abs() < 1e-4);
    let gesture_hover = h.text_centers(last_track_clip_prefix, false)[0];
    let cmd_mods = egui::Modifiers {
        command: true,
        mac_cmd: true,
        ..egui::Modifiers::NONE
    };
    h.wheel_at(gesture_hover, egui::vec2(0.0, 120.0), cmd_mods);
    let zoom_after_cmd = h.ui.timeline_zoom();
    assert!(
        zoom_after_cmd > 1.05,
        "Cmd+Scroll over scrollable 12-track matrix must zoom above 1.0x (got {zoom_after_cmd})"
    );
    assert!(
        !h.text_centers(last_track_clip_prefix, false).is_empty(),
        "Cmd+Scroll must not scroll tracks vertically off-screen"
    );

    h.step(vec![egui::Event::PointerMoved(gesture_hover)]);
    h.step(vec![egui::Event::Zoom(1.25)]);
    h.step(Vec::new());
    let zoom_after_pinch = h.ui.timeline_zoom();
    assert!(
        zoom_after_pinch > zoom_after_cmd + 0.05,
        "trackpad pinch Event::Zoom must zoom further ({zoom_after_pinch} vs {zoom_after_cmd})"
    );

    h.click_text_nth("-", true, 0);
    let zoom_after_minus = h.ui.timeline_zoom();
    assert!(
        zoom_after_minus < zoom_after_pinch - 0.05,
        "clicking `-` must zoom timeline back out ({zoom_after_minus} vs {zoom_after_pinch})"
    );

    h.click_text_nth("Fit", true, 0);
    assert!((h.ui.timeline_zoom() - 1.0).abs() < 1e-4);
    assert!(!h.text_centers("1.0x", true).is_empty());
}

#[test]
fn maestro_restraint_segmented_selector_defaults_to_slightly_paskovich_and_automates() {
    let params = Plugin::create().params_arc();
    assert_eq!(
        DisciplineMode::from(params.discipline_mode.value()),
        DisciplineMode::SlightlyPaskovich
    );
    params
        .load_analyzed_blueprint(golden_blueprint())
        .expect("load golden blueprint");
    assert_eq!(
        DisciplineMode::from(params.discipline_mode.value()),
        DisciplineMode::SlightlyPaskovich
    );

    let mut h = TestHostHarness::new(Arc::clone(&params), DialogHooks::default());
    assert!(!h.text_centers("Maestro Restraint", true).is_empty());
    assert!(!h.text_centers("Conservatory", true).is_empty());
    assert!(!h.text_centers("Slightly Paskovich", true).is_empty());
    assert!(!h.text_centers("Total Paskovich", true).is_empty());
    assert!(!h.text_centers("Light Extensions & Live Feel", true).is_empty());

    h.click_text_nth("Conservatory", true, 0);
    assert_eq!(
        DisciplineMode::from(params.discipline_mode.value()),
        DisciplineMode::Conservatory
    );
    assert!(!h.text_centers("Strict Theory & Tight Quantize", true).is_empty());

    h.click_text_nth("Total Paskovich", true, 0);
    assert_eq!(
        DisciplineMode::from(params.discipline_mode.value()),
        DisciplineMode::TotalPaskovich
    );
    assert!(!h.text_centers("Unfiltered Paskovich Mayhem", true).is_empty());

    h.click_text_nth("Slightly Paskovich", true, 0);
    assert_eq!(
        DisciplineMode::from(params.discipline_mode.value()),
        DisciplineMode::SlightlyPaskovich
    );
    assert!(!h.text_centers("Light Extensions & Live Feel", true).is_empty());

    let param_id: u32 = groove_plugin::GrooveParamsParamId::DisciplineMode.into();
    let recorded = h.automated_ids.lock().expect("lock").clone();
    assert!(
        recorded.iter().any(|&(id, v)| id == param_id && v.abs() < 1e-4),
        "Conservatory click must automate 0.0: {recorded:?}"
    );
    assert!(
        recorded.iter().any(|&(id, v)| id == param_id && (v - 0.5).abs() < 1e-4),
        "Slightly Paskovich click must automate 0.5: {recorded:?}"
    );
    assert!(
        recorded.iter().any(|&(id, v)| id == param_id && (v - 1.0).abs() < 1e-4),
        "Total Paskovich click must automate 1.0: {recorded:?}"
    );
}

fn assert_rect_within_bounds(h: &TestHostHarness, label: &str, exact: bool, bounds: egui::Rect) {
    let rects = h.text_rects(label, exact);
    assert!(
        !rects.is_empty(),
        "expected `{label}` (exact={exact}) rendered inside {bounds:?}"
    );
    let r = rects[0];
    assert!(
        r.left() >= bounds.left() - 1.0
            && r.right() <= bounds.right() + 1.0
            && r.top() >= bounds.top() - 1.0
            && r.bottom() <= bounds.bottom() + 1.0,
        "`{label}` rect {r:?} escapes viewport {bounds:?}"
    );
}

fn verify_three_row_viewport(h: &mut TestHostHarness, w: f32, h_px: f32) -> [egui::Rect; 11] {
    h.set_viewport(w, h_px);
    let bounds = egui::Rect::from_min_size(Pos2::ZERO, egui::vec2(w, h_px));

    let movements_y = h.text_centers("Movements & Dynamics", true)[0].y;
    let roster_y = h.text_centers("Orchestra Roster", true)[0].y;
    let discretion_y = h.text_centers("Maestro's Discretion", true)[0].y;
    let status_y = h.text_centers("Op. 3310", true)[0].y;

    assert!(
        movements_y < roster_y && roster_y < discretion_y && discretion_y < status_y,
        "expected 3-row vertical stack at {w}x{h_px}: movements={movements_y}, roster={roster_y}, discretion={discretion_y}, status={status_y}"
    );
    assert!(
        h.text_centers("Art: Auto", true).is_empty(),
        "roster rows must not render Art: Auto dropdown at {w}x{h_px}"
    );

    for (lbl, exact) in [
        ("PASKOVICH", true),
        ("Claim Masterpiece >>", true),
        ("Ensemble", false),
        ("MIDI", false),
        ("Silence!", true),
        ("Fit", true),
        ("Score Cues...", true),
        ("Maestro's Discretion", true),
        ("New Opus", true),
        ("Pocket", true),
        ("Heresy", true),
        ("Hubris", true),
        ("Maestro Restraint", true),
        ("Conservatory", true),
        ("Slightly Paskovich", true),
        ("Total Paskovich", true),
        ("Orchestra Size (1..16)", true),
        ("Opus Variation (0..127)", true),
        ("Concert Key & Mode", true),
        ("Manuscript:", false),
        ("Claim >>", true),
        ("Op. 3310", true),
    ] {
        assert_rect_within_bounds(h, lbl, exact, bounds);
    }

    // Verify Manuscript and New Opus sit stacked vertically under Concert Key & Mode.
    let r_key_hdr = h.text_rects("Concert Key & Mode", true)[0];
    let r_manuscript = h.text_rects("Manuscript:", false)[0];
    let r_new_opus = h.text_rects("New Opus", true)[0];
    assert!(
        r_key_hdr.bottom() < r_manuscript.top() && r_manuscript.bottom() < r_new_opus.top(),
        "Manuscript ({r_manuscript:?}) and New Opus ({r_new_opus:?}) must stack under Concert Key & Mode ({r_key_hdr:?})"
    );
    assert!(
        (r_key_hdr.left() - r_manuscript.left()).abs() < 4.0
            && (r_key_hdr.left() - r_new_opus.left()).abs() < 6.0,
        "Manuscript and New Opus must align under Mode selector column"
    );

    // Verify Claim >> is the rightmost button in the Orchestra Roster row.
    let r_roster_claim = h.text_rects("Claim >>", true)[0];
    let r_solo = h.text_rects("S", true)[0];
    assert!(
        r_roster_claim.left() > r_solo.right(),
        "Claim >> ({r_roster_claim:?}) must be rightmost past Solo S ({r_solo:?})"
    );

    let r_claim = h.text_rects("Claim Masterpiece >>", true)[0];
    let r_silence = h.text_rects("Silence!", true)[0];
    assert!(
        (r_claim.right() - r_silence.right()).abs() < 4.5,
        "Silence! ({r_silence:?}) must align right under Claim Masterpiece >> ({r_claim:?}) at {w}x{h_px}"
    );

    let r_cons = h.text_rects("Conservatory", true)[0];
    let r_slight = h.text_rects("Slightly Paskovich", true)[0];
    let r_total = h.text_rects("Total Paskovich", true)[0];
    assert!(
        r_cons.right() < r_slight.left() && r_slight.right() < r_total.left(),
        "Maestro Restraint segment labels must not overlap at {w}x{h_px}: {r_cons:?}, {r_slight:?}, {r_total:?}"
    );

    [
        h.text_rects("Pocket", true)[0],
        h.text_rects("Heresy", true)[0],
        h.text_rects("Hubris", true)[0],
        h.text_rects("Maestro Restraint", true)[0],
        r_cons,
        r_total,
        h.text_rects("Orchestra Size (1..16)", true)[0],
        h.text_rects("Opus Variation (0..127)", true)[0],
        r_key_hdr,
        r_manuscript,
        r_new_opus,
    ]
}

#[test]
fn three_row_layout_places_maestro_discretion_at_bottom_scrolls_roster_and_fits_min_width() {
    let params = Plugin::create().params_arc();
    params
        .load_blueprint_and_compile(twelve_stem_blueprint(), Vec::new(), true)
        .expect("load 12-stem blueprint");

    let mut h = TestHostHarness::new(Arc::clone(&params), DialogHooks::default());
    let arr = params.latest_arrangement().expect("12-track arrangement");
    assert_eq!(arr.tracks.len(), 12);
    let first_track_name = &arr.tracks[0].midi_track_name;
    let last_track_name = &arr.tracks[11].midi_track_name;

    let wide = verify_three_row_viewport(&mut h, 1040.0, 680.0);
    let narrow = verify_three_row_viewport(&mut h, 620.0, 560.0);
    for (a, b) in wide.iter().zip(narrow.iter()) {
        assert!(
            (a.width() - b.width()).abs() < 0.5,
            "Maestro's Discretion control width changed across window widths: wide={a:?}, narrow={b:?}"
        );
    }
    for idx in 0..3 {
        assert!(
            (wide[idx].left() - narrow[idx].left()).abs() < 0.5,
            "Maestro's Discretion knob column {idx} shifted across window widths: wide={:?}, narrow={:?}",
            wide[idx],
            narrow[idx]
        );
    }
    let restraint_w_wide = wide[5].right() - wide[4].left();
    let restraint_w_narrow = narrow[5].right() - narrow[4].left();
    assert!(
        (restraint_w_wide - restraint_w_narrow).abs() < 0.5,
        "Maestro Restraint span width must stay constant across widths: wide={restraint_w_wide}, narrow={restraint_w_narrow}"
    );
    let delta_zone2 = wide[3].left() - narrow[3].left();
    let delta_zone3 = wide[8].left() - narrow[8].left();
    assert!(
        delta_zone2 > 80.0 && delta_zone2 <= 96.5,
        "Expected equal horizontal gap growth up to 100px (4 -> 100, delta ~96): delta_zone2={delta_zone2}"
    );
    assert!(
        (delta_zone3 - 2.0 * delta_zone2).abs() < 1.0,
        "Expected equal horizontal spacing before & after Maestro Restraint: delta_zone2={delta_zone2}, delta_zone3={delta_zone3}"
    );

    h.set_viewport(620.0, 560.0);
    let mov_y_before = h.text_centers("Movements & Dynamics", true)[0].y;
    let disc_y_before = h.text_centers("Maestro's Discretion", true)[0].y;
    let first_track_pos = h.text_centers(first_track_name, false)[0];
    assert!(
        h.text_centers(last_track_name, false).is_empty(),
        "track 12 `{last_track_name}` should initially sit below scrolled Roster viewport at 620x560"
    );

    for _ in 0..3 {
        h.wheel_at(first_track_pos, egui::vec2(0.0, -400.0), egui::Modifiers::NONE);
    }
    for _ in 0..12 {
        h.step(Vec::new());
    }
    assert!(
        !h.text_centers(last_track_name, false).is_empty(),
        "vertical scrolling Orchestra Roster must reveal track 12 `{last_track_name}`"
    );
    assert!((h.text_centers("Movements & Dynamics", true)[0].y - mov_y_before).abs() < 0.5);
    assert!((h.text_centers("Maestro's Discretion", true)[0].y - disc_y_before).abs() < 0.5);
}

fn verify_export_submenu_and_modal(h: &mut TestHostHarness, bounds: egui::Rect) {
    h.click_text_nth("PASKOVICH", true, 0);
    h.click_text_nth("Export song as...", true, 0);
    for preset_label in [
        "1970s Italian Film Score",
        "Baroque Chamber Ensemble",
        "Dusty 1990s Boom Bap",
        "Dark Berlin Warehouse Techno",
        "Smoky Late-Night Jazz Trio",
        "1980s Tokyo City Pop",
        "Symphonic Doom Metal",
        "1994 General MIDI Sound Canvas",
        "Custom Style Prompt...",
    ] {
        assert_rect_within_bounds(h, preset_label, true, bounds);
    }

    h.click_text_nth("1980s Tokyo City Pop", true, 0);
    assert_rect_within_bounds(h, "REINCARNATION EXPORT", true, bounds);
    assert!(
        !h.text_centers("glossy 1980s Japanese city pop", false)
            .is_empty(),
        "modal must pre-fill selected preset prompt"
    );
    for modal_ctrl in [
        "Full Neural Ensemble",
        "Drumless Stems (DAW / MC-707)",
        "Follow Movements",
        "Constant Style",
        "WAV (48kHz 24-bit)",
        "FLAC",
        "MP3",
        "Render & Save...",
        "Cancel",
    ] {
        assert_rect_within_bounds(h, modal_ctrl, true, bounds);
    }
}

#[test]
fn paskovich_brand_menu_exports_midi_and_export_song_as_opens_reincarnation_modal() {
    let tmp = temp_test_dir("brand_menu_and_export");
    let midi_out = tmp.join("exported_score.mid");
    let captured_suggestion: Arc<Mutex<Option<(String, String)>>> = Arc::new(Mutex::new(None));
    let suggestion_hook = Arc::clone(&captured_suggestion);
    let midi_hook_path = midi_out.clone();

    let params = Plugin::create().params_arc();
    let dialogs = DialogHooks::from_sync(|| None, || None, || None).with_export_hooks(
        move || Some(midi_hook_path.clone()),
        move |suggested_name, ext| {
            *suggestion_hook.lock().expect("lock suggestion") =
                Some((suggested_name.to_string(), ext.to_string()));
            None
        },
    );
    let mut h = TestHostHarness::new(Arc::clone(&params), dialogs);

    assert!(
        h.text_centers("Export song as...", true).is_empty(),
        "Export song as... must live inside PASKOVICH menu, not Row 2"
    );
    h.click_text_nth("PASKOVICH", true, 0);
    h.click_text_nth("Export song as...", true, 0);
    assert!(h.text_centers("1970s Italian Film Score", true).is_empty());

    params
        .load_analyzed_blueprint(golden_blueprint())
        .expect("load golden blueprint");
    h.step(Vec::new());

    h.click_text_nth("PASKOVICH", true, 0);
    let bounds = egui::Rect::from_min_size(Pos2::ZERO, egui::vec2(1040.0, 680.0));
    for item in [
        "Feed the Maestro...",
        "Open Score...",
        "Archive Score...",
        "Export MIDI File (.mid)...",
        "Export song as...",
        "Summon Neural Orchestra",
    ] {
        assert_rect_within_bounds(&h, item, true, bounds);
    }

    h.click_text_nth("Export MIDI File (.mid)...", true, 0);
    assert!(midi_out.is_file(), "expected exported .mid file on disk");
    let smf_bytes = fs::read(&midi_out).expect("read .mid");
    let parsed_smf = midly::Smf::parse(&smf_bytes).expect("valid SMF");
    assert!(parsed_smf.tracks.len() > 1);

    verify_export_submenu_and_modal(&mut h, bounds);

    h.click_text_nth("Drumless Stems (DAW / MC-707)", true, 0);
    h.click_text_nth("Constant Style", true, 0);
    h.click_text_nth("FLAC", true, 0);
    h.click_text_nth("Render & Save...", true, 0);

    let recorded = captured_suggestion
        .lock()
        .expect("lock recorded")
        .clone()
        .expect("save_mrt2_audio dialog hook invoked");
    assert!(recorded.0.ends_with("_as_1980s_tokyo_city_pop.flac"));
    assert_eq!(recorded.1, "flac");
    assert!(h.text_centers("REINCARNATION EXPORT", true).is_empty());

    let _ = fs::remove_dir_all(&tmp);
}
