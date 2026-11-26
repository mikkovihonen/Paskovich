use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use groove_analyzer_bridge::{AnalyzerConfig, AnalyzerEvent, default_models_dir, spawn_analysis};
use groove_ir::SongBlueprint;
use groove_macos_drag::{
    is_outbound_drag_active, materialize_drag_midi_in_dir, set_outbound_drag_active_for_test,
    should_accept_dropped_audio_path,
};
use groove_midi::{CoreMidiPortTarget, ExportScope, smf_sha256, validate_smf_bytes};
use groove_plugin::editor::GrooveEditor;
use groove_plugin::{GrooveParams, OutputModeParam, PaskovichPlugin, Plugin, TempoModeParam};
use groove_synth::compile_arrangement;
use truce::core::events::{Event, EventBody, EventList, TransportInfo};
use truce::core::export::PluginExport;
use truce::core::state::snapshot_plugin;
use truce::params::Params;
use truce_test::{BlockRunner, driver};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("paskovich_e2e_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run_offline_ml_analysis(audio_fixture: &Path) -> SongBlueprint {
    let models_manifest = default_models_dir().join("models_manifest.json");
    assert!(
        models_manifest.is_file(),
        "offline models manifest missing at {}; run `uv run --directory python/analyzer groove-analyzer fetch-models`",
        models_manifest.display()
    );
    assert!(
        audio_fixture.is_file(),
        "missing audio fixture: {}",
        audio_fixture.display()
    );

    let cfg = AnalyzerConfig::new(workspace_root().join("python/analyzer"));
    assert!(cfg.offline, "analyzer must enforce HF_HUB_OFFLINE=1");

    let mut handle = spawn_analysis(&cfg, audio_fixture).expect("spawn ML analysis");
    let work_dir = handle.work_dir().to_path_buf();
    let mut progress_stages = Vec::new();
    let mut blueprint = None;

    while let Some(ev) = handle.recv() {
        match ev {
            AnalyzerEvent::Progress(p) => progress_stages.push((p.stage, p.progress)),
            AnalyzerEvent::Completed(bp) => {
                blueprint = Some(*bp);
                break;
            }
            AnalyzerEvent::Cancelled => panic!("unexpected analyzer cancellation"),
            AnalyzerEvent::Failed(err) => panic!("offline ML analysis failed: {err}"),
        }
    }
    handle.join();

    assert!(
        !work_dir.exists(),
        "isolated ML work_dir must be cleaned up: {}",
        work_dir.display()
    );
    assert!(
        progress_stages
            .last()
            .is_some_and(|(stage, p)| stage == "complete" && (*p - 1.0).abs() < 1e-6),
        "expected completion progress event, got: {progress_stages:?}"
    );

    let bp = blueprint.expect("expected Completed(SongBlueprint)");
    bp.validate().expect("analyzed blueprint must satisfy schema");
    bp
}

fn event_stream_signature(events: &[Event]) -> Vec<(u32, u8, EventBody)> {
    events
        .iter()
        .map(|ev| (ev.sample_offset, ev.port, ev.body))
        .collect()
}

fn assert_valid_playback_events(events: &[Event]) {
    let mut note_on_count = 0usize;
    let mut note_off_count = 0usize;
    let mut non_zero_offset = false;
    let mut last_offset = 0u32;

    for ev in events {
        assert!(
            ev.sample_offset >= last_offset,
            "event sample_offset went backwards: {} < {last_offset}",
            ev.sample_offset
        );
        last_offset = ev.sample_offset;
        if ev.sample_offset > 0 {
            non_zero_offset = true;
        }
        match ev.body {
            EventBody::NoteOn {
                channel,
                note,
                velocity,
                ..
            } => {
                assert!(channel < 16, "invalid MIDI channel: {channel}");
                assert!(note < 128, "invalid MIDI note: {note}");
                assert!(velocity > 0, "NoteOn velocity should be positive");
                note_on_count += 1;
            }
            EventBody::NoteOff { channel, note, .. } => {
                assert!(channel < 16, "invalid MIDI channel: {channel}");
                assert!(note < 128, "invalid MIDI note: {note}");
                note_off_count += 1;
            }
            _ => {}
        }
    }

    assert!(note_on_count > 0, "expected emitted MIDI NoteOn events");
    assert!(note_off_count > 0, "expected emitted MIDI NoteOff events");
    assert!(
        non_zero_offset,
        "expected events distributed beyond sample 0"
    );
}

fn verify_drag_mid_determinism(drag_dir: &Path, bp: &SongBlueprint, recipe_hash: &str) {
    let arr = compile_arrangement(bp, &[]).expect("compile arrangement");
    let mid_path_1 =
        materialize_drag_midi_in_dir(drag_dir, &arr, recipe_hash, &ExportScope::FullSong)
            .expect("materialize full song drag MIDI");
    let bytes_1 = fs::read(&mid_path_1).expect("read materialized .mid");
    let inspection = validate_smf_bytes(&bytes_1).expect("validate SMF bytes");
    assert!(inspection.note_on_count > 0);

    let mid_path_2 =
        materialize_drag_midi_in_dir(drag_dir, &arr, recipe_hash, &ExportScope::FullSong)
            .expect("re-materialize full song drag MIDI");
    let bytes_2 = fs::read(&mid_path_2).expect("read re-materialized .mid");
    assert_eq!(smf_sha256(&bytes_1), smf_sha256(&bytes_2));

    let sec_path = materialize_drag_midi_in_dir(
        drag_dir,
        &arr,
        recipe_hash,
        &ExportScope::SectionClip {
            section_id: bp.sections[0].id.clone(),
            track_index: None,
        },
    )
    .expect("materialize section drag MIDI");
    assert!(sec_path.is_file());
}

#[test]
fn e2e_audio_ml_to_plugin_playback_persistence_and_smf_drag() {
    let tmp_dir = temp_test_dir("audio_ml");
    let fixture = workspace_root().join("tests/fixtures/electronic_124bpm_loop.wav");
    let bp = run_offline_ml_analysis(&fixture);
    assert!(!bp.stems.is_empty(), "expected non-empty stems");
    assert!(!bp.sections.is_empty(), "expected non-empty sections");

    let bpm = bp.source_meta.median_bpm;
    let bp_for_setup = bp.clone();

    let run1 = driver!(Plugin)
        .sample_rate(48_000.0)
        .block_size(512)
        .duration(Duration::from_secs(6))
        .bpm(bpm)
        .playing(true)
        .capture_output_events(true)
        .setup(move |plugin, _ctx| {
            plugin
                .params()
                .tempo_mode
                .set_value(TempoModeParam::SourceTempoMap);
            plugin
                .params()
                .output_mode
                .set_value(OutputModeParam::HostOnly);
            plugin
                .params()
                .load_blueprint_and_compile(bp_for_setup, Vec::new(), true)
                .expect("load analyzed blueprint into plugin");
        })
        .run();

    assert_valid_playback_events(&run1.output_events);
    let sig1 = event_stream_signature(&run1.output_events);

    // Persistence 1: DAW `.pluginstate` blob snapshot + restore
    let plugin_state = snapshot_plugin(&run1.plugin);
    let run2 = driver!(Plugin)
        .sample_rate(48_000.0)
        .block_size(512)
        .duration(Duration::from_secs(6))
        .bpm(bpm)
        .playing(true)
        .capture_output_events(true)
        .state_blob(plugin_state)
        .run();
    assert_eq!(
        sig1,
        event_stream_signature(&run2.output_events),
        ".pluginstate restore must emit identical MIDI stream"
    );

    // Persistence 2: `.pasko.json` sidecar export + reload
    let sidecar_path = tmp_dir.join("session.pasko.json");
    run1.plugin
        .params()
        .save_blueprint_json(&sidecar_path)
        .expect("save .pasko.json sidecar");
    let sidecar_for_run3 = sidecar_path.clone();
    let run3 = driver!(Plugin)
        .sample_rate(48_000.0)
        .block_size(512)
        .duration(Duration::from_secs(6))
        .bpm(bpm)
        .playing(true)
        .capture_output_events(true)
        .setup(move |plugin, _ctx| {
            plugin
                .params()
                .tempo_mode
                .set_value(TempoModeParam::SourceTempoMap);
            plugin
                .params()
                .output_mode
                .set_value(OutputModeParam::HostOnly);
            plugin
                .params()
                .load_blueprint_json(&sidecar_for_run3)
                .expect("reload .pasko.json sidecar");
        })
        .run();
    assert_eq!(
        sig1,
        event_stream_signature(&run3.output_events),
        ".pasko.json reload must emit identical MIDI stream"
    );

    let snap = run1
        .plugin
        .params()
        .ui_snapshot()
        .expect("expected active UiBlueprintSnapshot");
    verify_drag_mid_determinism(&tmp_dir.join("drag"), &bp, &snap.recipe_hash);

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn e2e_editor_drop_async_analysis_and_render() {
    let tmp_dir = temp_test_dir("editor_drop");
    let txt_path = tmp_dir.join("ignore.txt");
    fs::write(&txt_path, b"not audio").expect("write txt");

    let plugin = Plugin::create();
    let params = plugin.params_arc();
    let (mut editor, drop_slot) = GrooveEditor::build_with_drop_slot(Arc::clone(&params));
    let params_dyn: Arc<dyn Params> = params.clone();

    let (before_pixels, before_w, before_h) = editor
        .screenshot(Arc::clone(&params_dyn))
        .expect("baseline editor screenshot");
    assert!(before_w > 0 && before_h > 0);

    // 1. Unsupported drop clears slot without loading a blueprint.
    *drop_slot.lock().expect("lock drop slot") = Some(txt_path);
    let _ = editor
        .screenshot(Arc::clone(&params_dyn))
        .expect("tick editor after unsupported drop");
    assert!(
        drop_slot.lock().expect("lock drop slot").is_none(),
        "editor should consume drop_slot item"
    );
    assert!(
        params.ui_snapshot().is_none(),
        "unsupported file must not load a blueprint"
    );

    // 2. Self-drop suppression guard rejects audio drops while outbound drag is active.
    let acoustic_fixture = workspace_root().join("tests/fixtures/acoustic_drift_drums_loop.wav");
    assert!(acoustic_fixture.is_file());
    set_outbound_drag_active_for_test(true);
    assert!(is_outbound_drag_active());
    assert!(!should_accept_dropped_audio_path(&acoustic_fixture));
    set_outbound_drag_active_for_test(false);
    assert!(should_accept_dropped_audio_path(&acoustic_fixture));

    // 3. Drop real audio fixture into GrooveEditor and drive async ML + compile via UI ticks.
    *drop_slot.lock().expect("lock drop slot") = Some(acoustic_fixture);
    let deadline = Instant::now() + Duration::from_secs(120);
    let (after_pixels, after_w, after_h) = loop {
        let shot = editor
            .screenshot(Arc::clone(&params_dyn))
            .expect("editor screenshot while polling ML");
        if let Some(snap) = params.ui_snapshot()
            && snap.arrangement.is_some()
        {
            break shot;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for GrooveEditor async ML analysis"
        );
        thread::sleep(Duration::from_millis(100));
    };
    assert_eq!((after_w, after_h), (before_w, before_h));
    assert_ne!(
        after_pixels, before_pixels,
        "rendered GrooveEditor pixels must change once blueprint loads"
    );

    let snap = params
        .ui_snapshot()
        .expect("ui_snapshot after analysis completed");
    let arr = snap.arrangement.as_deref().expect("compiled arrangement");
    let drag_dir = tmp_dir.join("drag");
    let mid_path =
        materialize_drag_midi_in_dir(&drag_dir, arr, &snap.recipe_hash, &ExportScope::FullSong)
            .expect("materialize editor-analyzed SMF");
    let mid_bytes = fs::read(&mid_path).expect("read .mid");
    let inspection = validate_smf_bytes(&mid_bytes).expect("validate SMF");
    assert!(inspection.note_on_count > 0);

    let _ = fs::remove_dir_all(&tmp_dir);
}

struct E2eUiHarness {
    ctx: egui::Context,
    plugin_ctx: truce::core::editor::PluginContext<GrooveParams>,
    ui: groove_plugin::editor::GrooveUi,
}

impl E2eUiHarness {
    fn new(
        params: Arc<GrooveParams>,
        dialogs: groove_plugin::editor::DialogHooks,
    ) -> Self {
        use groove_plugin::editor::{GrooveUi, concert_hall_noir_visuals};
        use truce::core::editor::{ClosureBridge, PluginContext};

        let ctx = egui::Context::default();
        ctx.set_visuals(concert_hall_noir_visuals());
        let p_get = Arc::clone(&params);
        let p_set = Arc::clone(&params);
        let p_plain = Arc::clone(&params);
        let p_fmt = Arc::clone(&params);
        let bridge: Arc<dyn truce::core::editor::EditorBridge> = Arc::new(ClosureBridge {
            begin_edit: Box::new(|_| {}),
            set_param: Box::new(move |id, norm| p_set.set_normalized(id, norm)),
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
        Self {
            ctx,
            plugin_ctx: PluginContext::new(bridge, params),
            ui: GrooveUi::new_for_test(dialogs),
        }
    }

    fn frame(&mut self, events: Vec<egui::Event>) -> Vec<egui::epaint::ClippedShape> {
        use truce_egui::EditorUi as _;
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1040.0, 680.0),
            )),
            focused: true,
            events,
            ..Default::default()
        };
        self.ctx
            .run_ui(raw, |egui_ui| self.ui.ui(egui_ui, &self.plugin_ctx))
            .shapes
    }

    fn click_label(&mut self, label: &str) {
        fn walk(s: &egui::epaint::Shape, label: &str) -> Option<egui::Pos2> {
            match s {
                egui::epaint::Shape::Text(ts) if ts.galley.text() == label => {
                    Some(ts.pos + ts.galley.size() * 0.5)
                }
                egui::epaint::Shape::Vec(v) => v.iter().find_map(|x| walk(x, label)),
                _ => None,
            }
        }
        let shapes = self.frame(Vec::new());
        let pos = shapes
            .iter()
            .find_map(|c| walk(&c.shape, label))
            .expect("rendered button present");
        let _ = self.frame(vec![egui::Event::PointerMoved(pos)]);
        let _ = self.frame(vec![egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }]);
        let _ = self.frame(vec![egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }]);
        let _ = self.frame(Vec::new());
    }
}

#[test]
fn e2e_feed_maestro_and_open_score_preserve_custom_routing() {
    use groove_plugin::editor::DialogHooks;

    let tmp_dir = temp_test_dir("feed_open_custom");
    let audio_fixture = workspace_root().join("tests/fixtures/electronic_124bpm_loop.wav");
    assert!(audio_fixture.is_file());
    let score_path = tmp_dir.join("custom_routed.pasko.json");

    let params = Plugin::create().params_arc();
    params
        .apply_hardware_profile("custom")
        .expect("select custom routing before analysis");
    assert_eq!(params.active_hardware_profile(), "custom");

    let picked_audio = Arc::new(Mutex::new(Some(audio_fixture)));
    let mut h1 = E2eUiHarness::new(
        Arc::clone(&params),
        DialogHooks::from_sync(
            move || picked_audio.lock().expect("lock audio").take(),
            || None,
            || None,
        ),
    );

    // 1. Click "Feed the Maestro..." -> full offline ML analysis completes cleanly.
    h1.click_label("Feed the Maestro...");
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let _ = h1.frame(Vec::new());
        if let Some(snap) = params.ui_snapshot()
            && snap.arrangement.is_some()
        {
            break;
        }
        assert!(Instant::now() < deadline, "Feed the Maestro timed out");
        thread::sleep(Duration::from_millis(100));
    }

    assert_eq!(params.active_hardware_profile(), "custom");
    params
        .edit_track_route(0, 1, |r| r.midi_channel = 15)
        .expect("custom route track 0 -> Ch 15");
    params
        .save_blueprint_json(&score_path)
        .expect("save custom-routed .pasko.json");

    // 2. Fresh plugin instance opens the archived score via "Open Score" button.
    let params2 = Plugin::create().params_arc();
    let score_pick = score_path.clone();
    let mut h2 = E2eUiHarness::new(
        Arc::clone(&params2),
        DialogHooks::from_sync(|| None, move || Some(score_pick.clone()), || None),
    );
    h2.click_label("Open Score");

    let loaded_snap = params2.ui_snapshot().expect("Open Score loaded snapshot");
    assert_eq!(loaded_snap.recipe.hardware_profile, "custom");
    assert_eq!(
        loaded_snap.arrangement.expect("arrangement").tracks[0].midi_channel,
        15
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[cfg(target_os = "macos")]
fn drive_coremidi_only_playback(
    params: &GrooveParams,
    bpm: f64,
    total_blocks: usize,
) {
    let sr = 48_000.0;
    let block_frames = 512usize;
    let empty_events = EventList::with_capacity(0);
    let mut runner = BlockRunner::<PaskovichPlugin, f32>::new(params)
        .sample_rate(sr)
        .outputs(2, block_frames);

    for block_idx in 0..total_blocks {
        let pos_samples = i64::try_from(block_idx * block_frames).expect("sample offset fits i64");
        #[allow(clippy::cast_precision_loss)]
        let pos_secs = (pos_samples as f64) / sr;
        let pos_beats = pos_secs * (bpm / 60.0);
        let transport = TransportInfo {
            playing: true,
            recording: false,
            tempo: bpm,
            time_sig_num: 4,
            time_sig_den: 4,
            position_samples: pos_samples,
            position_seconds: pos_secs,
            position_beats: pos_beats,
            bar_start_beats: (pos_beats / 4.0).floor() * 4.0,
            loop_active: false,
            loop_start_beats: 0.0,
            loop_end_beats: 0.0,
        };
        runner = runner.transport(transport);
        let out = runner.run(params, &[], &empty_events);
        assert!(
            out.events.is_empty(),
            "CoreMidiOnly mode must suppress host DAW events, got {:?}",
            out.events
        );
    }
}

#[cfg(target_os = "macos")]
fn create_midi_input_with_retry(name: &str) -> midir::MidiInput {
    for attempt in 0..4 {
        match midir::MidiInput::new(name) {
            Ok(client) => return client,
            Err(_) if attempt < 3 => thread::sleep(Duration::from_millis(50)),
            Err(e) => panic!("create MidiInput: {e:?}"),
        }
    }
    unreachable!()
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_plugin_coremidi_live_loopback() {
    use midir::ext::VirtualInput;

    let golden_path = workspace_root().join("tests/fixtures/golden_blueprint.json");
    let bp = SongBlueprint::from_json_str(&fs::read_to_string(&golden_path).expect("read golden"))
        .expect("parse golden blueprint");

    let port_name = format!("PaskovichPluginLoopback-{}", std::process::id());
    let received: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
    let midi_in = create_midi_input_with_retry("paskovich-plugin-e2e-loopback-rx");
    let _rx_conn = midi_in
        .create_virtual(
            &port_name,
            move |_ts, bytes, state| {
                if let Ok(mut guard) = state.lock() {
                    guard.push(bytes.to_vec());
                }
            },
            Arc::clone(&received),
        )
        .expect("create virtual CoreMIDI receiver");

    let params = Plugin::create().params_arc();
    let _ = params.ensure_coremidi_sender(false);

    let conn_deadline = Instant::now() + Duration::from_secs(3);
    loop {
        params.set_coremidi_target(CoreMidiPortTarget::HardwareNameContains(port_name.clone()));
        if params.connected_coremidi_port().contains(&port_name) {
            break;
        }
        assert!(
            Instant::now() < conn_deadline,
            "timed out connecting plugin CoreMIDI to `{port_name}` (current: {})",
            params.connected_coremidi_port()
        );
        thread::sleep(Duration::from_millis(25));
    }

    params
        .tempo_mode
        .set_value(TempoModeParam::SourceTempoMap);
    params
        .output_mode
        .set_value(OutputModeParam::CoreMidiOnly);
    params
        .load_blueprint_and_compile(bp.clone(), Vec::new(), true)
        .expect("load golden blueprint");

    thread::sleep(Duration::from_millis(25));
    received.lock().expect("lock rx").clear();

    drive_coremidi_only_playback(&params, bp.source_meta.median_bpm, 400);

    let wire_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let msgs = received.lock().expect("lock rx");
        let saw_note_on = msgs
            .iter()
            .any(|m| m.len() == 3 && (m[0] & 0xF0) == 0x90 && m[2] > 0);
        let saw_note_off = msgs
            .iter()
            .any(|m| {
                m.len() == 3
                    && ((m[0] & 0xF0) == 0x80 || ((m[0] & 0xF0) == 0x90 && m[2] == 0))
            });
        let saw_cc = msgs
            .iter()
            .any(|m| m.len() == 3 && (m[0] & 0xF0) == 0xB0);
        let saw_clock = msgs.iter().any(|m| m.as_slice() == [0xF8]);
        if saw_note_on && saw_note_off && saw_cc && saw_clock {
            break;
        }
        assert!(
            Instant::now() < wire_deadline,
            "missing CoreMIDI wire bytes (note_on={saw_note_on}, note_off={saw_note_off}, cc={saw_cc}, clock={saw_clock}); total={}",
            msgs.len()
        );
        drop(msgs);
        thread::sleep(Duration::from_millis(15));
    }

    received.lock().expect("lock rx").clear();
    params.panic_coremidi();

    let panic_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let msgs = received.lock().expect("lock rx");
        let saw_panic_cc = msgs
            .iter()
            .any(|m| m.len() == 3 && (m[0] & 0xF0) == 0xB0 && m[1] == 123 && m[2] == 0);
        let saw_note_off = msgs
            .iter()
            .any(|m| m.len() == 3 && (m[0] & 0xF0) == 0x80);
        if saw_panic_cc || saw_note_off {
            break;
        }
        assert!(
            Instant::now() < panic_deadline,
            "timed out waiting for CoreMIDI panic flush bytes; got={:?}",
            *msgs
        );
        drop(msgs);
        thread::sleep(Duration::from_millis(15));
    }
}
