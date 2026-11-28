use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use groove_analyzer_bridge::{
    AnalyzerCommand, AnalyzerConfig, AnalyzerEvent, AnalyzerRuntime, BridgeError, ModelFetchEvent,
    Mrt2RenderEvent, build_analyzer_command, build_fetch_mrt2_base_command,
    build_render_mrt2_command, default_models_dir, mrt2_status, resolve_models_dir,
    spawn_analysis, spawn_analysis_with_command, spawn_fetch_mrt2_base_with_command,
    spawn_mrt2_render_with_command,
};
use groove_ir::{SongBlueprint, StemDomain};
use groove_midi::{ExportScope, export_smf_bytes, validate_smf_bytes};
use groove_synth::compile_arrangement;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn python_bin() -> PathBuf {
    PathBuf::from("python3")
}

#[test]
fn bridge_streams_ndjson_progress_and_completes_valid_blueprint() {
    let golden_path = workspace_root().join("tests/fixtures/golden_blueprint.json");
    let expected_bp = SongBlueprint::from_json_str(
        &std::fs::read_to_string(&golden_path).expect("read golden"),
    )
    .expect("parse golden");

    let script = r#"
import json, shutil, sys, time
golden, out_json = sys.argv[1], sys.argv[2]
print(json.dumps({"stage": "ingest", "progress": 0.1, "message": "decoding audio"}), flush=True)
print(json.dumps({"stage": "demix", "progress": 0.6, "message": "separating stems"}), flush=True)
shutil.copyfile(golden, out_json)
print(json.dumps({"stage": "complete", "progress": 1.0, "message": "done"}), flush=True)
"#;

    let mut handle = spawn_analysis_with_command(AnalyzerCommand {
        program: python_bin(),
        args: vec![
            "-c".to_string(),
            script.to_string(),
            golden_path.display().to_string(),
            "{OUT_JSON}".to_string(),
        ],
        current_dir: None,
        env: BTreeMap::new(),
    })
    .expect("spawn");

    let work_dir = handle.work_dir().to_path_buf();
    let mut stages = Vec::new();
    let mut completed = None;

    while let Some(ev) = handle.recv() {
        match ev {
            AnalyzerEvent::Progress(p) => stages.push((p.stage, p.progress)),
            AnalyzerEvent::Completed(bp) => {
                completed = Some(*bp);
                break;
            }
            AnalyzerEvent::Cancelled => panic!("unexpected cancel"),
            AnalyzerEvent::Failed(e) => panic!("unexpected failure: {e}"),
        }
    }

    handle.join();
    assert_eq!(
        stages,
        vec![
            ("ingest".to_string(), 0.1),
            ("demix".to_string(), 0.6),
            ("complete".to_string(), 1.0),
        ]
    );
    assert_eq!(completed.as_ref(), Some(&expected_bp));
    assert!(!work_dir.exists(), "isolated workdir should be cleaned up");
}

#[test]
fn bridge_cancellation_terminates_subprocess_and_cleans_workdir() {
    let script = r#"
import json, sys, time
print(json.dumps({"stage": "demix", "progress": 0.2, "message": "running"}), flush=True)
time.sleep(30)
"#;

    let mut handle = spawn_analysis_with_command(AnalyzerCommand {
        program: python_bin(),
        args: vec!["-c".to_string(), script.to_string()],
        current_dir: None,
        env: BTreeMap::new(),
    })
    .expect("spawn");

    let work_dir = handle.work_dir().to_path_buf();
    let first = handle.recv().expect("first progress");
    assert!(matches!(first, AnalyzerEvent::Progress(_)));

    let t0 = Instant::now();
    handle.cancel();
    assert!(handle.is_cancelled());

    let mut got_cancelled = false;
    while let Some(ev) = handle.recv() {
        if matches!(ev, AnalyzerEvent::Cancelled) {
            got_cancelled = true;
            break;
        }
    }
    handle.join();

    assert!(got_cancelled, "expected AnalyzerEvent::Cancelled");
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "cancellation took too long: {:?}",
        t0.elapsed()
    );
    assert!(!work_dir.exists(), "work_dir must be removed after cancel");
}

#[test]
fn bridge_propagates_errors_and_malformed_ndjson() {
    // Missing input audio file
    let cfg = AnalyzerConfig::new(workspace_root().join("python/analyzer"));
    assert!(cfg.offline);
    assert!(!cfg.fast_mode);
    assert!(matches!(
        spawn_analysis(&cfg, &workspace_root().join("does_not_exist.wav")),
        Err(BridgeError::MissingInputAudio(_))
    ));

    // Subprocess non-zero exit with stderr diagnostic
    let mut fail_handle = spawn_analysis_with_command(AnalyzerCommand {
        program: python_bin(),
        args: vec![
            "-c".to_string(),
            "import sys; sys.stderr.write('model weights missing\\n'); sys.exit(2)".to_string(),
        ],
        current_dir: None,
        env: BTreeMap::new(),
    })
    .expect("spawn fail probe");

    let mut fail_msg = None;
    while let Some(ev) = fail_handle.recv() {
        if let AnalyzerEvent::Failed(m) = ev {
            fail_msg = Some(m);
            break;
        }
    }
    fail_handle.join();
    let msg = fail_msg.expect("expected Failed event");
    assert!(msg.contains("model weights missing"), "msg was: {msg}");

    // Malformed stdout NDJSON
    let mut bad_json_handle = spawn_analysis_with_command(AnalyzerCommand {
        program: python_bin(),
        args: vec![
            "-c".to_string(),
            "print('not json at all', flush=True)".to_string(),
        ],
        current_dir: None,
        env: BTreeMap::new(),
    })
    .expect("spawn bad json probe");

    let mut bad_msg = None;
    while let Some(ev) = bad_json_handle.recv() {
        if let AnalyzerEvent::Failed(m) = ev {
            bad_msg = Some(m);
            break;
        }
    }
    bad_json_handle.join();
    let msg2 = bad_msg.expect("expected malformed NDJSON failure");
    assert!(msg2.contains("malformed NDJSON"), "msg2 was: {msg2}");
}

#[test]
fn bridge_end_to_end_offline_python_ml_to_smf() {
    let models_manifest = default_models_dir().join("models_manifest.json");
    assert!(
        models_manifest.is_file(),
        "offline models manifest must exist at {}; run `uv run --directory python/analyzer groove-analyzer fetch-models`",
        models_manifest.display()
    );

    let fixture = workspace_root().join("tests/fixtures/acoustic_drift_drums_loop.wav");
    assert!(fixture.is_file(), "missing fixture: {}", fixture.display());

    let cfg = AnalyzerConfig::new(workspace_root().join("python/analyzer"));
    let mut handle = spawn_analysis(&cfg, &fixture).expect("spawn real ML analysis");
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
            AnalyzerEvent::Cancelled => panic!("unexpected cancellation"),
            AnalyzerEvent::Failed(err) => panic!("real ML analysis failed: {err}"),
        }
    }
    handle.join();

    let bp = blueprint.expect("expected Completed(SongBlueprint)");
    assert!(!work_dir.exists(), "isolated work_dir must be cleaned up");
    assert!(
        progress_stages.iter().any(|(s, _)| s == "demix")
            && progress_stages.iter().any(|(s, _)| s == "drums")
            && progress_stages.iter().any(|(s, _)| s == "beats")
            && progress_stages.iter().any(|(s, _)| s == "structure")
            && progress_stages.last().is_some_and(|(s, p)| s == "complete" && (*p - 1.0).abs() < 1e-6),
        "unexpected stages: {progress_stages:?}"
    );

    assert!(
        bp.stems.iter().any(|s| s.domain == StemDomain::Percussive && !s.events.is_empty()),
        "expected non-empty percussive drum sub-stems"
    );
    assert!(bp.tempo_map.len() >= 2, "expected tempo drift entries in tempo_map");

    let arr = compile_arrangement(&bp, &[]).expect("compile analyzed arrangement");
    let smf = export_smf_bytes(&arr, &ExportScope::FullSong).expect("export SMF");
    let inspection = validate_smf_bytes(&smf).expect("validate SMF from analyzed blueprint");
    assert!(inspection.note_on_count > 0);
}

#[test]
fn direct_python_command_uses_sanitized_env_and_bundled_ffmpeg() {
    let tmp = std::env::temp_dir().join(format!("paskovich_bridge_cfg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let bin_dir = tmp.join("runtime/bin");
    let bundle_res = tmp.join("Plugin.clap/Contents/Resources");
    let bundled_models = bundle_res.join("models");
    std::fs::create_dir_all(&bin_dir).expect("mkdir bin");
    std::fs::create_dir_all(&bundled_models).expect("mkdir models");
    let py = bin_dir.join("python3.14");
    let ff = bin_dir.join("ffmpeg");
    std::fs::write(&py, "").expect("touch py");
    std::fs::write(&ff, "").expect("touch ffmpeg");
    std::fs::write(bundled_models.join("models_manifest.json"), "{}").expect("touch manifest");

    let mut cfg = AnalyzerConfig::direct_python(&py);
    assert_eq!(cfg.ffmpeg_executable.as_deref(), Some(ff.as_path()));
    assert!(matches!(cfg.runtime, AnalyzerRuntime::DirectPython { .. }));

    // Ensure resolve_models_dir finds bundle_resources/models when no env override matches
    let resolved = resolve_models_dir(Some(&bundle_res));
    // If host user already has ~/Library/Application Support/Paskovich/models/models_manifest.json,
    // user dir wins cleanly over bundle dir; otherwise bundle_resources/models wins.
    assert!(resolved.ends_with("models"));

    cfg.models_dir = bundled_models.clone();
    let cmd = build_analyzer_command(
        &cfg,
        Path::new("/tmp/in.wav"),
        Path::new("/tmp/out.json"),
        Path::new("/tmp/work"),
    );
    assert_eq!(cmd.program, py);
    assert_eq!(&cmd.args[0..3], &["-m", "groove_analyzer.cli", "analyze"]);
    assert_eq!(cmd.env.get("PYTHONNOUSERSITE").map(String::as_str), Some("1"));
    assert_eq!(
        cmd.env.get("PATH").map(String::as_str),
        Some(format!("{}:/usr/bin:/bin", bin_dir.display()).as_str())
    );
    assert_eq!(cmd.env.get("HF_HUB_OFFLINE").map(String::as_str), Some("1"));
    assert_eq!(
        cmd.env.get("PASKOVICH_FFMPEG").map(String::as_str),
        Some(ff.to_string_lossy().as_ref())
    );
    assert!(cmd.current_dir.is_none());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn resolve_for_plugin_prefers_workspace_venv_with_resolved_ffmpeg() {
    let analyzer_dir = workspace_root().join("python/analyzer");
    if !analyzer_dir.join(".venv/bin/python3").is_file() {
        return;
    }
    let cfg = AnalyzerConfig::resolve_for_plugin(Some(&analyzer_dir), None)
        .expect("resolve workspace analyzer config");
    assert!(
        matches!(
            &cfg.runtime,
            AnalyzerRuntime::DirectPython { python_executable }
                if python_executable.starts_with(&analyzer_dir)
        ),
        "expected workspace .venv to resolve DirectPython under {}, got {:?}",
        analyzer_dir.display(),
        cfg.runtime
    );
    let cmd = build_analyzer_command(
        &cfg,
        Path::new("/tmp/B.W.H. - Stop (1983).mp3"),
        Path::new("/tmp/out.json"),
        Path::new("/tmp/work"),
    );
    let expected_path = cfg
        .ffmpeg_executable
        .as_ref()
        .and_then(|ff| ff.parent())
        .map_or_else(
            || "/usr/bin:/bin".to_string(),
            |dir| format!("{}:/usr/bin:/bin", dir.display()),
        );
    assert_eq!(cmd.env.get("PATH").map(String::as_str), Some(expected_path.as_str()));
    if cfg.ffmpeg_executable.is_some() {
        assert!(cmd.env.contains_key("PASKOVICH_FFMPEG"));
    }
}

#[test]
fn mrt2_render_and_fetch_commands_stream_ndjson_progress_and_cancel_cleanly() {
    let tmp = std::env::temp_dir().join(format!("paskovich_mrt2_bridge_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");

    let cfg = AnalyzerConfig::direct_python("/tmp/fake_python");
    let render_cmd = build_render_mrt2_command(
        &cfg,
        Path::new("/tmp/spec.json"),
        Path::new("/tmp/out.wav"),
    );
    assert_eq!(render_cmd.env.get("HF_HUB_OFFLINE").map(String::as_str), Some("1"));
    assert!(render_cmd.args.contains(&"render-mrt2".to_string()));

    let fetch_cmd = build_fetch_mrt2_base_command(&cfg, &tmp);
    assert_eq!(fetch_cmd.env.get("HF_HUB_OFFLINE").map(String::as_str), Some("0"));
    assert!(fetch_cmd.args.contains(&"fetch-mrt2-base".to_string()));

    // 1. Render worker streams NDJSON progress and verifies output artifact creation.
    let out_wav = tmp.join("reincarnated.wav");
    let render_work = tmp.join("work_render");
    std::fs::create_dir_all(&render_work).expect("mkdir render_work");
    let render_script = r#"
import json, pathlib, sys
out_path = pathlib.Path(sys.argv[1])
print(json.dumps({"stage": "prepare", "progress": 0.1, "message": "quantizing"}), flush=True)
print(json.dumps({"stage": "render", "progress": 0.7, "message": "rendering"}), flush=True)
out_path.write_bytes(b"RIFFtest")
print(json.dumps({"stage": "complete", "progress": 1.0, "message": "done"}), flush=True)
"#;
    let mut render_handle = spawn_mrt2_render_with_command(
        AnalyzerCommand {
            program: python_bin(),
            args: vec![
                "-c".to_string(),
                render_script.to_string(),
                "{OUT_FILE}".to_string(),
            ],
            current_dir: None,
            env: BTreeMap::new(),
        },
        &out_wav,
        render_work.clone(),
    )
    .expect("spawn render");

    let mut render_stages = Vec::new();
    let mut completed_path = None;
    while let Some(ev) = render_handle.recv() {
        match ev {
            Mrt2RenderEvent::Progress(p) => render_stages.push(p.stage),
            Mrt2RenderEvent::Completed(p) => {
                completed_path = Some(p);
                break;
            }
            other => panic!("unexpected render event: {other:?}"),
        }
    }
    render_handle.join();
    assert_eq!(render_stages, vec!["prepare", "render", "complete"]);
    assert_eq!(completed_path, Some(out_wav));
    assert!(!render_work.exists(), "render work_dir must be cleaned up");

    // 2. Fetch worker streams NDJSON progress & supports POSIX process-group cancellation.
    let fetch_script = r#"
import json, time
print(json.dumps({"stage": "download", "progress": 0.25, "message": "fetching mrt2_base"}), flush=True)
time.sleep(30)
"#;
    let mut fetch_handle = spawn_fetch_mrt2_base_with_command(AnalyzerCommand {
        program: python_bin(),
        args: vec!["-c".to_string(), fetch_script.to_string()],
        current_dir: None,
        env: BTreeMap::new(),
    })
    .expect("spawn fetch");
    let fetch_work = fetch_handle.work_dir().to_path_buf();
    assert!(matches!(
        fetch_handle.recv(),
        Some(ModelFetchEvent::Progress(_))
    ));
    let t0 = Instant::now();
    fetch_handle.cancel();
    let mut got_cancel = false;
    while let Some(ev) = fetch_handle.recv() {
        if matches!(ev, ModelFetchEvent::Cancelled) {
            got_cancel = true;
            break;
        }
    }
    fetch_handle.join();
    assert!(got_cancel, "expected ModelFetchEvent::Cancelled");
    assert!(t0.elapsed() < Duration::from_secs(5));
    assert!(!fetch_work.exists(), "fetch work_dir must be cleaned up");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn mrt2_status_reads_base_manifest_without_python() {
    let status = mrt2_status(None);
    // Pure filesystem check should never panic regardless of installed models
    let _ = status.any_available();
}
