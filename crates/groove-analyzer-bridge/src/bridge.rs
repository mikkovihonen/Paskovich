use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use groove_ir::SongBlueprint;
use serde::{Deserialize, Serialize};
use thiserror::Error;

static JOB_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Errors emitted by the analyzer bridge configuration or spawn setup.
#[derive(Debug, Error)]
pub enum BridgeError {
    #[error("input audio path does not exist: {0}")]
    MissingInputAudio(PathBuf),

    #[error("failed to create temporary analyzer workdir {path}: {source}")]
    WorkDirCreate {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to spawn analyzer worker thread: {0}")]
    ThreadSpawn(#[from] std::io::Error),
}

/// NDJSON progress payload emitted on stdout by `groove-analyzer analyze --progress-ndjson`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalyzerProgress {
    pub stage: String,
    pub progress: f64,
    pub message: String,
}

/// Asynchronous events streamed from the dedicated analyzer OS thread to the caller.
#[derive(Debug, Clone, PartialEq)]
pub enum AnalyzerEvent {
    Progress(AnalyzerProgress),
    Completed(Box<SongBlueprint>),
    Cancelled,
    Failed(String),
}

/// Configuration for invoking the offline `uv` Python analyzer sidecar.
#[derive(Debug, Clone)]
pub struct AnalyzerConfig {
    pub uv_executable: PathBuf,
    pub analyzer_dir: PathBuf,
    pub models_dir: PathBuf,
    pub fast_mode: bool,
    pub offline: bool,
    pub extra_env: BTreeMap<String, String>,
}

impl AnalyzerConfig {
    /// Construct a default config pointing to `analyzer_dir` and `~/Library/Application Support/GrooveBlueprint/models`.
    #[must_use]
    pub fn new(analyzer_dir: impl Into<PathBuf>) -> Self {
        Self {
            uv_executable: PathBuf::from("uv"),
            analyzer_dir: analyzer_dir.into(),
            models_dir: default_models_dir(),
            fast_mode: false,
            offline: true,
            extra_env: BTreeMap::new(),
        }
    }
}

/// Resolve `~/Library/Application Support/GrooveBlueprint/models`.
#[must_use]
pub fn default_models_dir() -> PathBuf {
    let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("/tmp"), PathBuf::from);
    home.join("Library/Application Support/GrooveBlueprint/models")
}

/// Fully resolved subprocess invocation used internally (and testable in unit tests).
#[derive(Debug, Clone)]
pub struct AnalyzerCommand {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub current_dir: Option<PathBuf>,
    pub env: BTreeMap<String, String>,
}

/// Handle to a running dedicated OS-thread analysis job.
pub struct AnalyzerJobHandle {
    cancel_flag: Arc<AtomicBool>,
    child_pid: Arc<Mutex<Option<u32>>>,
    rx: mpsc::Receiver<AnalyzerEvent>,
    worker: Option<JoinHandle<()>>,
    work_dir: PathBuf,
}

impl AnalyzerJobHandle {
    /// Request cancellation of the running ML subprocess and worker thread.
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
        if let Ok(guard) = self.child_pid.lock()
            && let Some(pid) = *guard
        {
            // Terminate subprocess promptly via SIGTERM; the worker thread also calls Child::kill.
            let _ = Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }

    /// True once cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Acquire)
    }

    /// Unique per-job isolated work directory path.
    #[must_use]
    pub fn work_dir(&self) -> &Path {
        &self.work_dir
    }

    /// Non-blocking poll for the next [`AnalyzerEvent`] (intended for GUI frame loops).
    #[must_use]
    pub fn try_recv(&self) -> Option<AnalyzerEvent> {
        self.rx.try_recv().ok()
    }

    /// Blocking receive for the next [`AnalyzerEvent`]; returns `None` when channel closes.
    #[must_use]
    pub fn recv(&self) -> Option<AnalyzerEvent> {
        self.rx.recv().ok()
    }

    /// Wait for the dedicated worker thread to exit and clean up.
    pub fn join(&mut self) {
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AnalyzerJobHandle {
    fn drop(&mut self) {
        self.cancel();
        self.join();
    }
}

fn generate_unique_job_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let nb = nanos.to_le_bytes();
    let seq = JOB_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = u64::from(std::process::id());
    let lo_u64 = u64::from_le_bytes([nb[0], nb[1], nb[2], nb[3], nb[4], nb[5], nb[6], nb[7]]);
    let mixed = lo_u64 ^ pid.rotate_left(17) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mb = mixed.to_le_bytes();
    let sb = seq.to_le_bytes();
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        mb[0], mb[1], mb[2], mb[3],
        mb[4], mb[5],
        (mb[6] & 0x0f) | 0x40, mb[7],
        (sb[0] & 0x3f) | 0x80, sb[1],
        sb[2], sb[3], sb[4], sb[5], nb[8], nb[9]
    )
}

fn create_isolated_work_dir() -> Result<(PathBuf, String), BridgeError> {
    let job_id = generate_unique_job_id();
    let work_dir = std::env::temp_dir().join(format!("groove-blueprint-{job_id}"));
    std::fs::create_dir_all(&work_dir).map_err(|source| BridgeError::WorkDirCreate {
        path: work_dir.clone(),
        source,
    })?;
    Ok((work_dir, job_id))
}

fn read_bounded_stderr(stderr: impl Read + Send + 'static) -> JoinHandle<String> {
    thread::spawn(move || {
        let reader = BufReader::new(stderr);
        let mut buf = Vec::new();
        let _ = reader.take(64 * 1024).read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).into_owned()
    })
}

fn read_stdout_ndjson(
    stdout: impl Read + Send + 'static,
    tx: mpsc::Sender<AnalyzerEvent>,
    cancel_flag: Arc<AtomicBool>,
) -> JoinHandle<Result<(), String>> {
    thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line_res in reader.lines() {
            if cancel_flag.load(Ordering::Acquire) {
                return Ok(());
            }
            let line = match line_res {
                Ok(l) => l,
                Err(e) => return Err(format!("failed reading analyzer stdout: {e}")),
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<AnalyzerProgress>(trimmed) {
                Ok(mut prog) => {
                    prog.progress = prog.progress.clamp(0.0, 1.0);
                    if tx.send(AnalyzerEvent::Progress(prog)).is_err() {
                        return Ok(());
                    }
                }
                Err(err) => {
                    return Err(format!(
                        "malformed NDJSON progress line from analyzer: {err}; line={trimmed:?}"
                    ));
                }
            }
        }
        Ok(())
    })
}

fn build_uv_command(
    config: &AnalyzerConfig,
    input_audio: &Path,
    out_json: &Path,
    work_dir: &Path,
) -> AnalyzerCommand {
    let mut args = vec![
        "run".to_string(),
        "--directory".to_string(),
        config.analyzer_dir.display().to_string(),
        "groove-analyzer".to_string(),
        "analyze".to_string(),
        input_audio.display().to_string(),
        "--out".to_string(),
        out_json.display().to_string(),
        "--work-dir".to_string(),
        work_dir.display().to_string(),
        "--models-dir".to_string(),
        config.models_dir.display().to_string(),
        "--progress-ndjson".to_string(),
    ];
    if config.fast_mode {
        args.push("--fast".to_string());
    }

    let mut env = config.extra_env.clone();
    env.insert("PYTHONUNBUFFERED".to_string(), "1".to_string());
    if config.offline {
        env.insert("HF_HUB_OFFLINE".to_string(), "1".to_string());
    }

    AnalyzerCommand {
        program: config.uv_executable.clone(),
        args,
        current_dir: Some(config.analyzer_dir.clone()),
        env,
    }
}

fn wait_for_child_or_cancel(
    child: &mut Child,
    cancel_flag: &AtomicBool,
    child_pid: &Mutex<Option<u32>>,
    tx: &mpsc::Sender<AnalyzerEvent>,
) -> Option<std::process::ExitStatus> {
    loop {
        if cancel_flag.load(Ordering::Acquire) {
            let _ = child.kill();
            let _ = child.wait();
            if let Ok(mut guard) = child_pid.lock() {
                *guard = None;
            }
            let _ = tx.send(AnalyzerEvent::Cancelled);
            return None;
        }

        match child.try_wait() {
            Ok(Some(st)) => return Some(st),
            Ok(None) => thread::sleep(Duration::from_millis(25)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                if let Ok(mut guard) = child_pid.lock() {
                    *guard = None;
                }
                let _ = tx.send(AnalyzerEvent::Failed(format!(
                    "error waiting for analyzer process: {e}"
                )));
                return None;
            }
        }
    }
}

fn run_sidecar_worker(
    cmd_spec: &AnalyzerCommand,
    out_json: &Path,
    work_dir: PathBuf,
    cancel_flag: &Arc<AtomicBool>,
    child_pid: &Arc<Mutex<Option<u32>>>,
    tx: &mpsc::Sender<AnalyzerEvent>,
) {
    struct WorkDirGuard(PathBuf);
    impl Drop for WorkDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = WorkDirGuard(work_dir);

    let mut cmd = Command::new(&cmd_spec.program);
    cmd.args(&cmd_spec.args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = &cmd_spec.current_dir {
        cmd.current_dir(dir);
    }
    for (k, v) in &cmd_spec.env {
        cmd.env(k, v);
    }

    let mut child: Child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = tx.send(AnalyzerEvent::Failed(format!(
                "failed to spawn analyzer process ({}): {e}",
                cmd_spec.program.display()
            )));
            return;
        }
    };

    if let Ok(mut guard) = child_pid.lock() {
        *guard = Some(child.id());
    }

    let stdout_handle = child
        .stdout
        .take()
        .map(|out| read_stdout_ndjson(out, tx.clone(), Arc::clone(cancel_flag)));
    let stderr_handle = child.stderr.take().map(read_bounded_stderr);

    let Some(status) = wait_for_child_or_cancel(&mut child, cancel_flag, child_pid, tx) else {
        if let Some(h) = stdout_handle {
            let _ = h.join();
        }
        if let Some(h) = stderr_handle {
            let _ = h.join();
        }
        return;
    };

    if let Ok(mut guard) = child_pid.lock() {
        *guard = None;
    }

    let stdout_res = stdout_handle
        .map_or(Ok(()), |h| h.join().unwrap_or_else(|_| Err("stdout reader panicked".into())));
    let stderr_text = stderr_handle
        .map_or_else(String::new, |h| h.join().unwrap_or_default());

    if cancel_flag.load(Ordering::Acquire) {
        let _ = tx.send(AnalyzerEvent::Cancelled);
        return;
    }

    if !status.success() {
        let _ = tx.send(AnalyzerEvent::Failed(format!(
            "analyzer exited with status {status}: {}",
            stderr_text.trim()
        )));
        return;
    }

    if let Err(err) = stdout_res {
        let _ = tx.send(AnalyzerEvent::Failed(err));
        return;
    }

    let json_str = match std::fs::read_to_string(out_json) {
        Ok(s) => s,
        Err(e) => {
            let _ = tx.send(AnalyzerEvent::Failed(format!(
                "analyzer completed but output blueprint missing at {}: {e}",
                out_json.display()
            )));
            return;
        }
    };

    match SongBlueprint::from_json_str(&json_str) {
        Ok(bp) => {
            let _ = tx.send(AnalyzerEvent::Completed(Box::new(bp)));
        }
        Err(e) => {
            let _ = tx.send(AnalyzerEvent::Failed(format!(
                "analyzer produced invalid blueprint JSON: {e}"
            )));
        }
    }
}

/// Spawn a dedicated, cancellable OS thread running `uv run groove-analyzer analyze`.
///
/// # Errors
/// Returns [`BridgeError`] if `input_audio` is missing, the unique UUID workdir cannot be created,
/// or the OS worker thread fails to spawn.
pub fn spawn_analysis(
    config: &AnalyzerConfig,
    input_audio: &Path,
) -> Result<AnalyzerJobHandle, BridgeError> {
    if !input_audio.is_file() {
        return Err(BridgeError::MissingInputAudio(input_audio.to_path_buf()));
    }
    let (work_dir, _job_id) = create_isolated_work_dir()?;
    let out_json = work_dir.join("blueprint.json");
    let cmd = build_uv_command(config, input_audio, &out_json, &work_dir);
    spawn_analysis_internal(cmd, out_json, work_dir)
}

/// Spawn an analyzer job using an explicit [`AnalyzerCommand`] (useful for integration tests).
///
/// The placeholder tokens `"{OUT_JSON}"` and `"{WORK_DIR}"` in `cmd.args` are substituted with
/// the generated isolated temp directory paths if present.
///
/// # Errors
/// Returns [`BridgeError`] if the workdir or worker thread fails to initialize.
pub fn spawn_analysis_with_command(mut cmd: AnalyzerCommand) -> Result<AnalyzerJobHandle, BridgeError> {
    let (work_dir, _job_id) = create_isolated_work_dir()?;
    let out_json = work_dir.join("blueprint.json");
    let out_str = out_json.display().to_string();
    let work_str = work_dir.display().to_string();
    for arg in &mut cmd.args {
        if arg.contains("{OUT_JSON}") {
            *arg = arg.replace("{OUT_JSON}", &out_str);
        }
        if arg.contains("{WORK_DIR}") {
            *arg = arg.replace("{WORK_DIR}", &work_str);
        }
    }
    spawn_analysis_internal(cmd, out_json, work_dir)
}

fn spawn_analysis_internal(
    cmd: AnalyzerCommand,
    out_json: PathBuf,
    work_dir: PathBuf,
) -> Result<AnalyzerJobHandle, BridgeError> {
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let child_pid = Arc::new(Mutex::new(None));
    let (tx, rx) = mpsc::channel();

    let worker_cancel = Arc::clone(&cancel_flag);
    let worker_pid = Arc::clone(&child_pid);
    let worker_work_dir = work_dir.clone();

    let worker = thread::Builder::new()
        .name("groove-analyzer-sidecar".to_string())
        .spawn(move || {
            run_sidecar_worker(
                &cmd,
                &out_json,
                worker_work_dir,
                &worker_cancel,
                &worker_pid,
                &tx,
            );
        })?;

    Ok(AnalyzerJobHandle {
        cancel_flag,
        child_pid,
        rx,
        worker: Some(worker),
        work_dir,
    })
}
