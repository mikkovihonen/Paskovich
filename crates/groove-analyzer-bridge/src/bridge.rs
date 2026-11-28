use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use groove_ir::SongBlueprint;
use groove_synth::Mrt2RenderSpec;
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

/// Analyzer sidecar execution strategy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnalyzerRuntime {
    /// Development workspace invocation via `uv run --directory <analyzer_dir> groove-analyzer ...`.
    Uv {
        uv_executable: PathBuf,
        analyzer_dir: PathBuf,
    },
    /// Packaged standalone invocation via `<python_executable> -m groove_analyzer.cli ...` (no `uv`).
    DirectPython { python_executable: PathBuf },
}

/// Configuration for invoking the offline Python analyzer sidecar.
#[derive(Debug, Clone)]
pub struct AnalyzerConfig {
    pub runtime: AnalyzerRuntime,
    pub models_dir: PathBuf,
    pub ffmpeg_executable: Option<PathBuf>,
    pub fast_mode: bool,
    pub offline: bool,
    pub extra_env: BTreeMap<String, String>,
}

impl AnalyzerConfig {
    /// Construct a workspace `uv` config pointing to `analyzer_dir` and resolved models dir.
    #[must_use]
    pub fn new(analyzer_dir: impl Into<PathBuf>) -> Self {
        let dir = analyzer_dir.into();
        let ffmpeg_executable = resolve_dev_ffmpeg(Some(&dir), None);
        Self {
            runtime: AnalyzerRuntime::Uv {
                uv_executable: resolve_uv_executable(),
                analyzer_dir: dir,
            },
            models_dir: default_models_dir(),
            ffmpeg_executable,
            fast_mode: false,
            offline: true,
            extra_env: BTreeMap::new(),
        }
    }

    /// Construct a standalone embedded-Python config (no `uv` required).
    #[must_use]
    pub fn direct_python(python_executable: impl Into<PathBuf>) -> Self {
        let python = python_executable.into();
        let ffmpeg_executable = resolve_packaged_ffmpeg(&python);
        Self {
            runtime: AnalyzerRuntime::DirectPython {
                python_executable: python,
            },
            models_dir: default_models_dir(),
            ffmpeg_executable,
            fast_mode: false,
            offline: true,
            extra_env: BTreeMap::new(),
        }
    }

    /// Resolve runtime and models directory for shipped plugins or local dev checkouts.
    ///
    /// Priority order for runtime:
    /// 1. `PASKOVICH_PYTHON` env override (`DirectPython`)
    /// 2. `PASKOVICH_ANALYZER_DIR` / `GROOVE_ANALYZER_DIR` env override (`.venv` `DirectPython` or `Uv`)
    /// 3. When running unbundled (`bundle_resources` is `None`, e.g. `cargo test` / CLI dev),
    ///    prefer workspace checkouts (`workspace_analyzer_hint` or `./python/analyzer`) before installed runtimes
    /// 4. User runtime: `~/Library/Application Support/Paskovich/runtime/bin/python3.14`
    /// 5. Bundle resources runtime: `<bundle_resources>/runtime/bin/python3.14`
    /// 6. Developer workspace checkouts (`workspace_analyzer_hint`) for bundled dev installs
    /// 7. System shared runtime: `/Library/Application Support/Paskovich/runtime/bin/python3.14`
    #[must_use]
    pub fn resolve_for_plugin(
        workspace_analyzer_hint: Option<&Path>,
        bundle_resources: Option<&Path>,
    ) -> Option<Self> {
        let models_dir = resolve_models_dir(bundle_resources);

        if let Some(py) = std::env::var_os("PASKOVICH_PYTHON").map(PathBuf::from)
            && py.is_file()
        {
            let mut cfg = Self::direct_python(py);
            cfg.models_dir = models_dir;
            if cfg.ffmpeg_executable.is_none() {
                cfg.ffmpeg_executable =
                    resolve_dev_ffmpeg(workspace_analyzer_hint, bundle_resources);
            }
            return Some(cfg);
        }

        for env_key in ["PASKOVICH_ANALYZER_DIR", "GROOVE_ANALYZER_DIR"] {
            if let Some(dir) = std::env::var_os(env_key).map(PathBuf::from)
                && let Some(cfg) =
                    resolve_workspace_analyzer_config(&dir, bundle_resources, models_dir.clone())
            {
                return Some(cfg);
            }
        }

        if bundle_resources.is_none()
            && let Some(cfg) = resolve_dev_candidates(workspace_analyzer_hint, None, &models_dir)
        {
            return Some(cfg);
        }

        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from)
            && let Some(cfg) = try_packaged_runtime(
                home.join("Library/Application Support/Paskovich/runtime/bin/python3.14"),
                bundle_resources,
                &models_dir,
            )
        {
            return Some(cfg);
        }
        if let Some(res) = bundle_resources
            && let Some(cfg) = try_packaged_runtime(
                res.join("runtime/bin/python3.14"),
                bundle_resources,
                &models_dir,
            )
        {
            return Some(cfg);
        }

        if let Some(cfg) =
            resolve_dev_candidates(workspace_analyzer_hint, bundle_resources, &models_dir)
        {
            return Some(cfg);
        }

        try_packaged_runtime(
            PathBuf::from("/Library/Application Support/Paskovich/runtime/bin/python3.14"),
            bundle_resources,
            &models_dir,
        )
    }
}

fn try_packaged_runtime(
    candidate: PathBuf,
    bundle_resources: Option<&Path>,
    models_dir: &Path,
) -> Option<AnalyzerConfig> {
    if !candidate.is_file() {
        return None;
    }
    let mut cfg = AnalyzerConfig::direct_python(candidate);
    if cfg.ffmpeg_executable.is_none() {
        cfg.ffmpeg_executable = resolve_packaged_ffmpeg_from_resources(bundle_resources);
    }
    cfg.models_dir = models_dir.to_path_buf();
    Some(cfg)
}

fn resolve_dev_candidates(
    workspace_analyzer_hint: Option<&Path>,
    bundle_resources: Option<&Path>,
    models_dir: &Path,
) -> Option<AnalyzerConfig> {
    if let Some(dev_dir) = workspace_analyzer_hint
        && let Some(cfg) =
            resolve_workspace_analyzer_config(dev_dir, bundle_resources, models_dir.to_path_buf())
    {
        return Some(cfg);
    }
    let cwd_rel = PathBuf::from("python/analyzer");
    resolve_workspace_analyzer_config(&cwd_rel, bundle_resources, models_dir.to_path_buf())
}

fn resolve_packaged_ffmpeg(python_executable: &Path) -> Option<PathBuf> {
    if let Some(env_ff) = std::env::var_os("PASKOVICH_FFMPEG")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        && env_ff.is_file()
    {
        return Some(env_ff);
    }
    python_executable
        .parent()
        .map(|bin| bin.join("ffmpeg"))
        .filter(|p| p.is_file())
}

fn resolve_packaged_ffmpeg_from_resources(bundle_resources: Option<&Path>) -> Option<PathBuf> {
    let res = bundle_resources?;
    for rel in ["bin/ffmpeg", "runtime/bin/ffmpeg"] {
        let cand = res.join(rel);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn resolve_dev_ffmpeg(
    analyzer_dir: Option<&Path>,
    bundle_resources: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(env_ff) = std::env::var_os("PASKOVICH_FFMPEG")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        && env_ff.is_file()
    {
        return Some(env_ff);
    }
    if let Some(res_ff) = resolve_packaged_ffmpeg_from_resources(bundle_resources) {
        return Some(res_ff);
    }
    if let Some(dir) = analyzer_dir {
        let venv_ff = dir.join(".venv/bin/ffmpeg");
        if venv_ff.is_file() {
            return Some(venv_ff);
        }
        if let Some(repo_root) = dir.parent().and_then(Path::parent) {
            for rel in [
                "target/dist/ffmpeg-stage/bin/ffmpeg",
                "target/dist/staging/runtime_root/Library/Application Support/Paskovich/runtime/bin/ffmpeg",
            ] {
                let cand = repo_root.join(rel);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    if let Some(home_ff) = std::env::var_os("HOME")
        .map(PathBuf::from)
        .map(|h| h.join("Library/Application Support/Paskovich/runtime/bin/ffmpeg"))
        .filter(|p| p.is_file())
    {
        return Some(home_ff);
    }
    for sys_cand in [
        "/Library/Application Support/Paskovich/runtime/bin/ffmpeg",
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
    ] {
        let cand = PathBuf::from(sys_cand);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn resolve_workspace_analyzer_config(
    analyzer_dir: &Path,
    bundle_resources: Option<&Path>,
    models_dir: PathBuf,
) -> Option<AnalyzerConfig> {
    if !analyzer_dir.join("pyproject.toml").is_file() {
        return None;
    }
    let ffmpeg_executable = resolve_dev_ffmpeg(Some(analyzer_dir), bundle_resources);
    for bin_name in [".venv/bin/python3", ".venv/bin/python3.14", ".venv/bin/python"] {
        let venv_py = analyzer_dir.join(bin_name);
        if venv_py.is_file() {
            return Some(AnalyzerConfig {
                runtime: AnalyzerRuntime::DirectPython {
                    python_executable: venv_py,
                },
                models_dir,
                ffmpeg_executable,
                fast_mode: false,
                offline: true,
                extra_env: BTreeMap::new(),
            });
        }
    }
    let mut cfg = AnalyzerConfig::new(analyzer_dir);
    cfg.models_dir = models_dir;
    if cfg.ffmpeg_executable.is_none() {
        cfg.ffmpeg_executable = ffmpeg_executable;
    }
    Some(cfg)
}

fn resolve_uv_executable() -> PathBuf {
    if let Some(env_uv) = std::env::var_os("PASKOVICH_UV").map(PathBuf::from)
        && env_uv.is_file()
    {
        return env_uv;
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("uv");
            if cand.is_file() {
                return cand;
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        let local_uv = home.join(".local/bin/uv");
        if local_uv.is_file() {
            return local_uv;
        }
    }
    for common in ["/opt/homebrew/bin/uv", "/usr/local/bin/uv"] {
        let cand = PathBuf::from(common);
        if cand.is_file() {
            return cand;
        }
    }
    PathBuf::from("uv")
}

/// Resolve `<bundle>.{clap,vst3,component,app}/Contents/Resources` from an in-binary static marker.
#[cfg(target_os = "macos")]
#[must_use]
pub fn resolve_bundle_resources_dir<T: Sync>(marker: &'static T) -> Option<PathBuf> {
    use std::ffi::{CStr, c_char, c_int, c_void};

    #[repr(C)]
    struct DlInfo {
        fname: *const c_char,
        fbase: *mut c_void,
        sname: *const c_char,
        saddr: *mut c_void,
    }

    unsafe extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
    }

    let mut info = DlInfo {
        fname: std::ptr::null(),
        fbase: std::ptr::null_mut(),
        sname: std::ptr::null(),
        saddr: std::ptr::null_mut(),
    };
    let addr = std::ptr::from_ref(marker).cast::<c_void>();
    // SAFETY: `addr` points to a `'static` item inside the loaded image and `info` is valid stack memory.
    let ok = unsafe { dladdr(addr, &raw mut info) };
    if ok == 0 || info.fname.is_null() {
        return None;
    }
    // SAFETY: macOS `dladdr` sets `fname` to a valid NUL-terminated static path when returning non-zero.
    let fname = unsafe { CStr::from_ptr(info.fname) }.to_str().ok()?;
    let bin_path = Path::new(fname);
    let macos_dir = bin_path.parent()?;
    if macos_dir.file_name().and_then(|s| s.to_str()) != Some("MacOS") {
        return None;
    }
    let contents_dir = macos_dir.parent()?;
    Some(contents_dir.join("Resources"))
}

/// Stub returning `None` on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
#[must_use]
pub fn resolve_bundle_resources_dir<T: Sync>(_marker: &'static T) -> Option<PathBuf> {
    None
}

/// Resolve the active offline models directory in priority order:
/// 1. `PASKOVICH_MODELS_DIR` / `GROOVE_MODELS_DIR`
/// 2. `~/Library/Application Support/Paskovich/models` (when `models_manifest.json` exists)
/// 3. `<bundle_resources>/models` (when `models_manifest.json` exists)
/// 4. `/Library/Application Support/Paskovich/models` (when `models_manifest.json` exists)
/// 5. Fallback default: `~/Library/Application Support/Paskovich/models`
#[must_use]
pub fn resolve_models_dir(bundle_resources: Option<&Path>) -> PathBuf {
    for env_key in ["PASKOVICH_MODELS_DIR", "GROOVE_MODELS_DIR"] {
        if let Some(val) = std::env::var_os(env_key).filter(|v| !v.is_empty()) {
            return PathBuf::from(val);
        }
    }

    let user_dir = std::env::var_os("HOME")
        .map_or_else(|| PathBuf::from("/tmp"), PathBuf::from)
        .join("Library/Application Support/Paskovich/models");
    if user_dir.join("models_manifest.json").is_file() {
        return user_dir;
    }

    if let Some(res) = bundle_resources {
        let bundled = res.join("models");
        if bundled.join("models_manifest.json").is_file() {
            return bundled;
        }
    }

    let system_dir = PathBuf::from("/Library/Application Support/Paskovich/models");
    if system_dir.join("models_manifest.json").is_file() {
        return system_dir;
    }

    user_dir
}

/// Resolve default offline models directory (`resolve_models_dir(None)`).
#[must_use]
pub fn default_models_dir() -> PathBuf {
    resolve_models_dir(None)
}

/// Resolve the user-writable add-on overlay directory (`PASKOVICH_ADDONS_DIR` or
/// `~/Library/Application Support/Paskovich/models/addons`).
///
/// Downloading optional large packs like `mrt2_base` ALWAYS targets this writable overlay
/// so root-owned `/Library/Application Support/Paskovich/models` and signed bundles are
/// never modified or shadowed.
#[must_use]
pub fn default_addons_dir() -> PathBuf {
    if let Some(val) = std::env::var_os("PASKOVICH_ADDONS_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(val);
    }
    std::env::var_os("HOME")
        .map_or_else(|| PathBuf::from("/tmp"), PathBuf::from)
        .join("Library/Application Support/Paskovich/models/addons")
}

/// Availability status of bundled (`mrt2_small`) and user-overlay (`mrt2_base`) MRT2 models.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Mrt2ModelStatus {
    pub has_small: bool,
    pub has_base: bool,
    pub small_dir: Option<PathBuf>,
    pub base_dir: Option<PathBuf>,
}

impl Mrt2ModelStatus {
    /// True when at least one Magenta `RealTime` 2 model tier (`mrt2_small` or `mrt2_base`) is ready.
    #[must_use]
    pub const fn any_available(&self) -> bool {
        self.has_small || self.has_base
    }
}

fn manifest_entry_path(entry: &serde_json::Value, key: &str, base_dir: &Path) -> Option<PathBuf> {
    let raw = entry.get(key)?.as_str()?;
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        Some(p)
    } else {
        Some(base_dir.join(p))
    }
}

fn check_mrt2_entry_files(entry: &serde_json::Value, base_dir: &Path) -> Option<PathBuf> {
    let mlxfn = manifest_entry_path(entry, "mlxfn", base_dir)?;
    let state = manifest_entry_path(entry, "state", base_dir)?;
    if mlxfn.is_file() && state.is_file() {
        mlxfn.parent().map(Path::to_path_buf)
    } else {
        None
    }
}

/// Fast pure-filesystem probe of `mrt2_small` (base manifest) and `mrt2_base` (user overlay).
#[must_use]
pub fn mrt2_status(bundle_resources: Option<&Path>) -> Mrt2ModelStatus {
    let models_dir = resolve_models_dir(bundle_resources);
    let mut status = Mrt2ModelStatus::default();

    if let Ok(raw) = std::fs::read_to_string(models_dir.join("models_manifest.json"))
        && let Ok(manifest) = serde_json::from_str::<serde_json::Value>(&raw)
        && let Some(small_entry) = manifest.get("mrt2_small")
        && let Some(dir) = check_mrt2_entry_files(small_entry, &models_dir)
    {
        status.has_small = true;
        status.small_dir = Some(dir);
    }

    let addon_candidates = [
        default_addons_dir(),
        PathBuf::from("/Library/Application Support/Paskovich/models/addons"),
    ];
    for addon_dir in addon_candidates {
        let overlay_manifest = addon_dir.join("mrt2_base_manifest.json");
        if let Ok(raw) = std::fs::read_to_string(&overlay_manifest)
            && let Ok(manifest) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            let entry = manifest.get("mrt2_base").unwrap_or(&manifest);
            if let Some(dir) = check_mrt2_entry_files(entry, &addon_dir) {
                status.has_base = true;
                status.base_dir = Some(dir);
                break;
            }
        }
    }

    status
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

fn signal_process_group(pgid: u32, sig: libc::c_int) {
    if let Ok(pid_i32) = i32::try_from(pgid)
        && pid_i32 > 0
    {
        #[allow(unsafe_code)]
        unsafe {
            let _ = libc::kill(-pid_i32, sig);
        }
    }
}

impl AnalyzerJobHandle {
    /// Request cancellation of the running ML subprocess and worker thread.
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
        if let Ok(guard) = self.child_pid.lock()
            && let Some(pid) = *guard
        {
            signal_process_group(pid, libc::SIGTERM);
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
    let work_dir = std::env::temp_dir().join(format!("paskovich-{job_id}"));
    std::fs::create_dir_all(&work_dir).map_err(|source| BridgeError::WorkDirCreate {
        path: work_dir.clone(),
        source,
    })?;
    Ok((work_dir, job_id))
}

fn read_bounded_stderr(stderr: impl Read + Send + 'static) -> JoinHandle<String> {
    thread::spawn(move || {
        let mut reader = BufReader::new(stderr);
        let mut buf = Vec::new();
        {
            let mut limited = (&mut reader).take(64 * 1024);
            let _ = limited.read_to_end(&mut buf);
        }
        let _ = std::io::copy(&mut reader, &mut std::io::sink());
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

/// Asynchronous events streamed from `groove-analyzer render-mrt2`.
#[derive(Debug, Clone, PartialEq)]
pub enum Mrt2RenderEvent {
    Progress(AnalyzerProgress),
    Completed(PathBuf),
    Cancelled,
    Failed(String),
}

/// Asynchronous events streamed from `groove-analyzer fetch-mrt2-base`.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelFetchEvent {
    Progress(AnalyzerProgress),
    Completed,
    Cancelled,
    Failed(String),
}

/// Handle to a running dedicated OS-thread MRT2 audio render job.
pub struct Mrt2RenderHandle {
    cancel_flag: Arc<AtomicBool>,
    child_pid: Arc<Mutex<Option<u32>>>,
    rx: mpsc::Receiver<Mrt2RenderEvent>,
    worker: Option<JoinHandle<()>>,
    work_dir: PathBuf,
}

/// Handle to a running dedicated OS-thread `mrt2_base` download job.
pub struct ModelFetchHandle {
    cancel_flag: Arc<AtomicBool>,
    child_pid: Arc<Mutex<Option<u32>>>,
    rx: mpsc::Receiver<ModelFetchEvent>,
    worker: Option<JoinHandle<()>>,
    work_dir: PathBuf,
}

macro_rules! impl_sidecar_handle {
    ($handle:ty, $event:ty) => {
        impl $handle {
            /// Request cancellation of the running subprocess and worker thread.
            pub fn cancel(&self) {
                self.cancel_flag.store(true, Ordering::SeqCst);
                if let Ok(guard) = self.child_pid.lock()
                    && let Some(pid) = *guard
                {
                    signal_process_group(pid, libc::SIGTERM);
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

            /// Non-blocking poll for the next event (intended for GUI frame loops).
            #[must_use]
            pub fn try_recv(&self) -> Option<$event> {
                self.rx.try_recv().ok()
            }

            /// Blocking receive for the next event; returns `None` when channel closes.
            #[must_use]
            pub fn recv(&self) -> Option<$event> {
                self.rx.recv().ok()
            }

            /// Wait for the dedicated worker thread to exit and clean up.
            pub fn join(&mut self) {
                if let Some(handle) = self.worker.take() {
                    let _ = handle.join();
                }
            }
        }

        impl Drop for $handle {
            fn drop(&mut self) {
                self.cancel();
                self.join();
            }
        }
    };
}

impl_sidecar_handle!(Mrt2RenderHandle, Mrt2RenderEvent);
impl_sidecar_handle!(ModelFetchHandle, ModelFetchEvent);

/// Build the exact subprocess invocation (`DirectPython` or `Uv`) for an analysis job.
#[must_use]
pub fn build_analyzer_command(
    config: &AnalyzerConfig,
    input_audio: &Path,
    out_json: &Path,
    work_dir: &Path,
) -> AnalyzerCommand {
    let mut args = vec![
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
    build_cli_command(config, args, config.offline)
}

/// Build the exact subprocess invocation (`DirectPython` or `Uv`) for `render-mrt2`.
#[must_use]
pub fn build_render_mrt2_command(
    config: &AnalyzerConfig,
    spec_json: &Path,
    output_path: &Path,
) -> AnalyzerCommand {
    let args = vec![
        "render-mrt2".to_string(),
        spec_json.display().to_string(),
        "--out".to_string(),
        output_path.display().to_string(),
        "--models-dir".to_string(),
        config.models_dir.display().to_string(),
        "--progress-ndjson".to_string(),
    ];
    build_cli_command(config, args, config.offline)
}

/// Build the exact subprocess invocation (`DirectPython` or `Uv`) for `fetch-mrt2-base`.
///
/// Network access is enabled explicitly (`offline = false`) strictly for this user-initiated
/// add-on download into `addons_dir`.
#[must_use]
pub fn build_fetch_mrt2_base_command(
    config: &AnalyzerConfig,
    addons_dir: &Path,
) -> AnalyzerCommand {
    let args = vec![
        "fetch-mrt2-base".to_string(),
        "--addons-dir".to_string(),
        addons_dir.display().to_string(),
        "--progress-ndjson".to_string(),
    ];
    build_cli_command(config, args, false)
}

fn build_cli_command(
    config: &AnalyzerConfig,
    subcommand_args: Vec<String>,
    offline: bool,
) -> AnalyzerCommand {
    let mut env = BTreeMap::new();
    env.insert("PYTHONUNBUFFERED".to_string(), "1".to_string());
    if offline {
        env.insert("HF_HUB_OFFLINE".to_string(), "1".to_string());
        env.insert("TRANSFORMERS_OFFLINE".to_string(), "1".to_string());
    } else {
        env.insert("HF_HUB_OFFLINE".to_string(), "0".to_string());
        env.insert("TRANSFORMERS_OFFLINE".to_string(), "0".to_string());
    }

    let (program, args, current_dir) = match &config.runtime {
        AnalyzerRuntime::Uv {
            uv_executable,
            analyzer_dir,
        } => {
            let mut uv_args = vec![
                "run".to_string(),
                "--directory".to_string(),
                analyzer_dir.display().to_string(),
                "groove-analyzer".to_string(),
            ];
            uv_args.extend(subcommand_args);
            (uv_executable.clone(), uv_args, Some(analyzer_dir.clone()))
        }
        AnalyzerRuntime::DirectPython { python_executable } => {
            env.insert("PYTHONNOUSERSITE".to_string(), "1".to_string());
            let path_env = config
                .ffmpeg_executable
                .as_ref()
                .and_then(|ff| ff.parent())
                .map_or_else(
                    || "/usr/bin:/bin".to_string(),
                    |dir| format!("{}:/usr/bin:/bin", dir.display()),
                );
            env.insert("PATH".to_string(), path_env);
            let mut py_args = vec!["-m".to_string(), "groove_analyzer.cli".to_string()];
            py_args.extend(subcommand_args);
            (python_executable.clone(), py_args, None)
        }
    };

    if let Some(ffmpeg) = &config.ffmpeg_executable {
        env.insert("PASKOVICH_FFMPEG".to_string(), ffmpeg.display().to_string());
    }
    for (k, v) in &config.extra_env {
        env.insert(k.clone(), v.clone());
    }

    AnalyzerCommand {
        program,
        args,
        current_dir,
        env,
    }
}

fn clear_child_pid(child_pid: &Mutex<Option<u32>>) -> Option<u32> {
    child_pid.lock().ok().and_then(|mut guard| guard.take())
}

fn kill_child_process_group(child: &mut Child, child_pid: &Mutex<Option<u32>>) {
    let pgid = child_pid.lock().ok().and_then(|guard| *guard).unwrap_or_else(|| child.id());
    signal_process_group(pgid, libc::SIGTERM);
    for _ in 0..8 {
        if matches!(child.try_wait(), Ok(Some(_))) {
            clear_child_pid(child_pid);
            return;
        }
        thread::sleep(Duration::from_millis(25));
    }
    signal_process_group(pgid, libc::SIGKILL);
    let _ = child.kill();
    let _ = child.wait();
    clear_child_pid(child_pid);
}

fn wait_for_child_or_cancel(
    child: &mut Child,
    cancel_flag: &AtomicBool,
    child_pid: &Mutex<Option<u32>>,
    tx: &mpsc::Sender<AnalyzerEvent>,
) -> Option<std::process::ExitStatus> {
    loop {
        if cancel_flag.load(Ordering::Acquire) {
            kill_child_process_group(child, child_pid);
            let _ = tx.send(AnalyzerEvent::Cancelled);
            return None;
        }

        match child.try_wait() {
            Ok(Some(st)) => {
                clear_child_pid(child_pid);
                return Some(st);
            }
            Ok(None) => thread::sleep(Duration::from_millis(25)),
            Err(e) => {
                kill_child_process_group(child, child_pid);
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
    #[allow(unsafe_code)]
    unsafe {
        cmd.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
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

/// Spawn a dedicated, cancellable OS thread running the configured Python ML analyzer.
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
    let cmd = build_analyzer_command(config, input_audio, &out_json, &work_dir);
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

struct SidecarHandleParts<E> {
    cancel_flag: Arc<AtomicBool>,
    child_pid: Arc<Mutex<Option<u32>>>,
    tx: mpsc::Sender<E>,
}

fn spawn_generic_stdout_reader<E: Send + 'static>(
    stdout: impl Read + Send + 'static,
    tx: mpsc::Sender<E>,
    cancel_flag: Arc<AtomicBool>,
    map_progress: impl Fn(AnalyzerProgress) -> E + Send + Sync + 'static,
) -> JoinHandle<Result<(), String>> {
    thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line_res in reader.lines() {
            if cancel_flag.load(Ordering::Acquire) {
                return Ok(());
            }
            let line = match line_res {
                Ok(l) => l,
                Err(e) => return Err(format!("failed reading sidecar stdout: {e}")),
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<AnalyzerProgress>(trimmed) {
                Ok(mut prog) => {
                    prog.progress = prog.progress.clamp(0.0, 1.0);
                    if tx.send(map_progress(prog)).is_err() {
                        return Ok(());
                    }
                }
                Err(err) => {
                    return Err(format!("malformed NDJSON progress line: {err}; line={trimmed:?}"));
                }
            }
        }
        Ok(())
    })
}

fn wait_generic_child<E: Send + 'static>(
    child: &mut Child,
    parts: &SidecarHandleParts<E>,
    stdout_handle: Option<JoinHandle<Result<(), String>>>,
    stderr_handle: Option<JoinHandle<String>>,
    on_cancelled: impl FnOnce() -> E,
    on_failed: &impl Fn(String) -> E,
) -> Option<Result<(), String>> {
    loop {
        if parts.cancel_flag.load(Ordering::Acquire) {
            kill_child_process_group(child, &parts.child_pid);
            if let Some(h) = stdout_handle {
                let _ = h.join();
            }
            if let Some(h) = stderr_handle {
                let _ = h.join();
            }
            let _ = parts.tx.send(on_cancelled());
            return None;
        }
        match child.try_wait() {
            Ok(Some(st)) => {
                clear_child_pid(&parts.child_pid);
                let stdout_res = stdout_handle
                    .map_or(Ok(()), |h| h.join().unwrap_or_else(|_| Err("stdout reader panicked".into())));
                let stderr_text = stderr_handle.map_or_else(String::new, |h| h.join().unwrap_or_default());
                if !st.success() {
                    let _ = parts.tx.send(on_failed(format!(
                        "sidecar exited with status {st}: {}",
                        stderr_text.trim()
                    )));
                    return None;
                }
                return Some(stdout_res);
            }
            Ok(None) => thread::sleep(Duration::from_millis(25)),
            Err(e) => {
                kill_child_process_group(child, &parts.child_pid);
                if let Some(h) = stdout_handle {
                    let _ = h.join();
                }
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }
                let _ = parts.tx.send(on_failed(format!("error waiting for sidecar: {e}")));
                return None;
            }
        }
    }
}

fn spawn_generic_ndjson_job<E: Send + 'static>(
    thread_name: &str,
    cmd: AnalyzerCommand,
    work_dir: PathBuf,
    parts: SidecarHandleParts<E>,
    hooks: (
        impl Fn(AnalyzerProgress) -> E + Send + Sync + 'static,
        impl FnOnce() -> E + Send + 'static,
        impl Fn(String) -> E + Send + Sync + 'static,
        impl FnOnce() -> Result<E, String> + Send + 'static,
    ),
) -> Result<JoinHandle<()>, BridgeError> {
    let (map_progress, on_cancelled, on_failed, on_success) = hooks;
    let handle = thread::Builder::new()
        .name(thread_name.to_string())
        .spawn(move || {
            struct WorkDirGuard(PathBuf);
            impl Drop for WorkDirGuard {
                fn drop(&mut self) {
                    let _ = std::fs::remove_dir_all(&self.0);
                }
            }
            let _cleanup = WorkDirGuard(work_dir);

            let mut command = Command::new(&cmd.program);
            command
                .args(&cmd.args)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            if let Some(dir) = &cmd.current_dir {
                command.current_dir(dir);
            }
            for (k, v) in &cmd.env {
                command.env(k, v);
            }
            #[allow(unsafe_code)]
            unsafe {
                command.pre_exec(|| {
                    if libc::setpgid(0, 0) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }

            let mut child: Child = match command.spawn() {
                Ok(c) => c,
                Err(e) => {
                    let _ = parts.tx.send(on_failed(format!(
                        "failed to spawn sidecar process ({}): {e}",
                        cmd.program.display()
                    )));
                    return;
                }
            };

            if let Ok(mut guard) = parts.child_pid.lock() {
                *guard = Some(child.id());
            }

            let stdout_handle = child.stdout.take().map(|out| {
                spawn_generic_stdout_reader(
                    out,
                    parts.tx.clone(),
                    Arc::clone(&parts.cancel_flag),
                    map_progress,
                )
            });
            let stderr_handle = child.stderr.take().map(read_bounded_stderr);

            let Some(stdout_res) = wait_generic_child(
                &mut child,
                &parts,
                stdout_handle,
                stderr_handle,
                on_cancelled,
                &on_failed,
            ) else {
                return;
            };
            if let Err(err) = stdout_res {
                let _ = parts.tx.send(on_failed(err));
                return;
            }
            match on_success() {
                Ok(ev) => {
                    let _ = parts.tx.send(ev);
                }
                Err(msg) => {
                    let _ = parts.tx.send(on_failed(msg));
                }
            }
        })?;
    Ok(handle)
}

/// Spawn a dedicated, cancellable OS thread running `groove-analyzer render-mrt2`.
///
/// Writes `spec` as JSON inside an isolated temporary work directory and removes the
/// temporary directory on completion or cancellation.
///
/// # Errors
/// Returns [`BridgeError`] if the temp workdir/spec file cannot be created or thread spawn fails.
pub fn spawn_mrt2_render(
    config: &AnalyzerConfig,
    spec: &Mrt2RenderSpec,
    output_path: &Path,
) -> Result<Mrt2RenderHandle, BridgeError> {
    let (work_dir, _job_id) = create_isolated_work_dir()?;
    let spec_json = work_dir.join("mrt2_render_spec.json");
    let json_bytes = serde_json::to_vec_pretty(spec)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(&spec_json, json_bytes).map_err(|source| BridgeError::WorkDirCreate {
        path: spec_json.clone(),
        source,
    })?;
    let cmd = build_render_mrt2_command(config, &spec_json, output_path);
    spawn_mrt2_render_with_command(cmd, output_path, work_dir)
}

/// Spawn an MRT2 render worker with an explicit [`AnalyzerCommand`] (useful for unit tests).
///
/// Substitutes `{OUT_FILE}` and `{WORK_DIR}` placeholders if present.
///
/// # Errors
/// Returns [`BridgeError`] if thread spawn fails.
pub fn spawn_mrt2_render_with_command(
    mut cmd: AnalyzerCommand,
    output_path: &Path,
    work_dir: PathBuf,
) -> Result<Mrt2RenderHandle, BridgeError> {
    let out_str = output_path.display().to_string();
    let work_str = work_dir.display().to_string();
    for arg in &mut cmd.args {
        if arg.contains("{OUT_FILE}") {
            *arg = arg.replace("{OUT_FILE}", &out_str);
        }
        if arg.contains("{WORK_DIR}") {
            *arg = arg.replace("{WORK_DIR}", &work_str);
        }
    }

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let child_pid = Arc::new(Mutex::new(None));
    let (tx, rx) = mpsc::channel();
    let expected_out = output_path.to_path_buf();

    let worker = spawn_generic_ndjson_job(
        "groove-mrt2-renderer",
        cmd,
        work_dir.clone(),
        SidecarHandleParts {
            cancel_flag: Arc::clone(&cancel_flag),
            child_pid: Arc::clone(&child_pid),
            tx,
        },
        (
            Mrt2RenderEvent::Progress,
            || Mrt2RenderEvent::Cancelled,
            Mrt2RenderEvent::Failed,
            move || {
                if expected_out.is_file() {
                    Ok(Mrt2RenderEvent::Completed(expected_out))
                } else {
                    Err(format!(
                        "render-mrt2 exited cleanly but output file is missing at {}",
                        expected_out.display()
                    ))
                }
            },
        ),
    )?;

    Ok(Mrt2RenderHandle {
        cancel_flag,
        child_pid,
        rx,
        worker: Some(worker),
        work_dir,
    })
}

/// Spawn a dedicated, cancellable OS thread downloading `mrt2_base` into `default_addons_dir()`.
///
/// # Errors
/// Returns [`BridgeError`] if workdir creation or worker thread spawn fails.
pub fn spawn_fetch_mrt2_base(config: &AnalyzerConfig) -> Result<ModelFetchHandle, BridgeError> {
    let addons_dir = default_addons_dir();
    let cmd = build_fetch_mrt2_base_command(config, &addons_dir);
    spawn_fetch_mrt2_base_with_command(cmd)
}

/// Spawn a `fetch-mrt2-base` worker with an explicit [`AnalyzerCommand`] (useful for unit tests).
///
/// Substitutes `{ADDONS_DIR}` and `{WORK_DIR}` placeholders if present.
///
/// # Errors
/// Returns [`BridgeError`] if workdir creation or thread spawn fails.
pub fn spawn_fetch_mrt2_base_with_command(
    mut cmd: AnalyzerCommand,
) -> Result<ModelFetchHandle, BridgeError> {
    let (work_dir, _job_id) = create_isolated_work_dir()?;
    let addons_dir = default_addons_dir();
    let addons_str = addons_dir.display().to_string();
    let work_str = work_dir.display().to_string();
    for arg in &mut cmd.args {
        if arg.contains("{ADDONS_DIR}") {
            *arg = arg.replace("{ADDONS_DIR}", &addons_str);
        }
        if arg.contains("{WORK_DIR}") {
            *arg = arg.replace("{WORK_DIR}", &work_str);
        }
    }

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let child_pid = Arc::new(Mutex::new(None));
    let (tx, rx) = mpsc::channel();

    let worker = spawn_generic_ndjson_job(
        "groove-mrt2-fetch",
        cmd,
        work_dir.clone(),
        SidecarHandleParts {
            cancel_flag: Arc::clone(&cancel_flag),
            child_pid: Arc::clone(&child_pid),
            tx,
        },
        (
            ModelFetchEvent::Progress,
            || ModelFetchEvent::Cancelled,
            ModelFetchEvent::Failed,
            || Ok(ModelFetchEvent::Completed),
        ),
    )?;

    Ok(ModelFetchHandle {
        cancel_flag,
        child_pid,
        rx,
        worker: Some(worker),
        work_dir,
    })
}
