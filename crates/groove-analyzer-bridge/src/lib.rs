//! Dedicated, cancellable OS-thread bridge spawning the offline Python
//! ML sidecar (`groove-analyzer`) and streaming NDJSON progress events.
//!
//! Note: This NEVER uses `truce`'s shared `BackgroundTask` pool, ensuring host
//! plugin instances never stall on Python ML or subprocess/disk I/O.

pub mod bridge;

pub use bridge::{
    AnalyzerCommand, AnalyzerConfig, AnalyzerEvent, AnalyzerJobHandle, AnalyzerProgress,
    AnalyzerRuntime, BridgeError, build_analyzer_command, default_models_dir,
    resolve_bundle_resources_dir, resolve_models_dir, spawn_analysis, spawn_analysis_with_command,
};
