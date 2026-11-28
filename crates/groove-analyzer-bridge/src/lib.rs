//! Dedicated, cancellable OS-thread bridge spawning the offline Python
//! ML sidecar (`groove-analyzer`) and streaming NDJSON progress events.
//!
//! Note: This NEVER uses `truce`'s shared `BackgroundTask` pool, ensuring host
//! plugin instances never stall on Python ML or subprocess/disk I/O.

pub mod bridge;

pub use bridge::{
    AnalyzerCommand, AnalyzerConfig, AnalyzerEvent, AnalyzerJobHandle, AnalyzerProgress,
    AnalyzerRuntime, BridgeError, ModelFetchEvent, ModelFetchHandle, Mrt2ModelStatus,
    Mrt2RenderEvent, Mrt2RenderHandle, build_analyzer_command, build_fetch_mrt2_base_command,
    build_render_mrt2_command, default_addons_dir, default_models_dir, mrt2_status,
    resolve_bundle_resources_dir, resolve_models_dir, spawn_analysis, spawn_analysis_with_command,
    spawn_fetch_mrt2_base, spawn_fetch_mrt2_base_with_command, spawn_mrt2_render,
    spawn_mrt2_render_with_command,
};
