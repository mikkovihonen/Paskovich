//! Native macOS `.mid` file materialization and `NSDraggingSession` helpers for
//! `Paskovich`.

pub mod cache;
#[cfg(target_os = "macos")]
pub mod macos;

use thiserror::Error;

pub use cache::{
    drag_cache_dir, drag_mid_path, is_supported_audio_path, materialize_drag_midi,
    materialize_drag_midi_in_dir, scope_filename_tag,
};

#[cfg(target_os = "macos")]
pub use macos::{
    InstalledDropGuard, begin_midi_file_drag, extract_audio_path_from_pasteboard,
    install_audio_drop_handler, is_outbound_drag_active, set_outbound_drag_active_for_test,
    should_accept_dropped_audio_path,
};

#[derive(Debug, Error)]
pub enum DragError {
    #[error("MIDI export failed: {0}")]
    MidiExport(#[from] groove_midi::MidiExportError),
    #[error("drag cache I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("materialized MIDI file does not exist: {0}")]
    MissingMidiFile(String),
    #[error("AppKit drag session must be initiated on the macOS main thread")]
    NotMainThread,
    #[error("no active NSEvent available to initiate NSDraggingSession")]
    NoCurrentEvent,
    #[error("no target NSView available for NSDraggingSession")]
    NoTargetView,
    #[error("MIDI file path contains invalid UTF-8")]
    InvalidUtf8Path,
}
