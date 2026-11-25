use std::fs;
use std::path::{Path, PathBuf};

use groove_midi::{ExportScope, export_smf_bytes};
use groove_synth::CompiledArrangement;

use crate::DragError;

/// Canonical macOS cache location for materialized drag-and-drop MIDI files:
/// `~/Library/Caches/io.local.grooveblueprint/drag`.
#[must_use]
pub fn drag_cache_dir() -> PathBuf {
    let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("/tmp"), PathBuf::from);
    home.join("Library")
        .join("Caches")
        .join("io.local.grooveblueprint")
        .join("drag")
}

fn sanitize_component(raw: &str) -> String {
    let sanitized: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.is_empty() {
        "item".to_string()
    } else {
        sanitized
    }
}

/// Deterministic filename scope token (`full`, `track_01`, `drop_1_track_02`, `drop_1`).
#[must_use]
pub fn scope_filename_tag(scope: &ExportScope) -> String {
    match scope {
        ExportScope::FullSong => "full".to_string(),
        ExportScope::SingleTrack { track_index } => format!("track_{:02}", track_index + 1),
        ExportScope::SectionClip {
            section_id,
            track_index: Some(track_index),
        } => format!(
            "{}_track_{:02}",
            sanitize_component(section_id),
            track_index + 1
        ),
        ExportScope::SectionClip {
            section_id,
            track_index: None,
        } => sanitize_component(section_id),
    }
}

/// Compute `<cache_dir>/<recipe_hash>_<scope>.mid`.
#[must_use]
pub fn drag_mid_path(cache_dir: &Path, recipe_hash: &str, scope: &ExportScope) -> PathBuf {
    let short_hash = sanitize_component(recipe_hash);
    let prefix: String = short_hash.chars().take(24).collect();
    let scope_tag = scope_filename_tag(scope);
    cache_dir.join(format!("{prefix}_{scope_tag}.mid"))
}

/// Materialize an SMF Type 1 `.mid` file into `cache_dir/<recipe_hash>_<scope>.mid` atomically.
///
/// # Errors
/// Returns [`DragError`] if MIDI export or filesystem creation/write fails.
pub fn materialize_drag_midi_in_dir(
    cache_dir: &Path,
    arrangement: &CompiledArrangement,
    recipe_hash: &str,
    scope: &ExportScope,
) -> Result<PathBuf, DragError> {
    let target_path = drag_mid_path(cache_dir, recipe_hash, scope);
    fs::create_dir_all(cache_dir)?;

    let bytes = export_smf_bytes(arrangement, scope)?;
    let tmp_name = format!(
        ".{}.{}.tmp",
        target_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("drag.mid"),
        std::process::id()
    );
    let tmp_path = cache_dir.join(tmp_name);
    fs::write(&tmp_path, &bytes)?;
    fs::rename(&tmp_path, &target_path)?;
    Ok(target_path)
}

/// Materialize an SMF Type 1 `.mid` file under `~/Library/Caches/io.local.grooveblueprint/drag/`.
///
/// # Errors
/// Returns [`DragError`] if MIDI export or cache I/O fails.
pub fn materialize_drag_midi(
    arrangement: &CompiledArrangement,
    recipe_hash: &str,
    scope: &ExportScope,
) -> Result<PathBuf, DragError> {
    materialize_drag_midi_in_dir(&drag_cache_dir(), arrangement, recipe_hash, scope)
}

/// Check whether `path` has a supported audio extension for analysis ingestion.
#[must_use]
pub fn is_supported_audio_path(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "wav" | "wave" | "aif" | "aiff" | "flac" | "mp3" | "m4a" | "ogg" | "caf"
    )
}
