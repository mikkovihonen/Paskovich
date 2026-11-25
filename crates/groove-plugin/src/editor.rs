//! Full `truce-egui` arrangement energy timeline, track rack, generation controls,
//! offline analyzer bridge integration, `CoreMIDI` selector, and native macOS
//! `.mid` drag-out + self-drop suppression.

#[cfg(target_os = "macos")]
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use egui::{Align, Color32, CornerRadius, Layout, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use groove_analyzer_bridge::{AnalyzerConfig, AnalyzerEvent, AnalyzerJobHandle, spawn_analysis};
use groove_ir::{EnergyTier, PitchClass, ScaleKind};
use groove_macos_drag::materialize_drag_midi;
use groove_midi::{
    CoreMidiEngine, CoreMidiPortInfo, CoreMidiPortTarget, DEFAULT_VIRTUAL_PORT_NAME, ExportScope,
};
use groove_synth::{CompiledArrangement, CompiledTrack, PPQN};
use truce::core::editor::RawWindowHandle;
use truce::prelude::*;
use truce_egui::widgets::{param_dropdown, param_knob, param_slider};
use truce_egui::{EditorUi, EguiEditor};

use crate::params::{GrooveParams, GrooveParamsParamId as P, UiBlueprintSnapshot};

const ALL_PITCH_CLASSES: [PitchClass; 12] = [
    PitchClass::C,
    PitchClass::CSharp,
    PitchClass::D,
    PitchClass::DSharp,
    PitchClass::E,
    PitchClass::F,
    PitchClass::FSharp,
    PitchClass::G,
    PitchClass::GSharp,
    PitchClass::A,
    PitchClass::ASharp,
    PitchClass::B,
];

const ALL_SCALES: [ScaleKind; 9] = [
    ScaleKind::Minor,
    ScaleKind::Major,
    ScaleKind::Dorian,
    ScaleKind::Phrygian,
    ScaleKind::Lydian,
    ScaleKind::Mixolydian,
    ScaleKind::Locrian,
    ScaleKind::HarmonicMinor,
    ScaleKind::MelodicMinor,
];

fn tier_color(tier: EnergyTier) -> Color32 {
    match tier {
        EnergyTier::Low => Color32::from_rgb(71, 85, 105),   // Slate
        EnergyTier::Mid => Color32::from_rgb(13, 148, 136),  // Teal
        EnergyTier::High => Color32::from_rgb(217, 119, 6),  // Amber
        EnergyTier::Peak => Color32::from_rgb(225, 29, 72),  // Crimson
    }
}

fn scale_display(scale: ScaleKind) -> &'static str {
    match scale {
        ScaleKind::Major => "Major",
        ScaleKind::Minor => "Minor",
        ScaleKind::Dorian => "Dorian",
        ScaleKind::Phrygian => "Phrygian",
        ScaleKind::Lydian => "Lydian",
        ScaleKind::Mixolydian => "Mixolydian",
        ScaleKind::Locrian => "Locrian",
        ScaleKind::HarmonicMinor => "Harmonic Minor",
        ScaleKind::MelodicMinor => "Melodic Minor",
    }
}

fn profile_display(profile_id: &str) -> &'static str {
    match profile_id {
        "roland_mc707_8ch" => "Roland MC-707 (8ch)",
        "gm_standard_16ch" => "GM Standard (16ch)",
        _ => "Custom",
    }
}

fn resolve_analyzer_dir() -> Option<PathBuf> {
    if let Some(env_dir) = std::env::var_os("GROOVE_ANALYZER_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("pyproject.toml").is_file() {
            return Some(p);
        }
    }
    let workspace_dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python/analyzer");
    if workspace_dev.join("pyproject.toml").is_file() {
        return Some(workspace_dev);
    }
    if let Some(home) = std::env::var_os("HOME") {
        let installed =
            PathBuf::from(home).join("Library/Application Support/GrooveBlueprint/python/analyzer");
        if installed.join("pyproject.toml").is_file() {
            return Some(installed);
        }
    }
    let cwd_rel = PathBuf::from("python/analyzer");
    if cwd_rel.join("pyproject.toml").is_file() {
        return Some(cwd_rel);
    }
    None
}

/// Stateful `truce-egui` UI driving `GrooveBlueprint`.
pub struct GrooveUi {
    host_nsview_ptr: Arc<AtomicUsize>,
    dropped_audio: Arc<Mutex<Option<PathBuf>>>,
    hovering_audio: Arc<AtomicBool>,
    active_job: Option<AnalyzerJobHandle>,
    analysis_progress: f32,
    analysis_stage: String,
    analysis_message: String,
    status_line: String,
    cached_midi_ports: Vec<CoreMidiPortInfo>,
    selected_midi_port: Option<String>,
}

impl GrooveUi {
    fn new(
        host_nsview_ptr: Arc<AtomicUsize>,
        dropped_audio: Arc<Mutex<Option<PathBuf>>>,
        hovering_audio: Arc<AtomicBool>,
    ) -> Self {
        Self {
            host_nsview_ptr,
            dropped_audio,
            hovering_audio,
            active_job: None,
            analysis_progress: 0.0,
            analysis_stage: String::new(),
            analysis_message: String::new(),
            status_line: "Ready — drop an audio file or load a .groove.json blueprint.".to_string(),
            cached_midi_ports: CoreMidiEngine::list_output_ports(),
            selected_midi_port: None,
        }
    }

    fn start_audio_analysis(&mut self, audio_path: &Path) {
        if let Some(prev) = self.active_job.take() {
            prev.cancel();
        }
        let Some(analyzer_dir) = resolve_analyzer_dir() else {
            self.status_line =
                "Python analyzer directory not found (set GROOVE_ANALYZER_DIR).".to_string();
            return;
        };
        let cfg = AnalyzerConfig::new(analyzer_dir);
        match spawn_analysis(&cfg, audio_path) {
            Ok(job) => {
                self.analysis_progress = 0.02;
                self.analysis_stage = "starting".to_string();
                self.analysis_message = format!(
                    "Analyzing {}",
                    audio_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("audio")
                );
                self.status_line = self.analysis_message.clone();
                self.active_job = Some(job);
            }
            Err(err) => {
                self.status_line = format!("Failed to start analyzer: {err}");
            }
        }
    }

    fn poll_background_events(&mut self, ctx: &egui::Context, params: &GrooveParams) {
        #[cfg(target_os = "macos")]
        let outbound_active = groove_macos_drag::is_outbound_drag_active();
        #[cfg(not(target_os = "macos"))]
        let outbound_active = false;

        let dropped = if outbound_active {
            None
        } else {
            self.dropped_audio
                .lock()
                .ok()
                .and_then(|mut drop_slot| drop_slot.take())
        };
        if let Some(path) = dropped {
            self.start_audio_analysis(&path);
        }

        let mut finished = false;
        let mut completed_blueprint = None;
        let mut error_msg = None;
        let mut cancelled = false;

        if let Some(ref job) = self.active_job {
            while let Some(ev) = job.try_recv() {
                match ev {
                    AnalyzerEvent::Progress(p) => {
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            self.analysis_progress = p.progress.clamp(0.0, 1.0) as f32;
                        }
                        self.analysis_stage = p.stage;
                        self.analysis_message = p.message;
                    }
                    AnalyzerEvent::Completed(bp) => {
                        completed_blueprint = Some(*bp);
                        finished = true;
                        break;
                    }
                    AnalyzerEvent::Cancelled => {
                        cancelled = true;
                        finished = true;
                        break;
                    }
                    AnalyzerEvent::Failed(err) => {
                        error_msg = Some(err);
                        finished = true;
                        break;
                    }
                }
            }
            ctx.request_repaint();
        }

        if finished {
            self.active_job = None;
            if let Some(bp) = completed_blueprint {
                let filename = bp.source_meta.filename.clone();
                match params.load_blueprint_and_compile(bp, Vec::new(), true) {
                    Ok(_) => {
                        self.status_line = format!("Analyzed and compiled {filename}.");
                    }
                    Err(e) => {
                        self.status_line = format!("Compiled arrangement error: {e}");
                    }
                }
            } else if cancelled {
                self.status_line = "Audio analysis cancelled.".to_string();
            } else if let Some(err) = error_msg {
                self.status_line = format!("Analysis error: {err}");
            }
        }
    }

    fn trigger_drag_midi(
        &mut self,
        snapshot: &UiBlueprintSnapshot,
        scope: &ExportScope,
        label: &str,
    ) {
        let Some(ref arr) = snapshot.arrangement else {
            self.status_line = "No arrangement compiled to export.".to_string();
            return;
        };
        match materialize_drag_midi(arr, &snapshot.recipe_hash, scope) {
            Ok(path) => {
                #[cfg(target_os = "macos")]
                {
                    let ptr = self.host_nsview_ptr.load(Ordering::Acquire) as *mut c_void;
                    match groove_macos_drag::begin_midi_file_drag(ptr, &path) {
                        Ok(()) => {
                            self.status_line = format!(
                                "Dragging {label} -> {}",
                                path.file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("clip.mid")
                            );
                        }
                        Err(e) => {
                            self.status_line = format!(
                                "Materialized {} (drag session note: {e})",
                                path.display()
                            );
                        }
                    }
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let _ = (self.host_nsview_ptr.load(Ordering::Relaxed), path, label);
                }
            }
            Err(err) => {
                self.status_line = format!("MIDI export failed: {err}");
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn draw_top_bar(
        &mut self,
        ui: &mut egui::Ui,
        params: &GrooveParams,
        snapshot: Option<&UiBlueprintSnapshot>,
    ) {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);

            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("GROOVEBLUEPRINT")
                        .strong()
                        .size(15.0)
                        .color(Color32::from_rgb(235, 240, 248)),
                );

                if let Some(snap) = snapshot {
                    let stability_pct = (snap.tempo_stability * 100.0).round();
                    let summary = format!(
                        "{} · {:.1} BPM · {} {} · {:.0}% grid",
                        snap.filename,
                        snap.median_bpm,
                        snap.detected_key,
                        scale_display(snap.detected_scale),
                        stability_pct
                    );
                    ui.label(
                        egui::RichText::new(summary)
                            .size(12.0)
                            .color(Color32::from_rgb(165, 195, 230)),
                    );
                } else {
                    ui.label(
                        egui::RichText::new("No Song Loaded")
                            .size(12.0)
                            .color(Color32::from_rgb(145, 152, 166)),
                    );
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let drag_btn = egui::Button::new(
                        egui::RichText::new("Drag Full MIDI >>")
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(if snapshot.is_some() {
                        Color32::from_rgb(29, 108, 196)
                    } else {
                        Color32::from_rgb(56, 62, 74)
                    })
                    .sense(Sense::click_and_drag());

                    let resp = ui.add_enabled(snapshot.is_some(), drag_btn);
                    if let Some(snap) = snapshot
                        && resp.drag_started()
                    {
                        self.trigger_drag_midi(snap, &ExportScope::FullSong, "Full Song");
                    }
                    resp.on_hover_text(
                        "Drag materialized Type-1 SMF (.mid) to Ableton, Logic, Reaper, or Finder",
                    );
                });
            });

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);

                if ui.button("Browse Audio...").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter(
                            "Audio Files",
                            &["wav", "aif", "aiff", "flac", "mp3", "m4a", "ogg", "caf"],
                        )
                        .pick_file()
                {
                    self.start_audio_analysis(&path);
                }

                if ui.button("Load .groove.json").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("GrooveBlueprint JSON", &["json"])
                        .pick_file()
                {
                    match params.load_blueprint_json(&path) {
                        Ok(()) => {
                            self.status_line = format!(
                                "Loaded {}",
                                path.file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("blueprint.json")
                            );
                        }
                        Err(e) => {
                            self.status_line = format!("Failed to load .groove.json: {e}");
                        }
                    }
                }

                if ui
                    .add_enabled(snapshot.is_some(), egui::Button::new("Save .groove.json"))
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_file_name("arrangement.groove.json")
                        .add_filter("GrooveBlueprint JSON", &["json"])
                        .save_file()
                {
                    match params.save_blueprint_json(&path) {
                        Ok(()) => {
                            self.status_line = format!("Saved {}", path.display());
                        }
                        Err(e) => {
                            self.status_line = format!("Save failed: {e}");
                        }
                    }
                }

                let active_profile = snapshot
                    .map_or("roland_mc707_8ch", |s| s.recipe.hardware_profile.as_str());
                egui::ComboBox::from_id_salt("gb_profile_combo")
                    .selected_text(format!("Profile: {}", profile_display(active_profile)))
                    .width(175.0)
                    .show_ui(ui, |ui| {
                        for (id, label) in [
                            ("roland_mc707_8ch", "Roland MC-707 (8ch)"),
                            ("gm_standard_16ch", "GM Standard (16ch)"),
                            ("custom", "Custom Routing"),
                        ] {
                            if ui
                                .selectable_label(active_profile == id, label)
                                .clicked()
                                && let Err(e) = params.apply_hardware_profile(id)
                            {
                                self.status_line = e;
                            }
                        }
                    });

                let port_label = params.connected_coremidi_port();
                let combo_resp = egui::ComboBox::from_id_salt("gb_coremidi_port")
                    .selected_text(format!("MIDI Out: {port_label}"))
                    .width(195.0)
                    .show_ui(ui, |ui| {
                        let v_sel = self.selected_midi_port.is_none();
                        if ui
                            .selectable_label(v_sel, format!("Virtual: {DEFAULT_VIRTUAL_PORT_NAME}"))
                            .clicked()
                        {
                            self.selected_midi_port = None;
                            params.set_coremidi_target(CoreMidiPortTarget::VirtualDefault);
                        }
                        for port in &self.cached_midi_ports {
                            let is_sel = self.selected_midi_port.as_deref() == Some(&port.name);
                            if ui.selectable_label(is_sel, &port.name).clicked() {
                                self.selected_midi_port = Some(port.name.clone());
                                params.set_coremidi_target(
                                    CoreMidiPortTarget::HardwareNameContains(port.name.clone()),
                                );
                            }
                        }
                    });
                if combo_resp.response.clicked() {
                    self.cached_midi_ports = CoreMidiEngine::list_output_ports();
                }

                if ui
                    .button("Panic")
                    .on_hover_text("Send NoteOff + CC 123 on all channels")
                    .clicked()
                {
                    params.panic_coremidi();
                    self.status_line = "CoreMIDI All Notes Off flushed.".to_string();
                }

                if let Some(ref job) = self.active_job {
                    ui.add(
                        egui::ProgressBar::new(self.analysis_progress)
                            .desired_width(130.0)
                            .text(format!(
                                "{} ({:.0}%)",
                                self.analysis_stage,
                                self.analysis_progress * 100.0
                            )),
                    );
                    if ui.button("Cancel").clicked() {
                        job.cancel();
                    }
                }
            });
        });
    }

    #[allow(clippy::too_many_lines)]
    fn draw_right_controls(
        &mut self,
        ui: &mut egui::Ui,
        state: &PluginContext<GrooveParams>,
        snapshot: Option<&UiBlueprintSnapshot>,
    ) {
        ui.heading("Generation Controls");
        ui.separator();
        ui.add_space(4.0);

        // Knobs row using `truce_egui::widgets::param_knob`
        ui.horizontal(|ui| {
            param_knob(ui, state, P::GrooveFidelity, "Groove");
            param_knob(ui, state, P::HarmonicDivergence, "Harmony");
            param_knob(ui, state, P::MelodicMutation, "Mutation");
        });

        ui.add_space(8.0);
        ui.label("Output Tracks (1..16)");
        param_slider(ui, state, P::TargetTrackCount);

        ui.add_space(6.0);
        ui.label("Seed Variation Slot (0..127)");
        param_slider(ui, state, P::SeedSlot);

        ui.add_space(10.0);
        ui.horizontal(|ui| {
            param_dropdown(ui, state, P::DrumLayout, "Drum Layout", 2);
            param_dropdown(ui, state, P::TempoMode, "Tempo Mode", 2);
        });
        ui.add_space(4.0);
        param_dropdown(ui, state, P::OutputMode, "Output Routing", 2);

        ui.add_space(10.0);
        ui.separator();
        ui.label(egui::RichText::new("Target Key & Scale").strong());

        if let Some(snap) = snapshot {
            let mut key = snap.recipe.target_key;
            let mut scale = snap.recipe.target_scale;
            let mut changed_harmony = false;

            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("gb_target_key")
                    .selected_text(key.to_string())
                    .width(72.0)
                    .show_ui(ui, |ui| {
                        for pc in ALL_PITCH_CLASSES {
                            if ui.selectable_label(key == pc, pc.to_string()).clicked() {
                                key = pc;
                                changed_harmony = true;
                            }
                        }
                    });
                egui::ComboBox::from_id_salt("gb_target_scale")
                    .selected_text(scale_display(scale))
                    .width(150.0)
                    .show_ui(ui, |ui| {
                        for sk in ALL_SCALES {
                            if ui.selectable_label(scale == sk, scale_display(sk)).clicked() {
                                scale = sk;
                                changed_harmony = true;
                            }
                        }
                    });
            });

            if changed_harmony
                && let Err(e) = state.params().update_recipe_and_recompile(|r, _| {
                    r.target_key = key;
                    r.target_scale = scale;
                })
            {
                self.status_line = e;
            }

            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("Seed: 0x{:08X}", snap.recipe.seed))
                        .monospace()
                        .size(12.0),
                );
                if ui.button("Re-roll Seed").clicked()
                    && let Err(e) = state.params().update_recipe_and_recompile(|r, _| {
                        r.seed = r
                            .seed
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                    })
                {
                    self.status_line = e;
                }
            });
        } else {
            ui.label(
                egui::RichText::new("Load audio or .groove.json to edit Key/Scale/Seed.")
                    .weak()
                    .size(11.5),
            );
        }
    }

    fn draw_empty_drop_zone(&self, ui: &mut egui::Ui) {
        let hovering = self.hovering_audio.load(Ordering::Relaxed);
        let desired = Vec2::new(ui.available_width(), ui.available_height().max(180.0));
        let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());

        let fill = if hovering {
            Color32::from_rgba_unmultiplied(29, 108, 196, 48)
        } else {
            Color32::from_rgb(28, 30, 38)
        };
        let border = if hovering {
            Color32::from_rgb(80, 175, 255)
        } else {
            Color32::from_rgb(66, 72, 86)
        };

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(8), fill);
        painter.rect_stroke(
            rect,
            CornerRadius::same(8),
            Stroke::new(1.5_f32, border),
            StrokeKind::Inside,
        );

        let center = rect.center();
        painter.text(
            center - Vec2::new(0.0, 14.0),
            egui::Align2::CENTER_CENTER,
            "Drop an audio track here (.wav / .aiff / .flac / .mp3 / .m4a)",
            egui::FontId::proportional(15.0),
            Color32::from_rgb(226, 232, 240),
        );
        painter.text(
            center + Vec2::new(0.0, 12.0),
            egui::Align2::CENTER_CENTER,
            "Or use 'Browse Audio...' / 'Load .groove.json' in the top bar (100% offline Apple Silicon ML).",
            egui::FontId::proportional(12.0),
            Color32::from_rgb(148, 163, 184),
        );
    }

    #[allow(clippy::too_many_lines)]
    fn draw_timeline_and_matrix(
        &mut self,
        ui: &mut egui::Ui,
        state: &PluginContext<GrooveParams>,
        snapshot: &UiBlueprintSnapshot,
        arr: &CompiledArrangement,
    ) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Arrangement Energy Timeline").strong());
            ui.label(
                egui::RichText::new("· Drag any section or (Section × Track) cell out as .mid")
                    .weak()
                    .size(11.5),
            );
        });
        ui.add_space(4.0);

        #[allow(clippy::cast_precision_loss)]
        let total_ticks = arr.total_ticks.max(1) as f32;
        let width = ui.available_width().max(240.0);

        // 1. Horizontal Section Energy Strip
        let header_h = 44.0;
        let (header_rect, _) = ui.allocate_exact_size(Vec2::new(width, header_h), Sense::hover());

        for sec in &arr.section_markers {
            #[allow(clippy::cast_precision_loss)]
            let x0 = header_rect.left() + (sec.start_tick as f32 / total_ticks) * width;
            #[allow(clippy::cast_precision_loss)]
            let x1 = header_rect.left() + (sec.end_tick as f32 / total_ticks) * width;
            let cell_rect = Rect::from_min_max(
                Pos2::new(x0 + 1.0, header_rect.top()),
                Pos2::new((x1 - 1.0).max(x0 + 18.0), header_rect.bottom()),
            );

            let resp = ui.interact(
                cell_rect,
                ui.make_persistent_id(("sec_header", &sec.section_id)),
                Sense::click_and_drag(),
            );
            let base = tier_color(sec.energy_tier);
            let fill = if resp.hovered() {
                base.linear_multiply(1.2)
            } else {
                base
            };
            let p = ui.painter_at(cell_rect);
            p.rect_filled(cell_rect, CornerRadius::same(4), fill);
            p.rect_stroke(
                cell_rect,
                CornerRadius::same(4),
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 45)),
                StrokeKind::Inside,
            );
            p.text(
                cell_rect.center() - Vec2::new(0.0, 7.0),
                egui::Align2::CENTER_CENTER,
                &sec.short_name,
                egui::FontId::proportional(11.5),
                Color32::WHITE,
            );
            p.text(
                cell_rect.center() + Vec2::new(0.0, 8.0),
                egui::Align2::CENTER_CENTER,
                format!("[E:{}]", sec.energy_tier),
                egui::FontId::monospace(10.0),
                Color32::from_rgba_unmultiplied(255, 255, 255, 220),
            );

            if resp.drag_started() {
                self.trigger_drag_midi(
                    snapshot,
                    &ExportScope::SectionClip {
                        section_id: sec.section_id.clone(),
                        track_index: None,
                    },
                    &sec.short_name,
                );
            }
            resp.on_hover_text(format!("Drag full section {} (.mid)", sec.marker_text));
        }

        ui.add_space(4.0);

        // 2. Draggable (Section x Track) Clip Matrix
        let max_matrix_rows = arr.tracks.len().min(8);
        let row_h = 20.0;
        #[allow(clippy::cast_precision_loss)]
        let matrix_h = (max_matrix_rows as f32) * (row_h + 2.0);
        let (matrix_rect, _) =
            ui.allocate_exact_size(Vec2::new(width, matrix_h.max(24.0)), Sense::hover());

        for (row_idx, track) in arr.tracks.iter().take(max_matrix_rows).enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let y0 = matrix_rect.top() + (row_idx as f32) * (row_h + 2.0);
            for sec in &arr.section_markers {
                #[allow(clippy::cast_precision_loss)]
                let x0 = matrix_rect.left() + (sec.start_tick as f32 / total_ticks) * width;
                #[allow(clippy::cast_precision_loss)]
                let x1 = matrix_rect.left() + (sec.end_tick as f32 / total_ticks) * width;
                let cell_rect = Rect::from_min_max(
                    Pos2::new(x0 + 1.0, y0),
                    Pos2::new((x1 - 1.0).max(x0 + 14.0), y0 + row_h),
                );
                let note_count = track
                    .notes
                    .iter()
                    .filter(|n| n.start_tick >= sec.start_tick && n.start_tick < sec.end_tick)
                    .count();

                let resp = ui.interact(
                    cell_rect,
                    ui.make_persistent_id(("clip_cell", &sec.section_id, track.track_index)),
                    Sense::click_and_drag(),
                );
                let tint = tier_color(track.energy_tier);
                let bg = if track.muted || note_count == 0 {
                    Color32::from_rgb(36, 39, 48)
                } else if resp.hovered() {
                    tint.linear_multiply(0.95)
                } else {
                    tint.linear_multiply(0.65)
                };
                let p = ui.painter_at(cell_rect);
                p.rect_filled(cell_rect, CornerRadius::same(3), bg);
                p.text(
                    cell_rect.left_center() + Vec2::new(5.0, 0.0),
                    egui::Align2::LEFT_CENTER,
                    format!("{} ({})", track.role_label, note_count),
                    egui::FontId::monospace(9.5),
                    if note_count == 0 {
                        Color32::from_rgb(120, 128, 140)
                    } else {
                        Color32::WHITE
                    },
                );

                if resp.drag_started() {
                    let clip_label = format!("{}_{}", sec.short_name, track.role_label);
                    self.trigger_drag_midi(
                        snapshot,
                        &ExportScope::SectionClip {
                            section_id: sec.section_id.clone(),
                            track_index: Some(track.track_index),
                        },
                        &clip_label,
                    );
                }
                resp.on_hover_text(format!(
                    "Drag {} · {} clip ({} notes)",
                    sec.short_name, track.role_label, note_count
                ));
            }
        }

        // 3. Live transport playhead indicator spanning header + clip matrix
        if let Some(transport) = state.transport() {
            #[allow(clippy::cast_possible_truncation)]
            let playhead_ticks =
                (transport.position_beats.max(0.0) * f64::from(PPQN)) as f32;
            let frac = (playhead_ticks / total_ticks).clamp(0.0, 1.0);
            let px = header_rect.left() + frac * width;
            let line_painter = ui.painter();
            line_painter.line_segment(
                [
                    Pos2::new(px, header_rect.top()),
                    Pos2::new(px, matrix_rect.bottom()),
                ],
                Stroke::new(2.0_f32, Color32::from_rgb(248, 250, 252)),
            );
            if transport.playing {
                ui.ctx().request_repaint();
            }
        }
    }

    fn draw_track_rack(
        &mut self,
        ui: &mut egui::Ui,
        params: &GrooveParams,
        snapshot: &UiBlueprintSnapshot,
        tracks: &[CompiledTrack],
    ) {
        ui.label(egui::RichText::new("Output Track Rack").strong());
        ui.add_space(4.0);

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for track in tracks {
                    self.draw_track_row(ui, params, snapshot, track);
                }
            });
    }

    fn draw_track_row(
        &mut self,
        ui: &mut egui::Ui,
        params: &GrooveParams,
        snapshot: &UiBlueprintSnapshot,
        track: &CompiledTrack,
    ) {
        let route = snapshot
            .track_routing
            .iter()
            .find(|r| r.track_index == track.track_index);
        let is_solo = route.is_some_and(|r| r.solo);
        let is_muted = track.muted;
        let stems_tooltip = format!(
            "Stems: {} | Polyphony cap: {} voices | Notes: {}",
            track.source_stem_ids.join(", "),
            track.max_polyphony,
            track.notes.len()
        );

        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(35, 38, 46))
            .corner_radius(CornerRadius::same(4))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let drag_chip = egui::Button::new("Drag .mid")
                        .sense(Sense::click_and_drag());
                    let drag_resp = ui.add(drag_chip);
                    if drag_resp.drag_started() {
                        self.trigger_drag_midi(
                            snapshot,
                            &ExportScope::SingleTrack {
                                track_index: track.track_index,
                            },
                            &track.role_label,
                        );
                    }
                    drag_resp.on_hover_text("Drag track SMF (.mid) to DAW or Finder");

                    let dot_color = tier_color(track.energy_tier);
                    let (dot_rect, _) =
                        ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                    ui.painter().circle_filled(dot_rect.center(), 4.5, dot_color);

                    ui.label(
                        egui::RichText::new(&track.midi_track_name)
                            .strong()
                            .size(12.5)
                            .color(if is_muted {
                                Color32::from_rgb(130, 136, 148)
                            } else {
                                Color32::from_rgb(235, 240, 248)
                            }),
                    )
                    .on_hover_text(&stems_tooltip);

                    ui.label(
                        egui::RichText::new(track.source_stem_ids.join("+"))
                            .weak()
                            .size(11.0),
                    )
                    .on_hover_text(&stems_tooltip);

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        self.draw_track_row_controls(ui, params, track, is_solo, is_muted);
                    });
                });
            });
    }

    fn draw_track_row_controls(
        &mut self,
        ui: &mut egui::Ui,
        params: &GrooveParams,
        track: &CompiledTrack,
        is_solo: bool,
        is_muted: bool,
    ) {
        let solo_btn = egui::Button::new("S").fill(if is_solo {
            Color32::from_rgb(217, 119, 6)
        } else {
            Color32::from_rgb(54, 58, 68)
        });
        if ui.add(solo_btn).clicked()
            && let Err(e) = params.edit_track_route(
                track.track_index,
                track.midi_channel,
                |r| r.solo = !r.solo,
            )
        {
            self.status_line = e;
        }

        let mute_btn = egui::Button::new("M").fill(if is_muted {
            Color32::from_rgb(200, 48, 72)
        } else {
            Color32::from_rgb(54, 58, 68)
        });
        if ui.add(mute_btn).clicked()
            && let Err(e) = params.edit_track_route(
                track.track_index,
                track.midi_channel,
                |r| r.muted = !r.muted,
            )
        {
            self.status_line = e;
        }

        let mut ch = track.midi_channel;
        let ch_before = ch;
        egui::ComboBox::from_id_salt(("gb_track_ch", track.track_index))
            .selected_text(format!("Ch {ch}"))
            .width(64.0)
            .show_ui(ui, |ui| {
                for c in 1..=16u8 {
                    ui.selectable_value(&mut ch, c, format!("Ch {c}"));
                }
            });
        if ch != ch_before
            && let Err(e) = params.edit_track_route(
                track.track_index,
                track.midi_channel,
                |r| r.midi_channel = ch,
            )
        {
            self.status_line = e;
        }
    }
}

impl EditorUi<GrooveParams> for GrooveUi {
    fn ui(&mut self, ui: &mut egui::Ui, state: &PluginContext<GrooveParams>) {
        self.poll_background_events(ui.ctx(), state.params());
        let snapshot = state.params().ui_snapshot();

        egui::Panel::top("gb_top_bar")
            .exact_size(72.0)
            .resizable(false)
            .frame(egui::Frame::new().fill(Color32::from_rgb(22, 24, 30)).inner_margin(10.0))
            .show_inside(ui, |ui| {
                self.draw_top_bar(ui, state.params(), snapshot.as_ref());
            });

        egui::Panel::bottom("gb_status_bar")
            .exact_size(28.0)
            .resizable(false)
            .frame(egui::Frame::new().fill(Color32::from_rgb(20, 22, 28)).inner_margin(6.0))
            .show_inside(ui, |ui| {
                ui.label(
                    egui::RichText::new(&self.status_line)
                        .size(11.5)
                        .color(Color32::from_rgb(160, 172, 190)),
                );
            });

        egui::Panel::right("gb_right_controls")
            .exact_size(348.0)
            .resizable(false)
            .frame(egui::Frame::new().fill(Color32::from_rgb(26, 28, 35)).inner_margin(10.0))
            .show_inside(ui, |ui| {
                self.draw_right_controls(ui, state, snapshot.as_ref());
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(Color32::from_rgb(29, 31, 39)).inner_margin(10.0))
            .show_inside(ui, |ui| {
                if let Some(ref snap) = snapshot
                    && let Some(ref arr) = snap.arrangement
                {
                    self.draw_timeline_and_matrix(ui, state, snap, arr);
                    ui.add_space(8.0);
                    ui.separator();
                    self.draw_track_rack(ui, state.params(), snap, &arr.tracks);
                } else {
                    self.draw_empty_drop_zone(ui);
                }
            });
    }
}

/// Thin `truce::core::Editor` wrapper attaching macOS native audio-drop + self-drop
/// suppression hooks to the opened parent `NSView` cleanly while forwarding screenshots
/// and lifecycle events straight to `EguiEditor`.
pub struct GrooveEditor {
    inner: EguiEditor<GrooveParams>,
    host_nsview_ptr: Arc<AtomicUsize>,
    dropped_audio: Arc<Mutex<Option<PathBuf>>>,
    hovering_audio: Arc<AtomicBool>,
    #[cfg(target_os = "macos")]
    drop_guard: Option<groove_macos_drag::InstalledDropGuard>,
}

impl GrooveEditor {
    #[must_use]
    pub fn build(params: Arc<GrooveParams>) -> Box<dyn Editor> {
        let host_nsview_ptr = Arc::new(AtomicUsize::new(0));
        let dropped_audio = Arc::new(Mutex::new(None));
        let hovering_audio = Arc::new(AtomicBool::new(false));
        let ui = GrooveUi::new(
            Arc::clone(&host_nsview_ptr),
            Arc::clone(&dropped_audio),
            Arc::clone(&hovering_audio),
        );
        let inner = EguiEditor::with_ui(params, (1040, 680), ui)
            .with_visuals(truce_egui::theme::dark())
            .resizable(true)
            .maximizable(true)
            .min_size((880, 560));

        Box::new(Self {
            inner,
            host_nsview_ptr,
            dropped_audio,
            hovering_audio,
            #[cfg(target_os = "macos")]
            drop_guard: None,
        })
    }
}

impl Editor for GrooveEditor {
    fn size(&self) -> (u32, u32) {
        self.inner.size()
    }

    fn open(&mut self, parent: RawWindowHandle, context: PluginContext) {
        self.inner.open(parent, context);
        #[cfg(target_os = "macos")]
        if let RawWindowHandle::AppKit(ptr) = parent {
            self.host_nsview_ptr.store(ptr as usize, Ordering::Release);
            self.drop_guard = groove_macos_drag::install_audio_drop_handler(
                ptr,
                Arc::clone(&self.dropped_audio),
                Arc::clone(&self.hovering_audio),
            );
        }
    }

    fn close(&mut self) {
        #[cfg(target_os = "macos")]
        {
            self.drop_guard = None;
        }
        self.host_nsview_ptr.store(0, Ordering::Release);
        self.inner.close();
    }

    fn idle(&mut self) {
        self.inner.idle();
    }

    fn set_size(&mut self, width: u32, height: u32) -> bool {
        self.inner.set_size(width, height)
    }

    fn can_resize(&self) -> bool {
        self.inner.can_resize()
    }

    fn can_maximize(&self) -> bool {
        self.inner.can_maximize()
    }

    fn min_size(&self) -> (u32, u32) {
        <EguiEditor<GrooveParams> as Editor>::min_size(&self.inner)
    }

    fn max_size(&self) -> (u32, u32) {
        <EguiEditor<GrooveParams> as Editor>::max_size(&self.inner)
    }

    fn size_increment(&self) -> Option<(u32, u32)> {
        self.inner.size_increment()
    }

    fn aspect_ratio(&self) -> Option<(u32, u32)> {
        <EguiEditor<GrooveParams> as Editor>::aspect_ratio(&self.inner)
    }

    fn prefers_pow2(&self) -> bool {
        <EguiEditor<GrooveParams> as Editor>::prefers_pow2(&self.inner)
    }

    fn set_scale_factor(&mut self, factor: f64) {
        self.inner.set_scale_factor(factor);
    }

    fn set_uses_system_scale(&mut self, yes: bool) {
        self.inner.set_uses_system_scale(yes);
    }

    fn state_changed(&mut self) {
        self.inner.state_changed();
    }

    fn screenshot(&mut self, params: Arc<dyn truce::prelude::Params>) -> Option<(Vec<u8>, u32, u32)> {
        self.inner.screenshot(params)
    }
}
