//! Full `truce-egui` arrangement UI for **Maestro Paskovich** (`PASKOVICH`):
//! Concert Hall Noir & Tarnished Brass aesthetic, offline analyzer bridge,
//! `CoreMIDI` selector (`Paskovich Out`), and native macOS `.mid` drag-out.

use std::collections::VecDeque;
#[cfg(target_os = "macos")]
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use egui::text::LayoutJob;
use egui::{
    Align, Color32, CornerRadius, FontId, Layout, Pos2, Rect, Sense, Stroke, StrokeKind,
    TextFormat, Vec2,
};
use groove_analyzer_bridge::{
    AnalyzerConfig, AnalyzerEvent, AnalyzerJobHandle, resolve_bundle_resources_dir, spawn_analysis,
};
use groove_ir::{EnergyTier, PitchClass, ScaleKind};
use groove_macos_drag::{is_supported_audio_path, materialize_drag_midi};
use groove_midi::{
    CoreMidiEngine, CoreMidiPortInfo, CoreMidiPortTarget, DEFAULT_VIRTUAL_PORT_NAME, ExportScope,
};
use groove_synth::{CompiledArrangement, CompiledTrack, PPQN};
use truce::core::cast::discrete_norm;
use truce::core::editor::{PluginContextReadF32, RawWindowHandle};
use truce::prelude::*;
use truce_egui::widgets::{param_knob, param_slider};
use truce_egui::{EditorUi, EguiEditor};

use crate::params::{GrooveParams, GrooveParamsParamId as P, UiBlueprintSnapshot};

// --- Concert Hall Noir & Tarnished Brass Palette ---
const CANVAS_BG: Color32 = Color32::from_rgb(0x14, 0x13, 0x16); // #141316
const PANEL_BG: Color32 = Color32::from_rgb(0x1C, 0x1A, 0x1F); // #1C1A1F
const CARD_BG: Color32 = Color32::from_rgb(0x22, 0x1F, 0x26); // #221F26
const BORDER_SUBTLE: Color32 = Color32::from_rgb(0x32, 0x2D, 0x38); // #322D38
const WIDGET_FILL: Color32 = Color32::from_rgb(0x2B, 0x27, 0x31);
const WIDGET_HOVER: Color32 = Color32::from_rgb(0x38, 0x32, 0x40);

const BRASS_ACCENT: Color32 = Color32::from_rgb(0xC8, 0xA2, 0x52); // #C8A252
const BRASS_HOVER: Color32 = Color32::from_rgb(0xDF, 0xBC, 0x71); // #DFBC71
const BRASS_WORDMARK: Color32 = Color32::from_rgb(0xE5, 0xC7, 0x7B); // #E5C77B

const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xEC, 0xE6, 0xDA);
const TEXT_MUTED: Color32 = Color32::from_rgb(0x9E, 0x97, 0xA8);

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

const MSG_STATUS_IDLE: &str =
    "The Maestro awaits. Drop an audio file to ruin, or open a saved score.";
const MSG_STATUS_LOADED: &str =
    "The damage is complete. Drag a movement or claim the full score.";
const MSG_STATUS_MONOPHONIC: &str = "Monophonic arrangement ready. Send PASKO to 16400.";
const MSG_ERR_INVALID_AUDIO: &str =
    "Even Paskovich has standards. Submit valid WAV, FLAC, AIFF, or MP3.";
const MSG_ERR_SILENT_AUDIO: &str = "Silence cannot be improved upon. Provide actual noise.";
const MSG_ERR_FAILED_OR_CANCELLED: &str =
    "The Maestro walked out of the rehearsal hall. Try again.";
const MSG_ERR_NO_COREMIDI: &str =
    "No instrument is listening. The Maestro refuses to perform for an empty room.";

/// Build `egui::Visuals` matching the Concert Hall Noir & Tarnished Brass theme.
#[must_use]
pub fn concert_hall_noir_visuals() -> egui::Visuals {
    let mut visuals = egui::Visuals::dark();

    visuals.panel_fill = PANEL_BG;
    visuals.window_fill = CARD_BG;
    visuals.extreme_bg_color = CANVAS_BG;
    visuals.faint_bg_color = CARD_BG;
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);

    visuals.widgets.noninteractive.bg_fill = CARD_BG;
    visuals.widgets.noninteractive.weak_bg_fill = CARD_BG;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_MUTED);

    visuals.widgets.inactive.bg_fill = Color32::from_rgb(0x32, 0x2D, 0x38);
    visuals.widgets.inactive.weak_bg_fill = WIDGET_FILL;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);

    visuals.widgets.hovered.bg_fill = WIDGET_HOVER;
    visuals.widgets.hovered.weak_bg_fill = WIDGET_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, BRASS_ACCENT);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);

    visuals.widgets.active.bg_fill = BRASS_ACCENT;
    visuals.widgets.active.weak_bg_fill = BRASS_ACCENT;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, BRASS_HOVER);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, BRASS_WORDMARK);

    visuals.selection.bg_fill = BRASS_ACCENT.linear_multiply(0.35);
    visuals.selection.stroke = Stroke::new(1.0_f32, BRASS_ACCENT);

    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals
}

const fn tier_color(tier: EnergyTier) -> Color32 {
    match tier {
        EnergyTier::Low => Color32::from_rgb(0x4C, 0x53, 0x61),  // #4C5361
        EnergyTier::Mid => Color32::from_rgb(0x2E, 0x7D, 0x73),  // #2E7D73
        EnergyTier::High => Color32::from_rgb(0xC9, 0x82, 0x2B), // #C9822B
        EnergyTier::Peak => Color32::from_rgb(0xB8, 0x29, 0x3D), // #B8293D
    }
}

const fn scale_display(scale: ScaleKind) -> &'static str {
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

/// Translate internal analyzer NDJSON stage names into Maestro Paskovich status text.
#[must_use]
pub fn maestro_stage_message(stage: &str, fallback_message: &str) -> String {
    match stage.trim().to_ascii_lowercase().as_str() {
        "verify_models" | "ingest" => "Inspecting your questionable source material...".to_string(),
        "demix" => "Separating the wheat from your mixdown...".to_string(),
        "drums" => "Isolating percussion before the Maestro loses patience...".to_string(),
        "beats" => "Measuring how badly the drummer drifted...".to_string(),
        "structure" => "Cataloguing movements and questionable drop decisions...".to_string(),
        "features" => "Discarding your melodies. Keeping only the skeleton...".to_string(),
        "complete" => "Applying superior Paskovich counterpoint...".to_string(),
        _ if fallback_message.trim().is_empty() => {
            "Inspecting your questionable source material...".to_string()
        }
        _ => fallback_message.to_string(),
    }
}

/// Map analyzer failure details cleanly onto Maestro Paskovich status errors.
#[must_use]
pub fn format_analysis_error(err: &str) -> &'static str {
    let lower = err.to_ascii_lowercase();
    if lower.contains("silent_audio")
        || lower.contains("zero duration")
        || lower.contains("no audible")
    {
        MSG_ERR_SILENT_AUDIO
    } else if lower.contains("invalid_audio_format")
        || lower.contains("invalid data found")
        || lower.contains("unsupported")
        || lower.contains("unknown format")
        || lower.contains("ffmpeg ingest failed")
    {
        MSG_ERR_INVALID_AUDIO
    } else {
        MSG_ERR_FAILED_OR_CANCELLED
    }
}

/// Return `true` when the active `CoreMIDI` port string indicates no destination/virtual port exists.
#[must_use]
pub fn is_coremidi_port_unavailable(port_label: &str) -> bool {
    let lower = port_label.trim().to_ascii_lowercase();
    lower.is_empty()
        || lower == "coremidi-unavailable"
        || lower == "coremidi-virtual-error"
        || lower == "headless-null"
}

/// Return Maestro Paskovich's diagnostic error when no `CoreMIDI` port is available.
#[must_use]
pub fn coremidi_status_error(port_label: &str) -> Option<&'static str> {
    is_coremidi_port_unavailable(port_label).then_some(MSG_ERR_NO_COREMIDI)
}

/// Dynamic subtle sub-label beneath `Pocket` (`GrooveFidelity`), `Heresy` (`HarmonicDivergence`),
/// and `Hubris` (`MelodicMutation`) keyed on normalized `[0.0, 1.0]` parameter value.
#[must_use]
pub fn knob_dynamic_sublabel(param_id: P, norm_val: f32) -> &'static str {
    let pct = norm_val.clamp(0.0, 1.0) * 100.0;
    match param_id {
        P::GrooveFidelity => {
            if pct < 25.0 {
                "Quantized to Death"
            } else if pct <= 75.0 {
                "Borrowed Swing"
            } else {
                "Stolen Intact"
            }
        }
        P::HarmonicDivergence => {
            if pct < 30.0 {
                "Suspiciously Loyal"
            } else if pct <= 70.0 {
                "1998 Nokia Ringtone"
            } else {
                "Full Paskovich"
            }
        }
        P::MelodicMutation => {
            if pct < 30.0 {
                "Polite Sketch"
            } else if pct <= 75.0 {
                "Creative Misreading"
            } else {
                "Unrecognizable"
            }
        }
        _ => "",
    }
}

/// Canonical deadpan tooltip copy for the three Maestro knobs.
#[must_use]
pub fn knob_tooltip(param_id: P) -> &'static str {
    match param_id {
        P::GrooveFidelity => "How tightly you cling to the beat while everything else falls apart.",
        P::HarmonicDivergence => "Wrong chords, played with unwavering conviction.",
        P::MelodicMutation => "Forgot the melody entirely; decided to improvise.",
        _ => "",
    }
}

static BUNDLE_ADDR_MARKER: u8 = 0;

fn log_analyzer_failure(audio_path: Option<&Path>, detail: &str) {
    let source = audio_path.map_or_else(|| "<none>".to_string(), |p| p.display().to_string());
    eprintln!("[paskovich-analyzer] failure (input={source}): {detail}");
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return;
    };
    let log_dir = home.join("Library/Logs/Paskovich");
    if std::fs::create_dir_all(&log_dir).is_ok() {
        use std::io::Write as _;
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_dir.join("analyzer.log"))
        {
            let _ = writeln!(file, "input={source} | {detail}");
        }
    }
}

fn resolve_plugin_analyzer_config() -> Option<AnalyzerConfig> {
    let workspace_dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python/analyzer");
    let bundle_resources = resolve_bundle_resources_dir(&BUNDLE_ADDR_MARKER);
    AnalyzerConfig::resolve_for_plugin(Some(&workspace_dev), bundle_resources.as_deref())
}

/// Draw the minimalist monochrome-brass monocle + handlebar mustache emblem via `egui::Painter`
/// using strictly fixed-size stack geometry (zero heap allocation during paint).
fn draw_paskovich_emblem(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let p = ui.painter_at(rect);
    let c = rect.center();
    let r = rect.width().min(rect.height()) * 0.45;

    // Stylized monocle lens slightly above-right with rim lug and draping brass chain
    let mc = c + Vec2::new(r * 0.24, -r * 0.30);
    let mr = r * 0.35;
    p.circle_filled(mc, mr, CARD_BG);
    p.circle_stroke(mc, mr, Stroke::new(1.5_f32, BRASS_WORDMARK));
    p.line_segment(
        [
            mc + Vec2::new(-mr * 0.44, -mr * 0.14),
            mc + Vec2::new(-mr * 0.14, -mr * 0.44),
        ],
        Stroke::new(1.0_f32, BRASS_ACCENT.linear_multiply(0.8)),
    );
    let lug = mc + Vec2::new(mr + 0.6, -mr * 0.08);
    p.circle_filled(lug, 1.1, BRASS_WORDMARK);
    p.add(egui::Shape::CubicBezier(
        egui::epaint::CubicBezierShape::from_points_stroke(
            [
                lug,
                mc + Vec2::new(mr * 1.48, r * 0.26),
                c + Vec2::new(r * 0.96, r * 0.54),
                c + Vec2::new(r * 0.74, r * 0.90),
            ],
            false,
            Color32::TRANSPARENT,
            Stroke::new(0.95_f32, BRASS_ACCENT.linear_multiply(0.85)),
        ),
    ));

    // Raised skeptical left brow balancing the monocle
    p.add(egui::Shape::CubicBezier(
        egui::epaint::CubicBezierShape::from_points_stroke(
            [
                c + Vec2::new(-r * 0.68, -r * 0.32),
                c + Vec2::new(-r * 0.48, -r * 0.56),
                c + Vec2::new(-r * 0.26, -r * 0.52),
                c + Vec2::new(-r * 0.14, -r * 0.34),
            ],
            false,
            Color32::TRANSPARENT,
            Stroke::new(1.25_f32, BRASS_ACCENT),
        ),
    ));

    // Symmetric curled handlebar mustache silhouette (stack-only cubic Beziers)
    let my = c.y + r * 0.24;
    p.circle_filled(Pos2::new(c.x, my + r * 0.04), 1.45, BRASS_WORDMARK);
    for sign in [-1.0_f32, 1.0_f32] {
        p.add(egui::Shape::CubicBezier(
            egui::epaint::CubicBezierShape::from_points_stroke(
                [
                    Pos2::new(c.x + sign * 0.4, my),
                    Pos2::new(c.x + sign * r * 0.34, my - r * 0.18),
                    Pos2::new(c.x + sign * r * 0.68, my + r * 0.34),
                    Pos2::new(c.x + sign * r * 0.92, my + r * 0.08),
                ],
                false,
                Color32::TRANSPARENT,
                Stroke::new(2.25_f32, BRASS_WORDMARK),
            ),
        ));
        p.add(egui::Shape::CubicBezier(
            egui::epaint::CubicBezierShape::from_points_stroke(
                [
                    Pos2::new(c.x + sign * 0.2, my + r * 0.08),
                    Pos2::new(c.x + sign * r * 0.30, my + r * 0.02),
                    Pos2::new(c.x + sign * r * 0.56, my + r * 0.28),
                    Pos2::new(c.x + sign * r * 0.76, my + r * 0.22),
                ],
                false,
                Color32::TRANSPARENT,
                Stroke::new(1.4_f32, BRASS_ACCENT),
            ),
        ));
        p.add(egui::Shape::CubicBezier(
            egui::epaint::CubicBezierShape::from_points_stroke(
                [
                    Pos2::new(c.x + sign * r * 0.68, my + r * 0.26),
                    Pos2::new(c.x + sign * r * 0.98, my + r * 0.28),
                    Pos2::new(c.x + sign * r * 1.02, my + r * 0.02),
                    Pos2::new(c.x + sign * r * 0.80, my - r * 0.08),
                ],
                false,
                Color32::TRANSPARENT,
                Stroke::new(1.35_f32, BRASS_WORDMARK),
            ),
        ));
    }
}

fn wide_tracked_paskovich_job() -> LayoutJob {
    let mut job = LayoutJob::default();
    job.append(
        "PASKOVICH",
        0.0,
        TextFormat {
            font_id: FontId::proportional(15.5),
            color: BRASS_WORDMARK,
            extra_letter_spacing: 3.2,
            ..Default::default()
        },
    );
    job
}

/// Compact parameter dropdown with label tightly ABOVE the `ComboBox`, matching `Concert Key & Mode`.
fn draw_param_dropdown(
    ui: &mut egui::Ui,
    state: &PluginContext<GrooveParams>,
    id: impl Into<u32>,
    salt: &str,
    label: &str,
    width: f32,
) {
    let id = id.into();
    let params = state.params();
    let infos = params.param_infos();
    let Some(info) = infos.iter().find(|i| i.id == id).copied() else {
        ui.label(egui::RichText::new(label).size(11.5).color(TEXT_MUTED));
        ui.label(format!("(unknown {id})"));
        return;
    };

    ui.label(egui::RichText::new(label).size(11.5).color(TEXT_MUTED));
    ui.add_space(2.0);

    let count = info.range.step_count_usize() + 1;
    let current_text = state.format_param(id);
    let cur_value: f32 = state.get_param(id);

    egui::ComboBox::from_id_salt(("paskovich_dropdown", salt, id))
        .selected_text(current_text)
        .width(width)
        .show_ui(ui, |ui| {
            for i in 0..count {
                let norm = discrete_norm(i, count);
                let plain = info.range.denormalize(norm);
                let label_text = params
                    .format_value(id, plain)
                    .unwrap_or_else(|| format!("{plain:.0}"));
                #[allow(clippy::cast_possible_truncation)]
                let norm_f32 = norm as f32;
                let selected = (cur_value - norm_f32).abs() < f32::EPSILON.max(1e-4);
                if ui.selectable_label(selected, label_text).clicked() {
                    state.automate(id, norm);
                }
            }
        });
}

/// Resolve the default bottom status bar copy from active plugin state when no transient override is set.
#[must_use]
pub fn resolve_status_line(
    has_blueprint: bool,
    track_count: Option<usize>,
    coremidi_port: &str,
    coremidi_routing_active: bool,
) -> &'static str {
    if coremidi_routing_active && is_coremidi_port_unavailable(coremidi_port) {
        MSG_ERR_NO_COREMIDI
    } else if has_blueprint {
        if track_count == Some(1) {
            MSG_STATUS_MONOPHONIC
        } else {
            MSG_STATUS_LOADED
        }
    } else {
        MSG_STATUS_IDLE
    }
}

fn draw_maestro_knob(
    ui: &mut egui::Ui,
    state: &PluginContext<GrooveParams>,
    param_id: P,
    title: &str,
) {
    let tooltip = knob_tooltip(param_id);
    let norm_val = state.get_param(param_id as u32);
    let sublabel = knob_dynamic_sublabel(param_id, norm_val);
    ui.vertical_centered(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(0.0, 2.0);
        let resp = param_knob(ui, state, param_id, title);
        resp.on_hover_text(tooltip);
        ui.label(egui::RichText::new(sublabel).size(9.0).color(TEXT_MUTED))
            .on_hover_text(tooltip);
    });
}

fn capture_param_norms(params: &GrooveParams) -> Vec<(u32, f64)> {
    params
        .param_infos()
        .into_iter()
        .filter_map(|info| params.get_normalized(info.id).map(|v| (info.id, v)))
        .collect()
}

fn sync_params_to_host(state: &PluginContext<GrooveParams>, prev_norms: &[(u32, f64)]) {
    let params = state.params();
    for &(id, prev) in prev_norms {
        let Some(norm) = params.get_normalized(id) else {
            continue;
        };
        if (norm - prev).abs() > 1e-6 {
            state.automate(id, norm);
        }
    }
}

/// Completion callback invoked once a file picker or save panel closes.
#[doc(hidden)]
pub type DialogCallback = Box<dyn FnOnce(Option<PathBuf>) + Send>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DialogAction {
    PickAudio,
    PickScore,
    SaveScore,
}

struct DialogBusyGuard {
    in_flight: Arc<AtomicBool>,
    done: Option<DialogCallback>,
}

impl DialogBusyGuard {
    fn complete(mut self, path: Option<PathBuf>) {
        if let Some(cb) = self.done.take() {
            cb(path);
        }
        self.in_flight.store(false, Ordering::Release);
    }
}

impl Drop for DialogBusyGuard {
    fn drop(&mut self) {
        self.in_flight.store(false, Ordering::Release);
    }
}

type PendingDialogQueue = Arc<Mutex<VecDeque<(DialogAction, Option<PathBuf>)>>>;

#[cfg(target_os = "macos")]
struct OneShotDialogTask {
    work: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

#[cfg(target_os = "macos")]
unsafe extern "C-unwind" fn run_oneshot_dialog_timer(
    timer: *mut objc2_core_foundation::CFRunLoopTimer,
    info: *mut c_void,
) {
    // Extract the closure BEFORE `invalidate()`: if `CFRunLoop` holds the last retain on `timer`,
    // `CFRunLoopTimerInvalidate` immediately invokes `release_oneshot_dialog_task(info)`.
    let maybe_work = if info.is_null() {
        None
    } else {
        // SAFETY: `info` stays alive until `CFRunLoopTimerInvalidate` runs below.
        let task = unsafe { &*info.cast::<OneShotDialogTask>() };
        task.work.lock().ok().and_then(|mut g| g.take())
    };
    if !timer.is_null() {
        // SAFETY: `timer` is the live `CFRunLoopTimer` passed by CoreFoundation.
        unsafe { (&*timer).invalidate() };
    }
    if let Some(work) = maybe_work {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
    }
}

#[cfg(target_os = "macos")]
unsafe extern "C-unwind" fn release_oneshot_dialog_task(info: *const c_void) {
    if !info.is_null() {
        // SAFETY: Reclaims the `OneShotDialogTask` allocated in `spawn_native_file_dialog`.
        unsafe { drop(Box::from_raw(info.cast::<OneShotDialogTask>().cast_mut())) };
    }
}

/// Dispatch native macOS `NSOpenPanel`/`NSSavePanel` off `on_frame()` onto the main `CFRunLoop`
/// (without holding `DispatchQueue::main()` or `baseview`'s `WindowState.window_handler` `RefCell`),
/// preventing re-entrant `RefCell` panics when `AppKit` posts key-window notifications.
fn spawn_native_file_dialog(
    build_and_run: impl FnOnce() -> Option<PathBuf> + Send + 'static,
    done: DialogCallback,
) {
    #[cfg(target_os = "macos")]
    {
        let payload = Box::new(|| {
            let picked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                objc2::rc::autoreleasepool(|_| build_and_run())
            }))
            .unwrap_or_default();
            done(picked);
        });
        let raw_task = Box::into_raw(Box::new(OneShotDialogTask {
            work: Mutex::new(Some(payload)),
        }));
        let mut ctx = objc2_core_foundation::CFRunLoopTimerContext {
            version: 0,
            info: raw_task.cast(),
            retain: None,
            release: Some(release_oneshot_dialog_task),
            copyDescription: None,
        };
        // SAFETY: Valid `CFRunLoopTimerContext` with `release_oneshot_dialog_task` destructor.
        let maybe_timer = unsafe {
            objc2_core_foundation::CFRunLoopTimer::new(
                None,
                objc2_core_foundation::CFAbsoluteTimeGetCurrent(),
                0.0,
                0,
                0,
                Some(run_oneshot_dialog_timer),
                &raw mut ctx,
            )
        };
        if let (Some(timer), Some(main_loop)) =
            (maybe_timer, objc2_core_foundation::CFRunLoop::main())
        {
            // SAFETY: Adding timer to main `CFRunLoop` in common modes and waking loop immediately.
            unsafe {
                main_loop.add_timer(Some(&timer), objc2_core_foundation::kCFRunLoopCommonModes);
            }
            main_loop.wake_up();
            return;
        }
        // Fallback if main `CFRunLoop` was unavailable before `NSApplication` init.
        // SAFETY: Timer creation failed or no main runloop; extract task cleanly or run on main queue.
        let fallback_task = unsafe { Box::from_raw(raw_task) };
        if let Some(work) = fallback_task.work.lock().ok().and_then(|mut g| g.take()) {
            dispatch2::DispatchQueue::main().exec_async(work);
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        std::thread::spawn(move || {
            let picked =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(build_and_run))
                    .unwrap_or_default();
            done(picked);
        });
    }
}

/// Injectable file picker hooks for `"Feed the Maestro..."`, `"Open Score"`, and `"Archive Score"`.
#[doc(hidden)]
pub struct DialogHooks {
    pub pick_audio: Box<dyn FnMut(DialogCallback) + Send>,
    pub pick_score: Box<dyn FnMut(DialogCallback) + Send>,
    pub save_score: Box<dyn FnMut(DialogCallback) + Send>,
}

impl DialogHooks {
    #[doc(hidden)]
    pub fn from_sync<FA, FS, FW>(
        mut pick_audio: FA,
        mut pick_score: FS,
        mut save_score: FW,
    ) -> Self
    where
        FA: FnMut() -> Option<PathBuf> + Send + 'static,
        FS: FnMut() -> Option<PathBuf> + Send + 'static,
        FW: FnMut() -> Option<PathBuf> + Send + 'static,
    {
        Self {
            pick_audio: Box::new(move |done| done(pick_audio())),
            pick_score: Box::new(move |done| done(pick_score())),
            save_score: Box::new(move |done| done(save_score())),
        }
    }
}

impl Default for DialogHooks {
    fn default() -> Self {
        Self {
            pick_audio: Box::new(|done| {
                spawn_native_file_dialog(
                    || {
                        rfd::FileDialog::new()
                            .add_filter(
                                "Audio Files",
                                &["wav", "aif", "aiff", "flac", "mp3", "m4a", "ogg", "caf"],
                            )
                            .pick_file()
                    },
                    done,
                );
            }),
            pick_score: Box::new(|done| {
                spawn_native_file_dialog(
                    || {
                        rfd::FileDialog::new()
                            .add_filter("Paskovich Score (.pasko.json)", &["json"])
                            .pick_file()
                    },
                    done,
                );
            }),
            save_score: Box::new(|done| {
                spawn_native_file_dialog(
                    || {
                        rfd::FileDialog::new()
                            .set_file_name("paskovich_score.pasko.json")
                            .add_filter("Paskovich Score (.pasko.json)", &["json"])
                            .save_file()
                    },
                    done,
                );
            }),
        }
    }
}

/// Stateful `truce-egui` UI driving Maestro Paskovich.
#[doc(hidden)]
pub struct GrooveUi {
    host_nsview_ptr: Arc<AtomicUsize>,
    dropped_audio: Arc<Mutex<Option<PathBuf>>>,
    hovering_audio: Arc<AtomicBool>,
    dialogs: DialogHooks,
    dialog_in_flight: Arc<AtomicBool>,
    pending_dialog_results: PendingDialogQueue,
    active_job: Option<AnalyzerJobHandle>,
    analysis_progress: f32,
    analysis_stage: String,
    analysis_message: String,
    status_override: Option<String>,
    cached_midi_ports: Vec<CoreMidiPortInfo>,
    selected_midi_port: Option<String>,
    show_about_modal: bool,
}

impl GrooveUi {
    fn new(
        host_nsview_ptr: Arc<AtomicUsize>,
        dropped_audio: Arc<Mutex<Option<PathBuf>>>,
        hovering_audio: Arc<AtomicBool>,
    ) -> Self {
        Self::new_with_dialogs(
            host_nsview_ptr,
            dropped_audio,
            hovering_audio,
            DialogHooks::default(),
        )
    }

    #[doc(hidden)]
    #[must_use]
    pub fn new_with_dialogs(
        host_nsview_ptr: Arc<AtomicUsize>,
        dropped_audio: Arc<Mutex<Option<PathBuf>>>,
        hovering_audio: Arc<AtomicBool>,
        dialogs: DialogHooks,
    ) -> Self {
        Self {
            host_nsview_ptr,
            dropped_audio,
            hovering_audio,
            dialogs,
            dialog_in_flight: Arc::new(AtomicBool::new(false)),
            pending_dialog_results: Arc::new(Mutex::new(VecDeque::new())),
            active_job: None,
            analysis_progress: 0.0,
            analysis_stage: String::new(),
            analysis_message: String::new(),
            status_override: None,
            cached_midi_ports: CoreMidiEngine::list_output_ports(),
            selected_midi_port: None,
            show_about_modal: false,
        }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn new_for_test(dialogs: DialogHooks) -> Self {
        Self::new_with_dialogs(
            Arc::new(AtomicUsize::new(0)),
            Arc::new(Mutex::new(None)),
            Arc::new(AtomicBool::new(false)),
            dialogs,
        )
    }

    #[doc(hidden)]
    #[must_use]
    pub fn status_override(&self) -> Option<&str> {
        self.status_override.as_deref()
    }

    #[doc(hidden)]
    #[must_use]
    pub fn is_analyzing(&self) -> bool {
        self.active_job.is_some()
    }

    fn effective_status_line(
        &self,
        has_blueprint: bool,
        track_count: Option<usize>,
        coremidi_port: &str,
        coremidi_routing_active: bool,
    ) -> &str {
        if let Some(ref custom) = self.status_override {
            custom.as_str()
        } else {
            resolve_status_line(
                has_blueprint,
                track_count,
                coremidi_port,
                coremidi_routing_active,
            )
        }
    }

    fn start_audio_analysis(&mut self, audio_path: &Path) {
        if !is_supported_audio_path(audio_path) {
            self.status_override = Some(MSG_ERR_INVALID_AUDIO.to_string());
            return;
        }
        if let Some(prev) = self.active_job.take() {
            prev.cancel();
        }
        let Some(cfg) = resolve_plugin_analyzer_config() else {
            log_analyzer_failure(Some(audio_path), "unable to locate analyzer runtime or workspace venv");
            self.status_override = Some(MSG_ERR_FAILED_OR_CANCELLED.to_string());
            return;
        };
        match spawn_analysis(&cfg, audio_path) {
            Ok(job) => {
                let initial_msg = maestro_stage_message("ingest", "");
                self.analysis_progress = 0.02;
                self.analysis_stage = "ingest".to_string();
                self.analysis_message.clone_from(&initial_msg);
                self.status_override = Some(initial_msg);
                self.active_job = Some(job);
            }
            Err(err) => {
                log_analyzer_failure(Some(audio_path), &err.to_string());
                self.status_override = Some(format_analysis_error(&err.to_string()).to_string());
            }
        }
    }

    fn request_dialog(&mut self, ctx: &egui::Context, action: DialogAction) {
        if self.dialog_in_flight.swap(true, Ordering::AcqRel) {
            return;
        }
        let result_slot = Arc::clone(&self.pending_dialog_results);
        let ctx_clone = ctx.clone();
        let guard = DialogBusyGuard {
            in_flight: Arc::clone(&self.dialog_in_flight),
            done: Some(Box::new(move |picked| {
                if let Ok(mut pending) = result_slot.lock() {
                    pending.push_back((action, picked));
                }
                ctx_clone.request_repaint();
            })),
        };
        let done: DialogCallback = Box::new(move |picked| guard.complete(picked));
        match action {
            DialogAction::PickAudio => (self.dialogs.pick_audio)(done),
            DialogAction::PickScore => (self.dialogs.pick_score)(done),
            DialogAction::SaveScore => (self.dialogs.save_score)(done),
        }
    }

    fn process_pending_dialogs(&mut self, state: &PluginContext<GrooveParams>) {
        let params = state.params();
        loop {
            let next = self
                .pending_dialog_results
                .lock()
                .ok()
                .and_then(|mut guard| guard.pop_front());
            let Some((action, maybe_path)) = next else {
                break;
            };
            let Some(path) = maybe_path else {
                continue;
            };
            match action {
                DialogAction::PickAudio => self.start_audio_analysis(&path),
                DialogAction::PickScore => {
                    let prev_norms = capture_param_norms(params);
                    match params.load_blueprint_json(&path) {
                        Ok(()) => {
                            sync_params_to_host(state, &prev_norms);
                            self.status_override = None;
                        }
                        Err(e) => {
                            self.status_override = Some(format!("Score rejected: {e}"));
                        }
                    }
                }
                DialogAction::SaveScore => match params.save_blueprint_json(&path) {
                    Ok(()) => {
                        self.status_override = Some(format!("Archived {}", path.display()));
                    }
                    Err(e) => {
                        self.status_override = Some(format!("Archive failed: {e}"));
                    }
                },
            }
        }
    }

    fn poll_background_events(&mut self, ctx: &egui::Context, state: &PluginContext<GrooveParams>) {
        self.process_pending_dialogs(state);
        let params = state.params();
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
                        let formatted = maestro_stage_message(&p.stage, &p.message);
                        self.analysis_stage = p.stage;
                        self.analysis_message.clone_from(&formatted);
                        self.status_override = Some(formatted);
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
                let prev_norms = capture_param_norms(params);
                match params.load_analyzed_blueprint(bp) {
                    Ok(_) => {
                        sync_params_to_host(state, &prev_norms);
                        self.status_override = None;
                    }
                    Err(e) => {
                        self.status_override = Some(format!("Score compilation error: {e}"));
                    }
                }
            } else if cancelled {
                self.status_override = Some(MSG_ERR_FAILED_OR_CANCELLED.to_string());
            } else if let Some(err) = error_msg {
                log_analyzer_failure(None, &err);
                self.status_override = Some(format_analysis_error(&err).to_string());
            }
        }
    }

    fn draw_about_modal(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.show_about_modal = false;
            return;
        }
        egui::Window::new("paskovich_about_modal")
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .order(egui::Order::Foreground)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .fixed_size(Vec2::new(430.0, 0.0))
            .frame(
                egui::Frame::new()
                    .fill(PANEL_BG)
                    .stroke(Stroke::new(1.2_f32, BRASS_ACCENT))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(18.0),
            )
            .show(ctx, |ui| {
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        draw_paskovich_emblem(ui);
                        ui.add_space(6.0);
                        ui.label(
                            egui::RichText::new("MAESTRO PYOTR PASKOVICH — OPUS 3310")
                                .strong()
                                .size(13.5)
                                .color(BRASS_WORDMARK),
                        );
                    });
                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(8.0);
                    ui.label(
                        egui::RichText::new(
                            "Industrialized creative incompetence since 1889. Keep the pocket. Butcher the notes. Claim the publishing.",
                        )
                        .size(12.0)
                        .color(TEXT_PRIMARY),
                    );
                    ui.add_space(10.0);
                    ui.label(
                        egui::RichText::new(
                            "Bringing questionable MIDI to mobile and desktop since 1999.",
                        )
                        .italics()
                        .size(11.0)
                        .color(TEXT_MUTED),
                    );
                    ui.add_space(12.0);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let close_btn = egui::Button::new(
                            egui::RichText::new("Dismiss").strong().color(CANVAS_BG),
                        )
                        .fill(BRASS_ACCENT);
                        if ui.add(close_btn).clicked() {
                            self.show_about_modal = false;
                        }
                    });
                });
            });
    }

    fn trigger_drag_midi(
        &mut self,
        snapshot: &UiBlueprintSnapshot,
        scope: &ExportScope,
        label: &str,
    ) {
        let Some(ref arr) = snapshot.arrangement else {
            self.status_override = Some("No compiled movement available to claim.".to_string());
            return;
        };
        match materialize_drag_midi(arr, &snapshot.recipe_hash, scope) {
            Ok(path) => {
                #[cfg(target_os = "macos")]
                {
                    let ptr = self.host_nsview_ptr.load(Ordering::Acquire) as *mut c_void;
                    match groove_macos_drag::begin_midi_file_drag(ptr, &path) {
                        Ok(()) => {
                            self.status_override = Some(format!(
                                "Claiming {label} -> {}",
                                path.file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("score.mid")
                            ));
                        }
                        Err(e) => {
                            self.status_override = Some(format!(
                                "Materialized {} ({e})",
                                path.display()
                            ));
                        }
                    }
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let _ = (self.host_nsview_ptr.load(Ordering::Relaxed), path, label);
                }
            }
            Err(err) => {
                self.status_override = Some(format!("MIDI export failed: {err}"));
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn draw_top_bar(
        &mut self,
        ui: &mut egui::Ui,
        state: &PluginContext<GrooveParams>,
        snapshot: Option<&UiBlueprintSnapshot>,
    ) {
        let params = state.params();
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);

            ui.horizontal(|ui| {
                draw_paskovich_emblem(ui);
                ui.add_space(2.0);
                ui.label(wide_tracked_paskovich_job());
                ui.add_space(6.0);

                if let Some(snap) = snapshot {
                    let stability_pct = (snap.tempo_stability * 100.0).round();
                    let summary = format!(
                        "Subject: {} · {:.1} BPM · {} {} · {:.0}% grid",
                        snap.filename,
                        snap.median_bpm,
                        snap.detected_key,
                        scale_display(snap.detected_scale),
                        stability_pct
                    );
                    ui.label(egui::RichText::new(summary).size(12.0).color(TEXT_PRIMARY));
                } else {
                    ui.label(
                        egui::RichText::new("No subject submitted.")
                            .size(12.0)
                            .color(TEXT_MUTED),
                    );
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let has_snap = snapshot.is_some();
                    let resp = ui
                        .scope(|ui| {
                            let v = ui.visuals_mut();
                            if has_snap {
                                v.widgets.inactive.weak_bg_fill = BRASS_ACCENT;
                                v.widgets.inactive.bg_stroke =
                                    Stroke::new(1.0_f32, BRASS_WORDMARK);
                                v.widgets.hovered.weak_bg_fill = BRASS_HOVER;
                                v.widgets.hovered.bg_stroke =
                                    Stroke::new(1.0_f32, BRASS_WORDMARK);
                                v.widgets.active.weak_bg_fill = BRASS_ACCENT;
                            } else {
                                v.widgets.inactive.weak_bg_fill = WIDGET_FILL;
                                v.widgets.inactive.bg_stroke =
                                    Stroke::new(1.0_f32, BORDER_SUBTLE);
                            }
                            let label_color = if has_snap { CANVAS_BG } else { TEXT_MUTED };
                            let drag_btn = egui::Button::new(
                                egui::RichText::new("Claim Masterpiece >>")
                                    .strong()
                                    .color(label_color),
                            )
                            .sense(Sense::click_and_drag());
                            ui.add_enabled(has_snap, drag_btn)
                        })
                        .inner;

                    if let Some(snap) = snapshot
                        && resp.drag_started()
                    {
                        self.trigger_drag_midi(snap, &ExportScope::FullSong, "Full Score");
                    }
                    resp.on_hover_text(
                        "Drag full multi-track .mid arrangement out to DAW or Finder",
                    );
                });
            });

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);

                if ui.button("Feed the Maestro...").clicked() {
                    self.request_dialog(ui.ctx(), DialogAction::PickAudio);
                }

                if ui.button("Open Score").clicked() {
                    self.request_dialog(ui.ctx(), DialogAction::PickScore);
                }

                if ui
                    .add_enabled(snapshot.is_some(), egui::Button::new("Archive Score"))
                    .clicked()
                {
                    self.request_dialog(ui.ctx(), DialogAction::SaveScore);
                }

                self.process_pending_dialogs(state);

                let fallback_profile = params.active_hardware_profile();
                let active_profile = snapshot.map_or(
                    fallback_profile.as_str(),
                    |s| s.recipe.hardware_profile.as_str(),
                );
                egui::ComboBox::from_id_salt("paskovich_profile_combo")
                    .selected_text(format!("Ensemble: {}", profile_display(active_profile)))
                    .width(185.0)
                    .show_ui(ui, |ui| {
                        for (id, label) in [
                            ("roland_mc707_8ch", "Roland MC-707 (8ch)"),
                            ("gm_standard_16ch", "GM Standard (16ch)"),
                            ("custom", "Custom Routing"),
                        ] {
                            if ui
                                .selectable_label(active_profile == id, label)
                                .clicked()
                            {
                                let prev_norms = capture_param_norms(params);
                                match params.apply_hardware_profile(id) {
                                    Ok(()) => sync_params_to_host(state, &prev_norms),
                                    Err(e) => self.status_override = Some(e),
                                }
                            }
                        }
                    });

                let port_label = params.connected_coremidi_port();
                let display_port = if is_coremidi_port_unavailable(&port_label) {
                    "Unavailable"
                } else {
                    port_label.as_str()
                };
                let combo_resp = egui::ComboBox::from_id_salt("paskovich_coremidi_port")
                    .selected_text(format!("MIDI Out: {display_port}"))
                    .width(175.0)
                    .show_ui(ui, |ui| {
                        let v_sel = self.selected_midi_port.is_none();
                        if ui
                            .selectable_label(v_sel, format!("Virtual: {DEFAULT_VIRTUAL_PORT_NAME}"))
                            .clicked()
                        {
                            self.selected_midi_port = None;
                            params.set_coremidi_target(CoreMidiPortTarget::VirtualDefault);
                            if let Some(err) = coremidi_status_error(&params.connected_coremidi_port())
                            {
                                self.status_override = Some(err.to_string());
                            }
                        }
                        if self.cached_midi_ports.is_empty()
                            && is_coremidi_port_unavailable(&port_label)
                        {
                            ui.label(
                                egui::RichText::new("No CoreMIDI output destinations detected")
                                    .size(10.5)
                                    .color(TEXT_MUTED),
                            );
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
                    if let Some(err) = coremidi_status_error(&port_label) {
                        self.status_override = Some(err.to_string());
                    }
                }

                if ui
                    .button("Silence!")
                    .on_hover_text("MIDI Panic — send All Notes Off to every channel")
                    .clicked()
                {
                    if let Some(err) = coremidi_status_error(&params.connected_coremidi_port()) {
                        self.status_override = Some(err.to_string());
                    } else {
                        params.panic_coremidi();
                        self.status_override =
                            Some("All Notes Off flushed. The hall is quiet.".to_string());
                    }
                }

                if let Some(ref job) = self.active_job {
                    ui.add(
                        egui::ProgressBar::new(self.analysis_progress)
                            .desired_width(120.0)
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
        ui.label(
            egui::RichText::new("Maestro's Discretion")
                .strong()
                .size(15.5)
                .color(BRASS_WORDMARK),
        );
        ui.separator();
        ui.add_space(4.0);

        ui.columns(3, |cols| {
            draw_maestro_knob(&mut cols[0], state, P::GrooveFidelity, "Pocket");
            draw_maestro_knob(&mut cols[1], state, P::HarmonicDivergence, "Heresy");
            draw_maestro_knob(&mut cols[2], state, P::MelodicMutation, "Hubris");
        });

        ui.add_space(10.0);
        ui.label(
            egui::RichText::new("Orchestra Size (1..16)")
                .size(11.5)
                .color(TEXT_MUTED),
        );
        if param_slider(ui, state, P::TargetTrackCount).changed() {
            self.status_override = None;
        }

        ui.add_space(6.0);
        ui.label(
            egui::RichText::new("Opus Variation (0..127)")
                .size(11.5)
                .color(TEXT_MUTED),
        );
        param_slider(ui, state, P::SeedSlot);

        ui.add_space(10.0);
        draw_param_dropdown(
            ui,
            state,
            P::DrumLayout,
            "percussion_seating",
            "Percussion Seating",
            232.0,
        );
        ui.add_space(8.0);
        draw_param_dropdown(
            ui,
            state,
            P::TempoMode,
            "conductor_clock",
            "Conductor Clock",
            232.0,
        );
        ui.add_space(8.0);
        draw_param_dropdown(
            ui,
            state,
            P::OutputMode,
            "signal_routing",
            "Signal Routing",
            232.0,
        );

        ui.add_space(10.0);
        ui.separator();
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new("Concert Key & Mode")
                .size(11.5)
                .color(TEXT_MUTED),
        );
        ui.add_space(2.0);

        if let Some(snap) = snapshot {
            let mut key = snap.recipe.target_key;
            let mut scale = snap.recipe.target_scale;
            let mut changed_harmony = false;

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                egui::ComboBox::from_id_salt("paskovich_target_key")
                    .selected_text(key.to_string())
                    .width(74.0)
                    .show_ui(ui, |ui| {
                        for pc in ALL_PITCH_CLASSES {
                            if ui.selectable_label(key == pc, pc.to_string()).clicked() {
                                key = pc;
                                changed_harmony = true;
                            }
                        }
                    });
                egui::ComboBox::from_id_salt("paskovich_target_scale")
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
                self.status_override = Some(e);
            }

            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("Manuscript: 0x{:08X}", snap.recipe.seed))
                        .monospace()
                        .size(11.5)
                        .color(TEXT_PRIMARY),
                );
                if ui.button("New Opus").clicked()
                    && let Err(e) = state.params().update_recipe_and_recompile(|r, _| {
                        r.seed = r
                            .seed
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                    })
                {
                    self.status_override = Some(e);
                }
            });
        } else {
            ui.label(
                egui::RichText::new("Submit audio or Open Score to edit Key, Scale, and Opus.")
                    .size(11.0)
                    .color(TEXT_MUTED),
            );
        }
    }

    fn draw_empty_drop_zone(&self, ui: &mut egui::Ui) {
        let hovering = self.hovering_audio.load(Ordering::Relaxed);
        let desired = Vec2::new(ui.available_width(), ui.available_height().max(180.0));
        let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());

        let fill = if hovering {
            BRASS_ACCENT.linear_multiply(0.14)
        } else {
            CARD_BG
        };
        let border = if hovering { BRASS_ACCENT } else { BORDER_SUBTLE };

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
            "Place an audio recording upon the stand (.wav / .aiff / .flac / .mp3)",
            FontId::proportional(14.5),
            TEXT_PRIMARY,
        );
        painter.text(
            center + Vec2::new(0.0, 12.0),
            egui::Align2::CENTER_CENTER,
            "Or select 'Feed the Maestro...' / 'Open Score' above (100% offline Apple Silicon ML).",
            FontId::proportional(12.0),
            TEXT_MUTED,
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
            ui.label(
                egui::RichText::new("Movements & Dynamics")
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.label(
                egui::RichText::new("· Drag any movement or (Movement × Part) cell out as .mid")
                    .size(11.5)
                    .color(TEXT_MUTED),
            );
        });
        ui.add_space(4.0);

        #[allow(clippy::cast_precision_loss)]
        let total_ticks = arr.total_ticks.max(1) as f32;
        let width = ui.available_width().max(240.0);

        // 1. Horizontal Movement Energy Strip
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
                base.linear_multiply(1.18)
            } else {
                base
            };
            let p = ui.painter_at(cell_rect);
            p.rect_filled(cell_rect, CornerRadius::same(4), fill);
            p.rect_stroke(
                cell_rect,
                CornerRadius::same(4),
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(236, 230, 218, 42)),
                StrokeKind::Inside,
            );
            p.text(
                cell_rect.center() - Vec2::new(0.0, 7.0),
                egui::Align2::CENTER_CENTER,
                &sec.short_name,
                FontId::proportional(11.5),
                TEXT_PRIMARY,
            );
            p.text(
                cell_rect.center() + Vec2::new(0.0, 8.0),
                egui::Align2::CENTER_CENTER,
                format!("[E:{}]", sec.energy_tier),
                FontId::monospace(10.0),
                TEXT_PRIMARY.linear_multiply(0.92),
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
            resp.on_hover_text(format!("Drag full movement {} (.mid)", sec.marker_text));
        }

        ui.add_space(4.0);

        // 2. Draggable (Movement x Part) Clip Matrix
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
                    CARD_BG
                } else if resp.hovered() {
                    tint.linear_multiply(0.96)
                } else {
                    tint.linear_multiply(0.70)
                };
                let p = ui.painter_at(cell_rect);
                p.rect_filled(cell_rect, CornerRadius::same(3), bg);
                p.text(
                    cell_rect.left_center() + Vec2::new(5.0, 0.0),
                    egui::Align2::LEFT_CENTER,
                    format!("{} ({})", track.role_label, note_count),
                    FontId::monospace(9.5),
                    if note_count == 0 {
                        TEXT_MUTED
                    } else {
                        TEXT_PRIMARY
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
                Stroke::new(2.0_f32, BRASS_WORDMARK),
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
        ui.label(
            egui::RichText::new("Orchestra Roster")
                .strong()
                .color(TEXT_PRIMARY),
        );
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
            .fill(CARD_BG)
            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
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
                            .color(if is_muted { TEXT_MUTED } else { TEXT_PRIMARY }),
                    )
                    .on_hover_text(&stems_tooltip);

                    ui.label(
                        egui::RichText::new(track.source_stem_ids.join("+"))
                            .size(11.0)
                            .color(TEXT_MUTED),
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
        let solo_btn = if is_solo {
            egui::Button::new(egui::RichText::new("S").strong().color(CANVAS_BG))
                .fill(Color32::from_rgb(0xC9, 0x82, 0x2B))
        } else {
            egui::Button::new(egui::RichText::new("S").color(TEXT_PRIMARY)).fill(WIDGET_FILL)
        };
        if ui.add(solo_btn).clicked()
            && let Err(e) = params.edit_track_route(
                track.track_index,
                track.midi_channel,
                |r| r.solo = !r.solo,
            )
        {
            self.status_override = Some(e);
        }

        let mute_btn = if is_muted {
            egui::Button::new(egui::RichText::new("M").strong().color(TEXT_PRIMARY))
                .fill(Color32::from_rgb(0xB8, 0x29, 0x3D))
        } else {
            egui::Button::new(egui::RichText::new("M").color(TEXT_PRIMARY)).fill(WIDGET_FILL)
        };
        if ui.add(mute_btn).clicked()
            && let Err(e) = params.edit_track_route(
                track.track_index,
                track.midi_channel,
                |r| r.muted = !r.muted,
            )
        {
            self.status_override = Some(e);
        }

        let mut ch = track.midi_channel;
        let ch_before = ch;
        egui::ComboBox::from_id_salt(("paskovich_track_ch", track.track_index))
            .selected_text(format!("Ch {ch}"))
            .width(64.0)
            .height(360.0)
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
            self.status_override = Some(e);
        }
    }
}

impl EditorUi<GrooveParams> for GrooveUi {
    fn ui(&mut self, ui: &mut egui::Ui, state: &PluginContext<GrooveParams>) {
        self.poll_background_events(ui.ctx(), state);
        let snapshot = state.params().ui_snapshot();
        let has_blueprint = snapshot.is_some();

        egui::Panel::top("paskovich_top_bar")
            .exact_size(76.0)
            .resizable(false)
            .frame(egui::Frame::new().fill(PANEL_BG).inner_margin(10.0))
            .show_inside(ui, |ui| {
                self.draw_top_bar(ui, state, snapshot.as_ref());
            });

        let coremidi_port = state.params().connected_coremidi_port();
        let output_mode = state.params().output_mode.value();
        let coremidi_routing_active = matches!(
            output_mode,
            crate::params::OutputModeParam::HostAndCoreMidi
                | crate::params::OutputModeParam::CoreMidiOnly
        );
        let track_count = snapshot
            .as_ref()
            .and_then(|s| s.arrangement.as_ref().map(|a| a.tracks.len()))
            .or_else(|| {
                snapshot
                    .as_ref()
                    .map(|s| usize::from(s.recipe.target_track_count))
            });

        egui::Panel::bottom("paskovich_status_bar")
            .exact_size(28.0)
            .resizable(false)
            .frame(egui::Frame::new().fill(PANEL_BG).inner_margin(6.0))
            .show_inside(ui, |ui| {
                ui.horizontal(|ui| {
                    let status = self.effective_status_line(
                        has_blueprint,
                        track_count,
                        &coremidi_port,
                        coremidi_routing_active,
                    );
                    let status_color = if status == MSG_ERR_NO_COREMIDI
                        || status == MSG_ERR_INVALID_AUDIO
                        || status == MSG_ERR_SILENT_AUDIO
                        || status == MSG_ERR_FAILED_OR_CANCELLED
                    {
                        Color32::from_rgb(0xE0, 0x7A, 0x7A)
                    } else if status == MSG_STATUS_MONOPHONIC {
                        BRASS_WORDMARK
                    } else {
                        TEXT_MUTED
                    };
                    ui.label(egui::RichText::new(status).size(11.5).color(status_color));

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let about_btn = egui::Button::new(
                            egui::RichText::new("Op. 3310")
                                .size(10.5)
                                .color(TEXT_MUTED),
                        )
                        .fill(Color32::TRANSPARENT)
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE));
                        if ui
                            .add(about_btn)
                            .on_hover_text("About Maestro Pyotr Paskovich")
                            .clicked()
                        {
                            self.show_about_modal = !self.show_about_modal;
                        }
                    });
                });
            });

        if self.show_about_modal {
            self.draw_about_modal(ui.ctx());
        }

        egui::Panel::right("paskovich_right_controls")
            .exact_size(348.0)
            .resizable(false)
            .frame(egui::Frame::new().fill(PANEL_BG).inner_margin(12.0))
            .show_inside(ui, |ui| {
                self.draw_right_controls(ui, state, snapshot.as_ref());
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(CANVAS_BG).inner_margin(10.0))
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
        Self::build_with_drop_slot(params).0
    }

    #[doc(hidden)]
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn build_with_drop_slot(
        params: Arc<GrooveParams>,
    ) -> (Box<dyn Editor>, Arc<Mutex<Option<std::path::PathBuf>>>) {
        let host_nsview_ptr = Arc::new(AtomicUsize::new(0));
        let dropped_audio = Arc::new(Mutex::new(None));
        let hovering_audio = Arc::new(AtomicBool::new(false));
        let ui = GrooveUi::new(
            Arc::clone(&host_nsview_ptr),
            Arc::clone(&dropped_audio),
            Arc::clone(&hovering_audio),
        );
        let inner = EguiEditor::with_ui(params, (1040, 680), ui)
            .with_visuals(concert_hall_noir_visuals())
            .resizable(true)
            .maximizable(true)
            .min_size((880, 560));

        let editor: Box<dyn Editor> = Box::new(Self {
            inner,
            host_nsview_ptr,
            dropped_audio: Arc::clone(&dropped_audio),
            hovering_audio,
            #[cfg(target_os = "macos")]
            drop_guard: None,
        });
        (editor, dropped_audio)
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
