//! Modular UI components for Maestro Paskovich's **Score Directions**:
//! right-click in-clip context menus and the full Conductor's Score Modal.

use egui::{Align, Color32, CornerRadius, Layout, Stroke, Vec2};
use groove_ir::{
    ArticulationMark, DirectionScope, DirectionTarget, DynamicContour, DynamicLevel, MetricFeel,
    OctaveShift, PedalMode, PresenceRole, ScoreDirection, SimpliceMode, TimingFeel, VoicingStyle,
};
use groove_synth::{CompiledArrangement, CompiledTrack, articulation_label, dynamic_level_label};

use crate::params::{
    GrooveParams, QuickClipEdit, UiBlueprintSnapshot, empty_score_direction, next_direction_id,
};

const CANVAS_BG: Color32 = Color32::from_rgb(0x14, 0x13, 0x16);
const PANEL_BG: Color32 = Color32::from_rgb(0x1C, 0x1A, 0x1F);
const CARD_BG: Color32 = Color32::from_rgb(0x22, 0x1F, 0x26);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(0x32, 0x2D, 0x38);
const BRASS_ACCENT: Color32 = Color32::from_rgb(0xC8, 0xA2, 0x52);
const BRASS_WORDMARK: Color32 = Color32::from_rgb(0xE5, 0xC7, 0x7B);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xEC, 0xE6, 0xDA);
const TEXT_MUTED: Color32 = Color32::from_rgb(0x9E, 0x97, 0xA8);

pub const ALL_ARTICULATIONS: [ArticulationMark; 7] = [
    ArticulationMark::Legato,
    ArticulationMark::Portamento,
    ArticulationMark::Tenuto,
    ArticulationMark::Marcato,
    ArticulationMark::Staccato,
    ArticulationMark::Staccatissimo,
    ArticulationMark::Choked,
];

pub const ALL_DYNAMICS: [DynamicLevel; 7] = [
    DynamicLevel::Pp,
    DynamicLevel::P,
    DynamicLevel::Mp,
    DynamicLevel::Mf,
    DynamicLevel::F,
    DynamicLevel::Ff,
    DynamicLevel::Sfz,
];

pub const ALL_CONTOURS: [DynamicContour; 3] = [
    DynamicContour::Crescendo,
    DynamicContour::Diminuendo,
    DynamicContour::Swell,
];

pub const ALL_TIMING_FEELS: [TimingFeel; 3] = [
    TimingFeel::Straight,
    TimingFeel::LaidBack,
    TimingFeel::Pushed,
];

pub const ALL_METRIC_FEELS: [MetricFeel; 2] = [MetricFeel::HalfTime, MetricFeel::DoubleTime];

pub const ALL_OCTAVE_SHIFTS: [OctaveShift; 3] = [
    OctaveShift::OctaveUp,
    OctaveShift::OctaveDown,
    OctaveShift::OctaveDoubling,
];

pub const ALL_VOICINGS: [VoicingStyle; 3] = [
    VoicingStyle::Close,
    VoicingStyle::OpenDrop2,
    VoicingStyle::PowerFifths,
];

pub const ALL_PRESENCE: [PresenceRole; 3] = [
    PresenceRole::Tacet,
    PresenceRole::Sparse,
    PresenceRole::Soli,
];

/// Stateful modal draft for editing a song-wide, movement-scoped, or bar-range [`ScoreDirection`].
pub struct DirectionModalState {
    pub open: bool,
    pub draft: ScoreDirection,
    pub editing_existing: bool,
    pub start_bar: u32,
    pub end_bar: u32,
}

impl Default for DirectionModalState {
    fn default() -> Self {
        Self {
            open: false,
            draft: empty_score_direction(
                "dir_1".to_string(),
                DirectionTarget::Tutti,
                DirectionScope::WholeSong,
            ),
            editing_existing: false,
            start_bar: 1,
            end_bar: 5,
        }
    }
}

impl DirectionModalState {
    /// Open the Conductor's Score modal pre-bound to `(target, scope)`, loading any existing rule.
    pub fn open_for(
        &mut self,
        mut target: DirectionTarget,
        scope: DirectionScope,
        existing: &[ScoreDirection],
        arr: &CompiledArrangement,
    ) {
        target.normalize();
        let matched = existing.iter().find(|d| {
            let mut t = d.target.clone();
            t.normalize();
            t == target && d.scope == scope
        });

        self.open = true;
        if let Some(found) = matched {
            self.draft = found.clone();
            self.editing_existing = true;
        } else {
            self.draft = empty_score_direction(next_direction_id(existing), target, scope);
            self.editing_existing = false;
        }
        self.sync_bar_inputs_from_scope(arr);
    }

    fn sync_bar_inputs_from_scope(&mut self, arr: &CompiledArrangement) {
        if let DirectionScope::BarRange { start_bar, end_bar } = &self.draft.scope {
            self.start_bar = *start_bar;
            self.end_bar = *end_bar;
        } else {
            self.start_bar = 1;
            self.end_bar = arr.section_markers.len().max(4).try_into().unwrap_or(5);
        }
    }
}

/// Canonical sorted stem IDs for a [`CompiledTrack`].
#[must_use]
pub fn sorted_track_stem_ids(track: &CompiledTrack) -> Vec<String> {
    let mut ids = track.source_stem_ids.clone();
    ids.sort();
    ids.dedup();
    ids
}

/// Human-friendly display label for a [`DirectionTarget`].
#[must_use]
pub fn target_display_name(target: &DirectionTarget, tracks: &[CompiledTrack]) -> String {
    match target {
        DirectionTarget::Tutti => "Tutti (All Orchestra)".to_string(),
        DirectionTarget::DrumSection => "Percussion Section".to_string(),
        DirectionTarget::TonalSection => "Tonal Section".to_string(),
        DirectionTarget::Track {
            stem_ids,
            track_index,
        } => tracks
            .iter()
            .find(|t| sorted_track_stem_ids(t) == *stem_ids)
            .or_else(|| tracks.iter().find(|t| t.track_index == *track_index))
            .map_or_else(
                || format!("Track {}", track_index + 1),
                |t| format!("{:02}_{}", t.track_index + 1, t.role_label),
            ),
    }
}

/// Human-friendly display label for a [`DirectionScope`].
#[must_use]
pub fn scope_display_name(scope: &DirectionScope, arr: &CompiledArrangement) -> String {
    match scope {
        DirectionScope::WholeSong => "Entire Song".to_string(),
        DirectionScope::Section { section_id } => arr
            .section_markers
            .iter()
            .find(|s| &s.section_id == section_id)
            .map_or_else(|| section_id.clone(), |s| s.short_name.clone()),
        DirectionScope::BarRange { start_bar, end_bar } => {
            format!("Bars {start_bar}..{}", end_bar.saturating_sub(1))
        }
    }
}

/// Compact summary of all set attributes inside one [`ScoreDirection`].
#[must_use]
pub fn direction_summary_tokens(dir: &ScoreDirection) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(p) = dir.presence {
        out.push(presence_label(p).to_string());
    }
    if let Some(a) = dir.articulation {
        out.push(articulation_label(a).to_string());
    }
    if dir.simplice == Some(SimpliceMode::TieRepeats) {
        out.push("Simplice".to_string());
    }
    if let Some(d) = dir.dynamic_level {
        out.push(dynamic_level_label(d).to_string());
    }
    if let Some(c) = dir.dynamic_contour {
        out.push(contour_label(c).to_string());
    }
    if let Some(p) = dir.sustain_pedal {
        out.push(pedal_label(p).to_string());
    }
    if let Some(t) = dir.timing_feel {
        out.push(timing_feel_label(t).to_string());
    }
    if let Some(m) = dir.metric_feel {
        out.push(metric_feel_label(m).to_string());
    }
    if let Some(o) = dir.octave_shift {
        out.push(octave_label(o).to_string());
    }
    if let Some(v) = dir.voicing {
        out.push(voicing_label(v).to_string());
    }
    out
}

#[must_use]
pub const fn contour_label(c: DynamicContour) -> &'static str {
    match c {
        DynamicContour::Crescendo => "Cresc.",
        DynamicContour::Diminuendo => "Dim.",
        DynamicContour::Swell => "Swell",
    }
}

#[must_use]
pub const fn pedal_label(p: PedalMode) -> &'static str {
    match p {
        PedalMode::ConPedale => "Con Pedale",
        PedalMode::SenzaPedale => "Senza Pedale",
    }
}

#[must_use]
pub const fn timing_feel_label(t: TimingFeel) -> &'static str {
    match t {
        TimingFeel::Straight => "Straight",
        TimingFeel::LaidBack => "Laid Back",
        TimingFeel::Pushed => "Pushed",
    }
}

#[must_use]
pub const fn metric_feel_label(m: MetricFeel) -> &'static str {
    match m {
        MetricFeel::HalfTime => "Half-Time",
        MetricFeel::DoubleTime => "Double-Time",
    }
}

#[must_use]
pub const fn octave_label(o: OctaveShift) -> &'static str {
    match o {
        OctaveShift::OctaveUp => "8va (+1 Oct)",
        OctaveShift::OctaveDown => "8vb (-1 Oct)",
        OctaveShift::OctaveDoubling => "Octaves",
    }
}

#[must_use]
pub const fn voicing_label(v: VoicingStyle) -> &'static str {
    match v {
        VoicingStyle::Close => "Close",
        VoicingStyle::OpenDrop2 => "Open Drop-2",
        VoicingStyle::PowerFifths => "Power 5ths",
    }
}

#[must_use]
pub const fn presence_label(p: PresenceRole) -> &'static str {
    match p {
        PresenceRole::Tacet => "Tacet (Silent)",
        PresenceRole::Sparse => "Sparse",
        PresenceRole::Soli => "Soli (Lead Focus)",
    }
}

/// Render compact rounded direction badge pills inside a visible clip bounds slice.
pub fn draw_in_clip_badges(
    painter: &egui::Painter,
    tokens: &[String],
    cursor_x: &mut f32,
    center_y: f32,
    max_right_x: f32,
) {
    if tokens.is_empty() || *cursor_x + 20.0 >= max_right_x {
        return;
    }
    let font = egui::FontId::monospace(8.5);
    let badge_h = 14.0;
    let pad_x = 4.0;
    for (idx, tok) in tokens.iter().enumerate() {
        let galley = painter.layout_no_wrap(tok.clone(), font.clone(), BRASS_WORDMARK);
        let pill_w = galley.size().x + pad_x * 2.0;
        let remaining_after = tokens.len().saturating_sub(idx + 1);
        let overflow_reserve = if remaining_after > 0 { 22.0 } else { 0.0 };
        if *cursor_x + pill_w + overflow_reserve > max_right_x {
            let overflow_txt = format!("+{}", tokens.len() - idx);
            let og = painter.layout_no_wrap(overflow_txt, font.clone(), BRASS_ACCENT);
            if *cursor_x + og.size().x <= max_right_x {
                painter.galley(
                    egui::Pos2::new(*cursor_x, center_y - og.size().y * 0.5),
                    og,
                    BRASS_ACCENT,
                );
            }
            break;
        }
        let rect = egui::Rect::from_min_size(
            egui::Pos2::new(*cursor_x, center_y - badge_h * 0.5),
            egui::vec2(pill_w, badge_h),
        );
        painter.rect_filled(
            rect,
            CornerRadius::same(3),
            Color32::from_rgba_unmultiplied(0x14, 0x13, 0x16, 200),
        );
        painter.rect_stroke(
            rect,
            CornerRadius::same(3),
            Stroke::new(0.8_f32, BRASS_ACCENT),
            egui::StrokeKind::Inside,
        );
        painter.galley(
            egui::Pos2::new(*cursor_x + pad_x, center_y - galley.size().y * 0.5),
            galley,
            BRASS_WORDMARK,
        );
        *cursor_x += pill_w + 3.0;
    }
}

/// Context passed into [`draw_clip_context_menu`].
pub struct ClipMenuCtx<'a> {
    pub params: &'a GrooveParams,
    pub target: &'a DirectionTarget,
    pub scope: &'a DirectionScope,
    pub modal: &'a mut DirectionModalState,
    pub existing: &'a [ScoreDirection],
    pub arr: &'a CompiledArrangement,
    pub status_override: &'a mut Option<String>,
}

fn trigger_menu_edit(ctx: &mut ClipMenuCtx<'_>, edit: QuickClipEdit) {
    if let Err(e) = ctx
        .params
        .apply_quick_clip_edit(ctx.target.clone(), ctx.scope, edit)
    {
        *ctx.status_override = Some(e);
    }
}

fn draw_voicing_submenu(ui: &mut egui::Ui, ctx: &mut ClipMenuCtx<'_>) {
    ui.menu_button("Voicing", |ui| {
        if ui.button("Clear Voicing").clicked() {
            trigger_menu_edit(ctx, QuickClipEdit::SetVoicing(None));
            ui.close();
        }
        ui.separator();
        for v in ALL_VOICINGS {
            if ui.button(voicing_label(v)).clicked() {
                trigger_menu_edit(ctx, QuickClipEdit::SetVoicing(Some(v)));
                ui.close();
            }
        }
    });
}

fn draw_feel_register_submenu(ui: &mut egui::Ui, ctx: &mut ClipMenuCtx<'_>) {
    ui.menu_button("Feel, Register & Presence", |ui| {
        if ui.button("Simplice (Tie Rapid Repeats)").clicked() {
            trigger_menu_edit(ctx, QuickClipEdit::ToggleSimplice);
            ui.close();
        }
        ui.separator();
        for tf in ALL_TIMING_FEELS {
            if ui.button(timing_feel_label(tf)).clicked() {
                trigger_menu_edit(ctx, QuickClipEdit::SetTimingFeel(Some(tf)));
                ui.close();
            }
        }
        for mf in ALL_METRIC_FEELS {
            if ui.button(metric_feel_label(mf)).clicked() {
                trigger_menu_edit(ctx, QuickClipEdit::SetMetricFeel(Some(mf)));
                ui.close();
            }
        }
        ui.separator();
        for oct in ALL_OCTAVE_SHIFTS {
            if ui.button(octave_label(oct)).clicked() {
                trigger_menu_edit(ctx, QuickClipEdit::SetOctave(Some(oct)));
                ui.close();
            }
        }
        for pres in ALL_PRESENCE {
            if ui.button(presence_label(pres)).clicked() {
                trigger_menu_edit(ctx, QuickClipEdit::SetPresence(Some(pres)));
                ui.close();
            }
        }
    });
}

/// Right-click quick context menu directly on a Movement Header or `(Movement x Part)` clip cell.
pub fn draw_clip_context_menu(ui: &mut egui::Ui, ctx: &mut ClipMenuCtx<'_>) {
    ui.label(
        egui::RichText::new(format!(
            "{} · {}",
            target_display_name(ctx.target, &ctx.arr.tracks),
            scope_display_name(ctx.scope, ctx.arr)
        ))
        .strong()
        .size(11.5)
        .color(BRASS_WORDMARK),
    );
    ui.separator();

    ui.menu_button("Articulation", |ui| {
        if ui.button("Auto (Default)").clicked() {
            trigger_menu_edit(ctx, QuickClipEdit::SetArticulation(None));
            ui.close();
        }
        for art in ALL_ARTICULATIONS {
            if ui.button(articulation_label(art)).clicked() {
                trigger_menu_edit(ctx, QuickClipEdit::SetArticulation(Some(art)));
                ui.close();
            }
        }
    });

    ui.menu_button("Dynamics & Pedal", |ui| {
        if ui.button("Clear Dynamic Level").clicked() {
            trigger_menu_edit(ctx, QuickClipEdit::SetDynamicLevel(None));
            ui.close();
        }
        for lvl in ALL_DYNAMICS {
            if ui.button(dynamic_level_label(lvl)).clicked() {
                trigger_menu_edit(ctx, QuickClipEdit::SetDynamicLevel(Some(lvl)));
                ui.close();
            }
        }
        ui.separator();
        for cnt in ALL_CONTOURS {
            if ui.button(contour_label(cnt)).clicked() {
                trigger_menu_edit(ctx, QuickClipEdit::SetDynamicContour(Some(cnt)));
                ui.close();
            }
        }
        if ui.button("Clear Hairpin").clicked() {
            trigger_menu_edit(ctx, QuickClipEdit::SetDynamicContour(None));
            ui.close();
        }
        ui.separator();
        if ui.button("Con Pedale (CC 64)").clicked() {
            trigger_menu_edit(ctx, QuickClipEdit::SetPedal(Some(PedalMode::ConPedale)));
            ui.close();
        }
        if ui.button("Senza Pedale").clicked() {
            trigger_menu_edit(ctx, QuickClipEdit::SetPedal(Some(PedalMode::SenzaPedale)));
            ui.close();
        }
    });

    draw_feel_register_submenu(ui, ctx);
    draw_voicing_submenu(ui, ctx);

    if ui.button("Simplice (Tie Repeats)").clicked() {
        trigger_menu_edit(ctx, QuickClipEdit::ToggleSimplice);
        ui.close();
    }
    if ui.button("Tacet (Silence Clip)").clicked() {
        trigger_menu_edit(ctx, QuickClipEdit::SetPresence(Some(PresenceRole::Tacet)));
        ui.close();
    }
    ui.separator();
    if ui.button("Edit Full Directions...").clicked() {
        ctx.modal.open_for(
            ctx.target.clone(),
            ctx.scope.clone(),
            ctx.existing,
            ctx.arr,
        );
        ui.close();
    }
    if ui.button("Clear Clip Instructions").clicked() {
        trigger_menu_edit(ctx, QuickClipEdit::ClearScope);
        ui.close();
    }
}

/// Render the full Conductor's Score Modal for authoring song-wide, movement, or bar-range cues.
#[allow(clippy::too_many_lines)]
pub fn draw_conductor_modal(
    ctx: &egui::Context,
    params: &GrooveParams,
    snapshot: &UiBlueprintSnapshot,
    arr: &CompiledArrangement,
    modal: &mut DirectionModalState,
    status_override: &mut Option<String>,
) {
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        modal.open = false;
        return;
    }

    egui::Window::new("paskovich_conductor_modal")
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .auto_sized()
        .order(egui::Order::Foreground)
        .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
        .frame(
            egui::Frame::new()
                .fill(PANEL_BG)
                .stroke(Stroke::new(1.2_f32, BRASS_ACCENT))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(16.0),
        )
        .show(ctx, |ui| {
            ui.set_width(590.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("CONDUCTOR'S SCORE DIRECTIONS")
                        .strong()
                        .size(13.5)
                        .color(BRASS_WORDMARK),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button("×").clicked() {
                        modal.open = false;
                    }
                });
            });
            ui.separator();
            ui.add_space(6.0);

            draw_target_and_scope_pickers(ui, arr, modal, &snapshot.recipe.directions);
            ui.add_space(8.0);
            draw_dimension_grid(ui, &mut modal.draft);
            ui.add_space(10.0);

            ui.horizontal(|ui| {
                if ui.button("Clear Draft Fields").clicked() {
                    modal.draft = empty_score_direction(
                        modal.draft.id.clone(),
                        modal.draft.target.clone(),
                        modal.draft.scope.clone(),
                    );
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let save_btn = egui::Button::new(
                        egui::RichText::new("Apply Cue").strong().color(CANVAS_BG),
                    )
                    .fill(BRASS_ACCENT);
                    if ui.add(save_btn).clicked() {
                        let mut to_save = modal.draft.clone();
                        to_save.enabled = true;
                        match params.upsert_score_direction(to_save) {
                            Ok(()) => {
                                *status_override = None;
                                modal.open = false;
                            }
                            Err(e) => *status_override = Some(e),
                        }
                    }
                    if ui.button("Close").clicked() {
                        modal.open = false;
                    }
                });
            });

            if !snapshot.recipe.directions.is_empty() {
                ui.add_space(8.0);
                ui.separator();
                draw_active_ledger(ui, params, snapshot, arr, modal, status_override);
            }
        });
}

fn draw_bar_range_inputs(ui: &mut egui::Ui, modal: &mut DirectionModalState) {
    if let DirectionScope::BarRange { start_bar, end_bar } = &mut modal.draft.scope {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("Bars (start..end exclusive):")
                    .size(11.0)
                    .color(TEXT_MUTED),
            );
            let s_resp = ui.add(egui::DragValue::new(start_bar).range(1..=512).prefix("From "));
            if *end_bar <= *start_bar {
                *end_bar = *start_bar + 1;
            }
            let e_resp = ui.add(
                egui::DragValue::new(end_bar)
                    .range((*start_bar + 1)..=513)
                    .prefix("Before Bar "),
            );
            if s_resp.changed() || e_resp.changed() {
                modal.start_bar = *start_bar;
                modal.end_bar = *end_bar;
            }
        });
    }
}

fn draw_target_and_scope_pickers(
    ui: &mut egui::Ui,
    arr: &CompiledArrangement,
    modal: &mut DirectionModalState,
    existing: &[ScoreDirection],
) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("Performer:").size(11.5).color(TEXT_MUTED));
        let cur_target = target_display_name(&modal.draft.target, &arr.tracks);
        let mut target_changed = false;
        egui::ComboBox::from_id_salt("conductor_target_combo")
            .selected_text(cur_target)
            .width(195.0)
            .show_ui(ui, |ui| {
                for cand in [
                    DirectionTarget::Tutti,
                    DirectionTarget::DrumSection,
                    DirectionTarget::TonalSection,
                ] {
                    let lbl = target_display_name(&cand, &arr.tracks);
                    if ui.selectable_label(modal.draft.target == cand, lbl).clicked() {
                        modal.draft.target = cand;
                        target_changed = true;
                    }
                }
                ui.separator();
                for tr in &arr.tracks {
                    let cand = DirectionTarget::Track {
                        stem_ids: sorted_track_stem_ids(tr),
                        track_index: tr.track_index,
                    };
                    let lbl = target_display_name(&cand, &arr.tracks);
                    if ui.selectable_label(modal.draft.target == cand, lbl).clicked() {
                        modal.draft.target = cand;
                        target_changed = true;
                    }
                }
            });

        ui.add_space(8.0);
        ui.label(egui::RichText::new("Span:").size(11.5).color(TEXT_MUTED));
        let cur_scope = scope_display_name(&modal.draft.scope, arr);
        let mut scope_changed = false;
        egui::ComboBox::from_id_salt("conductor_scope_combo")
            .selected_text(cur_scope)
            .width(175.0)
            .show_ui(ui, |ui| {
                if ui
                    .selectable_label(
                        matches!(modal.draft.scope, DirectionScope::WholeSong),
                        "Entire Song",
                    )
                    .clicked()
                {
                    modal.draft.scope = DirectionScope::WholeSong;
                    scope_changed = true;
                }
                for sec in &arr.section_markers {
                    let cand = DirectionScope::Section {
                        section_id: sec.section_id.clone(),
                    };
                    if ui
                        .selectable_label(modal.draft.scope == cand, &sec.short_name)
                        .clicked()
                    {
                        modal.draft.scope = cand;
                        scope_changed = true;
                    }
                }
                if ui
                    .selectable_label(
                        matches!(modal.draft.scope, DirectionScope::BarRange { .. }),
                        "Custom Bar Range...",
                    )
                    .clicked()
                {
                    let end = modal.end_bar.max(modal.start_bar + 1);
                    modal.draft.scope = DirectionScope::BarRange {
                        start_bar: modal.start_bar.max(1),
                        end_bar: end,
                    };
                    scope_changed = true;
                }
            });

        if target_changed || scope_changed {
            let t = modal.draft.target.clone();
            let s = modal.draft.scope.clone();
            modal.open_for(t, s, existing, arr);
        }
    });

    draw_bar_range_inputs(ui, modal);
}

fn draw_dimension_grid(ui: &mut egui::Ui, draft: &mut ScoreDirection) {
    egui::Frame::group(ui.style())
        .fill(CARD_BG)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(10.0)
        .show(ui, |ui| {
            egui::Grid::new("conductor_dimensions_grid")
                .num_columns(4)
                .spacing([10.0, 6.0])
                .show(ui, |ui| {
                    ui.label(egui::RichText::new("Articulation").size(11.0).color(TEXT_MUTED));
                    combo_opt(
                        ui,
                        "dir_art",
                        &mut draft.articulation,
                        &ALL_ARTICULATIONS,
                        |a| articulation_label(*a),
                    );
                    ui.label(egui::RichText::new("Repeat Tie").size(11.0).color(TEXT_MUTED));
                    let mut tie_on = draft.simplice == Some(SimpliceMode::TieRepeats);
                    if ui
                        .checkbox(&mut tie_on, "Simplice (Tie Rapid Repeats)")
                        .changed()
                    {
                        draft.simplice = tie_on.then_some(SimpliceMode::TieRepeats);
                    }
                    ui.end_row();

                    ui.label(egui::RichText::new("Dynamics").size(11.0).color(TEXT_MUTED));
                    combo_opt(ui, "dir_dyn", &mut draft.dynamic_level, &ALL_DYNAMICS, |d| {
                        dynamic_level_label(*d)
                    });
                    ui.label(egui::RichText::new("Hairpin").size(11.0).color(TEXT_MUTED));
                    combo_opt(
                        ui,
                        "dir_cnt",
                        &mut draft.dynamic_contour,
                        &ALL_CONTOURS,
                        |c| contour_label(*c),
                    );
                    ui.end_row();

                    ui.label(egui::RichText::new("Timing Feel").size(11.0).color(TEXT_MUTED));
                    combo_opt(
                        ui,
                        "dir_tim",
                        &mut draft.timing_feel,
                        &ALL_TIMING_FEELS,
                        |t| timing_feel_label(*t),
                    );
                    ui.label(egui::RichText::new("Metric Feel").size(11.0).color(TEXT_MUTED));
                    combo_opt(
                        ui,
                        "dir_met",
                        &mut draft.metric_feel,
                        &ALL_METRIC_FEELS,
                        |m| metric_feel_label(*m),
                    );
                    ui.end_row();

                    ui.label(egui::RichText::new("Register").size(11.0).color(TEXT_MUTED));
                    combo_opt(
                        ui,
                        "dir_oct",
                        &mut draft.octave_shift,
                        &ALL_OCTAVE_SHIFTS,
                        |o| octave_label(*o),
                    );
                    ui.label(egui::RichText::new("Voicing").size(11.0).color(TEXT_MUTED));
                    combo_opt(ui, "dir_voi", &mut draft.voicing, &ALL_VOICINGS, |v| {
                        voicing_label(*v)
                    });
                    ui.end_row();

                    ui.label(egui::RichText::new("Presence").size(11.0).color(TEXT_MUTED));
                    combo_opt(ui, "dir_pres", &mut draft.presence, &ALL_PRESENCE, |p| {
                        presence_label(*p)
                    });
                    ui.label(egui::RichText::new("Pedal (CC 64)").size(11.0).color(TEXT_MUTED));
                    combo_opt(
                        ui,
                        "dir_ped",
                        &mut draft.sustain_pedal,
                        &[PedalMode::ConPedale, PedalMode::SenzaPedale],
                        |p| pedal_label(*p),
                    );
                    ui.end_row();
                });
        });
}

fn combo_opt<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    salt: &str,
    value: &mut Option<T>,
    options: &[T],
    label_fn: impl Fn(&T) -> &'static str,
) {
    let selected_text = value.as_ref().map_or("Auto", &label_fn);
    egui::ComboBox::from_id_salt(salt)
        .selected_text(selected_text)
        .width(150.0)
        .show_ui(ui, |ui| {
            if ui.selectable_label(value.is_none(), "Auto").clicked() {
                *value = None;
            }
            for &opt in options {
                if ui
                    .selectable_label(value.as_ref() == Some(&opt), label_fn(&opt))
                    .clicked()
                {
                    *value = Some(opt);
                }
            }
        });
}

fn draw_active_ledger(
    ui: &mut egui::Ui,
    params: &GrooveParams,
    snapshot: &UiBlueprintSnapshot,
    arr: &CompiledArrangement,
    modal: &mut DirectionModalState,
    status_override: &mut Option<String>,
) {
    ui.label(
        egui::RichText::new(format!(
            "Active Score Cues ({})",
            snapshot.recipe.directions.len()
        ))
        .strong()
        .size(11.5)
        .color(TEXT_PRIMARY),
    );
    ui.add_space(4.0);

    egui::ScrollArea::vertical()
        .id_salt("conductor_ledger_scroll")
        .max_height(130.0)
        .show(ui, |ui| {
            for dir in &snapshot.recipe.directions {
                let target_lbl = target_display_name(&dir.target, &arr.tracks);
                let scope_lbl = scope_display_name(&dir.scope, arr);
                let summary = direction_summary_tokens(dir).join(" · ");
                ui.horizontal(|ui| {
                    let mut en = dir.enabled;
                    if ui.checkbox(&mut en, "").changed()
                        && let Err(e) = params.toggle_score_direction_enabled(&dir.id)
                    {
                        *status_override = Some(e);
                    }
                    let txt = format!("{target_lbl} @ {scope_lbl}: {summary}");
                    let color = if dir.enabled { TEXT_PRIMARY } else { TEXT_MUTED };
                    if ui
                        .selectable_label(
                            modal.draft.id == dir.id && modal.editing_existing,
                            egui::RichText::new(txt).size(11.0).color(color),
                        )
                        .clicked()
                    {
                        modal.draft = dir.clone();
                        modal.editing_existing = true;
                        modal.sync_bar_inputs_from_scope(arr);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("×").on_hover_text("Delete cue").clicked()
                            && let Err(e) = params.delete_score_direction(&dir.id)
                        {
                            *status_override = Some(e);
                        }
                    });
                });
            }
        });
}
