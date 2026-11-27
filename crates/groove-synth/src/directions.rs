use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use groove_ir::{
    ArticulationMark, DirectionScope, DirectionTarget, DynamicContour, DynamicLevel,
    HardwareProfile, MetricFeel, OctaveShift, PedalMode, PresenceRole, ScoreDirection,
    SimpliceMode, SongBlueprint, TimingFeel, VoicingStyle,
};

use crate::harmony::ResolvedChord;
use crate::reducer::{ReducedTrackPlan, reduce_tracks, resolve_hardware_profile};
use crate::timing::{TimingMap, build_section_markers};
use crate::types::{CompiledCc, CompiledClipCues, CompiledSectionMarker, CompiledTempoPoint, PPQN};

#[derive(Debug, Clone)]
struct CompiledRule {
    rule: ScoreDirection,
    sorted_stems: Vec<String>,
    start_tick: u64,
    end_tick: u64,
    scope_rank: u8,
    span_ticks: u64,
    target_rank: u8,
    order_idx: usize,
}

impl CompiledRule {
    fn matches_track(&self, stem_ids: &[String], is_drum: bool) -> bool {
        match &self.rule.target {
            DirectionTarget::Tutti => true,
            DirectionTarget::DrumSection => is_drum,
            DirectionTarget::TonalSection => !is_drum,
            DirectionTarget::Track { .. } => self.sorted_stems == stem_ids,
        }
    }

    fn matches_scope_interval(&self, start_tick: u64, end_tick: u64) -> bool {
        self.start_tick < end_tick && self.end_tick > start_tick
    }

    fn matches_tick(&self, tick: u64) -> bool {
        tick >= self.start_tick && tick < self.end_tick
    }
}

/// Merged musical instruction state active at a specific `(track, tick)` instant.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedDirective {
    pub articulation: Option<ArticulationMark>,
    pub dynamic_level: Option<DynamicLevel>,
    pub dynamic_contour: Option<DynamicContour>,
    pub contour_t: f64,
    pub sustain_pedal: Option<PedalMode>,
    pub timing_feel: Option<TimingFeel>,
    pub metric_feel: Option<MetricFeel>,
    pub octave_shift: Option<OctaveShift>,
    pub voicing: Option<VoicingStyle>,
    pub presence: Option<PresenceRole>,
    pub simplice: Option<SimpliceMode>,
    pub is_solo_track: bool,
    pub is_ducked_by_soli: bool,
}

impl Default for ResolvedDirective {
    fn default() -> Self {
        Self {
            articulation: None,
            dynamic_level: None,
            dynamic_contour: None,
            contour_t: 0.0,
            sustain_pedal: None,
            timing_feel: None,
            metric_feel: None,
            octave_shift: None,
            voicing: None,
            presence: None,
            simplice: None,
            is_solo_track: false,
            is_ducked_by_soli: false,
        }
    }
}

/// Collection of pre-resolved [`ScoreDirection`] rules ordered deterministically by specificity.
#[derive(Debug, Clone)]
pub struct InstructionTable {
    rules: Vec<CompiledRule>,
    total_ticks: u64,
}

impl InstructionTable {
    /// Build a deterministic lookup table for all enabled directions with at least one setting.
    #[must_use]
    pub fn build(
        blueprint: &SongBlueprint,
        timing: &TimingMap,
        sections: &[CompiledSectionMarker],
    ) -> Self {
        let total_ticks = timing.total_ticks.max(1);
        let mut rules = Vec::new();

        for (order_idx, raw_rule) in blueprint.generation_recipe.directions.iter().enumerate() {
            if !raw_rule.enabled || !raw_rule.has_any_directive() {
                continue;
            }
            let mut rule = raw_rule.clone();
            rule.normalize();

            let Some((start_tick, end_tick, scope_rank)) =
                resolve_scope_bounds(&rule.scope, timing, sections, total_ticks)
            else {
                continue;
            };
            let span_ticks = end_tick.saturating_sub(start_tick).max(1);
            let (sorted_stems, target_rank) = match &rule.target {
                DirectionTarget::Tutti => (Vec::new(), 0u8),
                DirectionTarget::DrumSection | DirectionTarget::TonalSection => (Vec::new(), 1u8),
                DirectionTarget::Track { stem_ids, .. } => (stem_ids.clone(), 2u8),
            };

            rules.push(CompiledRule {
                rule,
                sorted_stems,
                start_tick,
                end_tick,
                scope_rank,
                span_ticks,
                target_rank,
                order_idx,
            });
        }

        // Merge order: lowest specificity first -> highest specificity overrides last.
        rules.sort_by(|a, b| {
            a.scope_rank
                .cmp(&b.scope_rank)
                .then_with(|| Reverse(a.span_ticks).cmp(&Reverse(b.span_ticks)))
                .then_with(|| a.target_rank.cmp(&b.target_rank))
                .then_with(|| a.order_idx.cmp(&b.order_idx))
        });

        Self { rules, total_ticks }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Compute normalized tick spans `(start_tick, end_tick)` where each active non-muted
    /// track has `PresenceRole::Soli` enabled.
    #[must_use]
    pub fn collect_global_soli_spans(&self, plans: &[ReducedTrackPlan<'_>]) -> Vec<(u64, u64)> {
        if self.rules.is_empty() {
            return Vec::new();
        }
        let mut spans = Vec::new();
        for plan in plans {
            if plan.muted {
                continue;
            }
            let ctx = self.track_context(plan, &[]);
            spans.extend(ctx.collect_presence_spans(PresenceRole::Soli));
        }
        merge_intervals(&mut spans)
    }

    /// Build a fast, deterministic per-track evaluation context for synthesis & clip UI cues.
    #[must_use]
    pub fn track_context(
        &self,
        plan: &ReducedTrackPlan<'_>,
        global_soli_spans: &[(u64, u64)],
    ) -> TrackDirectionContext {
        let stem_ids = sorted_plan_stem_ids(plan);
        let matching: Vec<CompiledRule> = self
            .rules
            .iter()
            .filter(|r| r.matches_track(&stem_ids, plan.is_drum))
            .cloned()
            .collect();

        TrackDirectionContext {
            track_index: plan.track_index,
            is_drum: plan.is_drum,
            stem_ids,
            rules: matching,
            total_ticks: self.total_ticks,
            global_soli_spans: global_soli_spans.to_vec(),
        }
    }

    /// Populate movement-header cue tokens (`Tutti`, `DrumSection`, `TonalSection`) cleanly.
    pub fn populate_section_headers(&self, sections: &mut [CompiledSectionMarker]) {
        for sec in sections {
            let mut explicit_tutti = false;
            let mut tokens = BTreeSet::new();
            let mut details = Vec::new();

            for entry in &self.rules {
                if !entry.matches_scope_interval(sec.start_tick, sec.end_tick) {
                    continue;
                }
                match entry.rule.target {
                    DirectionTarget::Tutti
                    | DirectionTarget::DrumSection
                    | DirectionTarget::TonalSection => {
                        if !matches!(entry.rule.scope, DirectionScope::WholeSong) {
                            explicit_tutti = true;
                        }
                        collect_rule_tokens(&entry.rule, &mut tokens);
                        details.push(format_rule_line(&entry.rule));
                    }
                    DirectionTarget::Track { .. } => {}
                }
            }

            sec.cue_tokens = tokens.into_iter().collect();
            sec.has_explicit_tutti = explicit_tutti;
            sec.detail_lines = details;
        }
    }
}

/// Track-scoped evaluator created once per `ReducedTrackPlan` during `compile_arrangement`.
#[derive(Debug, Clone)]
pub struct TrackDirectionContext {
    pub track_index: u8,
    pub is_drum: bool,
    pub stem_ids: Vec<String>,
    rules: Vec<CompiledRule>,
    total_ticks: u64,
    global_soli_spans: Vec<(u64, u64)>,
}

impl TrackDirectionContext {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty() && self.global_soli_spans.is_empty()
    }

    /// Resolve merged instruction fields active at `tick`.
    #[must_use]
    pub fn resolve(&self, tick: u64) -> ResolvedDirective {
        let mut out = ResolvedDirective::default();
        let mut contour_span = (0u64, self.total_ticks);

        for entry in &self.rules {
            if !entry.matches_tick(tick) {
                continue;
            }
            let r = &entry.rule;
            if r.articulation.is_some() {
                out.articulation = r.articulation;
            }
            if r.dynamic_level.is_some() {
                out.dynamic_level = r.dynamic_level;
            }
            if r.dynamic_contour.is_some() {
                out.dynamic_contour = r.dynamic_contour;
                contour_span = (entry.start_tick, entry.end_tick);
            }
            if r.sustain_pedal.is_some() {
                out.sustain_pedal = r.sustain_pedal;
            }
            if r.timing_feel.is_some() {
                out.timing_feel = r.timing_feel;
            }
            if r.metric_feel.is_some() {
                out.metric_feel = r.metric_feel;
            }
            if r.octave_shift.is_some() {
                out.octave_shift = r.octave_shift;
            }
            if r.voicing.is_some() {
                out.voicing = r.voicing;
            }
            if r.presence.is_some() {
                out.presence = r.presence;
            }
            if r.simplice.is_some() {
                out.simplice = r.simplice;
            }
        }

        if out.dynamic_contour.is_some() {
            let span = contour_span.1.saturating_sub(contour_span.0).max(1);
            let offset = tick.saturating_sub(contour_span.0).min(span);
            #[allow(clippy::cast_precision_loss)]
            {
                out.contour_t = (offset as f64) / (span as f64);
            }
        }

        if out.presence == Some(PresenceRole::Soli) {
            out.is_solo_track = true;
        } else if !self.is_drum
            && !self.global_soli_spans.is_empty()
            && interval_contains(&self.global_soli_spans, tick)
        {
            out.is_ducked_by_soli = true;
        }

        out
    }

    /// True when `OctaveShift::OctaveDoubling` is active at `tick`.
    #[must_use]
    pub fn has_octave_doubling(&self, tick: u64) -> bool {
        !self.is_drum && self.resolve(tick).octave_shift == Some(OctaveShift::OctaveDoubling)
    }

    /// Collect merged `[start_tick, end_tick)` intervals where `PresenceRole == target_role` wins.
    #[must_use]
    pub fn collect_presence_spans(&self, target_role: PresenceRole) -> Vec<(u64, u64)> {
        self.collect_state_spans(|d| d.presence == Some(target_role))
    }

    /// Collect merged `[start_tick, end_tick)` intervals where a predicate holds on [`ResolvedDirective`].
    #[must_use]
    pub fn collect_state_spans(
        &self,
        pred: impl Fn(&ResolvedDirective) -> bool,
    ) -> Vec<(u64, u64)> {
        if self.rules.is_empty() {
            return Vec::new();
        }
        let mut boundaries = BTreeSet::new();
        boundaries.insert(0);
        boundaries.insert(self.total_ticks);
        for entry in &self.rules {
            boundaries.insert(entry.start_tick);
            boundaries.insert(entry.end_tick.min(self.total_ticks));
        }

        let pts: Vec<u64> = boundaries.into_iter().collect();
        let mut raw = Vec::new();
        for w in pts.windows(2) {
            if w[0] < w[1] && pred(&self.resolve(w[0])) {
                raw.push((w[0], w[1]));
            }
        }
        merge_intervals(&mut raw)
    }

    /// Generate Control Change (`CC 64` Sustain, `CC 65`/`5` Portamento, `CC 11` Expression curves) for this track.
    #[must_use]
    pub fn build_direction_ccs(
        &self,
        chords: &[ResolvedChord],
        tempo_events: &[CompiledTempoPoint],
    ) -> Vec<CompiledCc> {
        let mut ccs = Vec::new();

        // 1. Con Pedale (CC 64 = 127 across each chord inside span; CC 64 = 0 before chord changes)
        let pedal_spans = self.collect_state_spans(|d| {
            d.sustain_pedal == Some(PedalMode::ConPedale) && d.presence != Some(PresenceRole::Tacet)
        });
        for (p_start, p_end) in pedal_spans {
            emit_pedal_spans_over_chords(p_start, p_end, chords, &mut ccs);
        }

        // Force pedal lift cleanly on explicit SenzaPedale entries
        let dry_pedal_spans =
            self.collect_state_spans(|d| d.sustain_pedal == Some(PedalMode::SenzaPedale));
        for (d_start, _) in dry_pedal_spans {
            ccs.push(CompiledCc {
                tick: d_start,
                cc: 64,
                value: 0,
            });
        }

        // 2. Portamento (BPM-scaled CC 5 time across tempo changes + CC 65 on/off)
        let porta_spans = self.collect_state_spans(|d| {
            d.articulation == Some(ArticulationMark::Portamento)
                && d.presence != Some(PresenceRole::Tacet)
        });
        for (g_start, g_end) in porta_spans {
            emit_portamento_span_ccs(g_start, g_end, tempo_events, &mut ccs);
        }

        // 3. Smooth 16th-resolution CC 11 Expression curves across DynamicContour spans
        if !self.is_drum {
            let contour_spans = self.collect_state_spans(|d| {
                d.dynamic_contour.is_some() && d.presence != Some(PresenceRole::Tacet)
            });
            let step_ticks = u64::from((PPQN / 4).max(60));
            for (c_start, c_end) in contour_spans {
                if c_end <= c_start.saturating_add(1) {
                    continue;
                }
                let mut t = c_start;
                let mut prev_val: Option<u8> = None;
                while t < c_end {
                    let d = self.resolve(t);
                    if let Some(contour) = d.dynamic_contour {
                        let norm = d.contour_t.clamp(0.0, 1.0);
                        let curve = match contour {
                            DynamicContour::Crescendo => 48.0 + 79.0 * norm,
                            DynamicContour::Diminuendo => 127.0 - 79.0 * norm,
                            DynamicContour::Swell => {
                                56.0 + 71.0 * (std::f64::consts::PI * norm).sin()
                            }
                        };
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let expr = curve.round().clamp(1.0, 127.0) as u8;
                        if prev_val != Some(expr) {
                            ccs.push(CompiledCc {
                                tick: t,
                                cc: 11,
                                value: expr,
                            });
                            prev_val = Some(expr);
                        }
                    }
                    t = t.saturating_add(step_ticks);
                }
                ccs.push(CompiledCc {
                    tick: c_end,
                    cc: 11,
                    value: 127,
                });
            }
        }

        ccs.sort_by(|a, b| {
            a.tick
                .cmp(&b.tick)
                .then_with(|| (a.value > 0).cmp(&(b.value > 0)))
                .then_with(|| a.cc.cmp(&b.cc))
                .then_with(|| a.value.cmp(&b.value))
        });
        ccs.dedup();
        ccs
    }

    /// Precompute GUI badges & SMF `0xFF 0x01` cue text for every `(Section x Track)` clip.
    #[must_use]
    pub fn summarize_clips(&self, sections: &[CompiledSectionMarker]) -> Vec<CompiledClipCues> {
        let mut out = Vec::with_capacity(sections.len());
        for sec in sections {
            let mut has_explicit_override = false;
            let mut has_inherited_rule = false;
            let mut details = Vec::new();
            let mut tokens = BTreeSet::new();

            // Check segment midpoints covered inside this section so BarRange overrides are reflected
            let mut sample_points = BTreeSet::new();
            sample_points.insert(sec.start_tick);
            for entry in &self.rules {
                if !entry.matches_scope_interval(sec.start_tick, sec.end_tick) {
                    continue;
                }
                if entry.start_tick >= sec.start_tick && entry.start_tick < sec.end_tick {
                    sample_points.insert(entry.start_tick);
                }
                if entry.end_tick > sec.start_tick && entry.end_tick < sec.end_tick {
                    sample_points.insert(entry.end_tick);
                }
                let is_track = matches!(entry.rule.target, DirectionTarget::Track { .. });
                let is_scoped = !matches!(entry.rule.scope, DirectionScope::WholeSong);
                if is_track && is_scoped {
                    has_explicit_override = true;
                } else {
                    has_inherited_rule = true;
                }
                details.push(format_rule_line(&entry.rule));
            }

            let mut all_tacet = !sample_points.is_empty();
            for pt in sample_points {
                let d = self.resolve(pt);
                if d.presence == Some(PresenceRole::Tacet) {
                    tokens.insert("Tacet".to_string());
                } else {
                    all_tacet = false;
                    collect_resolved_tokens(&d, &mut tokens);
                }
            }

            let badge_tokens: Vec<String> = tokens.into_iter().collect();
            let midi_cue_text =
                (!badge_tokens.is_empty()).then(|| format!("Cue: {}", badge_tokens.join(", ")));

            out.push(CompiledClipCues {
                section_id: sec.section_id.clone(),
                track_index: self.track_index,
                is_tacet: all_tacet,
                has_explicit_override,
                has_inherited_rule,
                badge_tokens,
                detail_lines: details,
                midi_cue_text,
            });
        }
        out
    }
}

#[inline]
fn cc5_for_bpm(bpm: f64) -> u8 {
    let clamped = bpm.clamp(20.0, 300.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (34.0 * (120.0 / clamped)).round().clamp(18.0, 85.0) as u8
    }
}

fn emit_portamento_span_ccs(
    g_start: u64,
    g_end: u64,
    tempo_events: &[CompiledTempoPoint],
    ccs: &mut Vec<CompiledCc>,
) {
    let idx = tempo_events.partition_point(|tp| tp.tick <= g_start);
    let init_bpm = if idx == 0 {
        tempo_events.first().map_or(120.0, |t| t.bpm)
    } else {
        tempo_events[idx - 1].bpm
    };
    let mut last_cc5 = cc5_for_bpm(init_bpm);
    ccs.push(CompiledCc {
        tick: g_start,
        cc: 5,
        value: last_cc5,
    });
    ccs.push(CompiledCc {
        tick: g_start,
        cc: 65,
        value: 127,
    });
    for tp in tempo_events {
        if tp.tick > g_start && tp.tick < g_end {
            let next_cc5 = cc5_for_bpm(tp.bpm);
            if next_cc5 != last_cc5 {
                ccs.push(CompiledCc {
                    tick: tp.tick,
                    cc: 5,
                    value: next_cc5,
                });
                last_cc5 = next_cc5;
            }
        }
    }
    let off_tick = g_end.saturating_sub(1).max(g_start + 1);
    ccs.push(CompiledCc {
        tick: off_tick,
        cc: 65,
        value: 0,
    });
}

fn emit_pedal_spans_over_chords(
    p_start: u64,
    p_end: u64,
    chords: &[ResolvedChord],
    out: &mut Vec<CompiledCc>,
) {
    let mut emitted_any = false;
    for ch in chords {
        let s = ch.start_tick.max(p_start);
        let e = ch.end_tick.min(p_end);
        if e <= s.saturating_add(3) {
            continue;
        }
        emitted_any = true;
        out.push(CompiledCc {
            tick: s,
            cc: 64,
            value: 127,
        });
        out.push(CompiledCc {
            tick: e.saturating_sub(2).max(s + 1),
            cc: 64,
            value: 0,
        });
    }
    if !emitted_any && p_end > p_start.saturating_add(3) {
        out.push(CompiledCc {
            tick: p_start,
            cc: 64,
            value: 127,
        });
        out.push(CompiledCc {
            tick: p_end.saturating_sub(2).max(p_start + 1),
            cc: 64,
            value: 0,
        });
    }
}

fn resolve_scope_bounds(
    scope: &DirectionScope,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
    total_ticks: u64,
) -> Option<(u64, u64, u8)> {
    match scope {
        DirectionScope::WholeSong => Some((0, total_ticks, 0)),
        DirectionScope::Section { section_id } => sections
            .iter()
            .find(|s| &s.section_id == section_id)
            .map(|s| (s.start_tick, s.end_tick.max(s.start_tick + 1), 1)),
        DirectionScope::BarRange { start_bar, end_bar } => {
            if *end_bar <= *start_bar {
                return None;
            }
            let s = timing.bar_start_tick(*start_bar);
            let e = timing.bar_start_tick(*end_bar).max(s + 1);
            Some((s, e, 2))
        }
    }
}

fn merge_intervals(raw: &mut [(u64, u64)]) -> Vec<(u64, u64)> {
    if raw.is_empty() {
        return Vec::new();
    }
    raw.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(raw.len());
    for &(s, e) in raw.iter() {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
        } else if e > s {
            merged.push((s, e));
        }
    }
    merged
}

fn interval_contains(sorted_disjoint: &[(u64, u64)], tick: u64) -> bool {
    let idx = sorted_disjoint.partition_point(|&(s, _)| s <= tick);
    idx > 0 && tick < sorted_disjoint[idx - 1].1
}

/// Compact token label for an [`ArticulationMark`].
#[must_use]
pub const fn articulation_label(mark: ArticulationMark) -> &'static str {
    match mark {
        ArticulationMark::Legato => "Legato",
        ArticulationMark::Portamento => "Portamento",
        ArticulationMark::Tenuto => "Tenuto",
        ArticulationMark::Marcato => "Marcato",
        ArticulationMark::Staccato => "Staccato",
        ArticulationMark::Staccatissimo => "Staccatissimo",
        ArticulationMark::Choked => "Choked",
    }
}

/// Compact token label for a [`DynamicLevel`].
#[must_use]
pub const fn dynamic_level_label(level: DynamicLevel) -> &'static str {
    match level {
        DynamicLevel::Pp => "pp",
        DynamicLevel::P => "p",
        DynamicLevel::Mp => "mp",
        DynamicLevel::Mf => "mf",
        DynamicLevel::F => "f",
        DynamicLevel::Ff => "ff",
        DynamicLevel::Sfz => "sfz",
    }
}

fn collect_rule_tokens(r: &ScoreDirection, out: &mut BTreeSet<String>) {
    if let Some(p) = r.presence {
        out.insert(match p {
            PresenceRole::Tacet => "Tacet",
            PresenceRole::Sparse => "Sparse",
            PresenceRole::Soli => "Soli",
        }.to_string());
    }
    if let Some(a) = r.articulation {
        out.insert(articulation_label(a).to_string());
    }
    if r.simplice == Some(SimpliceMode::TieRepeats) {
        out.insert("Simplice".to_string());
    }
    if let Some(d) = r.dynamic_level {
        out.insert(dynamic_level_label(d).to_string());
    }
    if let Some(c) = r.dynamic_contour {
        out.insert(match c {
            DynamicContour::Crescendo => "Cresc.",
            DynamicContour::Diminuendo => "Dim.",
            DynamicContour::Swell => "Swell",
        }.to_string());
    }
    if let Some(ped) = r.sustain_pedal {
        out.insert(match ped {
            PedalMode::ConPedale => "Pedal",
            PedalMode::SenzaPedale => "NoPedal",
        }.to_string());
    }
    if let Some(t) = r.timing_feel {
        out.insert(match t {
            TimingFeel::Straight => "Straight",
            TimingFeel::LaidBack => "LaidBack",
            TimingFeel::Pushed => "Pushed",
        }.to_string());
    }
    if let Some(m) = r.metric_feel {
        out.insert(match m {
            MetricFeel::HalfTime => "HalfTime",
            MetricFeel::DoubleTime => "DoubleTime",
        }.to_string());
    }
    if let Some(o) = r.octave_shift {
        out.insert(match o {
            OctaveShift::OctaveUp => "8va",
            OctaveShift::OctaveDown => "8vb",
            OctaveShift::OctaveDoubling => "Octaves",
        }.to_string());
    }
    if let Some(v) = r.voicing {
        out.insert(match v {
            VoicingStyle::Close => "Close",
            VoicingStyle::OpenDrop2 => "OpenVoic",
            VoicingStyle::PowerFifths => "5ths",
        }.to_string());
    }
}

fn collect_resolved_tokens(d: &ResolvedDirective, out: &mut BTreeSet<String>) {
    let synthetic = ScoreDirection {
        id: String::new(),
        target: DirectionTarget::Tutti,
        scope: DirectionScope::WholeSong,
        enabled: true,
        articulation: d.articulation,
        dynamic_level: d.dynamic_level,
        dynamic_contour: d.dynamic_contour,
        sustain_pedal: d.sustain_pedal,
        timing_feel: d.timing_feel,
        metric_feel: d.metric_feel,
        octave_shift: d.octave_shift,
        voicing: d.voicing,
        presence: d.presence,
        simplice: d.simplice,
    };
    collect_rule_tokens(&synthetic, out);
}

fn format_rule_line(r: &ScoreDirection) -> String {
    let target_str = match &r.target {
        DirectionTarget::Tutti => "Tutti",
        DirectionTarget::DrumSection => "Drums",
        DirectionTarget::TonalSection => "Tonal",
        DirectionTarget::Track { .. } => "Part",
    };
    let scope_str = match &r.scope {
        DirectionScope::WholeSong => "Song".to_string(),
        DirectionScope::Section { section_id } => section_id.clone(),
        DirectionScope::BarRange { start_bar, end_bar } => {
            format!("Bars {start_bar}..{}", end_bar.saturating_sub(1))
        }
    };
    let mut toks = BTreeSet::new();
    collect_rule_tokens(r, &mut toks);
    let summary = toks.into_iter().collect::<Vec<_>>().join(", ");
    format!("[{target_str} @ {scope_str}] {summary}")
}

/// Build canonical sorted deduplicated `stem_ids` identifying a reduced output track.
#[must_use]
pub fn sorted_plan_stem_ids(plan: &ReducedTrackPlan<'_>) -> Vec<String> {
    let mut ids: Vec<String> = plan.stems.iter().map(|s| s.id.clone()).collect();
    ids.sort();
    ids.dedup();
    ids
}

/// Prune per-track [`ScoreDirection`] rules using a precomputed map of canonical sorted `stem_ids` -> `track_index`.
pub fn prune_directions_against_active_stems(
    directions: &mut Vec<ScoreDirection>,
    active_by_stems: &BTreeMap<Vec<String>, u8>,
) {
    directions.retain_mut(|dir| {
        dir.normalize();
        match &mut dir.target {
            DirectionTarget::Tutti
            | DirectionTarget::DrumSection
            | DirectionTarget::TonalSection => true,
            DirectionTarget::Track {
                stem_ids,
                track_index,
            } => {
                if let Some(&new_idx) = active_by_stems.get(stem_ids.as_slice()) {
                    *track_index = new_idx;
                    true
                } else {
                    false
                }
            }
        }
    });
}

/// Prune per-track [`ScoreDirection`] rules affected by an `Orchestra Size` or `Percussion Seating` change.
pub fn prune_directions_against_plans(
    directions: &mut Vec<ScoreDirection>,
    plans: &[ReducedTrackPlan<'_>],
) {
    let active_by_stems: BTreeMap<Vec<String>, u8> = plans
        .iter()
        .map(|plan| (sorted_plan_stem_ids(plan), plan.track_index))
        .collect();
    prune_directions_against_active_stems(directions, &active_by_stems);
}

/// Recompute reduced track plans for `blueprint` and prune affected per-track directions.
pub fn prune_directions_for_blueprint(blueprint: &mut SongBlueprint) {
    if blueprint.generation_recipe.directions.is_empty()
        || blueprint.stems.is_empty()
        || blueprint.tempo_map.is_empty()
    {
        return;
    }
    let Ok(timing) = TimingMap::build(blueprint) else {
        return;
    };
    let (sections, id_to_short) = build_section_markers(blueprint, &timing);
    let profile: HardwareProfile = resolve_hardware_profile(blueprint);
    let active_by_stems: BTreeMap<Vec<String>, u8> = {
        let plans = reduce_tracks(blueprint, &sections, &id_to_short, &profile, &[]);
        plans
            .iter()
            .map(|plan| (sorted_plan_stem_ids(plan), plan.track_index))
            .collect()
    };
    prune_directions_against_active_stems(
        &mut blueprint.generation_recipe.directions,
        &active_by_stems,
    );
}
