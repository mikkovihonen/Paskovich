use std::collections::BTreeMap;

use groove_ir::{DisciplineMode, PresenceRole, SongBlueprint, Stem, StemRole, VoicingStyle};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::directions::{ResolvedDirective, TrackDirectionContext};
use crate::grid_snap::{SnappedEvent, filter_pitch_bend_cents, filter_sequence_pitch_bend};
use crate::harmony::{ResolvedChord, chord_at_tick};
use crate::modal::{
    ChordToneSet, ModalProfile, ToneRole, collect_scale_pitches, nearest_pitch_in_register,
    scale_degree_distance, semitones_to_diatonic_steps, shift_pitch_by_diatonic_steps,
};
use crate::rearranger::{BarCadenceGoal, PreparedStemEvents, RearrangerPlan};
use crate::reducer::{BucketKind, ReducedTrackPlan};
use crate::resynth::{
    RawNote, clamp_register, push_tonal_note_with_octave, robust_midpoint, scale_velocity,
    section_energy_for_tick, target_pitch_from_norm, trim_end_tick_at_chord_change,
};
use crate::timing::{TimingMap, derive_seed_u64, ticks_per_beat};
use crate::types::{CompiledSectionMarker, PPQN};

struct EnsemblePitchContext {
    has_active_lead: bool,
    bass_notes: Vec<(u64, u64, u8)>,
    bass_prefix_max_end: Vec<u64>,
    lead_notes: Vec<(u64, u64, u8)>,
    lead_prefix_max_end: Vec<u64>,
    lead_rest_spans: Vec<(u64, u64)>,
    harmony_notes: Vec<(u8, u64, u64, u8)>,
    harmony_prefix_max_end: Vec<u64>,
}

impl EnsemblePitchContext {
    fn new(has_active_lead: bool) -> Self {
        Self {
            has_active_lead,
            bass_notes: Vec::new(),
            bass_prefix_max_end: Vec::new(),
            lead_notes: Vec::new(),
            lead_prefix_max_end: Vec::new(),
            lead_rest_spans: Vec::new(),
            harmony_notes: Vec::new(),
            harmony_prefix_max_end: Vec::new(),
        }
    }

    fn finalize_bass(&mut self) {
        self.bass_notes.sort_by_key(|&(s, e, p)| (s, e, p));
        self.bass_prefix_max_end.clear();
        self.bass_prefix_max_end.reserve(self.bass_notes.len());
        let mut max_e = 0u64;
        for &(_, e, _) in &self.bass_notes {
            max_e = max_e.max(e);
            self.bass_prefix_max_end.push(max_e);
        }
    }

    fn finalize_harmony(&mut self) {
        self.harmony_notes.sort_by_key(|&(tr, s, e, p)| (s, e, tr, p));
        self.harmony_prefix_max_end.clear();
        self.harmony_prefix_max_end.reserve(self.harmony_notes.len());
        let mut max_e = 0u64;
        for &(_, _, e, _) in &self.harmony_notes {
            max_e = max_e.max(e);
            self.harmony_prefix_max_end.push(max_e);
        }
    }

    fn overlapping_bass_max(&self, start_tick: u64, end_tick: u64) -> Option<u8> {
        let mut idx = self.bass_notes.partition_point(|&(s, _, _)| s < end_tick);
        let mut best: Option<u8> = None;
        while idx > 0 {
            idx -= 1;
            if self.bass_prefix_max_end[idx] <= start_tick {
                break;
            }
            let (_, e, p) = self.bass_notes[idx];
            if e > start_tick {
                best = Some(best.map_or(p, |b| b.max(p)));
            }
        }
        best
    }

    fn bass_pitch_at_tick(&self, tick: u64) -> Option<u8> {
        let mut idx = self.bass_notes.partition_point(|&(s, _, _)| s <= tick);
        while idx > 0 {
            idx -= 1;
            if self.bass_prefix_max_end[idx] <= tick {
                break;
            }
            let (_, e, p) = self.bass_notes[idx];
            if tick < e {
                return Some(p);
            }
        }
        None
    }

    fn overlapping_lead(&self, start_tick: u64, end_tick: u64) -> Vec<u8> {
        let mut idx = self.lead_notes.partition_point(|&(s, _, _)| s < end_tick);
        let mut out = Vec::new();
        while idx > 0 {
            idx -= 1;
            if self.lead_prefix_max_end[idx] <= start_tick {
                break;
            }
            let (_, e, p) = self.lead_notes[idx];
            if e > start_tick {
                out.push(p);
            }
        }
        out
    }

    fn is_in_lead_rest(&self, start_tick: u64, end_tick: u64) -> bool {
        if !self.has_active_lead || self.lead_rest_spans.is_empty() {
            return false;
        }
        let idx = self.lead_rest_spans.partition_point(|&(rs, _)| rs <= start_tick);
        if idx == 0 {
            return false;
        }
        let (rs, re) = self.lead_rest_spans[idx - 1];
        start_tick >= rs && start_tick < re && end_tick <= re + 240
    }

    fn claimed_harmony_pcs(&self, start_tick: u64, end_tick: u64, exclude_track: u8) -> [bool; 12] {
        let mut mask = [false; 12];
        let finalized_len = self.harmony_prefix_max_end.len().min(self.harmony_notes.len());
        let finalized = &self.harmony_notes[..finalized_len];
        let mut idx = finalized.partition_point(|&(_, s, _, _)| s < end_tick);
        while idx > 0 {
            idx -= 1;
            if self.harmony_prefix_max_end[idx] <= start_tick {
                break;
            }
            let (tr, _, e, p) = finalized[idx];
            if tr != exclude_track && e > start_tick {
                mask[usize::from(p % 12)] = true;
            }
        }
        mask
    }

    fn finalize_lead_rests(&mut self, timing: &TimingMap) {
        self.lead_notes.sort_by_key(|&(s, e, p)| (s, e, p));
        self.lead_prefix_max_end.clear();
        self.lead_prefix_max_end.reserve(self.lead_notes.len());
        let mut max_e = 0u64;
        for &(_, e, _) in &self.lead_notes {
            max_e = max_e.max(e);
            self.lead_prefix_max_end.push(max_e);
        }
        if !self.has_active_lead || self.lead_notes.is_empty() {
            return;
        }
        let min_gap = u64::from(PPQN) + u64::from(PPQN / 2);
        let mut cur_end = 0u64;
        for &(s, e, _) in &self.lead_notes {
            if s.saturating_sub(cur_end) >= min_gap {
                self.lead_rest_spans.push((cur_end, s));
            }
            cur_end = cur_end.max(e);
        }
        if timing.total_ticks.saturating_sub(cur_end) >= min_gap {
            self.lead_rest_spans.push((cur_end, timing.total_ticks));
        }
    }
}

/// Shared immutable context passed into each ensemble stage synthesizer.
#[derive(Clone, Copy)]
pub(crate) struct EnsembleEnv<'a> {
    pub blueprint: &'a SongBlueprint,
    pub timing: &'a TimingMap,
    pub sections: &'a [CompiledSectionMarker],
    pub chords: &'a [ResolvedChord],
    pub profile_drum_map: &'a BTreeMap<StemRole, u8>,
    pub rearranger: &'a RearrangerPlan,
    pub modal: ModalProfile,
}

fn synth_drums_with_turnarounds(prepared: &PreparedStemEvents, env: EnsembleEnv<'_>) -> Vec<RawNote> {
    let recipe = &env.blueprint.generation_recipe;
    let mode = recipe.discipline_mode;
    let pitch = env.profile_drum_map.get(&prepared.role).copied().unwrap_or(36);
    let is_fill_voice = matches!(
        prepared.role,
        StemRole::DrumSnare | StemRole::DrumTomLow | StemRole::DrumTomMid | StemRole::DrumTomHi
    );

    let mut out: Vec<RawNote> = prepared
        .events
        .iter()
        .map(|item| {
            let sec_e = section_energy_for_tick(
                env.sections,
                env.blueprint,
                &prepared.stem_id,
                item.start_tick,
            );
            let mut vel = scale_velocity(item.event.velocity, sec_e);
            if mode == DisciplineMode::Conservatory
                && is_fill_voice
                && let Some(arc) = prepared.measure_arcs.get(&item.event.bar)
                && arc.is_turnaround_bar
                && item.start_tick >= arc.turnaround_start_tick
            {
                let boost = if arc.cadence_goal == BarCadenceGoal::TransitionPickup {
                    10
                } else {
                    6
                };
                vel = vel.saturating_add(boost).min(127);
            }
            RawNote {
                start_tick: item.start_tick,
                end_tick: item.start_tick.saturating_add(item.dur_ticks),
                pitch,
                velocity: vel,
                accent_weight: item.event.accent_weight,
                pitch_bend_cents: 0,
            }
        })
        .collect();

    if mode == DisciplineMode::Conservatory
        && prepared.role == StemRole::DrumSnare
        && recipe.groove_fidelity < 0.95
        && recipe.melodic_mutation >= 0.50
    {
        for (&bar, arc) in &prepared.measure_arcs {
            if arc.cadence_goal != BarCadenceGoal::TransitionPickup {
                continue;
            }
            let b_start = env.timing.bar_start_tick(bar);
            let sec_e =
                section_energy_for_tick(env.sections, env.blueprint, &prepared.stem_id, b_start);
            if sec_e < 0.50 {
                continue;
            }
            let bar_end = b_start.saturating_add(env.timing.bar_duration_ticks_at_tick(b_start));
            let has_tail = out
                .iter()
                .any(|n| n.start_tick >= arc.turnaround_start_tick && n.start_tick < bar_end);
            if !has_tail {
                let tpb = ticks_per_beat(env.timing.time_sig_at_bar(bar)).max(1.0);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let step = (tpb * 0.5).round().max(1.0) as u64;
                let hit_t = bar_end.saturating_sub(step);
                if hit_t > arc.turnaround_start_tick {
                    out.push(RawNote {
                        start_tick: hit_t,
                        end_tick: hit_t.saturating_add((step / 2).max(60)),
                        pitch,
                        velocity: scale_velocity(92, sec_e),
                        accent_weight: 0.72,
                        pitch_bend_cents: 0,
                    });
                }
            }
        }
    }

    out
}

fn motif_slot_for_event(
    prepared: &PreparedStemEvents,
    bar: u32,
    idx_in_bar: usize,
) -> (i8, i8, bool, bool, BarCadenceGoal, u8) {
    let Some(arc) = prepared.measure_arcs.get(&bar) else {
        return (0, 0, false, false, BarCadenceGoal::None, 0);
    };
    let Some(tmpl) = prepared.motif_templates.get(&arc.motif_id) else {
        return (0, 0, false, false, arc.cadence_goal, arc.chorus_lift_tier);
    };
    if tmpl.slots.is_empty() {
        return (0, tmpl.head_bias_deg, false, false, arc.cadence_goal, arc.chorus_lift_tier);
    }
    let slot = &tmpl.slots[idx_in_bar.min(tmpl.slots.len() - 1)];
    (
        slot.diatonic_step,
        tmpl.head_bias_deg,
        slot.anchor_chord,
        slot.allow_modal_color,
        arc.cadence_goal,
        arc.chorus_lift_tier,
    )
}

fn is_chordal_stem_role(role: StemRole) -> bool {
    matches!(
        role,
        StemRole::HarmonyKeys | StemRole::HarmonyGuitar | StemRole::HarmonyPad | StemRole::Other
    )
}

fn count_bar_local_indices(role: StemRole, events: &[SnappedEvent]) -> Vec<usize> {
    let chordal = is_chordal_stem_role(role);
    let mut out = Vec::with_capacity(events.len());
    let mut cur_bar = 0u32;
    let mut cur_idx = 0usize;
    let mut seen_pg: Option<(u32, u64)> = None;
    let mut seen_tick: Option<u64> = None;
    for item in events {
        if item.event.bar == cur_bar {
            let is_new = if chordal
                && let Some(cur) = item.event.poly_group_id
                && let Some((prev, first_t)) = seen_pg
                && cur == prev
                && item.start_tick.saturating_sub(first_t) <= 120
            {
                false
            } else {
                seen_tick != Some(item.start_tick)
            };
            if is_new {
                cur_idx += 1;
                if let Some(cur) = item.event.poly_group_id
                    && seen_pg
                        .is_none_or(|(p, t)| p != cur || item.start_tick.saturating_sub(t) > 120)
                {
                    seen_pg = Some((cur, item.start_tick));
                }
                seen_tick = Some(item.start_tick);
            }
        } else {
            cur_bar = item.event.bar;
            cur_idx = 0;
            seen_pg = item.event.poly_group_id.map(|id| (id, item.start_tick));
            seen_tick = Some(item.start_tick);
        }
        out.push(cur_idx);
    }
    out
}

fn chord_tones(chord: &ResolvedChord) -> ChordToneSet<'_> {
    ChordToneSet {
        bass_pc: chord.bass_pc,
        root_pc: chord.root_pc,
        triad_pcs: &chord.triad_pcs,
        chord_pcs: &chord.chord_pcs,
        color_pcs: &chord.color_pcs,
        scale_pcs: chord.scale_pcs,
    }
}

fn decode_viterbi_indices(
    num_steps: usize,
    candidates: &[Vec<u8>],
    init_costs: &[Vec<i64>],
    step_transition: impl Fn(usize, u8, u8) -> i64,
) -> Vec<u8> {
    if num_steps == 0 || candidates.is_empty() {
        return Vec::new();
    }
    let mut dp: Vec<Vec<i64>> = vec![vec![i64::MAX / 4; candidates[0].len()]; num_steps];
    let mut back: Vec<Vec<usize>> = Vec::with_capacity(num_steps);
    dp[0].clone_from(&init_costs[0]);
    back.push(vec![0; candidates[0].len()]);

    for step in 1..num_steps {
        let cur_len = candidates[step].len();
        dp[step] = vec![i64::MAX / 4; cur_len];
        let mut step_back = vec![0usize; cur_len];
        for (c_idx, &cand_p) in candidates[step].iter().enumerate() {
            let mut best_cost = i64::MAX / 4;
            let mut best_prev = 0usize;
            for (p_idx, &prev_p) in candidates[step - 1].iter().enumerate() {
                let prev_val = dp[step - 1][p_idx];
                if prev_val < i64::MAX / 8 {
                    let total = prev_val.saturating_add(step_transition(step, prev_p, cand_p));
                    if total < best_cost {
                        best_cost = total;
                        best_prev = p_idx;
                    }
                }
            }
            dp[step][c_idx] = best_cost.saturating_add(init_costs[step][c_idx]);
            step_back[c_idx] = best_prev;
        }
        back.push(step_back);
    }

    let last = num_steps - 1;
    let mut cur_idx = dp[last]
        .iter()
        .enumerate()
        .min_by_key(|&(_, &cost)| cost)
        .map_or(0, |(idx, _)| idx);
    let mut path = vec![0u8; num_steps];
    path[last] = candidates[last][cur_idx];
    for step in (1..num_steps).rev() {
        cur_idx = back[step][cur_idx];
        path[step - 1] = candidates[step - 1][cur_idx];
    }
    path
}

fn next_phrase_window_end(events: &[SnappedEvent], win_start: usize) -> usize {
    let end_bar_lim = events[win_start].event.bar.saturating_add(4);
    let mut win_end = win_start + 1;
    while win_end < events.len() && events[win_end].event.bar < end_bar_lim && win_end - win_start < 64 {
        win_end += 1;
    }
    win_end
}

fn compute_chord_change_flags(
    slice: &[SnappedEvent],
    prev_tick_before_window: Option<u64>,
    chords: &[ResolvedChord],
) -> Vec<bool> {
    let mut prev_c_start = prev_tick_before_window.map(|t| chord_at_tick(chords, t).start_tick);
    slice
        .iter()
        .map(|item| {
            let cs = chord_at_tick(chords, item.start_tick).start_tick;
            let changed = prev_c_start != Some(cs);
            prev_c_start = Some(cs);
            changed
        })
        .collect()
}

struct BassStepParams<'a> {
    item: &'a SnappedEvent,
    step_idx: usize,
    total_steps: usize,
    is_change: bool,
    cand_pool: &'a [u8],
    env: EnsembleEnv<'a>,
    bounds: (u8, u8),
    mid_default: u8,
    anchor_slot: bool,
    cadence_goal: BarCadenceGoal,
    prev_global_pitch: Option<u8>,
    hubris: f64,
    mode: DisciplineMode,
    next_bar_is_new: bool,
    prepared: &'a PreparedStemEvents,
}

fn score_bass_candidates(params: &BassStepParams<'_>) -> Vec<i64> {
    let ev = &params.item.event;
    let chord = chord_at_tick(params.env.chords, params.item.start_tick);
    let tones = chord_tones(chord);
    let is_downbeat_anchor = params.is_change
        || (params.item.is_strong_beat
            && (params.item.snapped_beat_in_bar < 0.20 || ev.accent_weight >= 0.75));
    let is_pickup_tail = params.next_bar_is_new
        && (params.step_idx + 1 == params.total_steps
            || params
                .prepared
                .measure_arcs
                .get(&ev.bar)
                .is_some_and(|arc| {
                    arc.is_turnaround_bar && params.item.start_tick >= arc.turnaround_start_tick
                }));

    let target_hint = if ev.pitch_register_norm.is_some() {
        target_pitch_from_norm(ev.pitch_register_norm, params.bounds.0, params.bounds.1)
    } else {
        params.mid_default
    };

    params
        .cand_pool
        .iter()
        .map(|&cand| {
            let pc = cand % 12;
            let role = params.env.modal.classify_tone_role(pc, &tones);
            let mut cost = i64::from(cand.abs_diff(target_hint)) * 5;

            if is_downbeat_anchor {
                cost += match role {
                    ToneRole::BassAnchor => -900,
                    ToneRole::ChordTriad => -180,
                    ToneRole::ModalColor => 80,
                    ToneRole::ChordExtension => 140,
                    ToneRole::PassingSafe => 280,
                    ToneRole::HarshAvoid => 650,
                };
            } else if is_pickup_tail && !params.is_change && params.cadence_goal != BarCadenceGoal::None {
                let next_chord = chord_at_tick(params.env.chords, chord.end_tick.saturating_add(1));
                let diff_next = (i16::from(pc) - i16::from(next_chord.bass_pc)).rem_euclid(12);
                if diff_next.min(12 - diff_next) <= 2
                    && matches!(role, ToneRole::PassingSafe | ToneRole::ModalColor | ToneRole::ChordTriad)
                {
                    cost -= 180;
                }
            } else if params.item.is_strong_beat
                || ev.accent_weight >= 0.75
                || ev.duration_beats >= 0.75
                || params.anchor_slot
            {
                cost += match role {
                    ToneRole::BassAnchor => -360,
                    ToneRole::ChordTriad => -260,
                    ToneRole::ModalColor => -90,
                    ToneRole::ChordExtension => -40,
                    ToneRole::PassingSafe => 140,
                    ToneRole::HarshAvoid => 460,
                };
            } else {
                cost += match role {
                    ToneRole::BassAnchor | ToneRole::ChordTriad => -45,
                    ToneRole::ModalColor | ToneRole::PassingSafe => -35,
                    ToneRole::ChordExtension => -20,
                    ToneRole::HarshAvoid => {
                        if params.mode == DisciplineMode::Conservatory { 380 } else { 140 }
                    }
                };
            }

            if params.step_idx == 0
                && let Some(prev_p) = params.prev_global_pitch
                && let Some(raw_c) = ev.contour_step
            {
                let pitch_diff = (i16::from(cand) - (i16::from(prev_p) + i16::from(raw_c))).abs();
                cost += i64::from(pitch_diff) * if params.hubris < 0.25 { 35 } else { 15 };
            }
            cost
        })
        .collect()
}

struct BassTransCfg<'a> {
    item: &'a SnappedEvent,
    is_change: bool,
    motif_deg_step: i8,
    hubris: f64,
    bounds: (u8, u8),
    chord: &'a ResolvedChord,
}

fn bass_transition_cost(prev_p: u8, cand_p: u8, cfg: &BassTransCfg<'_>) -> i64 {
    if let Some(rc) = cfg.item.event.contour_step
        && matches!(rc, 12 | -12 | 7 | -7)
        && (cfg.hubris < 0.45 || !cfg.is_change)
    {
        let target_exact = i16::from(prev_p) + i16::from(rc);
        if target_exact >= i16::from(cfg.bounds.0) && target_exact <= i16::from(cfg.bounds.1) {
            let err = (i16::from(cand_p) - target_exact).abs();
            return if err == 0 { -520 } else { i64::from(err) * 65 };
        }
    }
    let actual_step = scale_degree_distance(prev_p, cand_p, cfg.chord.scale_pcs);
    let step_err = (actual_step - i16::from(cfg.motif_deg_step)).abs();
    let weight = if cfg.hubris <= 0.15 { 50 } else { 36 };
    let repeat_pen = if cfg.motif_deg_step != 0 && cand_p == prev_p { 120 } else { 0 };
    let leap_pen = i64::from(prev_p.abs_diff(cand_p).saturating_sub(12)) * 18;
    i64::from(step_err) * weight + repeat_pen + leap_pen
}

fn bass_cand_pool_for_step(
    chord: &ResolvedChord,
    mode: DisciplineMode,
    bounds: (u8, u8),
    mid_default: u8,
) -> Vec<u8> {
    if mode == DisciplineMode::Conservatory {
        let mut pool = collect_scale_pitches(chord.scale_pcs, bounds.0, bounds.1);
        if !pool.iter().any(|&p| p % 12 == chord.bass_pc) {
            pool.push(nearest_pitch_in_register(chord.bass_pc, mid_default, bounds.0, bounds.1));
            pool.sort_unstable();
            pool.dedup();
        }
        pool
    } else {
        (bounds.0..=bounds.1).collect()
    }
}

struct MonoEmitReq<'a> {
    stem: &'a Stem,
    env: EnsembleEnv<'a>,
    dir_ctx: &'a TrackDirectionContext,
    events: &'a [SnappedEvent],
    win_start: usize,
    decoded: &'a [u8],
    is_bass: bool,
}

fn emit_decoded_mono_window(
    req: &MonoEmitReq<'_>,
    prev_global_pitch: &mut Option<u8>,
    prev_bend: &mut Option<(u64, i16)>,
    blackboard: &mut EnsemblePitchContext,
    out: &mut Vec<RawNote>,
) {
    let mode = req.env.blueprint.generation_recipe.discipline_mode;
    for (step, &pitch) in req.decoded.iter().enumerate() {
        let item = &req.events[req.win_start + step];
        let dir = req.dir_ctx.resolve(item.start_tick);
        let sec_e = section_energy_for_tick(
            req.env.sections,
            req.env.blueprint,
            &req.stem.id,
            item.start_tick,
        );
        let end_tick = trim_end_tick_at_chord_change(
            item.start_tick,
            item.start_tick.saturating_add(item.dur_ticks),
            pitch,
            req.env.chords,
            &dir,
            mode,
            req.env.timing,
        );
        let tpb = ticks_per_beat(req.env.timing.time_sig_at_bar(item.event.bar)).max(1.0);
        let filtered_pb = filter_sequence_pitch_bend(
            req.events,
            req.win_start + step,
            *prev_bend,
            mode,
            req.stem.role,
            tpb,
        );
        if filtered_pb != 0 {
            *prev_bend = Some((item.start_tick, filtered_pb));
        }
        *prev_global_pitch = Some(pitch);

        let before = out.len();
        push_tonal_note_with_octave(
            out,
            RawNote {
                start_tick: item.start_tick,
                end_tick,
                pitch,
                velocity: scale_velocity(item.event.velocity, sec_e),
                accent_weight: item.event.accent_weight,
                pitch_bend_cents: filtered_pb,
            },
            dir.octave_shift,
        );
        if req.is_bass {
            for note in &out[before..] {
                blackboard
                    .bass_notes
                    .push((note.start_tick, note.end_tick, note.pitch));
            }
        } else if dir.presence != Some(PresenceRole::Tacet) {
            for note in &out[before..] {
                blackboard
                    .lead_notes
                    .push((note.start_tick, note.end_tick, note.pitch));
            }
        }
    }
}

struct BassWindowState<'a> {
    prepared: &'a PreparedStemEvents,
    stem: &'a Stem,
    env: EnsembleEnv<'a>,
    dir_ctx: &'a TrackDirectionContext,
    events: &'a [SnappedEvent],
    local_indices: &'a [usize],
    bounds: (u8, u8),
    mid_default: u8,
    hubris: f64,
    mode: DisciplineMode,
}

fn solve_bass_window(
    state: &BassWindowState<'_>,
    win_start: usize,
    win_end: usize,
    prev_global_pitch: &mut Option<u8>,
    prev_bend: &mut Option<(u64, i16)>,
    blackboard: &mut EnsemblePitchContext,
    out: &mut Vec<RawNote>,
) {
    let slice = &state.events[win_start..win_end];
    let slice_indices = &state.local_indices[win_start..win_end];
    let changes = compute_chord_change_flags(
        slice,
        (win_start > 0).then(|| state.events[win_start - 1].start_tick),
        state.env.chords,
    );

    let mut cands = Vec::with_capacity(slice.len());
    let mut costs = Vec::with_capacity(slice.len());
    for (step, item) in slice.iter().enumerate() {
        let chord = chord_at_tick(state.env.chords, item.start_tick);
        let pool = bass_cand_pool_for_step(chord, state.mode, state.bounds, state.mid_default);
        let (_, _, anchor_slot, _, cadence_goal, _) =
            motif_slot_for_event(state.prepared, item.event.bar, slice_indices[step]);
        let next_bar_is_new = slice
            .get(step + 1)
            .is_some_and(|nxt| nxt.event.bar != item.event.bar);
        let step_costs = score_bass_candidates(&BassStepParams {
            item,
            step_idx: step,
            total_steps: slice.len(),
            is_change: changes[step],
            cand_pool: &pool,
            env: state.env,
            bounds: state.bounds,
            mid_default: state.mid_default,
            anchor_slot,
            cadence_goal,
            prev_global_pitch: *prev_global_pitch,
            hubris: state.hubris,
            mode: state.mode,
            next_bar_is_new,
            prepared: state.prepared,
        });
        cands.push(pool);
        costs.push(step_costs);
    }

    let decoded = decode_viterbi_indices(slice.len(), &cands, &costs, |step, prev_p, cand_p| {
        let item = &slice[step];
        let chord = chord_at_tick(state.env.chords, item.start_tick);
        let (motif_deg_step, _, _, _, _, _) =
            motif_slot_for_event(state.prepared, item.event.bar, slice_indices[step]);
        bass_transition_cost(
            prev_p,
            cand_p,
            &BassTransCfg {
                item,
                is_change: changes[step],
                motif_deg_step,
                hubris: state.hubris,
                bounds: state.bounds,
                chord,
            },
        )
    });

    emit_decoded_mono_window(
        &MonoEmitReq {
            stem: state.stem,
            env: state.env,
            dir_ctx: state.dir_ctx,
            events: state.events,
            win_start,
            decoded: &decoded,
            is_bass: true,
        },
        prev_global_pitch,
        prev_bend,
        blackboard,
        out,
    );
}

fn solve_bass_stem(
    prepared: &PreparedStemEvents,
    stem: &Stem,
    env: EnsembleEnv<'_>,
    dir_ctx: &TrackDirectionContext,
    blackboard: &mut EnsemblePitchContext,
    rng: &mut ChaCha8Rng,
) -> Vec<RawNote> {
    let recipe = &env.blueprint.generation_recipe;
    let mode = recipe.discipline_mode;
    if mode == DisciplineMode::TotalPaskovich {
        return synth_bass_unrestrained(stem, &prepared.events, env, dir_ctx, blackboard, rng);
    }
    let events = &prepared.events;
    if events.is_empty() {
        return Vec::new();
    }

    let bounds = clamp_register(stem);
    let local_indices = count_bar_local_indices(stem.role, events);
    let state = BassWindowState {
        prepared,
        stem,
        env,
        dir_ctx,
        events,
        local_indices: &local_indices,
        bounds,
        mid_default: robust_midpoint(stem, bounds.0, bounds.1),
        hubris: recipe.melodic_mutation.clamp(0.0, 1.0),
        mode,
    };

    let mut out = Vec::with_capacity(events.len());
    let mut win_start = 0usize;
    let mut prev_global_pitch = None;
    let mut prev_bend = None;
    while win_start < events.len() {
        let win_end = next_phrase_window_end(events, win_start);
        solve_bass_window(
            &state,
            win_start,
            win_end,
            &mut prev_global_pitch,
            &mut prev_bend,
            blackboard,
            &mut out,
        );
        win_start = win_end;
    }
    out
}

fn synth_bass_unrestrained(
    stem: &Stem,
    events: &[SnappedEvent],
    env: EnsembleEnv<'_>,
    dir_ctx: &TrackDirectionContext,
    blackboard: &mut EnsemblePitchContext,
    rng: &mut ChaCha8Rng,
) -> Vec<RawNote> {
    let hubris = env.blueprint.generation_recipe.melodic_mutation.clamp(0.0, 1.0);
    let bounds = clamp_register(stem);
    let mut last_pitch = nearest_pitch_in_register(
        env.chords[0].bass_pc,
        robust_midpoint(stem, bounds.0, bounds.1),
        bounds.0,
        bounds.1,
    );
    let mut prev_bend = None;
    let mut out = Vec::with_capacity(events.len());

    for (idx, item) in events.iter().enumerate() {
        let ev = &item.event;
        let chord = chord_at_tick(env.chords, item.start_tick);
        let dir = dir_ctx.resolve(item.start_tick);
        let sec_e = section_energy_for_tick(env.sections, env.blueprint, &stem.id, item.start_tick);
        let scale_band = collect_scale_pitches(chord.scale_pcs, bounds.0, bounds.1);

        let pitch = if ev.accent_weight >= 0.75 {
            let use_alt =
                hubris > 0.2 && ev.beat_pos > 1.25 && rng.random_bool((hubris * 0.35).min(0.65));
            let pc = if use_alt && chord.chord_pcs.len() >= 3 {
                if rng.random_bool(0.7) { chord.chord_pcs[2] } else { chord.chord_pcs[1] }
            } else {
                chord.bass_pc
            };
            nearest_pitch_in_register(
                pc,
                target_pitch_from_norm(ev.pitch_register_norm, bounds.0, bounds.1),
                bounds.0,
                bounds.1,
            )
        } else {
            let delta = ev.contour_step.unwrap_or(0);
            let shifted = (i16::from(last_pitch) + i16::from(delta))
                .clamp(i16::from(bounds.0), i16::from(bounds.1));
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let proj = shifted as u8;
            let mut p_idx = scale_band
                .iter()
                .enumerate()
                .min_by_key(|&(_, &p)| (i16::from(p) - i16::from(proj)).abs())
                .map_or(0, |(k, _)| k);
            if hubris > 0.3 && rng.random_bool((hubris * 0.4).min(0.6)) {
                let jitter = rng.random_range(-1_i32..=1) as isize;
                p_idx = (p_idx.cast_signed() + jitter)
                    .clamp(0, scale_band.len().saturating_sub(1).cast_signed())
                    .cast_unsigned();
            }
            scale_band[p_idx]
        };

        last_pitch = pitch;
        let tpb = ticks_per_beat(env.timing.time_sig_at_bar(ev.bar)).max(1.0);
        let filtered_pb =
            filter_sequence_pitch_bend(events, idx, prev_bend, DisciplineMode::TotalPaskovich, stem.role, tpb);
        if filtered_pb != 0 {
            prev_bend = Some((item.start_tick, filtered_pb));
        }

        let before = out.len();
        push_tonal_note_with_octave(
            &mut out,
            RawNote {
                start_tick: item.start_tick,
                end_tick: item.start_tick.saturating_add(item.dur_ticks),
                pitch,
                velocity: scale_velocity(ev.velocity, sec_e),
                accent_weight: ev.accent_weight,
                pitch_bend_cents: filtered_pb,
            },
            dir.octave_shift,
        );
        for note in &out[before..] {
            blackboard
                .bass_notes
                .push((note.start_tick, note.end_tick, note.pitch));
        }
    }
    out
}

struct LeadStepParams<'a> {
    item: &'a SnappedEvent,
    step_idx: usize,
    total_steps: usize,
    local_idx: usize,
    is_change: bool,
    pool: &'a [u8],
    eff_lo: u8,
    bounds: (u8, u8),
    mid_default: u8,
    prev_global_pitch: Option<u8>,
    next_bar_is_new: bool,
    prepared: &'a PreparedStemEvents,
    env: EnsembleEnv<'a>,
    mode: DisciplineMode,
}

fn score_lead_role(
    role: ToneRole,
    is_anchored: bool,
    allow_modal_color: bool,
    dur_beats: f64,
    mode: DisciplineMode,
) -> i64 {
    if is_anchored {
        match role {
            ToneRole::ChordTriad | ToneRole::BassAnchor => -260,
            ToneRole::ModalColor => {
                if allow_modal_color { -210 } else { -120 }
            }
            ToneRole::ChordExtension => {
                if mode == DisciplineMode::Conservatory { -40 } else { -140 }
            }
            ToneRole::PassingSafe => 140,
            ToneRole::HarshAvoid => 380,
        }
    } else {
        match role {
            ToneRole::ChordTriad | ToneRole::BassAnchor => -140,
            ToneRole::ModalColor => -135,
            ToneRole::ChordExtension => -90,
            ToneRole::PassingSafe => -60,
            ToneRole::HarshAvoid => {
                if dur_beats >= 0.375 { 240 } else { 70 }
            }
        }
    }
}

fn score_lead_candidates(params: &LeadStepParams<'_>) -> Vec<i64> {
    let ev = &params.item.event;
    let chord = chord_at_tick(params.env.chords, params.item.start_tick);
    let tones = chord_tones(chord);
    let (motif_step, head_bias_deg, anchor_slot, allow_modal_color, cadence_goal, lift_tier) =
        motif_slot_for_event(params.prepared, ev.bar, params.local_idx);
    let reg_hint = target_pitch_from_norm(ev.pitch_register_norm, params.bounds.0, params.bounds.1);
    let tier_target = u8::try_from(
        (i16::from(reg_hint.midpoint(params.mid_default)) + i16::from(lift_tier) * 3)
            .clamp(i16::from(params.eff_lo), i16::from(params.bounds.1)),
    )
    .unwrap_or(reg_hint);

    let motif_head_pc = if params.local_idx == 0 {
        let deg_idx = (usize::from(chord.degree.saturating_sub(1))
            + usize::try_from(head_bias_deg.rem_euclid(7)).unwrap_or(0))
            % 7;
        Some(chord.scale_pcs[deg_idx])
    } else {
        None
    };

    let is_anchored = params.is_change
        || anchor_slot
        || params.item.is_strong_beat
        || ev.accent_weight >= 0.75
        || ev.duration_beats >= 0.75;
    let is_phrase_end = params.step_idx + 1 == params.total_steps && params.next_bar_is_new;

    params
        .pool
        .iter()
        .map(|&cand| {
            let pc = cand % 12;
            let role = params.env.modal.classify_tone_role(pc, &tones);
            let mut cost = i64::from(cand.abs_diff(tier_target)) * 6
                + score_lead_role(role, is_anchored, allow_modal_color, ev.duration_beats, params.mode);
            if motif_head_pc == Some(pc) {
                cost -= 190;
            }
            if is_phrase_end {
                match cadence_goal {
                    BarCadenceGoal::FullPhraseResolve => {
                        if chord.triad_pcs.contains(&pc) {
                            cost -= 260;
                        } else if chord.color_pcs.contains(&pc) {
                            cost -= 110;
                        }
                    }
                    BarCadenceGoal::HalfCadenceTension => {
                        if chord.color_pcs.contains(&pc) || pc == chord.scale_pcs[4] {
                            cost -= 150;
                        }
                    }
                    BarCadenceGoal::TransitionPickup => {
                        if chord.next_guide_pcs.contains(&pc) || chord.color_pcs.contains(&pc) {
                            cost -= 200;
                        }
                    }
                    BarCadenceGoal::None => {}
                }
            }
            if params.step_idx == 0
                && let Some(prev_p) = params.prev_global_pitch
            {
                let target_p = shift_pitch_by_diatonic_steps(
                    prev_p,
                    motif_step,
                    chord.scale_pcs,
                    params.eff_lo,
                    params.bounds.1,
                );
                cost += i64::from(cand.abs_diff(target_p)) * 14;
            }
            cost
        })
        .collect()
}

struct LeadStepTransMeta<'a> {
    chord: &'a ResolvedChord,
    prev_chord: Option<&'a ResolvedChord>,
    bass_prev: Option<u8>,
    bass_cur: Option<u8>,
    motif_deg_step: i8,
}

struct LeadTransCfg<'a> {
    item: &'a SnappedEvent,
    local_idx: usize,
    is_change: bool,
    meta: &'a LeadStepTransMeta<'a>,
    hubris: f64,
    mode: DisciplineMode,
}

fn lead_transition_cost(prev_p: u8, cand_p: u8, cfg: &LeadTransCfg<'_>) -> i64 {
    let item = cfg.item;
    let chord = cfg.meta.chord;
    let mut cost = if cfg.local_idx == 0 {
        // Bar-motif head transitions from the previous bar's tail should connect smoothly without forcing unison.
        let jump = prev_p.abs_diff(cand_p);
        if jump <= 5 {
            i64::from(jump) * 6
        } else {
            30 + i64::from(jump - 5) * 18
        }
    } else {
        let actual_step = scale_degree_distance(prev_p, cand_p, chord.scale_pcs);
        let step_err = (actual_step - i16::from(cfg.meta.motif_deg_step)).abs();
        let contour_w = if cfg.hubris <= 0.25 { 55 } else { 36 };
        let mut step_cost = i64::from(step_err) * contour_w;
        if cfg.meta.motif_deg_step != 0 && cand_p == prev_p {
            step_cost += 85;
        } else if cfg.meta.motif_deg_step == 0 && !cfg.is_change && cand_p != prev_p {
            step_cost += 65;
        }
        step_cost
    };
    if prev_p.abs_diff(cand_p) > 12 {
        cost += i64::from(prev_p.abs_diff(cand_p) - 12) * 20;
    }
    if cfg.is_change
        && let Some(prev_chord) = cfg.meta.prev_chord
        && prev_chord.next_guide_pcs.contains(&(cand_p % 12))
        && prev_p.abs_diff(cand_p) <= 2
    {
        cost -= 165;
    }
    if cfg.mode == DisciplineMode::Conservatory
        && item.is_strong_beat
        && let (Some(pb), Some(cb)) = (cfg.meta.bass_prev, cfg.meta.bass_cur)
    {
        let lead_dir = (i16::from(cand_p) - i16::from(prev_p)).signum();
        let bass_dir = (i16::from(cb) - i16::from(pb)).signum();
        let iv_cur = cand_p.abs_diff(cb) % 12;
        let iv_prev = prev_p.abs_diff(pb) % 12;
        if lead_dir != 0 && lead_dir == bass_dir {
            if iv_cur == 0 && iv_prev == 0 {
                cost += 260;
            } else if iv_cur == 7 && iv_prev == 7 {
                cost += 180;
            }
        } else if lead_dir != 0 && bass_dir != 0 && lead_dir == -bass_dir {
            cost -= 75;
        }
    }
    cost
}

struct LeadWindowState<'a> {
    prepared: &'a PreparedStemEvents,
    stem: &'a Stem,
    env: EnsembleEnv<'a>,
    dir_ctx: &'a TrackDirectionContext,
    events: &'a [SnappedEvent],
    local_indices: &'a [usize],
    bounds: (u8, u8),
    mid_default: u8,
    hubris: f64,
    mode: DisciplineMode,
}

fn solve_lead_window(
    state: &LeadWindowState<'_>,
    win_start: usize,
    win_end: usize,
    prev_global_pitch: &mut Option<u8>,
    prev_bend: &mut Option<(u64, i16)>,
    blackboard: &mut EnsemblePitchContext,
    out: &mut Vec<RawNote>,
) {
    let slice = &state.events[win_start..win_end];
    let slice_indices = &state.local_indices[win_start..win_end];
    let changes = compute_chord_change_flags(
        slice,
        (win_start > 0).then(|| state.events[win_start - 1].start_tick),
        state.env.chords,
    );

    let mut cands = Vec::with_capacity(slice.len());
    let mut costs = Vec::with_capacity(slice.len());
    let mut trans_meta = Vec::with_capacity(slice.len());
    for (step, item) in slice.iter().enumerate() {
        let chord = chord_at_tick(state.env.chords, item.start_tick);
        let prev_chord = (step > 0).then(|| chord_at_tick(state.env.chords, slice[step - 1].start_tick));
        let (bass_prev, bass_cur) = if step > 0
            && state.mode == DisciplineMode::Conservatory
            && item.is_strong_beat
        {
            (
                blackboard.bass_pitch_at_tick(slice[step - 1].start_tick),
                blackboard.bass_pitch_at_tick(item.start_tick),
            )
        } else {
            (None, None)
        };
        let (motif_deg_step, _, _, _, _, _) =
            motif_slot_for_event(state.prepared, item.event.bar, slice_indices[step]);
        trans_meta.push(LeadStepTransMeta {
            chord,
            prev_chord,
            bass_prev,
            bass_cur,
            motif_deg_step,
        });
        let bass_floor = blackboard
            .overlapping_bass_max(item.start_tick, item.start_tick.saturating_add(item.dur_ticks))
            .map_or(state.bounds.0, |bp| bp.saturating_add(3));
        let eff_lo = bass_floor.clamp(
            state.bounds.0,
            state.bounds.1.saturating_sub(2).max(state.bounds.0),
        );
        let mut pool = collect_scale_pitches(chord.scale_pcs, eff_lo, state.bounds.1);
        if pool.is_empty() {
            pool = collect_scale_pitches(chord.scale_pcs, state.bounds.0, state.bounds.1);
        }
        let next_bar_is_new = state
            .events
            .get(win_start + step + 1)
            .is_none_or(|nx| nx.event.bar != item.event.bar);
        let step_costs = score_lead_candidates(&LeadStepParams {
            item,
            step_idx: step,
            total_steps: slice.len(),
            local_idx: slice_indices[step],
            is_change: changes[step],
            pool: &pool,
            eff_lo,
            bounds: state.bounds,
            mid_default: state.mid_default,
            prev_global_pitch: *prev_global_pitch,
            next_bar_is_new,
            prepared: state.prepared,
            env: state.env,
            mode: state.mode,
        });
        cands.push(pool);
        costs.push(step_costs);
    }

    let decoded = decode_viterbi_indices(slice.len(), &cands, &costs, |step, prev_p, cand_p| {
        lead_transition_cost(
            prev_p,
            cand_p,
            &LeadTransCfg {
                item: &slice[step],
                local_idx: slice_indices[step],
                is_change: changes[step],
                meta: &trans_meta[step],
                hubris: state.hubris,
                mode: state.mode,
            },
        )
    });

    emit_decoded_mono_window(
        &MonoEmitReq {
            stem: state.stem,
            env: state.env,
            dir_ctx: state.dir_ctx,
            events: state.events,
            win_start,
            decoded: &decoded,
            is_bass: false,
        },
        prev_global_pitch,
        prev_bend,
        blackboard,
        out,
    );
}

fn solve_lead_stem(
    prepared: &PreparedStemEvents,
    stem: &Stem,
    env: EnsembleEnv<'_>,
    dir_ctx: &TrackDirectionContext,
    blackboard: &mut EnsemblePitchContext,
    rng: &mut ChaCha8Rng,
) -> Vec<RawNote> {
    let recipe = &env.blueprint.generation_recipe;
    let mode = recipe.discipline_mode;
    if mode == DisciplineMode::TotalPaskovich {
        return synth_lead_unrestrained(stem, &prepared.events, env, dir_ctx, blackboard, rng);
    }
    let events = &prepared.events;
    if events.is_empty() {
        return Vec::new();
    }

    let bounds = clamp_register(stem);
    let local_indices = count_bar_local_indices(stem.role, events);
    let state = LeadWindowState {
        prepared,
        stem,
        env,
        dir_ctx,
        events,
        local_indices: &local_indices,
        bounds,
        mid_default: robust_midpoint(stem, bounds.0, bounds.1),
        hubris: recipe.melodic_mutation.clamp(0.0, 1.0),
        mode,
    };

    let mut out = Vec::with_capacity(events.len());
    let mut win_start = 0usize;
    let mut prev_global_pitch = None;
    let mut prev_bend = None;
    while win_start < events.len() {
        let win_end = next_phrase_window_end(events, win_start);
        solve_lead_window(
            &state,
            win_start,
            win_end,
            &mut prev_global_pitch,
            &mut prev_bend,
            blackboard,
            &mut out,
        );
        win_start = win_end;
    }
    out
}

fn synth_lead_unrestrained(
    stem: &Stem,
    events: &[SnappedEvent],
    env: EnsembleEnv<'_>,
    dir_ctx: &TrackDirectionContext,
    blackboard: &mut EnsemblePitchContext,
    rng: &mut ChaCha8Rng,
) -> Vec<RawNote> {
    let hubris = env.blueprint.generation_recipe.melodic_mutation.clamp(0.0, 1.0);
    let bounds = clamp_register(stem);
    let mut last_pitch = nearest_pitch_in_register(
        env.chords[0].root_pc,
        robust_midpoint(stem, bounds.0, bounds.1),
        bounds.0,
        bounds.1,
    );
    let mut prev_bend = None;
    let mut out = Vec::with_capacity(events.len());

    for (idx, item) in events.iter().enumerate() {
        let ev = &item.event;
        let chord = chord_at_tick(env.chords, item.start_tick);
        let dir = dir_ctx.resolve(item.start_tick);
        let sec_e = section_energy_for_tick(env.sections, env.blueprint, &stem.id, item.start_tick);
        let scale_band = collect_scale_pitches(chord.scale_pcs, bounds.0, bounds.1);

        let proj = if idx == 0 {
            target_pitch_from_norm(ev.pitch_register_norm, bounds.0, bounds.1)
        } else {
            let shifted = (i16::from(last_pitch) + i16::from(ev.contour_step.unwrap_or(0)))
                .clamp(i16::from(bounds.0), i16::from(bounds.1));
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                shifted as u8
            }
        };
        let mut next_idx = scale_band
            .iter()
            .enumerate()
            .min_by_key(|&(_, &p)| (i16::from(p) - i16::from(proj)).abs())
            .map_or(0, |(k, _)| k);
        if hubris > 0.0 && rng.random_bool((hubris * 0.65).min(0.85)) {
            let mut_range = if hubris > 0.65 { 2_i32 } else { 1_i32 };
            let delta = rng.random_range(-mut_range..=mut_range) as isize;
            next_idx = (next_idx.cast_signed() + delta)
                .clamp(0, scale_band.len().saturating_sub(1).cast_signed())
                .cast_unsigned();
        }
        let pitch = if ev.accent_weight >= 0.75
            && hubris > 0.0
            && rng.random_bool((0.4 + hubris * 0.5).min(0.95))
        {
            let ct_pc = chord.chord_pcs[rng.random_range(0..chord.chord_pcs.len())];
            nearest_pitch_in_register(ct_pc, scale_band[next_idx], bounds.0, bounds.1)
        } else {
            scale_band[next_idx]
        };

        last_pitch = pitch;
        let tpb = ticks_per_beat(env.timing.time_sig_at_bar(ev.bar)).max(1.0);
        let filtered_pb =
            filter_sequence_pitch_bend(events, idx, prev_bend, DisciplineMode::TotalPaskovich, stem.role, tpb);
        if filtered_pb != 0 {
            prev_bend = Some((item.start_tick, filtered_pb));
        }

        let before = out.len();
        push_tonal_note_with_octave(
            &mut out,
            RawNote {
                start_tick: item.start_tick,
                end_tick: item.start_tick.saturating_add(item.dur_ticks),
                pitch,
                velocity: scale_velocity(ev.velocity, sec_e),
                accent_weight: ev.accent_weight,
                pitch_bend_cents: filtered_pb,
            },
            dir.octave_shift,
        );
        if dir.presence != Some(PresenceRole::Tacet) {
            for note in &out[before..] {
                blackboard
                    .lead_notes
                    .push((note.start_tick, note.end_tick, note.pitch));
            }
        }
    }
    out
}

fn group_harmony_events(snapped: &[SnappedEvent], timing: &TimingMap) -> Vec<Vec<SnappedEvent>> {
    let mut timed = snapped.to_vec();
    timed.sort_by(|a, b| {
        a.start_tick
            .cmp(&b.start_tick)
            .then_with(|| a.event.voice_index.cmp(&b.event.voice_index))
    });

    let mut groups: Vec<Vec<SnappedEvent>> = Vec::new();
    for item in timed {
        let st = item.start_tick;
        let bar_ticks = timing.bar_duration_ticks_at_tick(st);
        let merged = if let Some(last_grp) = groups.last_mut() {
            let first_t = last_grp[0].start_tick;
            let first_pg = last_grp[0].event.poly_group_id;
            let same_poly = item.event.poly_group_id.is_some()
                && item.event.poly_group_id == first_pg
                && st.saturating_sub(first_t) <= bar_ticks / 2;
            let same_tick = item.event.poly_group_id.is_none() && st == first_t;
            same_poly || same_tick
        } else {
            false
        };
        if merged {
            if let Some(last_grp) = groups.last_mut() {
                last_grp.push(item);
            }
        } else {
            groups.push(vec![item]);
        }
    }
    groups
}

fn is_sequential_arpeggio_pluck(
    groups: &[Vec<SnappedEvent>],
    g_idx: usize,
    arp_ioi_limit: u64,
    dir: &ResolvedDirective,
) -> bool {
    let item = &groups[g_idx][0];
    let ev = &item.event;
    let ev_tick = item.start_tick;
    let prev_close = g_idx > 0
        && ev_tick.saturating_sub(groups[g_idx - 1][0].start_tick) <= arp_ioi_limit
        && ev.poly_group_id.is_some()
        && groups[g_idx - 1][0].event.poly_group_id != ev.poly_group_id;
    let next_close = g_idx + 1 < groups.len()
        && groups[g_idx + 1][0].start_tick.saturating_sub(ev_tick) <= arp_ioi_limit
        && ev.poly_group_id.is_some()
        && groups[g_idx + 1][0].event.poly_group_id != ev.poly_group_id;
    (prev_close || next_close) && ev.duration_beats <= 1.25 && dir.voicing.is_none()
}

fn role_register_center(role: StemRole, lo: u8, hi: u8, norm: Option<f64>, lift_tier: u8) -> u8 {
    let reg_hint = target_pitch_from_norm(norm, lo, hi);
    let band_span = i16::from(hi.saturating_sub(lo));
    let role_bias = match role {
        StemRole::HarmonyPad => i16::from(lo) + (band_span * 38) / 100,
        StemRole::HarmonyKeys => i16::from(lo) + (band_span * 50) / 100,
        StemRole::HarmonyGuitar | StemRole::Other => i16::from(lo) + (band_span * 64) / 100,
        _ => i16::from(reg_hint),
    };
    let blended = i16::midpoint(role_bias, i16::from(reg_hint)) + i16::from(lift_tier) * 2;
    u8::try_from(blended.clamp(i16::from(lo), i16::from(hi))).unwrap_or(reg_hint)
}

struct ChordVoicingReq<'a> {
    role: StemRole,
    track_index: u8,
    chord: &'a ResolvedChord,
    dir: &'a ResolvedDirective,
    bounds: (u8, u8),
    max_poly: u8,
    center: u8,
    prev_voicing: &'a [u8],
    start_tick: u64,
    end_tick: u64,
    hubris: f64,
    mode: DisciplineMode,
}

fn build_chord_voicing_pool(
    req: &ChordVoicingReq<'_>,
    floor_pitch: u8,
    allowed_pcs: &[u8],
) -> Vec<u8> {
    let mut pool: Vec<u8> = (floor_pitch..=req.bounds.1)
        .filter(|&p| allowed_pcs.contains(&(p % 12)))
        .collect();
    if pool.is_empty() {
        pool = (req.bounds.0..=req.bounds.1)
            .filter(|&p| allowed_pcs.contains(&(p % 12)))
            .collect();
    }
    if pool.is_empty() {
        pool.push(nearest_pitch_in_register(
            req.chord.root_pc,
            req.center,
            req.bounds.0,
            req.bounds.1,
        ));
    }
    pool
}

fn rank_harmony_chord_pool(
    req: &ChordVoicingReq<'_>,
    pool: &[u8],
    bass_max: Option<u8>,
    overlapping_lead: &[u8],
    claimed_pcs: [bool; 12],
) -> Vec<(i32, u8)> {
    let guide_third = req.chord.triad_pcs.get(1).copied();
    let guide_seventh = req
        .chord
        .chord_pcs
        .iter()
        .copied()
        .find(|pc| !req.chord.triad_pcs.contains(pc));
    let mut ranked: Vec<(i32, u8)> = pool
        .iter()
        .map(|&cand| {
            let pc = cand % 12;
            let vl_cost = if req.prev_voicing.is_empty() {
                0
            } else {
                req.prev_voicing
                    .iter()
                    .map(|&pv| i32::from(cand.abs_diff(pv)))
                    .min()
                    .unwrap_or(0)
            };
            let mut score = vl_cost * 3 + (i32::from(cand) - i32::from(req.center)).abs();
            if req.mode == DisciplineMode::Conservatory {
                if Some(pc) == guide_third && !claimed_pcs[usize::from(pc)] {
                    score -= 10;
                } else if Some(pc) == guide_seventh && !claimed_pcs[usize::from(pc)] {
                    score -= 7;
                } else if req.chord.color_pcs.contains(&pc) && !claimed_pcs[usize::from(pc)] {
                    score -= 6;
                } else if req.chord.triad_pcs.contains(&pc) {
                    score -= 4;
                }
                if pc == req.chord.bass_pc && bass_max.is_some() && cand < 60 {
                    score += 14;
                }
                if overlapping_lead
                    .iter()
                    .any(|&lp| matches!(lp.abs_diff(cand) % 12, 1 | 11))
                {
                    score += 40;
                }
            } else if req.chord.triad_pcs.contains(&pc) {
                score -= 2;
            }
            (score, cand)
        })
        .collect();
    ranked.sort_by_key(|&(sc, cand)| (sc, cand));
    ranked
}

fn pick_ensemble_chord_voicing(
    req: &ChordVoicingReq<'_>,
    blackboard: &EnsemblePitchContext,
    rng: &mut ChaCha8Rng,
) -> (Vec<u8>, bool, bool) {
    let bass_max = blackboard.overlapping_bass_max(req.start_tick, req.end_tick);
    let floor_pitch = if req.mode == DisciplineMode::TotalPaskovich {
        req.bounds.0
    } else {
        bass_max
            .map_or(req.bounds.0, |bp| bp.saturating_add(4))
            .clamp(req.bounds.0, req.bounds.1.saturating_sub(4).max(req.bounds.0))
    };

    let mut allowed_pcs: Vec<u8> = if req.dir.voicing == Some(VoicingStyle::PowerFifths) {
        vec![req.chord.root_pc, (req.chord.root_pc + 7) % 12]
    } else {
        let mut base = req.chord.chord_pcs.clone();
        if req.mode != DisciplineMode::TotalPaskovich {
            for &cp in &req.chord.color_pcs {
                if !base.contains(&cp) {
                    base.push(cp);
                }
            }
        }
        base
    };
    if allowed_pcs.is_empty() {
        allowed_pcs.push(req.chord.root_pc);
    }

    let overlapping_lead = blackboard.overlapping_lead(req.start_tick, req.end_tick);
    let lead_active_here = !overlapping_lead.is_empty();
    let in_lead_rest = blackboard.is_in_lead_rest(req.start_tick, req.end_tick);
    let claimed_pcs =
        blackboard.claimed_harmony_pcs(req.start_tick, req.end_tick, req.track_index);

    let base_voice_cap = req.chord.chord_pcs.len().max(1);
    let mut desired = match req.role {
        StemRole::Other => usize::from(req.max_poly.min(2)),
        _ => usize::from(req.max_poly.clamp(1, 4)).min(base_voice_cap),
    };
    if req.mode == DisciplineMode::Conservatory
        && lead_active_here
        && desired >= 3
        && req.dir.voicing.is_none()
        && !req.dir.is_solo_track
    {
        desired -= 1;
    }

    let pool = build_chord_voicing_pool(req, floor_pitch, &allowed_pcs);
    let ranked =
        rank_harmony_chord_pool(req, &pool, bass_max, &overlapping_lead, claimed_pcs);

    let min_gap = |a: u8, b: u8| -> u8 {
        if req.mode == DisciplineMode::Conservatory && a.min(b) < 60 { 3 } else { 2 }
    };
    let mut chosen: Vec<u8> = Vec::with_capacity(desired);
    for &(_, cand) in &ranked {
        if chosen.len() >= desired {
            break;
        }
        let no_mud = chosen.iter().all(|&ex| {
            let diff = ex.abs_diff(cand);
            let low_m9 = diff == 13 && ex.min(cand) < 60;
            diff >= min_gap(ex, cand)
                && (req.mode != DisciplineMode::Conservatory || (diff != 1 && !low_m9))
        });
        if !chosen.contains(&cand) && no_mud {
            chosen.push(cand);
        }
    }
    if chosen.is_empty() {
        chosen.push(ranked[0].1);
    }

    if req.mode != DisciplineMode::Conservatory
        && req.hubris > 0.45
        && chosen.len() >= 2
        && rng.random_bool((req.hubris * 0.30).min(0.45))
    {
        let inv = chosen[0].saturating_add(12);
        if inv <= req.bounds.1 && !chosen.contains(&inv) {
            chosen[0] = inv;
        }
    }
    if req.dir.voicing == Some(VoicingStyle::OpenDrop2) && chosen.len() >= 3 {
        chosen.sort_unstable();
        let drop_idx = chosen.len() - 2;
        let dropped = chosen[drop_idx].saturating_sub(12);
        if dropped >= floor_pitch.max(28) && !chosen.contains(&dropped) {
            chosen[drop_idx] = dropped;
        }
    }
    chosen.sort_unstable();
    (chosen, lead_active_here, in_lead_rest)
}

struct HarmonyCursor {
    prev_voicing: Vec<u8>,
    prev_arp_pitch: u8,
}

struct HarmonyStemCtx<'a> {
    prepared: &'a PreparedStemEvents,
    stem: &'a Stem,
    track_index: u8,
    max_poly: u8,
    env: EnsembleEnv<'a>,
    dir_ctx: &'a TrackDirectionContext,
}

fn arp_candidates_and_costs(
    slice: &[Vec<SnappedEvent>],
    hctx: &HarmonyStemCtx<'_>,
    blackboard: &EnsemblePitchContext,
    cursor: &HarmonyCursor,
) -> (Vec<Vec<u8>>, Vec<Vec<i64>>) {
    let mode = hctx.env.blueprint.generation_recipe.discipline_mode;
    let bounds = clamp_register(hctx.stem);
    let mut cands = Vec::with_capacity(slice.len());
    let mut costs = Vec::with_capacity(slice.len());

    for (offset, grp) in slice.iter().enumerate() {
        let item = &grp[0];
        let chord = chord_at_tick(hctx.env.chords, item.start_tick);
        let bass_max = blackboard
            .overlapping_bass_max(item.start_tick, item.start_tick.saturating_add(item.dur_ticks));
        let eff_lo = if mode == DisciplineMode::TotalPaskovich {
            bounds.0
        } else {
            bass_max
                .map_or(bounds.0, |bp| bp.saturating_add(3))
                .clamp(bounds.0, bounds.1.saturating_sub(3).max(bounds.0))
        };
        let mut allowed = chord.triad_pcs.clone();
        if mode == DisciplineMode::Conservatory {
            allowed.extend(&chord.color_pcs);
        } else {
            allowed.extend(&chord.chord_pcs);
        }
        let mut pool: Vec<u8> = (eff_lo..=bounds.1)
            .filter(|&p| allowed.contains(&(p % 12)))
            .collect();
        if pool.is_empty() {
            pool.push(nearest_pitch_in_register(
                chord.root_pc,
                cursor.prev_arp_pitch,
                bounds.0,
                bounds.1,
            ));
        }

        let lift = hctx
            .prepared
            .measure_arcs
            .get(&item.event.bar)
            .map_or(0, |arc| arc.chorus_lift_tier);
        let reg_center =
            role_register_center(hctx.stem.role, eff_lo, bounds.1, item.event.pitch_register_norm, lift);
        let overlapping_lead = blackboard
            .overlapping_lead(item.start_tick, item.start_tick.saturating_add(item.dur_ticks));

        let step_costs = pool
            .iter()
            .map(|&cand| {
                let mut cost = i64::from(cand.abs_diff(reg_center)) * 8;
                if chord.triad_pcs.contains(&(cand % 12)) {
                    cost -= 80;
                }
                if mode == DisciplineMode::Conservatory
                    && overlapping_lead
                        .iter()
                        .any(|&lp| matches!(lp.abs_diff(cand) % 12, 1 | 11))
                {
                    cost += 280;
                }
                if offset == 0 {
                    let proj = item.event.contour_step.map_or(reg_center, |step_st| {
                        shift_pitch_by_diatonic_steps(
                            cursor.prev_arp_pitch,
                            semitones_to_diatonic_steps(
                                step_st,
                                hctx.env.blueprint.source_meta.detected_scale,
                            ),
                            chord.scale_pcs,
                            eff_lo,
                            bounds.1,
                        )
                    });
                    cost += i64::from(cand.abs_diff(proj)) * 18;
                }
                cost
            })
            .collect();
        cands.push(pool);
        costs.push(step_costs);
    }
    (cands, costs)
}

fn solve_arpeggio_run(
    slice: &[Vec<SnappedEvent>],
    hctx: &HarmonyStemCtx<'_>,
    blackboard: &mut EnsemblePitchContext,
    cursor: &mut HarmonyCursor,
    out: &mut Vec<RawNote>,
) {
    let mode = hctx.env.blueprint.generation_recipe.discipline_mode;
    let (cands, costs) = arp_candidates_and_costs(slice, hctx, blackboard, cursor);
    let decoded = decode_viterbi_indices(slice.len(), &cands, &costs, |offset, prev_p, cand_p| {
        let item = &slice[offset][0];
        let chord = chord_at_tick(hctx.env.chords, item.start_tick);
        let exp_steps = semitones_to_diatonic_steps(
            item.event.contour_step.unwrap_or(0),
            hctx.env.blueprint.source_meta.detected_scale,
        );
        let act = scale_degree_distance(prev_p, cand_p, chord.scale_pcs);
        let repeat_pen = if exp_steps != 0 && cand_p == prev_p { 80 } else { 0 };
        i64::from((act - i16::from(exp_steps)).abs() * 35 + repeat_pen)
    });

    for (offset, &pitch) in decoded.iter().enumerate() {
        let item = &slice[offset][0];
        let dir = hctx.dir_ctx.resolve(item.start_tick);
        let sec_e = section_energy_for_tick(
            hctx.env.sections,
            hctx.env.blueprint,
            &hctx.stem.id,
            item.start_tick,
        );
        let end_tick = trim_end_tick_at_chord_change(
            item.start_tick,
            item.start_tick.saturating_add(item.dur_ticks),
            pitch,
            hctx.env.chords,
            &dir,
            mode,
            hctx.env.timing,
        );
        let lead_here = !blackboard.overlapping_lead(item.start_tick, end_tick).is_empty();
        let in_rest = blackboard.is_in_lead_rest(item.start_tick, end_tick);
        let vel_scale = if mode == DisciplineMode::Conservatory && in_rest {
            1.07
        } else if mode == DisciplineMode::Conservatory && lead_here {
            0.92
        } else {
            1.0
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let vel = (f64::from(scale_velocity(item.event.velocity, sec_e)) * vel_scale)
            .round()
            .clamp(1.0, 127.0) as u8;
        let pb = filter_pitch_bend_cents(
            mode,
            hctx.stem.role,
            item.event.pitch_bend_cents,
            item.event.duration_beats,
            item.event.confidence,
            None,
            99.0,
        );
        let before = out.len();
        push_tonal_note_with_octave(
            out,
            RawNote {
                start_tick: item.start_tick,
                end_tick,
                pitch,
                velocity: vel,
                accent_weight: item.event.accent_weight,
                pitch_bend_cents: pb,
            },
            dir.octave_shift,
        );
        if dir.presence != Some(PresenceRole::Tacet) {
            for note in &out[before..] {
                blackboard
                    .harmony_notes
                    .push((hctx.track_index, note.start_tick, note.end_tick, note.pitch));
            }
        }
        cursor.prev_arp_pitch = pitch;
        cursor.prev_voicing = vec![pitch];
    }
}

fn push_harmony_chord_note(
    item: &SnappedEvent,
    pitch: u8,
    vel_scale: f64,
    dir: &ResolvedDirective,
    hctx: &HarmonyStemCtx<'_>,
    blackboard: &mut EnsemblePitchContext,
    out: &mut Vec<RawNote>,
) {
    let mode = hctx.env.blueprint.generation_recipe.discipline_mode;
    let sec_e =
        section_energy_for_tick(hctx.env.sections, hctx.env.blueprint, &hctx.stem.id, item.start_tick);
    let end_tick = trim_end_tick_at_chord_change(
        item.start_tick,
        item.start_tick.saturating_add(item.dur_ticks),
        pitch,
        hctx.env.chords,
        dir,
        mode,
        hctx.env.timing,
    );
    let pb = filter_pitch_bend_cents(
        mode,
        hctx.stem.role,
        item.event.pitch_bend_cents,
        item.event.duration_beats,
        item.event.confidence,
        None,
        99.0,
    );
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let vel = (f64::from(scale_velocity(item.event.velocity, sec_e)) * vel_scale)
        .round()
        .clamp(1.0, 127.0) as u8;
    let before = out.len();
    push_tonal_note_with_octave(
        out,
        RawNote {
            start_tick: item.start_tick,
            end_tick,
            pitch,
            velocity: vel,
            accent_weight: item.event.accent_weight,
            pitch_bend_cents: pb,
        },
        dir.octave_shift,
    );
    if dir.presence != Some(PresenceRole::Tacet) {
        for note in &out[before..] {
            blackboard
                .harmony_notes
                .push((hctx.track_index, note.start_tick, note.end_tick, note.pitch));
        }
    }
}

fn emit_harmony_group(
    raw_group: &[SnappedEvent],
    hctx: &HarmonyStemCtx<'_>,
    blackboard: &mut EnsemblePitchContext,
    cursor: &mut HarmonyCursor,
    rng: &mut ChaCha8Rng,
    out: &mut Vec<RawNote>,
) {
    let recipe = &hctx.env.blueprint.generation_recipe;
    let mode = recipe.discipline_mode;
    let bounds = clamp_register(hctx.stem);
    let mut group = raw_group.to_vec();
    group.sort_by(|a, b| {
        a.event
            .voice_index
            .cmp(&b.event.voice_index)
            .then_with(|| {
                a.event
                    .pitch_register_norm
                    .unwrap_or(0.5)
                    .total_cmp(&b.event.pitch_register_norm.unwrap_or(0.5))
            })
            .then_with(|| b.event.velocity.cmp(&a.event.velocity))
    });

    let start_tick = group.iter().map(|item| item.start_tick).min().unwrap_or(0);
    let max_end_tick = group
        .iter()
        .map(|item| item.start_tick.saturating_add(item.dur_ticks))
        .max()
        .unwrap_or(start_tick + 1);
    let dir = hctx.dir_ctx.resolve(start_tick);
    let chord = chord_at_tick(hctx.env.chords, start_tick);
    let lift = hctx
        .prepared
        .measure_arcs
        .get(&group[0].event.bar)
        .map_or(0, |arc| arc.chorus_lift_tier);
    let center =
        role_register_center(hctx.stem.role, bounds.0, bounds.1, group[0].event.pitch_register_norm, lift)
            .midpoint(cursor.prev_arp_pitch);

    let poly_target = if group.len() > 1 {
        u8::try_from(group.len().clamp(3, 6)).unwrap_or(4)
    } else {
        hctx.max_poly
    };
    let (voicing, lead_here, in_rest) = pick_ensemble_chord_voicing(
        &ChordVoicingReq {
            role: hctx.stem.role,
            track_index: hctx.track_index,
            chord,
            dir: &dir,
            bounds,
            max_poly: poly_target,
            center,
            prev_voicing: &cursor.prev_voicing,
            start_tick,
            end_tick: max_end_tick,
            hubris: recipe.melodic_mutation.clamp(0.0, 1.0),
            mode,
        },
        blackboard,
        rng,
    );

    let vel_scale = if mode == DisciplineMode::Conservatory && in_rest {
        1.08
    } else if mode == DisciplineMode::Conservatory && lead_here && !dir.is_solo_track {
        0.90
    } else {
        1.0
    };

    if group.len() > 1 {
        let mut expanded = voicing.clone();
        let mut oct_idx = 0usize;
        while expanded.len() < group.len() && oct_idx < voicing.len() * 2 {
            let base = voicing[oct_idx % voicing.len()];
            let cand_hi = base.saturating_add(12);
            let cand_lo = base.saturating_sub(12);
            if cand_hi <= bounds.1 && !expanded.contains(&cand_hi) {
                expanded.push(cand_hi);
            } else if cand_lo >= bounds.0 && !expanded.contains(&cand_lo) {
                expanded.push(cand_lo);
            }
            oct_idx += 1;
        }
        expanded.sort_unstable();
        let mut emitted = Vec::with_capacity(group.len());
        for (idx, item) in group.iter().enumerate() {
            let pitch = expanded[idx % expanded.len()];
            emitted.push(pitch);
            push_harmony_chord_note(item, pitch, vel_scale, &dir, hctx, blackboard, out);
        }
        emitted.sort_unstable();
        emitted.dedup();
        if let Some(&top) = emitted.last() {
            cursor.prev_arp_pitch = top;
        }
        cursor.prev_voicing = emitted;
    } else {
        let item = &group[0];
        for &pitch in &voicing {
            push_harmony_chord_note(item, pitch, vel_scale, &dir, hctx, blackboard, out);
        }
        cursor.prev_arp_pitch = voicing[voicing.len() / 2];
        cursor.prev_voicing = voicing;
    }
}

fn synth_harmony_stem(
    hctx: &HarmonyStemCtx<'_>,
    blackboard: &mut EnsemblePitchContext,
    rng: &mut ChaCha8Rng,
) -> Vec<RawNote> {
    let bounds = clamp_register(hctx.stem);
    let groups = group_harmony_events(&hctx.prepared.events, hctx.env.timing);
    if groups.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut cursor = HarmonyCursor {
        prev_voicing: Vec::new(),
        prev_arp_pitch: role_register_center(hctx.stem.role, bounds.0, bounds.1, None, 0),
    };

    let mut g_idx = 0usize;
    while g_idx < groups.len() {
        let head = &groups[g_idx][0];
        let head_dir = hctx.dir_ctx.resolve(head.start_tick);
        let tpb = hctx.env.timing.ticks_per_beat_at_tick(head.start_tick);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let arp_ioi_limit = (tpb * 1.05).round().max(1.0) as u64;

        if groups[g_idx].len() == 1
            && is_sequential_arpeggio_pluck(&groups, g_idx, arp_ioi_limit, &head_dir)
        {
            let mut arp_end = g_idx + 1;
            while arp_end < groups.len() && groups[arp_end].len() == 1 && arp_end - g_idx < 48 {
                let d_cur = hctx.dir_ctx.resolve(groups[arp_end][0].start_tick);
                if is_sequential_arpeggio_pluck(&groups, arp_end, arp_ioi_limit, &d_cur)
                    && groups[arp_end][0]
                        .start_tick
                        .saturating_sub(groups[arp_end - 1][0].start_tick)
                        <= arp_ioi_limit
                {
                    arp_end += 1;
                } else {
                    break;
                }
            }
            solve_arpeggio_run(&groups[g_idx..arp_end], hctx, blackboard, &mut cursor, &mut out);
            g_idx = arp_end;
        } else {
            emit_harmony_group(&groups[g_idx], hctx, blackboard, &mut cursor, rng, &mut out);
            g_idx += 1;
        }
    }

    out
}

fn harmony_priority_rank(plan: &ReducedTrackPlan<'_>) -> u8 {
    match plan.stems.first().map_or(StemRole::Other, |s| s.role) {
        StemRole::HarmonyPad => 0,
        StemRole::HarmonyKeys => 1,
        StemRole::HarmonyGuitar => 2,
        _ => 3,
    }
}

fn has_active_lead_track(
    plans: &[ReducedTrackPlan<'_>],
    dir_contexts: &[TrackDirectionContext],
    rearranger: &RearrangerPlan,
) -> bool {
    plans.iter().zip(dir_contexts.iter()).any(|(plan, dc)| {
        plan.kind == BucketKind::Lead
            && plan.stems.iter().any(|stem| {
                rearranger.by_stem_id.get(&stem.id).is_some_and(|prep| {
                    prep.events
                        .iter()
                        .any(|ev| dc.resolve(ev.start_tick).presence != Some(PresenceRole::Tacet))
                })
            })
    })
}

/// Synthesize raw note streams across all reduced tracks using coordinated ensemble passes:
/// `Drums -> Bass -> Lead/Vocal -> Harmony (Pad -> Keys -> Guitar -> Other)`.
pub(crate) fn synthesize_ensemble_raw(
    plans: &[ReducedTrackPlan<'_>],
    dir_contexts: &[TrackDirectionContext],
    env: EnsembleEnv<'_>,
) -> Vec<Vec<RawNote>> {
    let recipe = &env.blueprint.generation_recipe;
    let mut blackboard =
        EnsemblePitchContext::new(has_active_lead_track(plans, dir_contexts, env.rearranger));
    let mut results: Vec<Vec<RawNote>> = vec![Vec::new(); plans.len()];

    blackboard.finalize_bass();

    for (p_idx, plan) in plans.iter().enumerate().filter(|(_, p)| p.is_drum) {
        for &stem in &plan.stems {
            if let Some(prep) = env.rearranger.by_stem_id.get(&stem.id) {
                results[p_idx].extend(synth_drums_with_turnarounds(prep, env));
            }
        }
    }

    blackboard.finalize_bass();

    for (p_idx, plan) in plans
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.is_drum && p.kind == BucketKind::Bass)
    {
        for &stem in &plan.stems {
            if let Some(prep) = env.rearranger.by_stem_id.get(&stem.id) {
                let mut rng = ChaCha8Rng::seed_from_u64(derive_seed_u64(
                    recipe.seed,
                    recipe.seed_slot,
                    &stem.id,
                ));
                results[p_idx].extend(solve_bass_stem(
                    prep,
                    stem,
                    env,
                    &dir_contexts[p_idx],
                    &mut blackboard,
                    &mut rng,
                ));
            }
        }
        blackboard.finalize_harmony();
    }

    blackboard.finalize_bass();

    for (p_idx, plan) in plans
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.is_drum && p.kind == BucketKind::Lead)
    {
        for &stem in &plan.stems {
            if let Some(prep) = env.rearranger.by_stem_id.get(&stem.id) {
                let mut rng = ChaCha8Rng::seed_from_u64(derive_seed_u64(
                    recipe.seed,
                    recipe.seed_slot,
                    &stem.id,
                ));
                results[p_idx].extend(solve_lead_stem(
                    prep,
                    stem,
                    env,
                    &dir_contexts[p_idx],
                    &mut blackboard,
                    &mut rng,
                ));
            }
        }
        blackboard.finalize_harmony();
    }
    blackboard.finalize_lead_rests(env.timing);

    let mut harm_indices: Vec<usize> = plans
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.is_drum && p.kind == BucketKind::Harmony)
        .map(|(idx, _)| idx)
        .collect();
    harm_indices.sort_by_key(|&idx| (harmony_priority_rank(&plans[idx]), idx));

    for p_idx in harm_indices {
        let plan = &plans[p_idx];
        for &stem in &plan.stems {
            if let Some(prep) = env.rearranger.by_stem_id.get(&stem.id) {
                let mut rng = ChaCha8Rng::seed_from_u64(derive_seed_u64(
                    recipe.seed,
                    recipe.seed_slot,
                    &stem.id,
                ));
                results[p_idx].extend(synth_harmony_stem(
                    &HarmonyStemCtx {
                        prepared: prep,
                        stem,
                        track_index: plan.track_index,
                        max_poly: plan.max_polyphony,
                        env,
                        dir_ctx: &dir_contexts[p_idx],
                    },
                    &mut blackboard,
                    &mut rng,
                ));
            }
        }
        blackboard.finalize_harmony();
    }

    results
}
