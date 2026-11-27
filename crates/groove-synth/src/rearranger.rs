use std::cmp::Ordering;
use std::collections::BTreeMap;

use groove_ir::{
    DisciplineMode, PresenceRole, RhythmicEvent, ScaleKind, Section, SectionLabel, SongBlueprint,
    Stem, StemRole,
};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::directions::TrackDirectionContext;
use crate::grid_snap::SnappedEvent;
use crate::modal::semitones_to_diatonic_steps;
use crate::timing::{TimingMap, derive_seed_u64};

/// High-level cadential/structural intent for the end of a bar or phrase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarCadenceGoal {
    None,
    HalfCadenceTension,
    FullPhraseResolve,
    TransitionPickup,
}

/// Structural & orchestral annotations computed per `(stem, bar)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeasureArc {
    pub section_label: SectionLabel,
    pub occurrence: u8,
    pub motif_id: u16,
    pub phrase_pos: u8,
    pub phrase_len: u8,
    pub is_turnaround_bar: bool,
    pub turnaround_start_tick: u64,
    pub cadence_goal: BarCadenceGoal,
    /// `0` = normal; `1..=2` = subtle register/voicing energy lift on recurring Chorus/Drop/Solo.
    pub chorus_lift_tier: u8,
}

/// Abstract diatonic motif cell shared across similar bars and recurring sections.
#[derive(Debug, Clone)]
pub struct MotifSlotSpec {
    pub diatonic_step: i8,
    pub anchor_chord: bool,
    pub allow_modal_color: bool,
}

/// Abstract motif sequence keyed by `(SectionLabel, stem_id, motif_id)` so harmonic changes transpose motifs cleanly.
#[derive(Debug, Clone)]
pub struct MotifTemplate {
    pub slots: Vec<MotifSlotSpec>,
    pub head_bias_deg: i8,
}

/// Preprocessed, repair-checked, and bar-annotated event stream for one stem inside a track plan.
#[derive(Debug, Clone)]
pub struct PreparedStemEvents {
    pub stem_id: String,
    pub role: StemRole,
    pub events: Vec<SnappedEvent>,
    pub measure_arcs: BTreeMap<u32, MeasureArc>,
    pub motif_templates: BTreeMap<u16, MotifTemplate>,
}

/// Full arrangement-level structural plan consumed by `ensemble.rs`.
#[derive(Debug, Clone)]
pub struct RearrangerPlan {
    pub by_stem_id: BTreeMap<String, PreparedStemEvents>,
    pub turnaround_bars: BTreeMap<u32, u64>,
    pub chorus_lift_bars: BTreeMap<u32, u8>,
}

#[derive(Debug, Clone)]
struct BarFingerprint {
    bar: u32,
    onset_mask_16: u16,
    head_count: usize,
    avg_confidence: f64,
    mean_contour_sign: i8,
}

fn sorted_sections(blueprint: &SongBlueprint) -> Vec<&Section> {
    let mut secs: Vec<&Section> = blueprint.sections.iter().collect();
    secs.sort_by(|a, b| {
        a.start_bar
            .cmp(&b.start_bar)
            .then_with(|| a.end_bar.cmp(&b.end_bar))
            .then_with(|| a.id.cmp(&b.id))
    });
    secs
}

fn is_chordal_stem_role(role: StemRole) -> bool {
    matches!(
        role,
        StemRole::HarmonyKeys | StemRole::HarmonyGuitar | StemRole::HarmonyPad | StemRole::Other
    )
}

fn build_bar_fingerprints(
    role: StemRole,
    events: &[SnappedEvent],
    timing: &TimingMap,
) -> BTreeMap<u32, BarFingerprint> {
    let chordal = is_chordal_stem_role(role);
    let mut by_bar: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (idx, item) in events.iter().enumerate() {
        by_bar.entry(item.event.bar).or_default().push(idx);
    }

    let mut out = BTreeMap::new();
    for (bar, idxs) in by_bar {
        let bar_start = timing.bar_start_tick(bar);
        let bar_dur = timing.bar_duration_ticks_at_tick(bar_start).max(1);
        let mut mask = 0u16;
        let mut head_count = 0usize;
        let mut seen_pg: Option<(u32, u64)> = None;
        let mut seen_tick: Option<u64> = None;
        let mut conf_sum = 0.0_f64;
        let mut contour_sum = 0_i32;

        for idx in idxs {
            let item = &events[idx];
            let is_new_head = if chordal
                && let Some(cur) = item.event.poly_group_id
                && let Some((prev, first_t)) = seen_pg
                && cur == prev
                && item.start_tick.saturating_sub(first_t) <= 120
            {
                false
            } else {
                seen_tick != Some(item.start_tick)
            };
            if !is_new_head {
                continue;
            }
            if let Some(cur) = item.event.poly_group_id
                && seen_pg.is_none_or(|(p, t)| p != cur || item.start_tick.saturating_sub(t) > 120)
            {
                seen_pg = Some((cur, item.start_tick));
            }
            seen_tick = Some(item.start_tick);
            head_count += 1;
            conf_sum += item.event.confidence;
            contour_sum += i32::from(item.event.contour_step.unwrap_or(0).signum());

            #[allow(clippy::cast_precision_loss)]
            let rel = (item.start_tick.saturating_sub(bar_start) as f64) / (bar_dur as f64);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let slot = ((rel * 16.0).round() as u32).min(15);
            mask |= 1u16 << slot;
        }

        #[allow(clippy::cast_precision_loss)]
        let avg_confidence = if head_count == 0 {
            0.0
        } else {
            conf_sum / (head_count as f64)
        };
        let mean_contour_sign = match contour_sum.cmp(&0) {
            Ordering::Greater => 1,
            Ordering::Less => -1,
            Ordering::Equal => 0,
        };
        out.insert(
            bar,
            BarFingerprint {
                bar,
                onset_mask_16: mask,
                head_count,
                avg_confidence,
                mean_contour_sign,
            },
        );
    }
    out
}

fn bar_similarity(a: &BarFingerprint, b: &BarFingerprint) -> f64 {
    let union = (a.onset_mask_16 | b.onset_mask_16).count_ones();
    if union == 0 {
        return 1.0;
    }
    let inter = (a.onset_mask_16 & b.onset_mask_16).count_ones();
    let jaccard = f64::from(inter) / f64::from(union);
    let count_ratio = if a.head_count == 0 && b.head_count == 0 {
        1.0
    } else {
        let min_c = a.head_count.min(b.head_count);
        let max_c = a.head_count.max(b.head_count).max(1);
        f64::from(u32::try_from(min_c).unwrap_or(16))
            / f64::from(u32::try_from(max_c).unwrap_or(16))
    };
    let contour_bonus = if a.mean_contour_sign == b.mean_contour_sign {
        0.10
    } else {
        0.0
    };
    (0.65 * jaccard + 0.25 * count_ratio + contour_bonus).min(1.0)
}

fn clone_bar_events_to_target_bar(
    events: &[SnappedEvent],
    donor_bar: u32,
    target_bar: u32,
    timing: &TimingMap,
) -> Vec<SnappedEvent> {
    let donor_start = timing.bar_start_tick(donor_bar);
    let target_start = timing.bar_start_tick(target_bar);
    let donor_len = timing.bar_duration_ticks_at_tick(donor_start).max(1);
    let target_len = timing.bar_duration_ticks_at_tick(target_start).max(1);

    let target_tpb = crate::timing::ticks_per_beat(timing.time_sig_at_bar(target_bar)).max(1.0);
    let mut cloned = Vec::new();
    for item in events {
        if item.event.bar != donor_bar {
            continue;
        }
        let rel_ticks = item.start_tick.saturating_sub(donor_start);
        let scaled_rel = if donor_len == target_len {
            rel_ticks
        } else {
            u64::try_from(u128::from(rel_ticks) * u128::from(target_len) / u128::from(donor_len))
                .unwrap_or(rel_ticks)
        };
        let clamped_rel = scaled_rel.min(target_len.saturating_sub(1));
        let new_start = target_start.saturating_add(clamped_rel);
        #[allow(clippy::cast_precision_loss)]
        let new_snapped_beat_in_bar = (clamped_rel as f64) / target_tpb;
        let new_beat_pos = 1.0 + new_snapped_beat_in_bar;
        let new_tick_in_bar = u32::try_from(clamped_rel).unwrap_or(15_360).min(15_360);
        let new_ev = RhythmicEvent {
            bar: target_bar,
            beat_pos: new_beat_pos,
            tick_in_bar: new_tick_in_bar,
            poly_group_id: item
                .event
                .poly_group_id
                .map(|pg| pg ^ target_bar.wrapping_mul(0x9E37_79B9)),
            ..item.event.clone()
        };
        cloned.push(SnappedEvent {
            event: new_ev,
            start_tick: new_start,
            dur_ticks: item.dur_ticks.min(target_len.saturating_sub(clamped_rel).max(1)),
            snapped_beat_in_bar: new_snapped_beat_in_bar,
            sub_grid: item.sub_grid,
            is_strong_beat: item.is_strong_beat,
        });
    }
    cloned
}

fn collect_active_drum_bars(
    snapped_by_stem: &BTreeMap<String, (&Stem, Vec<SnappedEvent>, &TrackDirectionContext)>,
) -> BTreeMap<u32, usize> {
    let mut counts = BTreeMap::new();
    for (stem, events, _) in snapped_by_stem.values() {
        if !stem.role.is_drum() {
            continue;
        }
        for item in events {
            *counts.entry(item.event.bar).or_insert(0) += 1;
        }
    }
    counts
}

struct DropoutRepairCtx<'a> {
    sections: &'a [&'a Section],
    drum_bars: &'a BTreeMap<u32, usize>,
    has_any_drums: bool,
    mode: DisciplineMode,
    timing: &'a TimingMap,
}

fn maybe_repair_partial_dropouts(
    stem: &Stem,
    events: &mut Vec<SnappedEvent>,
    dir_ctx: &TrackDirectionContext,
    ctx: &DropoutRepairCtx<'_>,
) {
    if ctx.mode != DisciplineMode::Conservatory || stem.role.is_drum() {
        return;
    }

    let fps = build_bar_fingerprints(stem.role, events, ctx.timing);
    let mut additions: Vec<SnappedEvent> = Vec::new();
    let mut replace_bars: Vec<u32> = Vec::new();

    for sec in ctx.sections {
        let stem_e = sec
            .per_stem_energy
            .get(&stem.id)
            .copied()
            .unwrap_or(stem.overall_energy);
        if stem_e < 0.20 || sec.end_bar.saturating_sub(sec.start_bar) < 3 {
            continue;
        }

        let mut healthy: Vec<&BarFingerprint> = (sec.start_bar..sec.end_bar)
            .filter_map(|b| fps.get(&b))
            .filter(|fp| fp.head_count >= 3 && fp.avg_confidence >= 0.55)
            .collect();
        if healthy.len() < 2 {
            continue;
        }
        healthy.sort_by(|a, b| {
            b.avg_confidence
                .total_cmp(&a.avg_confidence)
                .then_with(|| a.bar.cmp(&b.bar))
        });

        for b in sec.start_bar..sec.end_bar {
            let is_dropout = match fps.get(&b) {
                None => true,
                Some(fp) => fp.head_count <= 1 && fp.avg_confidence < 0.65,
            };
            if !is_dropout || (ctx.has_any_drums && ctx.drum_bars.get(&b).copied().unwrap_or(0) < 2)
            {
                continue;
            }
            let b_start = ctx.timing.bar_start_tick(b);
            let b_mid = b_start.saturating_add(ctx.timing.bar_duration_ticks_at_tick(b_start) / 2);
            if matches!(
                dir_ctx.resolve(b_start).presence,
                Some(PresenceRole::Tacet | PresenceRole::Sparse)
            ) || matches!(
                dir_ctx.resolve(b_mid).presence,
                Some(PresenceRole::Tacet | PresenceRole::Sparse)
            ) {
                continue;
            }

            let target_parity = (b.saturating_sub(sec.start_bar)) % 2;
            let donor = healthy
                .iter()
                .find(|fp| (fp.bar.saturating_sub(sec.start_bar)) % 2 == target_parity)
                .copied()
                .unwrap_or(healthy[0]);

            replace_bars.push(b);
            additions.extend(clone_bar_events_to_target_bar(
                events,
                donor.bar,
                b,
                ctx.timing,
            ));
        }
    }

    if !additions.is_empty() {
        events.retain(|item| !replace_bars.contains(&item.event.bar));
        events.extend(additions);
        events.sort_by(|a, b| {
            a.start_tick
                .cmp(&b.start_tick)
                .then_with(|| a.event.voice_index.cmp(&b.event.voice_index))
        });
    }
}

struct MotifBuildArgs<'a> {
    stem_role: StemRole,
    is_variant: bool,
    donor_events: &'a [&'a SnappedEvent],
    base_template: Option<&'a MotifTemplate>,
    source_scale: ScaleKind,
    hubris: f64,
    mode: DisciplineMode,
}

fn extract_head_events<'a>(role: StemRole, donor_events: &'a [&'a SnappedEvent]) -> Vec<&'a SnappedEvent> {
    let chordal = is_chordal_stem_role(role);
    let mut head_events = Vec::new();
    let mut seen_pg: Option<(u32, u64)> = None;
    let mut seen_tick: Option<u64> = None;
    for &item in donor_events {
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
            if let Some(cur) = item.event.poly_group_id
                && seen_pg.is_none_or(|(p, t)| p != cur || item.start_tick.saturating_sub(t) > 120)
            {
                seen_pg = Some((cur, item.start_tick));
            }
            seen_tick = Some(item.start_tick);
            head_events.push(item);
        }
    }
    head_events
}

fn build_motif_template(args: &MotifBuildArgs<'_>, rng: &mut ChaCha8Rng) -> MotifTemplate {
    if args.donor_events.is_empty() {
        return MotifTemplate {
            slots: Vec::new(),
            head_bias_deg: 0,
        };
    }

    let head_events = extract_head_events(args.stem_role, args.donor_events);

    if args.is_variant
        && let Some(base) = args.base_template
        && !base.slots.is_empty()
    {
        let mut slots = base.slots.clone();
        if slots.len() < head_events.len() {
            for item in &head_events[slots.len()..] {
                let raw_step = semitones_to_diatonic_steps(
                    item.event.contour_step.unwrap_or(0),
                    args.source_scale,
                );
                slots.push(MotifSlotSpec {
                    diatonic_step: raw_step,
                    anchor_chord: item.is_strong_beat || item.event.accent_weight >= 0.75,
                    allow_modal_color: !item.is_strong_beat,
                });
            }
        }
        let tail_start = (slots.len() * 2) / 3;
        for slot in slots.iter_mut().skip(tail_start) {
            if args.hubris >= 0.25 && rng.random_bool((0.40 + 0.45 * args.hubris).min(0.85)) {
                let delta: i8 = if rng.random_bool(0.5) { 1 } else { -1 };
                slot.diatonic_step = (slot.diatonic_step + delta).clamp(-4, 4);
                slot.allow_modal_color = true;
            }
        }
        return MotifTemplate {
            slots,
            head_bias_deg: base.head_bias_deg,
        };
    }

    let head_bias_deg = if args.hubris >= 0.35 && args.mode != DisciplineMode::TotalPaskovich {
        let choices = [0i8, 0, 2, -2, 4];
        choices[rng.random_range(0..choices.len())]
    } else {
        0
    };

    let mut slots = Vec::with_capacity(head_events.len());
    for (idx, item) in head_events.iter().enumerate() {
        let raw_step = semitones_to_diatonic_steps(
            item.event.contour_step.unwrap_or(0),
            args.source_scale,
        );
        let step = if idx == 0 {
            0
        } else if args.hubris <= 0.08 || args.mode == DisciplineMode::TotalPaskovich {
            raw_step
        } else {
            let mut cur_step = raw_step;
            let prev_ev = &head_events[idx - 1].event;
            let rapid_same_register_repeat = raw_step == 0
                && (item.event.beat_pos - prev_ev.beat_pos).abs() <= 0.60
                && item
                    .event
                    .pitch_register_norm
                    .zip(prev_ev.pitch_register_norm)
                    .is_some_and(|(a, b)| (a - b).abs() <= 0.05);
            let is_large_bass_leap = args.stem_role == StemRole::Bass
                && matches!(item.event.contour_step, Some(12 | -12 | 7 | -7));
            if !is_large_bass_leap
                && !rapid_same_register_repeat
                && rng.random_bool((args.hubris * 0.65).clamp(0.0, 0.78))
            {
                let max_jit = if args.hubris >= 0.65 { 2i8 } else { 1i8 };
                let jit = i8::try_from(rng.random_range(-i32::from(max_jit)..=i32::from(max_jit)))
                    .unwrap_or(0);
                // Keep walking/leaping lines moving in their intended direction when raw_step != 0.
                if raw_step != 0 && (cur_step + jit) * raw_step <= 0 {
                    cur_step = raw_step.signum();
                } else {
                    cur_step = (cur_step + jit).clamp(-5, 5);
                }
            }
            cur_step
        };

        let anchor_chord = item.is_strong_beat || item.event.accent_weight >= 0.75;
        let allow_modal_color =
            !anchor_chord || (args.hubris >= 0.45 && idx > 0 && idx + 1 < head_events.len());
        slots.push(MotifSlotSpec {
            diatonic_step: step,
            anchor_chord,
            allow_modal_color,
        });
    }

    MotifTemplate {
        slots,
        head_bias_deg,
    }
}

fn compute_global_section_tables(
    sections: &[&Section],
    mode: DisciplineMode,
    timing: &TimingMap,
) -> (
    BTreeMap<String, u8>,
    BTreeMap<u32, u64>,
    BTreeMap<u32, u8>,
) {
    let mut sec_occ_map = BTreeMap::new();
    let mut first_occ_by_label: BTreeMap<SectionLabel, (u8, f64)> = BTreeMap::new();
    let mut sec_base_energy = BTreeMap::new();

    for sec in sections {
        let entry = first_occ_by_label.entry(sec.label).or_insert((0, sec.energy_score));
        let occ = entry.0;
        sec_occ_map.insert(sec.id.clone(), occ);
        sec_base_energy.insert(sec.id.clone(), entry.1);
        entry.0 = entry.0.saturating_add(1);
    }

    let mut turnaround_bars = BTreeMap::new();
    let mut chorus_lift_bars = BTreeMap::new();

    for (s_idx, sec) in sections.iter().enumerate() {
        let sec_len = sec.end_bar.saturating_sub(sec.start_bar).max(1);
        let phrase_len = if sec_len >= 4 { 4 } else { sec_len };
        let next_energy = sections
            .get(s_idx + 1)
            .map_or(sec.energy_score, |n| n.energy_score);
        let occ = sec_occ_map.get(&sec.id).copied().unwrap_or(0);
        let first_e = sec_base_energy.get(&sec.id).copied().unwrap_or(sec.energy_score);
        let lift_tier = if mode != DisciplineMode::TotalPaskovich
            && occ >= 1
            && matches!(
                sec.label,
                SectionLabel::Chorus
                    | SectionLabel::Drop
                    | SectionLabel::Solo
                    | SectionLabel::PreChorus
            )
            && sec.energy_score + 0.03 >= first_e
        {
            if sec.energy_score >= first_e + 0.08 {
                2
            } else {
                1
            }
        } else {
            0
        };

        for bar in sec.start_bar..sec.end_bar {
            let b_in_sec = bar.saturating_sub(sec.start_bar);
            let phrase_pos = b_in_sec % phrase_len;
            let is_phrase_end = phrase_pos.saturating_add(1) == phrase_len;
            let is_sec_end = bar.saturating_add(1) >= sec.end_bar;
            if is_phrase_end || (is_sec_end && next_energy > sec.energy_score) {
                let b_start = timing.bar_start_tick(bar);
                let b_dur = timing.bar_duration_ticks_at_tick(b_start);
                let tpb = timing.ticks_per_beat_at_tick(b_start);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let pickup_span = (tpb * 1.25).round().max(1.0) as u64;
                let turn_tick = b_start.saturating_add(b_dur.saturating_sub(pickup_span));
                turnaround_bars.insert(bar, turn_tick);
            }
            if lift_tier > 0 {
                chorus_lift_bars.insert(bar, lift_tier);
            }
        }
    }

    (sec_occ_map, turnaround_bars, chorus_lift_bars)
}

struct StemClusterCfg<'a> {
    blueprint: &'a SongBlueprint,
    timing: &'a TimingMap,
    sections: &'a [&'a Section],
    sec_occ_map: &'a BTreeMap<String, u8>,
    turnaround_bars: &'a BTreeMap<u32, u64>,
    chorus_lift_bars: &'a BTreeMap<u32, u8>,
}

type FamilyCanonicalEntry = Vec<(u16, BarFingerprint)>;

fn resolve_bar_motif_id(
    bar: u32,
    phrase_pos: u32,
    sec_label: SectionLabel,
    fps: &BTreeMap<u32, BarFingerprint>,
    family_canonicals: &mut BTreeMap<(SectionLabel, u32), FamilyCanonicalEntry>,
    next_motif_id: &mut u16,
) -> (u16, Option<u16>) {
    let slot_bucket = phrase_pos % 2;
    let Some(fp) = fps.get(&bar) else {
        return (0, None);
    };
    let entry = family_canonicals
        .entry((sec_label, slot_bucket))
        .or_insert_with(|| {
            let id = *next_motif_id;
            *next_motif_id = next_motif_id.saturating_add(1);
            vec![(id, fp.clone())]
        });

    let best_match = entry
        .iter()
        .enumerate()
        .map(|(idx, (_, cand))| (idx, bar_similarity(fp, cand)))
        .max_by(|a, b| a.1.total_cmp(&b.1));

    let motif_id = if let Some((idx, sim)) = best_match
        && sim >= 0.58
    {
        entry[idx].0
    } else {
        let new_id = *next_motif_id;
        *next_motif_id = next_motif_id.saturating_add(1);
        entry.push((new_id, fp.clone()));
        new_id
    };
    let base_id = (entry[0].0 != motif_id).then_some(entry[0].0);
    (motif_id, base_id)
}

fn annotate_stem_bars_and_motifs(
    stem: &Stem,
    events: &[SnappedEvent],
    dir_ctx: &TrackDirectionContext,
    cfg: &StemClusterCfg<'_>,
) -> (BTreeMap<u32, MeasureArc>, BTreeMap<u16, MotifTemplate>) {
    let recipe = &cfg.blueprint.generation_recipe;
    let fps = build_bar_fingerprints(stem.role, events, cfg.timing);
    let mut measure_arcs = BTreeMap::new();
    let mut motif_templates: BTreeMap<u16, MotifTemplate> = BTreeMap::new();
    let mut family_canonicals: BTreeMap<(SectionLabel, u32), FamilyCanonicalEntry> = BTreeMap::new();
    let mut next_motif_id = 1u16;

    for (s_idx, sec) in cfg.sections.iter().enumerate() {
        let sec_len = sec.end_bar.saturating_sub(sec.start_bar).max(1);
        let phrase_len = if sec_len >= 4 { 4 } else { sec_len };
        let occ = cfg.sec_occ_map.get(&sec.id).copied().unwrap_or(0);
        let next_energy = cfg
            .sections
            .get(s_idx + 1)
            .map_or(sec.energy_score, |n| n.energy_score);

        for bar in sec.start_bar..sec.end_bar {
            let b_in_sec = bar.saturating_sub(sec.start_bar);
            let phrase_pos = b_in_sec % phrase_len;
            let is_sec_end = bar.saturating_add(1) >= sec.end_bar;
            let is_phrase_end = phrase_pos.saturating_add(1) == phrase_len;
            let turn_tick = cfg.turnaround_bars.get(&bar).copied().unwrap_or(u64::MAX);
            let dir_b = dir_ctx.resolve(cfg.timing.bar_start_tick(bar));
            let allow_lift = dir_b.octave_shift.is_none() && dir_b.voicing.is_none();
            let raw_lift = if allow_lift {
                cfg.chorus_lift_bars.get(&bar).copied().unwrap_or(0)
            } else {
                0
            };

            let cadence_goal = if is_sec_end && next_energy > sec.energy_score + 0.08 {
                BarCadenceGoal::TransitionPickup
            } else if is_sec_end || is_phrase_end {
                BarCadenceGoal::FullPhraseResolve
            } else if phrase_len == 4 && phrase_pos == 1 {
                BarCadenceGoal::HalfCadenceTension
            } else {
                BarCadenceGoal::None
            };

            let (motif_id, base_id) = resolve_bar_motif_id(
                bar,
                phrase_pos,
                sec.label,
                &fps,
                &mut family_canonicals,
                &mut next_motif_id,
            );

            if motif_id != 0 && !motif_templates.contains_key(&motif_id) {
                let donor_slice: Vec<&SnappedEvent> =
                    events.iter().filter(|item| item.event.bar == bar).collect();
                let base_tmpl = base_id.and_then(|id| motif_templates.get(&id)).cloned();
                let mut rng = ChaCha8Rng::seed_from_u64(derive_seed_u64(
                    recipe.seed,
                    recipe.seed_slot,
                    &format!("motif:{:?}:{motif_id}:{}", sec.label, stem.id),
                ));
                let tmpl = build_motif_template(
                    &MotifBuildArgs {
                        stem_role: stem.role,
                        is_variant: base_id.is_some(),
                        donor_events: &donor_slice,
                        base_template: base_tmpl.as_ref(),
                        source_scale: cfg.blueprint.source_meta.detected_scale,
                        hubris: recipe.melodic_mutation.clamp(0.0, 1.0),
                        mode: recipe.discipline_mode,
                    },
                    &mut rng,
                );
                motif_templates.insert(motif_id, tmpl);
            }

            measure_arcs.insert(
                bar,
                MeasureArc {
                    section_label: sec.label,
                    occurrence: occ,
                    motif_id,
                    phrase_pos: u8::try_from(phrase_pos).unwrap_or(0),
                    phrase_len: u8::try_from(phrase_len).unwrap_or(4),
                    is_turnaround_bar: turn_tick != u64::MAX,
                    turnaround_start_tick: turn_tick,
                    cadence_goal,
                    chorus_lift_tier: raw_lift,
                },
            );
        }
    }

    (measure_arcs, motif_templates)
}

impl RearrangerPlan {
    /// Analyze measures, cluster motifs across bars and recurring sections, repair energy-gated
    /// dropouts, and tag turnaround / chorus lift arcs without touching `SongBlueprint` order.
    #[must_use]
    pub fn build(
        blueprint: &SongBlueprint,
        timing: &TimingMap,
        snapped_by_stem: BTreeMap<String, (&Stem, Vec<SnappedEvent>, &TrackDirectionContext)>,
    ) -> Self {
        let sections = sorted_sections(blueprint);
        let mode = blueprint.generation_recipe.discipline_mode;
        let drum_bars = collect_active_drum_bars(&snapped_by_stem);
        let has_any_drums = snapped_by_stem.values().any(|(st, _, _)| st.role.is_drum());
        let (sec_occ_map, turnaround_bars, chorus_lift_bars) =
            compute_global_section_tables(&sections, mode, timing);

        let repair_ctx = DropoutRepairCtx {
            sections: &sections,
            drum_bars: &drum_bars,
            has_any_drums,
            mode,
            timing,
        };
        let cluster_cfg = StemClusterCfg {
            blueprint,
            timing,
            sections: &sections,
            sec_occ_map: &sec_occ_map,
            turnaround_bars: &turnaround_bars,
            chorus_lift_bars: &chorus_lift_bars,
        };

        let mut by_stem_id = BTreeMap::new();
        for (stem_id, (stem, mut events, dir_ctx)) in snapped_by_stem {
            maybe_repair_partial_dropouts(stem, &mut events, dir_ctx, &repair_ctx);
            let (measure_arcs, motif_templates) =
                annotate_stem_bars_and_motifs(stem, &events, dir_ctx, &cluster_cfg);

            by_stem_id.insert(
                stem_id,
                PreparedStemEvents {
                    stem_id: stem.id.clone(),
                    role: stem.role,
                    events,
                    measure_arcs,
                    motif_templates,
                },
            );
        }

        Self {
            by_stem_id,
            turnaround_bars,
            chorus_lift_bars,
        }
    }
}
