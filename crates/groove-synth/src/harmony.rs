use std::collections::BTreeMap;

use groove_ir::{ChordEvent, ChordQuality, DisciplineMode, ScaleKind, SectionLabel, SongBlueprint};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::modal::{
    ModalProfile, collect_next_guide_pcs, diatonic_chord_pcs, diatonic_triad_pcs,
    scale_pitch_classes,
};
use crate::timing::{TimingMap, derive_seed_u64};
use crate::types::CompiledSectionMarker;

/// Structural role of a harmonic slot within a multi-bar metric phrase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PhraseSlotRole {
    Opening,
    Continuation,
    PreCadence,
    Cadence,
}

/// Concrete chord resolved in `target_key` + `target_scale` with modal color and voice-leading targets.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedChord {
    pub start_tick: u64,
    pub end_tick: u64,
    pub bar: u32,
    pub phrase_role: PhraseSlotRole,
    pub degree: u8,
    pub root_pc: u8,
    pub bass_pc: u8,
    /// Full harmonic pitch classes (including optional 7th/9th extensions).
    pub chord_pcs: Vec<u8>,
    /// Core triad/power pitch classes `(root, 3rd/sus, 5th)` free of upper extensions.
    pub triad_pcs: Vec<u8>,
    /// Characteristic pitch classes of the active mode safe to highlight over this chord.
    pub color_pcs: Vec<u8>,
    /// Target guide-tone pitch classes (`3rd`, `7th`, `color`) belonging to the upcoming chord.
    pub next_guide_pcs: Vec<u8>,
    pub scale_pcs: [u8; 7],
    pub tension: f64,
    pub confidence: f64,
}

fn quality_intervals(quality: ChordQuality) -> &'static [u8] {
    match quality {
        ChordQuality::Maj => &[0, 4, 7],
        ChordQuality::Min => &[0, 3, 7],
        ChordQuality::Dim => &[0, 3, 6],
        ChordQuality::Aug => &[0, 4, 8],
        ChordQuality::Sus2 => &[0, 2, 7],
        ChordQuality::Sus4 => &[0, 5, 7],
        ChordQuality::Dom7 => &[0, 4, 7, 10],
        ChordQuality::Maj7 => &[0, 4, 7, 11],
        ChordQuality::Min7 => &[0, 3, 7, 10],
        ChordQuality::Min7b5 => &[0, 3, 6, 10],
        ChordQuality::Dim7 => &[0, 3, 6, 9],
        ChordQuality::Add9 => &[0, 2, 4, 7],
        ChordQuality::Sus47 => &[0, 5, 7, 10],
        ChordQuality::Power => &[0, 7],
    }
}

fn triad_slice_for_quality(root_pc: u8, quality: ChordQuality) -> Vec<u8> {
    let ivs = match quality {
        ChordQuality::Maj | ChordQuality::Dom7 | ChordQuality::Maj7 | ChordQuality::Add9 => {
            &[0u8, 4, 7][..]
        }
        ChordQuality::Min | ChordQuality::Min7 => &[0u8, 3, 7][..],
        ChordQuality::Dim | ChordQuality::Min7b5 | ChordQuality::Dim7 => &[0u8, 3, 6][..],
        ChordQuality::Aug => &[0u8, 4, 8][..],
        ChordQuality::Sus2 => &[0u8, 2, 7][..],
        ChordQuality::Sus4 | ChordQuality::Sus47 => &[0u8, 5, 7][..],
        ChordQuality::Power => &[0u8, 7][..],
    };
    ivs.iter().map(|&iv| (root_pc + iv) % 12).collect()
}

fn chord_pcs_from_quality(root_pc: u8, quality: ChordQuality) -> (Vec<u8>, Vec<u8>) {
    let triad = triad_slice_for_quality(root_pc, quality);
    let pcs: Vec<u8> = quality_intervals(quality)
        .iter()
        .map(|&iv| (root_pc + iv) % 12)
        .collect();
    (pcs, triad)
}

fn sanitize_source_chord(
    chord: &ChordEvent,
    scale_pcs: [u8; 7],
    source_scale: ScaleKind,
    profile: ModalProfile,
    mode: DisciplineMode,
) -> (u8, Vec<u8>, Vec<u8>) {
    let mode_changed = profile.scale != source_scale;
    if mode == DisciplineMode::TotalPaskovich && !mode_changed {
        let base_pc = scale_pcs[usize::from(chord.degree.saturating_sub(1)) % 7];
        let root_pc = u8::try_from((i16::from(base_pc) + i16::from(chord.accidental)).rem_euclid(12))
            .unwrap_or(0);
        let (pcs, triad) = chord_pcs_from_quality(root_pc, chord.quality);
        return (chord.degree, pcs, triad);
    }

    let strip_accidental = (mode == DisciplineMode::Conservatory && chord.confidence < 0.85)
        || (mode_changed && mode != DisciplineMode::TotalPaskovich);
    let eff_acc = if strip_accidental { 0 } else { chord.accidental };
    let deg = profile.stabilize_degree(chord.degree, chord.confidence, mode);
    let base_pc = scale_pcs[usize::from(deg.saturating_sub(1)) % 7];
    let root_pc = u8::try_from((i16::from(base_pc) + i16::from(eff_acc)).rem_euclid(12)).unwrap_or(0);

    let add_7th = match mode {
        DisciplineMode::Conservatory => {
            (deg == 5 && chord.tension >= 0.60)
                || (chord.tension >= 0.82
                    && matches!(
                        chord.quality,
                        ChordQuality::Dom7 | ChordQuality::Min7 | ChordQuality::Maj7
                    ))
        }
        DisciplineMode::SlightlyPaskovich => chord.tension >= 0.58,
        DisciplineMode::TotalPaskovich => chord.tension >= 0.45,
    };

    if !mode_changed
        && eff_acc == 0
        && matches!(
            chord.quality,
            ChordQuality::Sus2 | ChordQuality::Sus4 | ChordQuality::Power
        )
    {
        let (mut pcs, triad) = chord_pcs_from_quality(root_pc, chord.quality);
        if add_7th {
            let seventh = scale_pcs[(usize::from(deg.saturating_sub(1)) + 6) % 7];
            if !pcs.contains(&seventh) {
                pcs.push(seventh);
            }
        }
        return (deg, pcs, triad);
    }

    let is_jazz_drift = matches!(
        chord.quality,
        ChordQuality::Dim7 | ChordQuality::Min7b5 | ChordQuality::Aug | ChordQuality::Sus47
    ) || (chord.quality == ChordQuality::Dom7 && deg != 5)
        || (matches!(
            chord.quality,
            ChordQuality::Maj7 | ChordQuality::Min7 | ChordQuality::Add9
        ) && chord.tension < 0.65);

    if eff_acc == 0 && (mode_changed || mode == DisciplineMode::Conservatory || is_jazz_drift) {
        let triad = diatonic_triad_pcs(scale_pcs, deg);
        let pcs = diatonic_chord_pcs(scale_pcs, deg, add_7th, false);
        return (deg, pcs, triad);
    }

    let (pcs, triad) = chord_pcs_from_quality(root_pc, chord.quality);
    (deg, pcs, triad)
}

#[derive(Clone, Copy)]
struct SlotHarmonicCtx {
    idx: usize,
    bar_in_phrase: u32,
    sub_slot: u32,
    phrase_role: PhraseSlotRole,
    section_label: SectionLabel,
    is_section_downbeat: bool,
    is_section_end: bool,
    prev_degree: u8,
    scale_pcs: [u8; 7],
    source_scale: ScaleKind,
    profile: ModalProfile,
    heresy: f64,
}

fn pick_modal_degree(ctx: &SlotHarmonicCtx, chord: &ChordEvent, rng: &mut ChaCha8Rng) -> u8 {
    let profile = ctx.profile;
    match ctx.phrase_role {
        PhraseSlotRole::Opening => {
            if ctx.is_section_downbeat && chord.tension < 0.72 {
                return 1;
            }
            for &cand in profile.opening_degrees {
                if cand == 1 || (cand != ctx.prev_degree && rng.random_bool(0.45)) {
                    return cand;
                }
            }
            1
        }
        PhraseSlotRole::Cadence => {
            let mut scored: Vec<(u8, u8)> = profile
                .cadential_degrees
                .iter()
                .enumerate()
                .map(|(rank, &cand)| {
                    let repeat_pen = u8::from(cand == ctx.prev_degree) * 6;
                    let high_tension_bias = u8::from(!(chord.tension >= 0.60 && rank == 0));
                    (repeat_pen + high_tension_bias + u8::try_from(rank).unwrap_or(4), cand)
                })
                .collect();
            scored.sort_unstable();
            if rng.random_bool(0.75) || scored.len() == 1 {
                scored[0].1
            } else {
                scored[rng.random_range(0..scored.len().min(2))].1
            }
        }
        PhraseSlotRole::Continuation | PhraseSlotRole::PreCadence => {
            let mut scored: Vec<(u8, u8)> = profile
                .mid_phrase_degrees
                .iter()
                .map(|&cand| {
                    let pc_prev =
                        i16::from(ctx.scale_pcs[usize::from(ctx.prev_degree.saturating_sub(1)) % 7]);
                    let pc_cand = i16::from(ctx.scale_pcs[usize::from(cand.saturating_sub(1)) % 7]);
                    let diff = (pc_cand - pc_prev).abs();
                    let dist = u8::try_from(diff.min(12 - diff)).unwrap_or(12);
                    let repeat_pen = u8::from(cand == ctx.prev_degree) * 6;
                    let color_pen = u8::from(!profile.color_degrees.contains(&cand)) * 2;
                    (dist + repeat_pen + color_pen, cand)
                })
                .collect();
            scored.sort_unstable();
            let top = scored.len().min(3);
            scored[rng.random_range(0..top)].1
        }
    }
}

fn resolve_low_heresy_slot(
    ctx: &SlotHarmonicCtx,
    chord: &ChordEvent,
    mode: DisciplineMode,
    family_motif: &mut BTreeMap<(SectionLabel, u32, u32, u8), u8>,
    rng: &mut ChaCha8Rng,
) -> (u8, Vec<u8>, Vec<u8>) {
    let sub_prob = match mode {
        DisciplineMode::Conservatory => (ctx.heresy * 0.90).clamp(0.0, 0.45),
        DisciplineMode::SlightlyPaskovich => (ctx.heresy * 1.15).clamp(0.0, 0.70),
        DisciplineMode::TotalPaskovich => (ctx.heresy * 1.40).clamp(0.0, 0.85),
    };
    let key = (ctx.section_label, ctx.bar_in_phrase, ctx.sub_slot, chord.degree);
    let deg = if mode == DisciplineMode::Conservatory
        && let Some(&memorized) = family_motif.get(&key)
        && !(ctx.is_section_end && ctx.phrase_role == PhraseSlotRole::Cadence)
    {
        memorized
    } else {
        let base = if ctx.is_section_downbeat && chord.tension < 0.55 {
            1
        } else if ctx.phrase_role == PhraseSlotRole::Cadence
            && mode != DisciplineMode::TotalPaskovich
            && rng.random_bool((ctx.heresy * 0.85).clamp(0.0, 0.75))
        {
            pick_modal_degree(ctx, chord, rng)
        } else if rng.random_bool(sub_prob) {
            ctx.profile.substitute_degree(chord.degree, mode)
        } else {
            chord.degree
        };
        let clean = ctx.profile.stabilize_degree(base, chord.confidence, mode);
        family_motif.insert(key, clean);
        clean
    };

    let mode_changed = ctx.profile.scale != ctx.source_scale;
    let add_7th = match mode {
        DisciplineMode::Conservatory => {
            (deg == 5 && chord.tension >= 0.60)
                || (chord.tension >= 0.85 && rng.random_bool(ctx.heresy))
        }
        DisciplineMode::SlightlyPaskovich => chord.tension >= 0.62,
        DisciplineMode::TotalPaskovich => {
            chord.tension >= 0.40 && rng.random_bool((0.35 + ctx.heresy).min(0.95))
        }
    };
    let add_9th = match mode {
        DisciplineMode::Conservatory => false,
        DisciplineMode::SlightlyPaskovich => chord.tension >= 0.85 && rng.random_bool(0.50),
        DisciplineMode::TotalPaskovich => {
            chord.tension >= 0.72 && rng.random_bool((ctx.heresy * 1.2).min(0.85))
        }
    };

    if !mode_changed
        && deg == chord.degree
        && chord.accidental == 0
        && !add_7th
        && !add_9th
        && mode == DisciplineMode::TotalPaskovich
    {
        let root_pc = ctx.scale_pcs[usize::from(deg.saturating_sub(1)) % 7];
        let (pcs, triad) = chord_pcs_from_quality(root_pc, chord.quality);
        return (deg, pcs, triad);
    }

    let triad = diatonic_triad_pcs(ctx.scale_pcs, deg);
    let pcs = diatonic_chord_pcs(ctx.scale_pcs, deg, add_7th, add_9th);
    (deg, pcs, triad)
}

fn resolve_high_heresy_slot(
    ctx: &SlotHarmonicCtx,
    chord: &ChordEvent,
    mode: DisciplineMode,
    family_motif: &mut BTreeMap<(SectionLabel, u32, u32, u8), u8>,
    rng: &mut ChaCha8Rng,
) -> (u8, Vec<u8>, Vec<u8>) {
    let key = (ctx.section_label, ctx.bar_in_phrase, ctx.sub_slot, chord.degree);
    let deg = match mode {
        DisciplineMode::Conservatory => {
            if ctx.is_section_end && ctx.phrase_role == PhraseSlotRole::Cadence {
                ctx.profile.cadential_degrees[0]
            } else if let Some(&memorized) = family_motif.get(&key) {
                if ctx.phrase_role == PhraseSlotRole::PreCadence
                    && ctx.heresy >= 0.82
                    && rng.random_bool(0.30)
                {
                    pick_modal_degree(ctx, chord, rng)
                } else {
                    memorized
                }
            } else {
                let d = pick_modal_degree(ctx, chord, rng);
                family_motif.insert(key, d);
                d
            }
        }
        DisciplineMode::SlightlyPaskovich => {
            if let Some(&memorized) = family_motif.get(&key)
                && (ctx.phrase_role == PhraseSlotRole::Opening || rng.random_bool(0.65))
            {
                memorized
            } else {
                let d = pick_modal_degree(ctx, chord, rng);
                family_motif.entry(key).or_insert(d);
                d
            }
        }
        DisciplineMode::TotalPaskovich => {
            if ctx.idx == 0 && chord.tension < 0.5 {
                1
            } else {
                pick_modal_degree(ctx, chord, rng)
            }
        }
    };

    let add_7th = match mode {
        DisciplineMode::Conservatory => {
            (deg == ctx.profile.cadential_degrees[0] && chord.tension >= 0.58)
                || chord.tension >= 0.82
        }
        DisciplineMode::SlightlyPaskovich => {
            chord.tension >= 0.60
                || (ctx.phrase_role == PhraseSlotRole::Cadence && rng.random_bool(0.5))
        }
        DisciplineMode::TotalPaskovich => {
            chord.tension >= 0.35 || rng.random_bool((ctx.heresy * 0.65).min(0.9))
        }
    };
    let add_9th = match mode {
        DisciplineMode::Conservatory => false,
        DisciplineMode::SlightlyPaskovich => chord.tension >= 0.84 && rng.random_bool(0.45),
        DisciplineMode::TotalPaskovich => {
            chord.tension >= 0.68 && rng.random_bool((ctx.heresy * 0.75).min(0.85))
        }
    };

    let triad = diatonic_triad_pcs(ctx.scale_pcs, deg);
    let pcs = diatonic_chord_pcs(ctx.scale_pcs, deg, add_7th, add_9th);
    (deg, pcs, triad)
}

fn resolve_slot_with_phrase_memory(
    ctx: &SlotHarmonicCtx,
    chord: &ChordEvent,
    mode: DisciplineMode,
    family_motif: &mut BTreeMap<(SectionLabel, u32, u32, u8), u8>,
    rng: &mut ChaCha8Rng,
) -> (u8, Vec<u8>, Vec<u8>) {
    if ctx.heresy <= f64::EPSILON {
        sanitize_source_chord(chord, ctx.scale_pcs, ctx.source_scale, ctx.profile, mode)
    } else if ctx.heresy <= 0.5 {
        resolve_low_heresy_slot(ctx, chord, mode, family_motif, rng)
    } else {
        resolve_high_heresy_slot(ctx, chord, mode, family_motif, rng)
    }
}

fn coalesce_micro_chords(sorted: Vec<&ChordEvent>, mode: DisciplineMode) -> Vec<ChordEvent> {
    if mode != DisciplineMode::Conservatory || sorted.len() < 2 {
        return sorted.into_iter().cloned().collect();
    }
    let mut merged: Vec<ChordEvent> = Vec::with_capacity(sorted.len());
    for ch in sorted {
        if let Some(prev) = merged.last_mut()
            && ch.duration_beats < 0.75
            && ch.confidence < 0.75
            && ch.confidence < prev.confidence
        {
            prev.duration_beats += ch.duration_beats;
        } else {
            merged.push(ch.clone());
        }
    }
    merged
}

fn default_empty_progression(
    timing: &TimingMap,
    target_root: u8,
    scale_pcs: [u8; 7],
    profile: ModalProfile,
) -> Vec<ResolvedChord> {
    let (chord_pcs, triad_pcs) = chord_pcs_from_quality(target_root, profile.tonic_quality);
    let color_pcs = profile.compute_color_pcs(scale_pcs, 1, &triad_pcs, target_root);
    let next_guide_pcs = collect_next_guide_pcs(&triad_pcs, &chord_pcs, &color_pcs, target_root);
    vec![ResolvedChord {
        start_tick: 0,
        end_tick: timing.total_ticks.max(1),
        bar: 1,
        phrase_role: PhraseSlotRole::Opening,
        degree: 1,
        root_pc: target_root,
        bass_pc: target_root,
        chord_pcs,
        triad_pcs,
        color_pcs,
        next_guide_pcs,
        scale_pcs,
        tension: 0.25,
        confidence: 1.0,
    }]
}

fn resolve_slot_bass_pc(
    chord: &ChordEvent,
    mode: DisciplineMode,
    heresy: f64,
    scale_pcs: [u8; 7],
    triad_pcs: &[u8],
    chord_pcs: &mut Vec<u8>,
) -> u8 {
    let root_pc = chord_pcs[0];
    let Some(bd) = chord.bass_degree else {
        return root_pc;
    };
    if heresy > 0.35 {
        return root_pc;
    }
    let eff_b_acc = if mode == DisciplineMode::Conservatory && chord.confidence < 0.85 {
        0
    } else {
        chord.bass_accidental
    };
    let base = scale_pcs[usize::from(bd.saturating_sub(1)) % 7];
    let shifted = (i16::from(base) + i16::from(eff_b_acc)).rem_euclid(12);
    let candidate = u8::try_from(shifted).unwrap_or(root_pc);
    if mode == DisciplineMode::Conservatory {
        if triad_pcs.contains(&candidate) {
            candidate
        } else {
            root_pc
        }
    } else {
        if !chord_pcs.contains(&candidate) && heresy <= 0.15 {
            chord_pcs.push(candidate);
        }
        candidate
    }
}

struct BarPhraseMeta {
    section_label: SectionLabel,
    bar_in_phrase: u32,
    phrase_len: u32,
    is_section_downbeat: bool,
    is_section_end: bool,
}

fn resolve_bar_phrase_meta(
    sorted_secs: &[&groove_ir::Section],
    bar: u32,
    chord_start_tick: u64,
    sections: &[CompiledSectionMarker],
) -> BarPhraseMeta {
    if let Some(sec) = sorted_secs
        .iter()
        .find(|s| bar >= s.start_bar && bar < s.end_bar)
        .or_else(|| sorted_secs.last())
    {
        let sec_len = sec.end_bar.saturating_sub(sec.start_bar).max(1);
        let phrase_len = if sec_len >= 4 { 4 } else { sec_len };
        let bar_in_sec = bar.saturating_sub(sec.start_bar);
        let bar_in_phrase = bar_in_sec % phrase_len;
        let is_sec_downbeat = bar == sec.start_bar
            && sections
                .iter()
                .any(|m| m.section_id == sec.id && chord_start_tick.abs_diff(m.start_tick) <= 60);
        let is_sec_end = bar.saturating_add(1) >= sec.end_bar;
        return BarPhraseMeta {
            section_label: sec.label,
            bar_in_phrase,
            phrase_len,
            is_section_downbeat: is_sec_downbeat,
            is_section_end: is_sec_end,
        };
    }

    BarPhraseMeta {
        section_label: SectionLabel::Verse,
        bar_in_phrase: bar.saturating_sub(1) % 4,
        phrase_len: 4,
        is_section_downbeat: bar == 1,
        is_section_end: false,
    }
}

fn precompute_slot_meta(
    sorted: &[ChordEvent],
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
) -> Vec<(u64, u64, BarPhraseMeta, u32)> {
    let mut sorted_secs: Vec<_> = blueprint.sections.iter().collect();
    sorted_secs.sort_by(|a, b| {
        a.start_bar
            .cmp(&b.start_bar)
            .then_with(|| a.end_bar.cmp(&b.end_bar))
            .then_with(|| a.id.cmp(&b.id))
    });
    let mut cur_bar = 0u32;
    let mut sub_slot = 0u32;
    sorted
        .iter()
        .map(|chord| {
            let st = timing.event_start_tick(chord.bar, chord.beat, 0.0, 0.0);
            let dur = timing.duration_ticks(chord.bar, chord.duration_beats);
            let end = st.saturating_add(dur);
            if chord.bar == cur_bar {
                sub_slot += 1;
            } else {
                cur_bar = chord.bar;
                sub_slot = 0;
            }
            let pmeta = resolve_bar_phrase_meta(&sorted_secs, chord.bar, st, sections);
            (st, end, pmeta, sub_slot)
        })
        .collect()
}

fn attach_next_guide_targets(resolved: &mut [ResolvedChord]) {
    let len = resolved.len();
    for i in 0..len {
        let nxt = &resolved[(i + 1) % len];
        let guides = collect_next_guide_pcs(
            &nxt.triad_pcs,
            &nxt.chord_pcs,
            &nxt.color_pcs,
            nxt.root_pc,
        );
        resolved[i].next_guide_pcs = guides;
    }
}

/// Build the deterministic, mode-native, metric-phrase-aligned harmonic progression for `blueprint`.
#[must_use]
pub fn build_harmonic_progression(
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
) -> Vec<ResolvedChord> {
    let recipe = &blueprint.generation_recipe;
    let mode = recipe.discipline_mode;
    let target_root = recipe.target_key.semitone();
    let scale_pcs = scale_pitch_classes(target_root, recipe.target_scale);
    let profile = ModalProfile::for_scale(recipe.target_scale);
    let source_scale = blueprint.source_meta.detected_scale;
    let heresy = recipe.harmonic_divergence.clamp(0.0, 1.0);

    let mut rng = ChaCha8Rng::seed_from_u64(derive_seed_u64(
        recipe.seed,
        recipe.seed_slot,
        "__harmony__",
    ));

    if blueprint.harmonic_grid.is_empty() {
        return default_empty_progression(timing, target_root, scale_pcs, profile);
    }

    let mut raw_sorted: Vec<&ChordEvent> = blueprint.harmonic_grid.iter().collect();
    raw_sorted.sort_by(|a, b| a.bar.cmp(&b.bar).then_with(|| a.beat.total_cmp(&b.beat)));
    let sorted = coalesce_micro_chords(raw_sorted, mode);
    let slot_meta = precompute_slot_meta(&sorted, blueprint, timing, sections);

    let mut resolved = Vec::with_capacity(sorted.len());
    let mut prev_degree = 1u8;
    let mut family_motif: BTreeMap<(SectionLabel, u32, u32, u8), u8> = BTreeMap::new();

    for (idx, chord) in sorted.iter().enumerate() {
        let (start_tick, end_tick, ref pmeta, sub_slot) = slot_meta[idx];
        let next_is_sec_end = idx + 1 == sorted.len()
            || slot_meta.get(idx + 1).is_some_and(|n| n.2.is_section_downbeat);
        let phrase_role = if pmeta.bar_in_phrase == 0 && sub_slot == 0 {
            PhraseSlotRole::Opening
        } else if pmeta.bar_in_phrase.saturating_add(1) == pmeta.phrase_len || pmeta.is_section_end
        {
            PhraseSlotRole::Cadence
        } else if pmeta.phrase_len >= 3
            && pmeta.bar_in_phrase.saturating_add(2) == pmeta.phrase_len
        {
            PhraseSlotRole::PreCadence
        } else {
            PhraseSlotRole::Continuation
        };

        let ctx = SlotHarmonicCtx {
            idx,
            bar_in_phrase: pmeta.bar_in_phrase,
            sub_slot,
            phrase_role,
            section_label: pmeta.section_label,
            is_section_downbeat: pmeta.is_section_downbeat,
            is_section_end: pmeta.is_section_end || next_is_sec_end,
            prev_degree,
            scale_pcs,
            source_scale,
            profile,
            heresy,
        };

        let (degree, mut chord_pcs, triad_pcs) =
            resolve_slot_with_phrase_memory(&ctx, chord, mode, &mut family_motif, &mut rng);
        prev_degree = degree;
        let root_pc = chord_pcs[0];
        let bass_pc =
            resolve_slot_bass_pc(chord, mode, heresy, scale_pcs, &triad_pcs, &mut chord_pcs);
        let color_pcs = profile.compute_color_pcs(scale_pcs, degree, &triad_pcs, bass_pc);

        resolved.push(ResolvedChord {
            start_tick,
            end_tick,
            bar: chord.bar,
            phrase_role,
            degree,
            root_pc,
            bass_pc,
            chord_pcs,
            triad_pcs,
            color_pcs,
            next_guide_pcs: Vec::new(),
            scale_pcs,
            tension: chord.tension,
            confidence: chord.confidence,
        });
    }

    attach_next_guide_targets(&mut resolved);
    resolved
}

/// Look up the active chord at `tick`, falling back to the nearest preceding or first chord.
#[must_use]
pub fn chord_at_tick(chords: &[ResolvedChord], tick: u64) -> &ResolvedChord {
    let idx = chords.partition_point(|c| c.start_tick <= tick);
    if idx == 0 {
        &chords[0]
    } else {
        &chords[idx - 1]
    }
}
