use groove_ir::{ChordEvent, ChordQuality, DisciplineMode, ScaleKind, SongBlueprint};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::timing::{TimingMap, derive_seed_u64};
use crate::types::CompiledSectionMarker;

/// Concrete chord resolved in `target_key` + `target_scale` for a harmonic rhythm slot.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedChord {
    pub start_tick: u64,
    pub end_tick: u64,
    pub degree: u8,
    pub root_pc: u8,
    pub bass_pc: u8,
    /// Full harmonic pitch classes (including optional 7th/9th extensions).
    pub chord_pcs: Vec<u8>,
    /// Core triad/power pitch classes `(root, 3rd/sus, 5th)` free of upper extensions.
    pub triad_pcs: Vec<u8>,
    pub scale_pcs: [u8; 7],
    pub tension: f64,
    pub confidence: f64,
}

/// Seven pitch classes in `0..12` for `(target_key, target_scale)`.
#[must_use]
pub fn scale_pitch_classes(root_pc: u8, scale: ScaleKind) -> [u8; 7] {
    let intervals = scale.intervals();
    let mut pcs = [0u8; 7];
    for (i, &iv) in intervals.iter().enumerate() {
        pcs[i] = (root_pc + iv) % 12;
    }
    pcs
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

fn diatonic_triad_pcs(scale_pcs: [u8; 7], degree: u8) -> Vec<u8> {
    let idx = usize::from(degree.saturating_sub(1)) % 7;
    vec![
        scale_pcs[idx],
        scale_pcs[(idx + 2) % 7],
        scale_pcs[(idx + 4) % 7],
    ]
}

fn diatonic_chord_pcs(scale_pcs: [u8; 7], degree: u8, add_7th: bool, add_9th: bool) -> Vec<u8> {
    let idx = usize::from(degree.saturating_sub(1)) % 7;
    let mut pcs = diatonic_triad_pcs(scale_pcs, degree);
    if add_7th {
        let seventh = scale_pcs[(idx + 6) % 7];
        if !pcs.contains(&seventh) {
            pcs.push(seventh);
        }
    }
    if add_9th {
        let ninth = scale_pcs[(idx + 1) % 7];
        if !pcs.contains(&ninth) {
            pcs.push(ninth);
        }
    }
    pcs
}

fn chord_pcs_from_quality(
    root_pc: u8,
    quality: ChordQuality,
    tension: f64,
    add_ext: bool,
) -> (Vec<u8>, Vec<u8>) {
    let triad = triad_slice_for_quality(root_pc, quality);
    let mut pcs: Vec<u8> = quality_intervals(quality)
        .iter()
        .map(|&iv| (root_pc + iv) % 12)
        .collect();
    if add_ext && pcs.len() == 3 && tension >= 0.45 {
        let seventh = match quality {
            ChordQuality::Maj | ChordQuality::Aug => (root_pc + 11) % 12,
            ChordQuality::Dim => (root_pc + 9) % 12,
            _ => (root_pc + 10) % 12,
        };
        if !pcs.contains(&seventh) {
            pcs.push(seventh);
        }
    }
    if add_ext && tension >= 0.72 {
        let ninth = (root_pc + 2) % 12;
        if !pcs.contains(&ninth) {
            pcs.push(ninth);
        }
    }
    (pcs, triad)
}

fn substitute_degree(degree: u8) -> u8 {
    match degree {
        6 | 3 => 1,
        1 => 6,
        4 => 2,
        2 => 4,
        5 => 7,
        7 => 5,
        other => other,
    }
}

fn resolve_chord_raw(
    idx: usize,
    chord: &ChordEvent,
    prev_degree: u8,
    is_section_downbeat: bool,
    scale_pcs: [u8; 7],
    h: f64,
    rng: &mut ChaCha8Rng,
) -> (u8, Vec<u8>, Vec<u8>) {
    if h <= f64::EPSILON {
        let base_deg_pc = scale_pcs[usize::from(chord.degree.saturating_sub(1)) % 7];
        let shifted = (i16::from(base_deg_pc) + i16::from(chord.accidental)).rem_euclid(12);
        let root_pc = u8::try_from(shifted).unwrap_or(0);
        let (pcs, triad) = chord_pcs_from_quality(root_pc, chord.quality, chord.tension, false);
        return (chord.degree, pcs, triad);
    }

    if h <= 0.5 {
        let sub_prob = (h * 1.4).clamp(0.0, 0.85);
        let deg = if rng.random_bool(sub_prob) {
            substitute_degree(chord.degree)
        } else {
            chord.degree
        };
        let add_7th = chord.tension >= 0.40 && rng.random_bool((0.35 + h).min(0.95));
        let add_9th = chord.tension >= 0.72 && rng.random_bool((h * 1.2).min(0.85));
        if deg == chord.degree && chord.accidental == 0 && !add_7th && !add_9th {
            let root_pc = scale_pcs[usize::from(deg - 1) % 7];
            let (pcs, triad) = chord_pcs_from_quality(root_pc, chord.quality, chord.tension, false);
            return (deg, pcs, triad);
        }
        let triad = diatonic_triad_pcs(scale_pcs, deg);
        let pcs = diatonic_chord_pcs(scale_pcs, deg, add_7th, add_9th);
        return (deg, pcs, triad);
    }

    let candidates: &[u8] = if is_section_downbeat && chord.tension < 0.55 {
        &[1, 6, 4]
    } else if chord.tension >= 0.70 {
        &[5, 7, 2, 4]
    } else if chord.tension >= 0.40 {
        &[4, 2, 6, 3, 5]
    } else {
        &[1, 6, 4, 3]
    };

    let deg = if idx == 0 && chord.tension < 0.5 {
        1
    } else {
        let mut scored: Vec<(u8, u8)> = candidates
            .iter()
            .map(|&cand| {
                let pc_prev = i16::from(scale_pcs[usize::from(prev_degree - 1) % 7]);
                let pc_cand = i16::from(scale_pcs[usize::from(cand - 1) % 7]);
                let diff = (pc_cand - pc_prev).abs();
                let dist = diff.min(12 - diff);
                let d = u8::try_from(dist).unwrap_or(12);
                let penalty = u8::from(cand == prev_degree) * 3;
                (d + penalty, cand)
            })
            .collect();
        scored.sort_unstable();
        let pool_len = scored.len().min(3);
        let pick = rng.random_range(0..pool_len);
        scored[pick].1
    };

    let add_7th = chord.tension >= 0.35 || rng.random_bool((h * 0.65).min(0.9));
    let add_9th = chord.tension >= 0.68 && rng.random_bool((h * 0.75).min(0.85));
    let triad = diatonic_triad_pcs(scale_pcs, deg);
    let pcs = diatonic_chord_pcs(scale_pcs, deg, add_7th, add_9th);
    (deg, pcs, triad)
}

fn sanitize_source_chord_conservatory(
    chord: &ChordEvent,
    scale_pcs: [u8; 7],
) -> (u8, Vec<u8>, Vec<u8>) {
    let eff_acc = if chord.confidence >= 0.85 {
        chord.accidental
    } else {
        0
    };
    let deg = if chord.degree == 7 && chord.confidence < 0.78 {
        5
    } else {
        chord.degree
    };
    let base_pc = scale_pcs[usize::from(deg.saturating_sub(1)) % 7];
    let root_pc = u8::try_from((i16::from(base_pc) + i16::from(eff_acc)).rem_euclid(12)).unwrap_or(0);

    let add_7th = (deg == 5 && chord.tension >= 0.60) || chord.tension >= 0.85;
    let is_jazz_qual = matches!(
        chord.quality,
        ChordQuality::Dim7 | ChordQuality::Min7b5 | ChordQuality::Aug | ChordQuality::Sus47
    ) || (chord.quality == ChordQuality::Dom7 && deg != 5)
        || (matches!(chord.quality, ChordQuality::Maj7 | ChordQuality::Min7 | ChordQuality::Add9)
            && chord.tension < 0.65);

    if eff_acc == 0 && is_jazz_qual {
        let triad = diatonic_triad_pcs(scale_pcs, deg);
        let pcs = diatonic_chord_pcs(scale_pcs, deg, add_7th, false);
        return (deg, pcs, triad);
    }

    if eff_acc == 0 && matches!(chord.quality, ChordQuality::Sus2 | ChordQuality::Sus4 | ChordQuality::Power) {
        let (mut pcs, triad) = chord_pcs_from_quality(root_pc, chord.quality, chord.tension, false);
        if add_7th {
            let seventh = scale_pcs[(usize::from(deg.saturating_sub(1)) + 6) % 7];
            if !pcs.contains(&seventh) {
                pcs.push(seventh);
            }
        }
        return (deg, pcs, triad);
    }

    if eff_acc == 0 {
        let triad = diatonic_triad_pcs(scale_pcs, deg);
        let pcs = diatonic_chord_pcs(scale_pcs, deg, add_7th, false);
        return (deg, pcs, triad);
    }

    let (pcs, triad) = chord_pcs_from_quality(root_pc, chord.quality, chord.tension, false);
    (deg, pcs, triad)
}

struct SlotHarmonicCtx {
    idx: usize,
    total_slots: usize,
    prev_degree: u8,
    is_section_downbeat: bool,
    next_is_section_downbeat: bool,
    scale_pcs: [u8; 7],
    h: f64,
}

fn pick_cadential_degree(
    ctx: &SlotHarmonicCtx,
    phrase_slot: usize,
    tension: f64,
    is_section_start: bool,
    is_section_end: bool,
    allow_mediant: bool,
    rng: &mut ChaCha8Rng,
) -> u8 {
    if is_section_start || (phrase_slot == 0 && tension < 0.72) {
        return 1;
    }
    if is_section_end || phrase_slot == 3 {
        let cad_pool: &[u8] = if tension >= 0.45 {
            &[5, 4]
        } else if allow_mediant {
            &[4, 5, 6]
        } else {
            &[4, 5]
        };
        for &c in cad_pool {
            if c != ctx.prev_degree {
                return c;
            }
        }
        return cad_pool[0];
    }

    let mid_pool: &[u8] = if allow_mediant {
        &[4, 2, 6, 3, 5]
    } else if tension >= 0.55 {
        &[4, 2, 6, 5]
    } else {
        &[4, 6, 2]
    };

    let mut scored: Vec<(u8, u8)> = mid_pool
        .iter()
        .map(|&cand| {
            let pc_prev =
                i16::from(ctx.scale_pcs[usize::from(ctx.prev_degree.saturating_sub(1)) % 7]);
            let pc_cand = i16::from(ctx.scale_pcs[usize::from(cand.saturating_sub(1)) % 7]);
            let diff = (pc_cand - pc_prev).abs();
            let dist = u8::try_from(diff.min(12 - diff)).unwrap_or(12);
            let repeat_pen = u8::from(cand == ctx.prev_degree) * 6;
            (dist + repeat_pen, cand)
        })
        .collect();
    scored.sort_unstable();
    let pool = scored.len().min(3);
    let choice = rng.random_range(0..pool);
    scored[choice].1
}

struct ConservatoryHarmonyState {
    section_motif: Vec<u8>,
    last_section_start: usize,
}

fn resolve_chord_conservatory(
    ctx: &SlotHarmonicCtx,
    chord: &ChordEvent,
    state: &mut ConservatoryHarmonyState,
    rng: &mut ChaCha8Rng,
) -> (u8, Vec<u8>, Vec<u8>) {
    if ctx.h <= f64::EPSILON {
        return sanitize_source_chord_conservatory(chord, ctx.scale_pcs);
    }

    if ctx.is_section_downbeat {
        state.section_motif.clear();
        state.last_section_start = ctx.idx;
    }

    if ctx.h <= 0.5 {
        let (_, _, _) = sanitize_source_chord_conservatory(chord, ctx.scale_pcs);
        let sub_prob = (ctx.h * 0.9).clamp(0.0, 0.45);
        let mut deg = if ctx.is_section_downbeat && chord.tension < 0.55 {
            chord.degree
        } else if rng.random_bool(sub_prob) {
            let s = substitute_degree(chord.degree);
            if s == 7 { 5 } else { s }
        } else {
            chord.degree
        };
        if deg == 7 && chord.confidence < 0.78 {
            deg = 5;
        }
        let add_7th = (deg == 5 && chord.tension >= 0.60) || chord.tension >= 0.85;
        let triad = diatonic_triad_pcs(ctx.scale_pcs, deg);
        let pcs = diatonic_chord_pcs(ctx.scale_pcs, deg, add_7th, false);
        return (deg, pcs, triad);
    }

    // Phrase-structured 4-bar cadential cycle (`h > 0.5`): coherent progression motif repeated across phrases
    let slot_in_section = ctx.idx.saturating_sub(state.last_section_start);
    let phrase_slot = slot_in_section % 4;
    let is_end = ctx.next_is_section_downbeat || ctx.idx + 1 == ctx.total_slots;

    let deg = if slot_in_section < 4 {
        let d = pick_cadential_degree(
            ctx,
            phrase_slot,
            chord.tension,
            ctx.is_section_downbeat || ctx.idx == 0,
            is_end,
            false,
            rng,
        );
        state.section_motif.push(d);
        d
    } else if let Some(&motif_deg) = state.section_motif.get(phrase_slot) {
        if phrase_slot == 3 && is_end {
            5
        } else if phrase_slot == 2 && ctx.h >= 0.78 && rng.random_bool(0.35) {
            pick_cadential_degree(ctx, phrase_slot, chord.tension, false, is_end, false, rng)
        } else {
            motif_deg
        }
    } else {
        pick_cadential_degree(ctx, phrase_slot, chord.tension, false, is_end, false, rng)
    };

    let add_7th = (deg == 5 && chord.tension >= 0.60) || chord.tension >= 0.85;
    let triad = diatonic_triad_pcs(ctx.scale_pcs, deg);
    let pcs = diatonic_chord_pcs(ctx.scale_pcs, deg, add_7th, false);
    (deg, pcs, triad)
}

fn resolve_chord_slightly_paskovich(
    ctx: &SlotHarmonicCtx,
    chord: &ChordEvent,
    rng: &mut ChaCha8Rng,
) -> (u8, Vec<u8>, Vec<u8>) {
    if ctx.h <= f64::EPSILON {
        let base_deg_pc = ctx.scale_pcs[usize::from(chord.degree.saturating_sub(1)) % 7];
        let eff_acc = if chord.confidence >= 0.65 { chord.accidental } else { 0 };
        let shifted = (i16::from(base_deg_pc) + i16::from(eff_acc)).rem_euclid(12);
        let root_pc = u8::try_from(shifted).unwrap_or(0);
        let (pcs, triad) = chord_pcs_from_quality(root_pc, chord.quality, chord.tension, false);
        return (chord.degree, pcs, triad);
    }

    if ctx.h <= 0.5 {
        let sub_prob = (ctx.h * 1.15).clamp(0.0, 0.70);
        let deg = if rng.random_bool(sub_prob) {
            substitute_degree(chord.degree)
        } else {
            chord.degree
        };
        let add_7th = chord.tension >= 0.62;
        let add_9th = chord.tension >= 0.85 && rng.random_bool(0.5);
        if deg == chord.degree && chord.accidental == 0 && !add_7th && !add_9th {
            let root_pc = ctx.scale_pcs[usize::from(deg - 1) % 7];
            let (pcs, triad) = chord_pcs_from_quality(root_pc, chord.quality, chord.tension, false);
            return (deg, pcs, triad);
        }
        let triad = diatonic_triad_pcs(ctx.scale_pcs, deg);
        let pcs = diatonic_chord_pcs(ctx.scale_pcs, deg, add_7th, add_9th);
        return (deg, pcs, triad);
    }

    let phrase_slot = ctx.idx % 4;
    let pull_cadence = (phrase_slot == 0 && rng.random_bool(0.60))
        || (phrase_slot == 3 && rng.random_bool(0.55));
    let deg = if pull_cadence || ctx.is_section_downbeat {
        pick_cadential_degree(
            ctx,
            phrase_slot,
            chord.tension,
            ctx.is_section_downbeat || (ctx.idx == 0 && chord.tension < 0.6),
            ctx.next_is_section_downbeat || ctx.idx + 1 == ctx.total_slots,
            true,
            rng,
        )
    } else {
        pick_cadential_degree(
            ctx,
            phrase_slot,
            chord.tension,
            false,
            false,
            true,
            rng,
        )
    };
    let add_7th = chord.tension >= 0.62 || (deg == 5 && rng.random_bool(0.5));
    let add_9th = chord.tension >= 0.85 && rng.random_bool(0.45);
    let triad = diatonic_triad_pcs(ctx.scale_pcs, deg);
    let pcs = diatonic_chord_pcs(ctx.scale_pcs, deg, add_7th, add_9th);
    (deg, pcs, triad)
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
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    target_root: u8,
    scale_pcs: [u8; 7],
) -> Vec<ResolvedChord> {
    let default_q = match blueprint.generation_recipe.target_scale {
        ScaleKind::Major | ScaleKind::Lydian | ScaleKind::Mixolydian => ChordQuality::Maj,
        ScaleKind::Locrian => ChordQuality::Dim,
        _ => ChordQuality::Min,
    };
    let (chord_pcs, triad_pcs) = chord_pcs_from_quality(target_root, default_q, 0.25, false);
    vec![ResolvedChord {
        start_tick: 0,
        end_tick: timing.total_ticks.max(1),
        degree: 1,
        root_pc: target_root,
        bass_pc: target_root,
        chord_pcs,
        triad_pcs,
        scale_pcs,
        tension: 0.25,
        confidence: 1.0,
    }]
}

fn resolve_slot_bass_pc(
    chord: &ChordEvent,
    mode: DisciplineMode,
    h: f64,
    scale_pcs: [u8; 7],
    triad_pcs: &[u8],
    chord_pcs: &mut Vec<u8>,
) -> u8 {
    let root_pc = chord_pcs[0];
    let Some(bd) = chord.bass_degree else {
        return root_pc;
    };
    if h > 0.35 {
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
        if triad_pcs.contains(&candidate) { candidate } else { root_pc }
    } else {
        if !chord_pcs.contains(&candidate) && h <= 0.15 {
            chord_pcs.push(candidate);
        }
        candidate
    }
}

/// Build the deterministic harmonic progression preserving source harmonic rhythm and tension
/// while remapping into `target_key` / `target_scale` according to `harmonic_divergence` and `discipline_mode`.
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
    let h = recipe.harmonic_divergence.clamp(0.0, 1.0);

    let mut rng = ChaCha8Rng::seed_from_u64(derive_seed_u64(
        recipe.seed,
        recipe.seed_slot,
        "__harmony__",
    ));

    if blueprint.harmonic_grid.is_empty() {
        return default_empty_progression(blueprint, timing, target_root, scale_pcs);
    }

    let mut raw_sorted: Vec<&ChordEvent> = blueprint.harmonic_grid.iter().collect();
    raw_sorted.sort_by(|a, b| a.bar.cmp(&b.bar).then_with(|| a.beat.total_cmp(&b.beat)));
    let sorted = coalesce_micro_chords(raw_sorted, mode);

    let slot_ticks: Vec<(u64, u64, bool)> = sorted
        .iter()
        .map(|chord| {
            let st = timing.event_start_tick(chord.bar, chord.beat, 0.0, 0.0);
            let dur = timing.duration_ticks(chord.bar, chord.duration_beats);
            let end = st.saturating_add(dur);
            let is_sec = sections.iter().any(|s| st.abs_diff(s.start_tick) <= 60);
            (st, end, is_sec)
        })
        .collect();

    let mut resolved = Vec::with_capacity(sorted.len());
    let mut prev_degree = 1u8;
    let mut cons_state = ConservatoryHarmonyState {
        section_motif: Vec::new(),
        last_section_start: 0,
    };

    for (idx, chord) in sorted.iter().enumerate() {
        let (start_tick, end_tick, is_section_downbeat) = slot_ticks[idx];
        let next_is_section_downbeat = slot_ticks.get(idx + 1).is_some_and(|x| x.2);
        let ctx = SlotHarmonicCtx {
            idx,
            total_slots: sorted.len(),
            prev_degree,
            is_section_downbeat,
            next_is_section_downbeat,
            scale_pcs,
            h,
        };

        let (degree, mut chord_pcs, triad_pcs) = match mode {
            DisciplineMode::Conservatory => {
                resolve_chord_conservatory(&ctx, chord, &mut cons_state, &mut rng)
            }
            DisciplineMode::SlightlyPaskovich => {
                resolve_chord_slightly_paskovich(&ctx, chord, &mut rng)
            }
            DisciplineMode::TotalPaskovich => resolve_chord_raw(
                idx,
                chord,
                prev_degree,
                is_section_downbeat,
                scale_pcs,
                h,
                &mut rng,
            ),
        };

        prev_degree = degree;
        let root_pc = chord_pcs[0];
        let bass_pc = resolve_slot_bass_pc(chord, mode, h, scale_pcs, &triad_pcs, &mut chord_pcs);

        resolved.push(ResolvedChord {
            start_tick,
            end_tick,
            degree,
            root_pc,
            bass_pc,
            chord_pcs,
            triad_pcs,
            scale_pcs,
            tension: chord.tension,
            confidence: chord.confidence,
        });
    }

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
