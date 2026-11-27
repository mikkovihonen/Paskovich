use groove_ir::{ChordEvent, ChordQuality, ScaleKind, SongBlueprint};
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
    pub chord_pcs: Vec<u8>,
    pub scale_pcs: [u8; 7],
    pub tension: f64,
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

fn diatonic_chord_pcs(scale_pcs: [u8; 7], degree: u8, add_7th: bool, add_9th: bool) -> Vec<u8> {
    let idx = usize::from(degree.saturating_sub(1)) % 7;
    let mut pcs = vec![
        scale_pcs[idx],
        scale_pcs[(idx + 2) % 7],
        scale_pcs[(idx + 4) % 7],
    ];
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

fn chord_pcs_from_quality(root_pc: u8, quality: ChordQuality, tension: f64, add_ext: bool) -> Vec<u8> {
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
    pcs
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

fn resolve_chord_at_slot(
    idx: usize,
    chord: &ChordEvent,
    prev_degree: u8,
    is_section_downbeat: bool,
    scale_pcs: [u8; 7],
    h: f64,
    rng: &mut ChaCha8Rng,
) -> (u8, Vec<u8>) {
    if h <= f64::EPSILON {
        let base_deg_pc = scale_pcs[usize::from(chord.degree.saturating_sub(1)) % 7];
        let shifted = (i16::from(base_deg_pc) + i16::from(chord.accidental)).rem_euclid(12);
        let root_pc = u8::try_from(shifted).unwrap_or(0);
        return (
            chord.degree,
            chord_pcs_from_quality(root_pc, chord.quality, chord.tension, false),
        );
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
        let pcs = if deg == chord.degree && chord.accidental == 0 && !add_7th && !add_9th {
            let root_pc = scale_pcs[usize::from(deg - 1) % 7];
            chord_pcs_from_quality(root_pc, chord.quality, chord.tension, false)
        } else {
            diatonic_chord_pcs(scale_pcs, deg, add_7th, add_9th)
        };
        return (deg, pcs);
    }

    // Fresh tension-matched chord progression with smooth voice-leading.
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
    let pcs = diatonic_chord_pcs(scale_pcs, deg, add_7th, add_9th);
    (deg, pcs)
}

/// Build the deterministic harmonic progression preserving source harmonic rhythm and tension
/// while remapping into `target_key` / `target_scale` according to `harmonic_divergence`.
#[must_use]
pub fn build_harmonic_progression(
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
) -> Vec<ResolvedChord> {
    let recipe = &blueprint.generation_recipe;
    let target_root = recipe.target_key.semitone();
    let scale_pcs = scale_pitch_classes(target_root, recipe.target_scale);
    let h = recipe.harmonic_divergence.clamp(0.0, 1.0);

    let mut rng = ChaCha8Rng::seed_from_u64(derive_seed_u64(
        recipe.seed,
        recipe.seed_slot,
        "__harmony__",
    ));

    if blueprint.harmonic_grid.is_empty() {
        let default_q = match recipe.target_scale {
            ScaleKind::Major | ScaleKind::Lydian | ScaleKind::Mixolydian => ChordQuality::Maj,
            ScaleKind::Locrian => ChordQuality::Dim,
            _ => ChordQuality::Min,
        };
        return vec![ResolvedChord {
            start_tick: 0,
            end_tick: timing.total_ticks.max(1),
            degree: 1,
            root_pc: target_root,
            bass_pc: target_root,
            chord_pcs: chord_pcs_from_quality(target_root, default_q, 0.25, false),
            scale_pcs,
            tension: 0.25,
        }];
    }

    let mut sorted: Vec<&ChordEvent> = blueprint.harmonic_grid.iter().collect();
    sorted.sort_by(|a, b| a.bar.cmp(&b.bar).then_with(|| a.beat.total_cmp(&b.beat)));

    let mut resolved = Vec::with_capacity(sorted.len());
    let mut prev_degree = 1u8;

    for (idx, chord) in sorted.iter().enumerate() {
        let start_tick = timing.event_start_tick(chord.bar, chord.beat, 0.0, 0.0);
        let dur = timing.duration_ticks(chord.bar, chord.duration_beats);
        let end_tick = start_tick.saturating_add(dur);
        let is_section_downbeat = sections
            .iter()
            .any(|s| start_tick.abs_diff(s.start_tick) <= 60);

        let (degree, mut chord_pcs) = resolve_chord_at_slot(
            idx,
            chord,
            prev_degree,
            is_section_downbeat,
            scale_pcs,
            h,
            &mut rng,
        );

        prev_degree = degree;
        let root_pc = chord_pcs[0];
        let bass_pc = if h <= 0.35
            && let Some(bd) = chord.bass_degree
        {
            let base = scale_pcs[usize::from(bd.saturating_sub(1)) % 7];
            let shifted = (i16::from(base) + i16::from(chord.bass_accidental)).rem_euclid(12);
            let candidate = u8::try_from(shifted).unwrap_or(root_pc);
            if !chord_pcs.contains(&candidate) && h <= 0.15 {
                chord_pcs.push(candidate);
            }
            candidate
        } else {
            root_pc
        };

        resolved.push(ResolvedChord {
            start_tick,
            end_tick,
            degree,
            root_pc,
            bass_pc,
            chord_pcs,
            scale_pcs,
            tension: chord.tension,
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
