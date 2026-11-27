use std::collections::BTreeMap;

use groove_ir::{
    DisciplineMode, RhythmicEvent, SongBlueprint, Stem, StemDomain, StemRole, SubdivisionKind,
    TimingFeel,
};

use crate::directions::TrackDirectionContext;
use crate::timing::{TimingMap, ticks_per_beat};
use crate::types::PPQN;

/// Beat-level rhythmic grid subdivision family chosen by the Beat DP solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SubGrid {
    Eighth,
    Sixteenth,
    Triplet,
    ThirtySecond,
}

impl SubGrid {
    #[must_use]
    fn complexity_penalty(self) -> f64 {
        match self {
            Self::Eighth => 0.0,
            Self::Sixteenth => 0.0018,
            Self::Triplet => 0.0022,
            Self::ThirtySecond => 0.0090,
        }
    }
}

/// Strong percussive hit anchor (in continuous bar beats + quantized tick) used to tighten Bass/Harmony lock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrumAnchorPoint {
    pub bar: u32,
    pub quantized_tick: u64,
    pub beat_idx_in_bar: u32,
    pub is_downbeat_slot: bool,
    pub is_primary_pocket: bool,
    pub strength: f64,
}

/// Ensemble timing model built once per [`SongBlueprint`] during arrangement compilation.
#[derive(Debug, Clone)]
pub struct EnsembleGridContext {
    pub mode: DisciplineMode,
    pub swing_ratio: f64,
    pub drum_bias_beats: f64,
    pub drum_beat_grids: BTreeMap<u32, SubGrid>,
    pub drum_anchors_by_bar: BTreeMap<u32, Vec<DrumAnchorPoint>>,
    pub bar_beat_offsets: Vec<u32>,
}

/// Effective continuous position inside 1-based bar (`0.0 = beat 1.0`) preserving 960-PPQN precision
/// when present, while honoring negative beat-1 pickups and synthetic `beat_pos` edits.
#[must_use]
pub fn continuous_beat_in_bar(ev: &RhythmicEvent) -> f64 {
    let expected = (ev.beat_pos - 1.0) + ev.microtiming_ratio;
    if expected < 0.0 {
        return expected;
    }
    let raw = f64::from(ev.tick_in_bar) / f64::from(PPQN);
    if (raw - expected).abs() <= 0.02 {
        raw
    } else {
        expected
    }
}

/// Milliseconds per signature beat active in 1-based `bar` under the compiled tempo mode.
#[must_use]
pub fn effective_beat_ms(blueprint: &SongBlueprint, timing: &TimingMap, bar: u32) -> f64 {
    let sig = timing.time_sig_at_bar(bar);
    let quarter_bpm = timing.effective_bpm_at_bar(blueprint, bar).clamp(20.0, 300.0);
    let quarter_ms = 60_000.0 / quarter_bpm;
    quarter_ms * (4.0 / f64::from(sig[1].max(1)))
}

fn precompute_bar_beat_offsets(timing: &TimingMap, max_bar: u32) -> Vec<u32> {
    let n = max_bar.max(1);
    let mut offsets = Vec::with_capacity(usize::try_from(n).unwrap_or(256));
    let mut total = 0u32;
    for b in 1..=n {
        offsets.push(total);
        total = total.saturating_add(u32::from(timing.time_sig_at_bar(b)[0].max(1)));
    }
    offsets
}

fn lookup_bar_beat_offset(offsets: &[u32], timing: &TimingMap, bar: u32) -> u32 {
    if bar <= 1 {
        return 0;
    }
    let idx = usize::try_from(bar - 1).unwrap_or(0);
    if let Some(&off) = offsets.get(idx) {
        return off;
    }
    let Some(&last_off) = offsets.last() else {
        return bar_beat_offset(timing, bar);
    };
    let mut total = last_off;
    let start_b = u32::try_from(offsets.len()).unwrap_or(1);
    for b in start_b..bar {
        total = total.saturating_add(u32::from(timing.time_sig_at_bar(b)[0].max(1)));
    }
    total
}

fn bar_beat_offset(timing: &TimingMap, bar: u32) -> u32 {
    let mut total = 0u32;
    for b in 1..bar {
        total = total.saturating_add(u32::from(timing.time_sig_at_bar(b)[0].max(1)));
    }
    total
}

fn role_swing_weight(role: StemRole) -> f64 {
    match role {
        StemRole::DrumClosedHh => 3.0,
        StemRole::DrumRide => 2.5,
        StemRole::DrumOpenHh => 1.5,
        StemRole::DrumSnare | StemRole::DrumClap => 1.2,
        StemRole::Bass => 0.8,
        _ => 0.0,
    }
}

fn tonal_swing_weight(role: StemRole) -> f64 {
    match role {
        StemRole::HarmonyGuitar | StemRole::HarmonyKeys => 0.6,
        StemRole::LeadMelody | StemRole::VocalMelody => 0.4,
        _ => 0.0,
    }
}

fn weighted_median(items: &mut [(f64, f64)]) -> Option<f64> {
    if items.is_empty() {
        return None;
    }
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total_w: f64 = items.iter().map(|(_, w)| *w).sum();
    if total_w <= 1e-9 {
        return Some(items[items.len() / 2].0);
    }
    let half = 0.5 * total_w;
    let mut acc = 0.0;
    for &(val, w) in items.iter() {
        acc += w;
        if acc >= half {
            return Some(val);
        }
    }
    items.last().map(|&(v, _)| v)
}

/// Compute song-level off-beat 8th swing ratio ($s_{\text{ref}} \in [0.50, 0.70]$) from rhythmic anchors,
/// excluding beat windows that clearly contain triplet (`~0.33`) or straight-16th (`~0.25`/`~0.75`) subdivisions.
#[must_use]
pub fn infer_song_swing_ratio(blueprint: &SongBlueprint) -> f64 {
    let mut samples: Vec<(f64, f64)> = Vec::new();
    let mut secondary_samples: Vec<(f64, f64)> = Vec::new();
    let mut stem_prior_ratios: Vec<(f64, f64)> = Vec::new();
    let mut triplet_head_weight = 0.0_f64;
    let mut swung_candidate_weight = 0.0_f64;

    for stem in &blueprint.stems {
        let base_w = role_swing_weight(stem.role);
        let tonal_w = tonal_swing_weight(stem.role);
        if base_w <= 0.0 && tonal_w <= 0.0 {
            continue;
        }
        if base_w > 0.0 && (0.45..=0.72).contains(&stem.swing_ratio) {
            stem_prior_ratios.push((stem.swing_ratio, base_w));
        }

        let mut beat_fracs: BTreeMap<(u32, i32), Vec<(f64, f64)>> = BTreeMap::new();
        for ev in &stem.events {
            let cont = continuous_beat_in_bar(ev);
            if cont < 0.0 {
                continue;
            }
            #[allow(clippy::cast_possible_truncation)]
            let beat_idx = cont.floor() as i32;
            let frac = cont - cont.floor();
            let weight_conf = ev.confidence.clamp(0.2, 1.0);
            beat_fracs
                .entry((ev.bar, beat_idx))
                .or_default()
                .push((frac, weight_conf));
        }

        for fracs in beat_fracs.values() {
            let has_triplet_first = fracs.iter().any(|&(f, _)| (0.29..=0.38).contains(&f));
            let has_straight_16 = fracs
                .iter()
                .any(|&(f, _)| (0.20..=0.29).contains(&f) || (0.71..=0.80).contains(&f));
            if has_triplet_first {
                for &(f, conf) in fracs {
                    if (0.29..=0.38).contains(&f) {
                        triplet_head_weight += conf * (if base_w > 0.0 { base_w } else { tonal_w });
                    }
                }
            }
            if has_triplet_first || has_straight_16 {
                continue;
            }
            for &(frac, weight_conf) in fracs {
                if (0.38..=0.72).contains(&frac) {
                    if (0.54..=0.70).contains(&frac) {
                        swung_candidate_weight +=
                            weight_conf * (if base_w > 0.0 { base_w } else { tonal_w });
                    }
                    if base_w > 0.0 {
                        samples.push((frac, base_w * weight_conf));
                    } else {
                        secondary_samples.push((frac, tonal_w * weight_conf));
                    }
                }
            }
        }
    }

    if triplet_head_weight > 0.0 && triplet_head_weight >= 0.45 * swung_candidate_weight.max(1e-6) {
        // Song uses authentic triplets over straight feel — never promote triplets into extreme 8th swing
        return 0.50;
    }

    if samples.len() >= 4
        && let Some(med) = weighted_median(&mut samples)
    {
        return if (med - 0.50).abs() <= 0.035 {
            0.50
        } else {
            med.clamp(0.535, 0.70)
        };
    }

    if samples.len() < 4 && !secondary_samples.is_empty() {
        samples.extend(secondary_samples);
        if samples.len() >= 2
            && let Some(med) = weighted_median(&mut samples)
        {
            return if (med - 0.50).abs() <= 0.035 {
                0.50
            } else {
                med.clamp(0.535, 0.70)
            };
        }
    }

    if let Some(med) = weighted_median(&mut stem_prior_ratios) {
        return if (med - 0.50).abs() <= 0.035 {
            0.50
        } else {
            med.clamp(0.535, 0.70)
        };
    }

    0.50
}

/// Measure systematic signed onset latency bias (in beats) on strong quarter-beat hits of a stem.
///
/// Uses an asymmetric lookahead window `[-0.09, +0.20]` beats across tonal stems and widens upward
/// compensation up to `+0.16` beats when `>= 75%` of beat anchors show tight unidirectional lag.
#[must_use]
pub fn estimate_stem_downbeat_bias_beats(stem: &Stem) -> f64 {
    let mut offsets: Vec<(f64, f64)> = Vec::new();
    for ev in &stem.events {
        if ev.confidence < 0.50 {
            continue;
        }
        let cont = continuous_beat_in_bar(ev);
        let nearest_beat = cont.round();
        let diff = cont - nearest_beat;
        if (-0.09..=0.20).contains(&diff) {
            let w = ev.confidence * (0.4 + 0.6 * ev.accent_weight);
            offsets.push((diff, w));
        }
    }
    if offsets.len() < 4 {
        return 0.0;
    }
    let med = weighted_median(&mut offsets).unwrap_or(0.0);
    offsets.sort_by(|a, b| a.0.total_cmp(&b.0));
    let q25 = offsets[offsets.len() / 4].0;
    let q75 = offsets[(offsets.len() * 3) / 4].0;
    let iqr = q75 - q25;
    if med > 0.025 && q25 > 0.020 && iqr <= 0.10 {
        return med.clamp(-0.08, 0.16);
    }
    med.clamp(-0.08, 0.08)
}

fn grid_points_for_subgrid(sub: SubGrid, swing_ratio: f64, is_straight_override: bool) -> Vec<f64> {
    let off8 = if is_straight_override || (swing_ratio - 0.50).abs() <= 0.035 {
        0.50
    } else {
        swing_ratio.clamp(0.535, 0.70)
    };
    let s4 = if off8 > 0.63 {
        (off8 + 0.12).clamp(0.75, 0.84)
    } else {
        0.75
    };
    match sub {
        SubGrid::Eighth => vec![0.0, off8, 1.0],
        SubGrid::Sixteenth => vec![0.0, 0.25, off8, s4, 1.0],
        SubGrid::Triplet => vec![0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
        SubGrid::ThirtySecond => vec![0.0, 0.125, 0.25, 0.375, off8, 0.625, s4, 0.875, 1.0],
    }
}

fn nearest_point_in_grid(x: f64, grid: &[f64]) -> (f64, f64) {
    let mut best_g = 0.0;
    let mut best_err = f64::INFINITY;
    for &g in grid {
        let err = (x - g).abs();
        if err < best_err {
            best_err = err;
            best_g = g;
        }
    }
    (best_g, best_err)
}

fn beat_has_dense_32nds(xs: &[f64]) -> bool {
    if xs.len() < 2 {
        return false;
    }
    let mut sorted = xs.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.windows(2).any(|w| (w[1] - w[0]) <= 0.155)
}

fn subgrid_transition_penalty(cur_m: usize, prev_m: usize, contiguous: bool) -> f64 {
    if cur_m == prev_m {
        0.0
    } else if cur_m >= 2 {
        if contiguous { 0.0012 } else { 0.0006 }
    } else if prev_m >= 2 {
        0.0002
    } else if contiguous {
        0.0008
    } else {
        0.0004
    }
}

/// Beat-scoped Viterbi DP selecting the parsimonious rhythmic subdivision grid per absolute beat.
fn solve_beat_subdivisions(
    events: &[&RhythmicEvent],
    timing: &TimingMap,
    bar_beat_offsets: &[u32],
    bias_beats: f64,
    swing_ratio: f64,
    drum_beat_hints: Option<&BTreeMap<u32, SubGrid>>,
    is_straight_override: bool,
) -> BTreeMap<u32, SubGrid> {
    if events.is_empty() {
        return BTreeMap::new();
    }

    // Partition event fractions inside shifted Voronoi beat windows `[b - 0.11, b + 0.89)`.
    let mut by_abs_beat: BTreeMap<u32, Vec<(f64, f64)>> = BTreeMap::new();
    for ev in events {
        let raw_adj = (continuous_beat_in_bar(ev) - bias_beats).max(-0.10);
        let sig_bpb = u32::from(timing.time_sig_at_bar(ev.bar)[0].max(1));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let beat_in_bar = (raw_adj + 0.11).floor().clamp(0.0, f64::from(sig_bpb)) as u32;
        let x = raw_adj - f64::from(beat_in_bar);
        let bar_off = lookup_bar_beat_offset(bar_beat_offsets, timing, ev.bar);
        let abs_beat = bar_off.saturating_add(beat_in_bar);
        let w = ev.confidence.clamp(0.15, 1.0) * (0.5 + 0.5 * ev.accent_weight);
        by_abs_beat.entry(abs_beat).or_default().push((x, w));
    }

    let beat_keys: Vec<u32> = by_abs_beat.keys().copied().collect();
    if beat_keys.is_empty() {
        return BTreeMap::new();
    }

    let subgrids = [
        SubGrid::Eighth,
        SubGrid::Sixteenth,
        SubGrid::Triplet,
        SubGrid::ThirtySecond,
    ];
    let grids_pts: [Vec<f64>; 4] = [
        grid_points_for_subgrid(SubGrid::Eighth, swing_ratio, is_straight_override),
        grid_points_for_subgrid(SubGrid::Sixteenth, swing_ratio, is_straight_override),
        grid_points_for_subgrid(SubGrid::Triplet, swing_ratio, is_straight_override),
        grid_points_for_subgrid(SubGrid::ThirtySecond, swing_ratio, is_straight_override),
    ];

    let n = beat_keys.len();
    let mut dp = vec![[f64::INFINITY; 4]; n];
    let mut back = vec![[0usize; 4]; n];

    let beat_cost = |abs_b: u32, pts: &[(f64, f64)], m_idx: usize| -> f64 {
        let sub = subgrids[m_idx];
        let xs_only: Vec<f64> = pts.iter().map(|p| p.0).collect();
        if sub == SubGrid::ThirtySecond && !beat_has_dense_32nds(&xs_only) {
            return 1e6;
        }
        let total_w: f64 = pts.iter().map(|p| p.1).sum::<f64>().max(1e-6);
        let mse_sum: f64 = pts
            .iter()
            .map(|&(x, w)| {
                let (_, err) = nearest_point_in_grid(x, &grids_pts[m_idx]);
                w * err * err
            })
            .sum();

        let mut drum_mismatch_pen = 0.0;
        if let Some(hints) = drum_beat_hints
            && let Some(&d_sub) = hints.get(&abs_b)
            && sub == SubGrid::Triplet
            && d_sub != SubGrid::Triplet
            && pts.len() < 2
        {
            // Prevent a lonely tonal off-beat slop from claiming triplet over straight drums
            drum_mismatch_pen = 0.0045 * total_w;
        } else if sub == SubGrid::Sixteenth && pts.len() == 1 && pts[0].0 >= 0.85 {
            // Prevent a single pushed downbeat / bias-shifted beat in [0.85, 0.89) from inventing 16ths
            drum_mismatch_pen = 0.008 * total_w;
        }
        mse_sum + sub.complexity_penalty() * total_w + drum_mismatch_pen
    };

    for (m, cell) in dp[0].iter_mut().enumerate() {
        *cell = beat_cost(beat_keys[0], &by_abs_beat[&beat_keys[0]], m);
    }

    for step in 1..n {
        let abs_b = beat_keys[step];
        let contiguous = abs_b == beat_keys[step - 1] + 1;
        let pts = &by_abs_beat[&abs_b];

        for cur_m in 0..4 {
            let emit = beat_cost(abs_b, pts, cur_m);
            let mut best_prev = 0usize;
            let mut best_val = f64::INFINITY;
            for (prev_m, &prev_cost) in dp[step - 1].iter().enumerate() {
                let pen = subgrid_transition_penalty(cur_m, prev_m, contiguous);
                let tot = prev_cost + pen + emit;
                if tot < best_val {
                    best_val = tot;
                    best_prev = prev_m;
                }
            }
            dp[step][cur_m] = best_val;
            back[step][cur_m] = best_prev;
        }
    }

    let mut chosen_idx = vec![0usize; n];
    chosen_idx[n - 1] = (0..4)
        .min_by(|&a, &b| dp[n - 1][a].total_cmp(&dp[n - 1][b]))
        .unwrap_or(1);
    for step in (1..n).rev() {
        chosen_idx[step - 1] = back[step][chosen_idx[step]];
    }

    let mut out = BTreeMap::new();
    for (step, &abs_b) in beat_keys.iter().enumerate() {
        out.insert(abs_b, subgrids[chosen_idx[step]]);
    }
    out
}

fn magnetic_residual_beats(
    diff_beats: f64,
    beat_ms: f64,
    ev: &RhythmicEvent,
    is_downbeat_or_strong: bool,
    g: f64,
    mode: DisciplineMode,
    is_straight_override: bool,
) -> f64 {
    if is_straight_override || mode == DisciplineMode::TotalPaskovich || g <= f64::EPSILON {
        return if is_straight_override {
            0.0
        } else {
            diff_beats * g
        };
    }

    let safe_beat_ms = beat_ms.max(150.0);
    let diff_ms = diff_beats * safe_beat_ms;
    let abs_ms = diff_ms.abs();

    let (deadzone_ms, outlier_ms, max_ms, max_beat_cap, free_snap_frac) = match mode {
        DisciplineMode::Conservatory => (12.0 * g, 45.0, 22.0 * g, 0.06 * g, 0.0),
        DisciplineMode::SlightlyPaskovich => (20.0 * g, 55.0, 34.0 * g, 0.12 * g, 0.40),
        DisciplineMode::TotalPaskovich => unreachable!(),
    };

    if ev.subdivision_hint == SubdivisionKind::Free
        && (mode == DisciplineMode::SlightlyPaskovich || ev.confidence < 0.88)
    {
        let free_ms = (diff_ms * free_snap_frac * g).clamp(-max_ms, max_ms);
        return (free_ms / safe_beat_ms).clamp(-max_beat_cap, max_beat_cap);
    }

    let conf = ev.confidence.clamp(0.15, 1.0);
    let metric_retain = if is_downbeat_or_strong { 0.55 } else { 0.90 };
    let sign = if diff_ms < 0.0 { -1.0 } else { 1.0 };

    let retained_ms = if abs_ms <= deadzone_ms {
        abs_ms * (0.35 + 0.65 * conf) * metric_retain * g
    } else if abs_ms <= outlier_ms {
        let base_lo = deadzone_ms * (0.35 + 0.65 * conf) * metric_retain * g;
        let span = (outlier_ms - deadzone_ms).max(1.0);
        let t = ((abs_ms - deadzone_ms) / span).clamp(0.0, 1.0);
        let eased = t.sqrt();
        let target_hi = max_ms * metric_retain;
        base_lo + eased * (target_hi - base_lo).max(0.0)
    } else {
        // Glitch outlier (> 45-55 ms): hard-pull close to grid
        let tight = if mode == DisciplineMode::Conservatory {
            0.35 * max_ms
        } else {
            0.60 * max_ms
        };
        tight * conf
    };

    let clamped_ms = retained_ms.min(max_ms) * sign;
    (clamped_ms / safe_beat_ms).clamp(-max_beat_cap, max_beat_cap)
}

fn is_drum_anchor_role(role: StemRole) -> bool {
    matches!(
        role,
        StemRole::DrumKick | StemRole::DrumSnare | StemRole::DrumClap | StemRole::DrumClosedHh
    )
}

fn is_strong_metric_slot(snapped_beat_in_bar: f64, time_sig: [u8; 2]) -> bool {
    let near = snapped_beat_in_bar.round();
    if (snapped_beat_in_bar - near).abs() > 0.08 {
        return false;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let b = near.max(0.0) as u32;
    let num = time_sig[0].max(1);
    if num == 4 {
        b == 0 || b == 2
    } else if num >= 6 && num.is_multiple_of(3) {
        b.is_multiple_of(3)
    } else {
        b == 0
    }
}

fn is_beat_slot(snapped_beat_in_bar: f64) -> bool {
    (snapped_beat_in_bar - snapped_beat_in_bar.round()).abs() <= 0.08
}

fn resolve_target_beat_in_bar(
    raw_beats: f64,
    abs_beat_off: u32,
    sig_bpb: u32,
    beat_grids: &BTreeMap<u32, SubGrid>,
    swing_ratio: f64,
    is_straight_override: bool,
) -> (u32, f64, SubGrid) {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mut beat_in_bar = (raw_beats + 0.11).floor().clamp(0.0, f64::from(sig_bpb)) as u32;
    let abs_b = abs_beat_off.saturating_add(beat_in_bar);
    let sub = beat_grids.get(&abs_b).copied().unwrap_or(SubGrid::Sixteenth);
    let grid_pts = grid_points_for_subgrid(sub, swing_ratio, is_straight_override);
    let x = raw_beats - f64::from(beat_in_bar);
    let (mut snapped_x, _) = nearest_point_in_grid(x, &grid_pts);
    if (snapped_x - 1.0).abs() <= 1e-6 {
        beat_in_bar = beat_in_bar.saturating_add(1);
        snapped_x = 0.0;
    }
    (beat_in_bar, f64::from(beat_in_bar) + snapped_x, sub)
}

/// Timed intermediate event produced after intelligent grid snapping and before pitch selection.
#[derive(Debug, Clone)]
pub struct SnappedEvent {
    pub event: RhythmicEvent,
    pub start_tick: u64,
    pub dur_ticks: u64,
    pub snapped_beat_in_bar: f64,
    pub sub_grid: SubGrid,
    pub is_strong_beat: bool,
}

fn collect_drum_anchors_by_bar(
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    bar_beat_offsets: &[u32],
    drum_beat_grids: &BTreeMap<u32, SubGrid>,
    drum_bias_beats: f64,
    swing_ratio: f64,
    mode: DisciplineMode,
) -> BTreeMap<u32, Vec<DrumAnchorPoint>> {
    let mut drum_anchors_by_bar: BTreeMap<u32, Vec<DrumAnchorPoint>> = BTreeMap::new();
    let g = blueprint.generation_recipe.groove_fidelity;
    for stem in &blueprint.stems {
        if !is_drum_anchor_role(stem.role) {
            continue;
        }
        let role_w = match stem.role {
            StemRole::DrumKick => 1.0,
            StemRole::DrumSnare | StemRole::DrumClap => 0.90,
            StemRole::DrumClosedHh => 0.30,
            _ => 0.40,
        };
        let is_primary_pocket = matches!(
            stem.role,
            StemRole::DrumKick | StemRole::DrumSnare | StemRole::DrumClap
        );
        for ev in &stem.events {
            if ev.accent_weight < 0.55 && ev.velocity < 68 {
                continue;
            }
            let raw_adj = (continuous_beat_in_bar(ev) - drum_bias_beats).max(-0.10);
            let mut bar = ev.bar;
            let mut sig = timing.time_sig_at_bar(bar);
            let mut sig_bpb = u32::from(sig[0].max(1));
            let abs_off = lookup_bar_beat_offset(bar_beat_offsets, timing, bar);
            let (mut beat_idx, mut target_in_bar, _) = resolve_target_beat_in_bar(
                raw_adj,
                abs_off,
                sig_bpb,
                drum_beat_grids,
                swing_ratio,
                false,
            );
            let diff = raw_adj - target_in_bar;
            while target_in_bar >= f64::from(sig_bpb) {
                target_in_bar -= f64::from(sig_bpb);
                bar = bar.saturating_add(1);
                sig = timing.time_sig_at_bar(bar);
                sig_bpb = u32::from(sig[0].max(1));
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    beat_idx = target_in_bar.floor().max(0.0) as u32;
                }
            }
            let beat_ms = effective_beat_ms(blueprint, timing, bar);
            let strong = is_strong_metric_slot(target_in_bar, sig);
            let residual = magnetic_residual_beats(diff, beat_ms, ev, strong, g, mode, false);
            let snapped_beat = 1.0 + target_in_bar + residual;
            let q_tick = timing.event_start_tick(bar, snapped_beat, 0.0, 0.0);
            drum_anchors_by_bar.entry(bar).or_default().push(DrumAnchorPoint {
                bar,
                quantized_tick: q_tick,
                beat_idx_in_bar: beat_idx,
                is_downbeat_slot: strong,
                is_primary_pocket,
                strength: role_w * ev.confidence.clamp(0.2, 1.0),
            });
        }
    }
    for anchors in drum_anchors_by_bar.values_mut() {
        anchors.sort_by_key(|a| a.quantized_tick);
    }
    drum_anchors_by_bar
}

impl EnsembleGridContext {
    /// Precompute song swing, drum beat subdivision consensus, and strong percussive hit anchors.
    #[must_use]
    pub fn build(blueprint: &SongBlueprint, timing: &TimingMap) -> Self {
        let mode = blueprint.generation_recipe.discipline_mode;
        let swing_ratio = infer_song_swing_ratio(blueprint);
        let max_bar = blueprint
            .sections
            .iter()
            .map(|s| s.end_bar)
            .chain(blueprint.stems.iter().flat_map(|st| st.events.iter()).map(|e| e.bar + 1))
            .max()
            .unwrap_or(2);
        let bar_beat_offsets = precompute_bar_beat_offsets(timing, max_bar);
        if mode == DisciplineMode::TotalPaskovich {
            return Self {
                mode,
                swing_ratio,
                drum_bias_beats: 0.0,
                drum_beat_grids: BTreeMap::new(),
                drum_anchors_by_bar: BTreeMap::new(),
                bar_beat_offsets,
            };
        }

        // Measure ensemble drum latency bias across Kick & Snare anchors
        let mut kick_snare_offsets: Vec<(f64, f64)> = Vec::new();
        let mut drum_events: Vec<&RhythmicEvent> = Vec::new();
        for stem in &blueprint.stems {
            let is_perc = stem.domain == StemDomain::Percussive || stem.role.is_drum();
            if !is_perc {
                continue;
            }
            for ev in &stem.events {
                drum_events.push(ev);
                if matches!(stem.role, StemRole::DrumKick | StemRole::DrumSnare | StemRole::DrumClap)
                    && ev.confidence >= 0.55
                {
                    let cont = continuous_beat_in_bar(ev);
                    let diff = cont - cont.round();
                    if diff.abs() <= 0.09 {
                        kick_snare_offsets.push((diff, ev.confidence));
                    }
                }
            }
        }
        let drum_bias_beats = if kick_snare_offsets.len() >= 4 {
            weighted_median(&mut kick_snare_offsets)
                .unwrap_or(0.0)
                .clamp(-0.06, 0.06)
        } else {
            0.0
        };

        let drum_beat_grids = solve_beat_subdivisions(
            &drum_events,
            timing,
            &bar_beat_offsets,
            drum_bias_beats,
            swing_ratio,
            None,
            false,
        );

        let drum_anchors_by_bar = collect_drum_anchors_by_bar(
            blueprint,
            timing,
            &bar_beat_offsets,
            &drum_beat_grids,
            drum_bias_beats,
            swing_ratio,
            mode,
        );

        Self {
            mode,
            swing_ratio,
            drum_bias_beats,
            drum_beat_grids,
            drum_anchors_by_bar,
            bar_beat_offsets,
        }
    }

    /// Snap a stem's events deterministically onto the ensemble-aware groove grid,
    /// deduplicate flams under `Conservatory`, and align tonal durations.
    #[must_use]
    pub fn snap_stem_events(
        &self,
        stem: &Stem,
        events: Vec<RhythmicEvent>,
        blueprint: &SongBlueprint,
        timing: &TimingMap,
        dir_ctx: &TrackDirectionContext,
    ) -> Vec<SnappedEvent> {
        let g = blueprint.generation_recipe.groove_fidelity;
        if self.mode == DisciplineMode::TotalPaskovich {
            return snap_raw_events(events, timing, dir_ctx, g);
        }

        let is_drum = stem.domain == StemDomain::Percussive || stem.role.is_drum();
        let raw_bias = if is_drum {
            self.drum_bias_beats
        } else {
            let b = estimate_stem_downbeat_bias_beats(stem).clamp(-0.08, 0.16);
            if b.abs() < 0.004 { 0.0 } else { b }
        };

        let refs: Vec<&RhythmicEvent> = events.iter().collect();
        let beat_grids = if is_drum {
            self.drum_beat_grids.clone()
        } else {
            solve_beat_subdivisions(
                &refs,
                timing,
                &self.bar_beat_offsets,
                raw_bias,
                self.swing_ratio,
                Some(&self.drum_beat_grids),
                false,
            )
        };

        let mut poly_head_delta: BTreeMap<u32, (u32, u64, u64)> = BTreeMap::new();
        let is_harmony_chordal = matches!(
            stem.role,
            StemRole::HarmonyKeys | StemRole::HarmonyGuitar | StemRole::HarmonyPad | StemRole::Other
        );
        let mut ctx = StemSnapCtx {
            stem_role: stem.role,
            is_drum,
            is_harmony_chordal,
            raw_bias,
            beat_grids: &beat_grids,
            blueprint,
            timing,
            dir_ctx,
            poly_head_delta: &mut poly_head_delta,
        };
        if is_harmony_chordal {
            let mut earliest_by_group: BTreeMap<u32, (u64, &RhythmicEvent)> = BTreeMap::new();
            for ev in &events {
                if let Some(pg) = ev.poly_group_id {
                    let raw_t = timing.event_start_tick_precise(ev, g);
                    earliest_by_group
                        .entry(pg)
                        .and_modify(|cur| {
                            if raw_t < cur.0 {
                                *cur = (raw_t, ev);
                            }
                        })
                        .or_insert((raw_t, ev));
                }
            }
            for head_ev in earliest_by_group.into_values().map(|(_, ev)| ev) {
                let _ = self.snap_single_stem_event(head_ev.clone(), &mut ctx);
            }
        }
        let mut snapped = Vec::with_capacity(events.len());
        for ev in events {
            snapped.push(self.snap_single_stem_event(ev, &mut ctx));
        }

        if self.mode == DisciplineMode::Conservatory {
            snapped = deduplicate_flams(snapped, blueprint, timing, is_drum);
        }

        snapped
    }

    fn attract_to_drum_anchor(
        &self,
        bar: u32,
        target_tick: u64,
        max_win_ticks: u64,
        is_bass: bool,
    ) -> u64 {
        let Some(anchors) = self.drum_anchors_by_bar.get(&bar) else {
            return target_tick;
        };
        let mut best: Option<(bool, f64, u64)> = None;
        for a in anchors {
            let d = a.quantized_tick.abs_diff(target_tick);
            if d <= max_win_ticks {
                #[allow(clippy::cast_precision_loss)]
                let cost = (d as f64) - a.strength.clamp(0.1, 1.0) * 6.0;
                let better = best.is_none_or(|(b_prim, b_cost, _)| {
                    (a.is_primary_pocket && !b_prim)
                        || (a.is_primary_pocket == b_prim && cost < b_cost)
                });
                if better {
                    best = Some((a.is_primary_pocket, cost, a.quantized_tick));
                }
            }
        }
        let Some((_, _, anchor_tick)) = best else {
            return target_tick;
        };
        if is_bass {
            anchor_tick
        } else {
            // Pull Harmony/Lead 75% toward drum anchor
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                let blended = (target_tick as f64) * 0.25 + (anchor_tick as f64) * 0.75;
                blended.round().max(0.0) as u64
            }
        }
    }
}

fn align_rhythmic_duration_beats(raw_dur: f64, sub: SubGrid) -> f64 {
    if raw_dur < 0.20 {
        return raw_dur;
    }
    let candidates: &[f64] = if sub == SubGrid::Triplet {
        &[1.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0, 2.0, 4.0]
    } else {
        &[0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
    };
    for &unit in candidates {
        if (raw_dur - unit).abs() <= 0.18 * unit {
            return unit;
        }
    }
    raw_dur
}

fn deduplicate_flams(
    mut events: Vec<SnappedEvent>,
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    is_drum: bool,
) -> Vec<SnappedEvent> {
    if events.len() < 2 {
        return events;
    }
    events.sort_by(|a, b| {
        a.start_tick
            .cmp(&b.start_tick)
            .then_with(|| a.event.voice_index.cmp(&b.event.voice_index))
    });

    let mut out: Vec<SnappedEvent> = Vec::with_capacity(events.len());
    for cur in events {
        let beat_ms = effective_beat_ms(blueprint, timing, cur.event.bar);
        let tpb = ticks_per_beat(timing.time_sig_at_bar(cur.event.bar));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let flam_ticks = ((32.0 / beat_ms.max(150.0)) * tpb).round().clamp(8.0, 0.08 * tpb) as u64;

        let should_merge = out.last().is_some_and(|prev| {
            cur.start_tick.saturating_sub(prev.start_tick) <= flam_ticks
                && (is_drum
                    || (!(prev.event.poly_group_id.is_some()
                        && prev.event.poly_group_id == cur.event.poly_group_id)
                        && prev.event.contour_step.unwrap_or(0) == 0
                        && cur.event.contour_step.unwrap_or(0) == 0))
        });
        if should_merge && let Some(prev) = out.last_mut() {
            prev.event.velocity = prev.event.velocity.max(cur.event.velocity);
            prev.event.accent_weight = prev.event.accent_weight.max(cur.event.accent_weight);
            prev.event.confidence = prev.event.confidence.max(cur.event.confidence);
            prev.dur_ticks = prev.dur_ticks.max(cur.dur_ticks);
        } else {
            out.push(cur);
        }
    }
    out
}

/// Apply discipline-aware pitch-bend glitch gating (strips poly/chord bends, deadzones sour detuning,
/// drops ultra-short/low-confidence gliss blips, and tames extreme jumps).
#[must_use]
pub fn filter_pitch_bend_cents(
    mode: DisciplineMode,
    stem_role: StemRole,
    raw_cents: i16,
    duration_beats: f64,
    confidence: f64,
    prev_cents: Option<i16>,
    min_delta_beats: f64,
) -> i16 {
    if raw_cents == 0 || mode == DisciplineMode::TotalPaskovich {
        return raw_cents;
    }
    if matches!(
        stem_role,
        StemRole::HarmonyKeys | StemRole::HarmonyGuitar | StemRole::HarmonyPad | StemRole::Other
    ) {
        return 0;
    }
    let abs_c = raw_cents.abs();
    match mode {
        DisciplineMode::Conservatory => {
            if !(35..=85).contains(&abs_c) || duration_beats < 0.45 || confidence < 0.60 {
                return 0;
            }
            if let Some(prev) = prev_cents
                && min_delta_beats <= 0.5
                && (prev - raw_cents).abs() >= 70
                && prev.signum() != raw_cents.signum()
            {
                return 0;
            }
            raw_cents
        }
        DisciplineMode::SlightlyPaskovich => {
            if abs_c < 28 || duration_beats < 0.25 || confidence < 0.45 {
                return 0;
            }
            raw_cents.clamp(-100, 100)
        }
        DisciplineMode::TotalPaskovich => raw_cents,
    }
}

/// Filter pitch bends sequentially with bidirectional whip-glitch detection across `<= 0.5` beats.
#[must_use]
pub fn filter_sequence_pitch_bend(
    snapped: &[SnappedEvent],
    idx: usize,
    prev_pb: Option<(u64, i16)>,
    mode: DisciplineMode,
    stem_role: StemRole,
    tpb: f64,
) -> i16 {
    let item = &snapped[idx];
    let ev = &item.event;
    let safe_tpb = tpb.max(1.0);
    let (prev_cents, prev_delta_beats) = prev_pb.map_or((None, 99.0), |(pt, pc)| {
        #[allow(clippy::cast_precision_loss)]
        let db = (item.start_tick.saturating_sub(pt) as f64) / safe_tpb;
        (Some(pc), db)
    });
    let pb = filter_pitch_bend_cents(
        mode,
        stem_role,
        ev.pitch_bend_cents,
        ev.duration_beats,
        ev.confidence,
        prev_cents,
        prev_delta_beats,
    );
    if pb == 0 || mode != DisciplineMode::Conservatory {
        return pb;
    }
    for prev_item in snapped[..idx].iter().rev() {
        #[allow(clippy::cast_precision_loss)]
        let pd = (item.start_tick.saturating_sub(prev_item.start_tick) as f64) / safe_tpb;
        if pd > 0.5 {
            break;
        }
        let pc = prev_item.event.pitch_bend_cents;
        if pc != 0 && (pb - pc).abs() >= 70 && pb.signum() != pc.signum() {
            return 0;
        }
    }
    for next_item in &snapped[idx + 1..] {
        #[allow(clippy::cast_precision_loss)]
        let nd = (next_item.start_tick.saturating_sub(item.start_tick) as f64) / safe_tpb;
        if nd > 0.5 {
            break;
        }
        let nc = next_item.event.pitch_bend_cents;
        if nc != 0 && (pb - nc).abs() >= 70 && pb.signum() != nc.signum() {
            return 0;
        }
    }
    pb
}

struct StemSnapCtx<'a> {
    stem_role: StemRole,
    is_drum: bool,
    is_harmony_chordal: bool,
    raw_bias: f64,
    beat_grids: &'a BTreeMap<u32, SubGrid>,
    blueprint: &'a SongBlueprint,
    timing: &'a TimingMap,
    dir_ctx: &'a TrackDirectionContext,
    poly_head_delta: &'a mut BTreeMap<u32, (u32, u64, u64)>,
}

fn snap_raw_events(
    events: Vec<RhythmicEvent>,
    timing: &TimingMap,
    dir_ctx: &TrackDirectionContext,
    groove_fidelity: f64,
) -> Vec<SnappedEvent> {
    events
        .into_iter()
        .map(|ev| {
            let approx = timing.event_start_tick_precise(&ev, groove_fidelity);
            let dir = dir_ctx.resolve(approx);
            let start_tick = if dir.timing_feel == Some(TimingFeel::Straight) {
                let snapped_b = ((ev.beat_pos - 1.0) * 4.0).round().max(0.0) / 4.0 + 1.0;
                timing.event_start_tick(ev.bar, snapped_b, 0.0, 0.0)
            } else {
                let base = timing.event_start_tick_precise(&ev, groove_fidelity);
                match dir.timing_feel {
                    Some(TimingFeel::LaidBack) => base.saturating_add(16),
                    Some(TimingFeel::Pushed) => base.saturating_sub(14),
                    _ => base,
                }
            };
            let dur_ticks = timing.duration_ticks(ev.bar, ev.duration_beats);
            let snapped_beat_in_bar = (ev.beat_pos - 1.0).max(0.0);
            let strong = is_strong_metric_slot(snapped_beat_in_bar, timing.time_sig_at_bar(ev.bar));
            SnappedEvent {
                event: ev,
                start_tick,
                dur_ticks,
                snapped_beat_in_bar,
                sub_grid: SubGrid::Sixteenth,
                is_strong_beat: strong,
            }
        })
        .collect()
}

impl EnsembleGridContext {
    fn snap_single_stem_event(&self, mut ev: RhythmicEvent, ctx: &mut StemSnapCtx<'_>) -> SnappedEvent {
        let g = ctx.blueprint.generation_recipe.groove_fidelity;
        let approx_raw_tick = ctx.timing.event_start_tick_precise(&ev, g);
        let dir = ctx.dir_ctx.resolve(approx_raw_tick);
        let is_straight_dir = dir.timing_feel == Some(TimingFeel::Straight);
        let cont_raw = (continuous_beat_in_bar(&ev) - ctx.raw_bias).max(-0.10);
        let mut sig = ctx.timing.time_sig_at_bar(ev.bar);
        let mut sig_bpb = u32::from(sig[0].max(1));
        let abs_off = lookup_bar_beat_offset(&self.bar_beat_offsets, ctx.timing, ev.bar);
        let (_, mut target_in_bar, sub_grid) = resolve_target_beat_in_bar(
            cont_raw,
            abs_off,
            sig_bpb,
            ctx.beat_grids,
            self.swing_ratio,
            is_straight_dir,
        );
        let diff_beats = cont_raw - target_in_bar;
        while target_in_bar >= f64::from(sig_bpb) {
            target_in_bar -= f64::from(sig_bpb);
            ev.bar = ev.bar.saturating_add(1);
            sig = ctx.timing.time_sig_at_bar(ev.bar);
            sig_bpb = u32::from(sig[0].max(1));
        }
        let beat_ms = effective_beat_ms(ctx.blueprint, ctx.timing, ev.bar);
        let strong = is_strong_metric_slot(target_in_bar, sig);
        let residual =
            magnetic_residual_beats(diff_beats, beat_ms, &ev, strong, g, self.mode, is_straight_dir);

        let tpb = ticks_per_beat(ctx.timing.time_sig_at_bar(ev.bar));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let strum_win_ticks =
            ((75.0 / beat_ms.max(150.0)) * tpb).round().clamp(16.0, 0.16 * tpb) as u64;

        let mut base_tick = if ctx.is_harmony_chordal
            && let Some(pg) = ev.poly_group_id
            && let Some(&(head_bar, head_raw_t, head_snapped_t)) = ctx.poly_head_delta.get(&pg)
            && ev.bar == head_bar
            && approx_raw_tick.saturating_sub(head_raw_t) <= strum_win_ticks
        {
            let spread = approx_raw_tick.saturating_sub(head_raw_t);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let max_spread = ((28.0 / beat_ms.max(150.0)) * tpb).round().clamp(4.0, 90.0) as u64;
            head_snapped_t.saturating_add(spread.min(max_spread))
        } else {
            let target_tick =
                ctx.timing.event_start_tick(ev.bar, 1.0 + target_in_bar + residual, 0.0, 0.0);
            let is_rhythm_section = matches!(
                ctx.stem_role,
                StemRole::Bass
                    | StemRole::HarmonyKeys
                    | StemRole::HarmonyGuitar
                    | StemRole::HarmonyPad
                    | StemRole::Other
            );
            let anchor_slot_eligible = ctx.stem_role == StemRole::Bass
                || strong
                || (is_rhythm_section && is_beat_slot(target_in_bar));
            let locked = if self.mode == DisciplineMode::Conservatory
                && !ctx.is_drum
                && !is_straight_dir
                && anchor_slot_eligible
            {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let win_ticks = ((32.0 / beat_ms.max(150.0)) * tpb).round().min(0.09 * tpb) as u64;
                self.attract_to_drum_anchor(
                    ev.bar,
                    target_tick,
                    win_ticks,
                    ctx.stem_role == StemRole::Bass,
                )
            } else {
                target_tick
            };
            if ctx.is_harmony_chordal
                && let Some(pg) = ev.poly_group_id
            {
                ctx.poly_head_delta
                    .insert(pg, (ev.bar, approx_raw_tick, locked));
            }
            locked
        };

        base_tick = match dir.timing_feel {
            Some(TimingFeel::LaidBack) => base_tick.saturating_add(16),
            Some(TimingFeel::Pushed) => base_tick.saturating_sub(14),
            _ => base_tick,
        };

        let eff_dur_beats = if self.mode == DisciplineMode::Conservatory && !ctx.is_drum {
            align_rhythmic_duration_beats(ev.duration_beats, sub_grid)
        } else {
            ev.duration_beats
        };
        let dur_ticks = ctx.timing.duration_ticks(ev.bar, eff_dur_beats);

        SnappedEvent {
            event: ev,
            start_tick: base_tick,
            dur_ticks,
            snapped_beat_in_bar: target_in_bar,
            sub_grid,
            is_strong_beat: strong,
        }
    }
}
