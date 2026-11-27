use std::collections::BTreeMap;

use groove_ir::{
    ArticulationMark, DisciplineMode, DynamicContour, DynamicLevel, HardwareProfile, MetricFeel,
    OctaveShift, PedalMode, PresenceRole, RhythmicEvent, SimpliceMode, SongBlueprint, Stem,
    StemRole, VoicingStyle,
};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::directions::{ResolvedDirective, TrackDirectionContext};
use crate::grid_snap::{
    EnsembleGridContext, SnappedEvent, filter_pitch_bend_cents, filter_sequence_pitch_bend,
};
use crate::harmony::{ResolvedChord, chord_at_tick};
use crate::reducer::{BucketKind, ReducedTrackPlan};
use crate::timing::{TimingMap, derive_seed_u64, ticks_per_beat};
use crate::types::{
    CompiledNote, CompiledPitchBend, CompiledSectionMarker, CompiledTrack, PPQN,
};

#[derive(Debug, Clone)]
struct RawNote {
    start_tick: u64,
    end_tick: u64,
    pitch: u8,
    velocity: u8,
    accent_weight: f64,
    pitch_bend_cents: i16,
}

fn section_energy_for_tick(
    sections: &[CompiledSectionMarker],
    blueprint: &SongBlueprint,
    stem_id: &str,
    tick: u64,
) -> f64 {
    if let Some(marker) = sections
        .iter()
        .find(|s| tick >= s.start_tick && tick < s.end_tick)
        && let Some(sec) = blueprint
            .sections
            .iter()
            .find(|s| s.id == marker.section_id)
    {
        return sec
            .per_stem_energy
            .get(stem_id)
            .copied()
            .unwrap_or(sec.energy_score);
    }
    0.65
}

fn scale_velocity(base_velocity: u8, section_energy: f64) -> u8 {
    // Soft section-energy preservation (0.88..1.04) around base velocity
    let factor = 0.88 + 0.16 * section_energy.clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let scaled = (f64::from(base_velocity) * factor).round().clamp(1.0, 127.0) as u8;
    scaled
}

fn clamp_register(stem: &Stem) -> (u8, u8) {
    let mut lo = stem.register_midi_low.min(127);
    let mut hi = stem.register_midi_high.min(127);
    if lo == 0 && hi == 0 {
        return match stem.role {
            StemRole::Bass => (28, 52),
            StemRole::LeadMelody | StemRole::VocalMelody => (55, 84),
            _ => (48, 76),
        };
    }
    if hi < lo {
        std::mem::swap(&mut lo, &mut hi);
    }
    (lo, hi)
}

fn nearest_pitch_in_register(pc: u8, target_mid: u8, lo: u8, hi: u8) -> u8 {
    let mut best = None::<(i16, u8)>;
    for oct in 0..=10u8 {
        let cand = oct.saturating_mul(12).saturating_add(pc % 12);
        if cand <= 127 && cand >= lo && cand <= hi {
            let dist = (i16::from(cand) - i16::from(target_mid)).abs();
            if best.is_none_or(|(bd, _)| dist < bd) {
                best = Some((dist, cand));
            }
        }
    }
    if let Some((_, pitch)) = best {
        return pitch;
    }
    // Fallback if register band is narrower than an octave
    let mut c = (target_mid / 12) * 12 + (pc % 12);
    while c < lo && c + 12 <= 127 {
        c += 12;
    }
    while c > hi && c >= 12 {
        c -= 12;
    }
    c.clamp(lo, hi)
}

fn target_pitch_from_norm(norm: Option<f64>, lo: u8, hi: u8) -> u8 {
    let n = norm.unwrap_or(0.5).clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let p = (f64::from(lo) + n * f64::from(hi - lo)).round() as u8;
    p.clamp(lo, hi)
}

fn collect_scale_pitches_in_band(scale_pcs: [u8; 7], lo: u8, hi: u8) -> Vec<u8> {
    let mut out = Vec::new();
    for p in lo..=hi {
        let pc = p % 12;
        if scale_pcs.contains(&pc) {
            out.push(p);
        }
    }
    if out.is_empty() {
        out.push(lo);
    }
    out
}

fn is_strong_beat(beat_pos: f64) -> bool {
    let nearest = beat_pos.round();
    if (beat_pos - nearest).abs() > 0.16 {
        return false;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let b = nearest.max(1.0) as u32;
    b % 2 == 1
}

fn is_low_confidence_bleed(ev: &RhythmicEvent, role: StemRole, mode: DisciplineMode) -> bool {
    if role.is_drum() {
        return false;
    }
    match mode {
        DisciplineMode::Conservatory => {
            (ev.confidence < 0.38 && ev.duration_beats < 0.30)
                || (role == StemRole::Other && ev.confidence < 0.45 && ev.accent_weight < 0.55)
        }
        DisciplineMode::SlightlyPaskovich => {
            matches!(
                role,
                StemRole::HarmonyKeys
                    | StemRole::HarmonyGuitar
                    | StemRole::HarmonyPad
                    | StemRole::Other
            ) && ev.confidence < 0.25
                && ev.duration_beats < 0.20
        }
        DisciplineMode::TotalPaskovich => false,
    }
}

fn preprocess_stem_events(
    stem: &Stem,
    timing: &TimingMap,
    g: f64,
    mode: DisciplineMode,
    dir_ctx: &TrackDirectionContext,
) -> Vec<RhythmicEvent> {
    let mut events: Vec<&RhythmicEvent> = stem.events.iter().collect();
    events.sort_by(|a, b| a.bar.cmp(&b.bar).then_with(|| a.beat_pos.total_cmp(&b.beat_pos)));

    if dir_ctx.is_empty() && mode == DisciplineMode::TotalPaskovich {
        return events.into_iter().cloned().collect();
    }

    let raw_count = events.len();
    let mut filtered_fallback: Option<RhythmicEvent> = None;
    let mut out = Vec::with_capacity(raw_count);
    for ev in events {
        if raw_count > 2 && is_low_confidence_bleed(ev, stem.role, mode) {
            if filtered_fallback.as_ref().is_none_or(|f| ev.confidence > f.confidence) {
                filtered_fallback = Some(ev.clone());
            }
            continue;
        }
        let approx_tick = timing.event_start_tick(ev.bar, ev.beat_pos, ev.microtiming_ratio, g);
        let d = dir_ctx.resolve(approx_tick);

        match d.presence {
            Some(PresenceRole::Tacet) => continue,
            Some(PresenceRole::Sparse) if ev.accent_weight < 0.65 && ev.beat_pos >= 1.2 => {
                continue;
            }
            _ => {}
        }

        let mut cur = ev.clone();
        if d.metric_feel == Some(MetricFeel::HalfTime) {
            if stem.role.is_drum() {
                if matches!(stem.role, StemRole::DrumSnare | StemRole::DrumClap) {
                    if (cur.beat_pos - 2.0).abs() <= 0.25 {
                        cur.beat_pos = 3.0;
                    } else if (cur.beat_pos - 4.0).abs() <= 0.25 {
                        continue;
                    }
                } else if !is_strong_beat(cur.beat_pos) && cur.accent_weight < 0.78 {
                    continue;
                }
                cur.duration_beats = (cur.duration_beats * 1.5).min(6.0);
            } else {
                if !is_strong_beat(cur.beat_pos) && cur.accent_weight < 0.72 {
                    continue;
                }
                cur.duration_beats = (cur.duration_beats * 2.0).min(8.0);
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                cur.tick_in_bar =
                    ((cur.beat_pos - 1.0).max(0.0) * f64::from(PPQN)).round().clamp(0.0, 15_360.0) as u32;
            }
        }

        if d.metric_feel == Some(MetricFeel::DoubleTime) && cur.duration_beats >= 0.75 {
            let half_dur = (cur.duration_beats * 0.5).clamp(0.25, 2.0);
            cur.duration_beats = half_dur;
            let sig_beats = f64::from(timing.time_sig_at_bar(cur.bar)[0].max(1));
            let mut next_bar = cur.bar;
            let mut next_beat = cur.beat_pos + half_dur;
            while next_beat >= 1.0 + sig_beats {
                next_beat -= sig_beats;
                next_bar = next_bar.saturating_add(1);
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let next_vel = ((f64::from(cur.velocity) * 0.86).round().clamp(1.0, 127.0)) as u8;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let next_tick_in_bar =
                ((next_beat - 1.0).max(0.0) * f64::from(PPQN)).round().clamp(0.0, 15_360.0) as u32;
            let second = RhythmicEvent {
                bar: next_bar,
                beat_pos: next_beat,
                tick_in_bar: next_tick_in_bar,
                subdivision_hint: cur.subdivision_hint,
                microtiming_ratio: cur.microtiming_ratio,
                duration_beats: half_dur,
                velocity: next_vel,
                accent_weight: (cur.accent_weight * 0.75).clamp(0.0, 1.0),
                voice_index: cur.voice_index,
                pitch_bend_cents: cur.pitch_bend_cents,
                confidence: cur.confidence,
                contour_step: if stem.role.is_drum() {
                    None
                } else {
                    Some(if stem.role == StemRole::Bass { 7 } else { 2 })
                },
                pitch_register_norm: cur.pitch_register_norm,
                poly_group_id: cur.poly_group_id,
            };
            out.push(cur);
            out.push(second);
        } else {
            out.push(cur);
        }
    }

    if out.is_empty() && raw_count > 0 && let Some(fb) = filtered_fallback {
        let approx_tick = timing.event_start_tick(fb.bar, fb.beat_pos, fb.microtiming_ratio, g);
        if dir_ctx.resolve(approx_tick).presence != Some(PresenceRole::Tacet) {
            out.push(fb);
        }
    }

    out.sort_by(|a, b| a.bar.cmp(&b.bar).then_with(|| a.beat_pos.total_cmp(&b.beat_pos)));
    out
}

fn push_tonal_note_with_octave(out: &mut Vec<RawNote>, mut note: RawNote, shift: Option<OctaveShift>) {
    match shift {
        Some(OctaveShift::OctaveUp) => {
            if note.pitch <= 108 {
                note.pitch = note.pitch.saturating_add(12);
            }
            out.push(note);
        }
        Some(OctaveShift::OctaveDown) => {
            if note.pitch >= 36 {
                note.pitch = note.pitch.saturating_sub(12);
            }
            out.push(note);
        }
        Some(OctaveShift::OctaveDoubling) => {
            let companion = if note.pitch <= 108 {
                note.pitch.saturating_add(12)
            } else {
                note.pitch.saturating_sub(12)
            };
            out.push(note.clone());
            if companion != note.pitch && companion >= 24 {
                note.pitch = companion;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    note.velocity = (f64::from(note.velocity) * 0.90).round().clamp(1.0, 127.0) as u8;
                }
                out.push(note);
            }
        }
        None => out.push(note),
    }
}

fn synth_percussive_stem(
    stem: &Stem,
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
    profile: &HardwareProfile,
    dir_ctx: &TrackDirectionContext,
    ensemble_grid: &EnsembleGridContext,
) -> Vec<RawNote> {
    let g = blueprint.generation_recipe.groove_fidelity;
    let mode = blueprint.generation_recipe.discipline_mode;
    let pitch = profile.drum_note_map.get(&stem.role).copied().unwrap_or(36);
    let events = preprocess_stem_events(stem, timing, g, mode, dir_ctx);
    let snapped = ensemble_grid.snap_stem_events(stem, events, blueprint, timing, dir_ctx);

    snapped
        .into_iter()
        .map(|s| {
            let sec_e = section_energy_for_tick(sections, blueprint, &stem.id, s.start_tick);
            RawNote {
                start_tick: s.start_tick,
                end_tick: s.start_tick.saturating_add(s.dur_ticks),
                pitch,
                velocity: scale_velocity(s.event.velocity, sec_e),
                accent_weight: s.event.accent_weight,
                pitch_bend_cents: 0,
            }
        })
        .collect()
}

fn nearest_scale_pitch_to_target(scale_band: &[u8], target: u8) -> u8 {
    scale_band
        .iter()
        .copied()
        .min_by_key(|&p| (i16::from(p) - i16::from(target)).abs())
        .unwrap_or(target)
}

fn project_chromatic_contour(last_pitch: u8, contour: i8, lo: u8, hi: u8) -> u8 {
    let shifted = (i16::from(last_pitch) + i16::from(contour)).clamp(i16::from(lo), i16::from(hi));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        shifted as u8
    }
}

fn robust_midpoint(stem: &Stem, lo: u8, hi: u8) -> u8 {
    let r_lo = stem.robust_register_low.clamp(lo, hi);
    let r_hi = stem.robust_register_high.clamp(r_lo, hi);
    r_lo.midpoint(r_hi)
}

fn is_avoid_pitch_class(pc: u8, chord: &ResolvedChord) -> bool {
    let pc_mod = pc % 12;
    let semi_clash = chord
        .triad_pcs
        .iter()
        .any(|&tp| (pc_mod + 12 - (tp % 12)) % 12 == 1);
    if semi_clash {
        return true;
    }
    let has_p5 = chord
        .triad_pcs
        .contains(&((chord.root_pc + 7) % 12));
    has_p5 && ((pc_mod + 12 - (chord.root_pc % 12)) % 12 == 6)
}

fn collect_safe_scale_pitches_in_band(
    chord: &ResolvedChord,
    lo: u8,
    hi: u8,
) -> Vec<u8> {
    let mut safe: Vec<u8> = (lo..=hi)
        .filter(|&p| {
            let pc = p % 12;
            chord.triad_pcs.contains(&pc)
                || (chord.scale_pcs.contains(&pc) && !is_avoid_pitch_class(pc, chord))
        })
        .collect();
    if safe.is_empty() {
        safe = collect_scale_pitches_in_band(chord.scale_pcs, lo, hi);
    }
    safe
}

fn collect_triad_pitches_in_band(chord: &ResolvedChord, lo: u8, hi: u8, target: u8) -> Vec<u8> {
    let mut out: Vec<u8> = (lo..=hi)
        .filter(|&p| chord.triad_pcs.contains(&(p % 12)))
        .collect();
    if out.is_empty() {
        out.push(nearest_pitch_in_register(chord.root_pc, target, lo, hi));
    }
    out
}

fn trim_end_tick_at_chord_change(
    start_tick: u64,
    raw_end: u64,
    pitch: u8,
    chords: &[ResolvedChord],
    dir: &ResolvedDirective,
    mode: DisciplineMode,
    timing: &TimingMap,
) -> u64 {
    if mode == DisciplineMode::TotalPaskovich
        || matches!(
            dir.articulation,
            Some(ArticulationMark::Legato | ArticulationMark::Portamento)
        )
        || dir.sustain_pedal == Some(PedalMode::ConPedale)
    {
        return raw_end;
    }
    let next_idx = chords.partition_point(|c| c.start_tick <= start_tick);
    let Some(next_chord) = chords.get(next_idx) else {
        return raw_end;
    };
    if next_chord.start_tick <= start_tick + 1 || raw_end < next_chord.start_tick {
        return raw_end;
    }
    let pc = pitch % 12;
    match mode {
        DisciplineMode::Conservatory => {
            if next_chord.triad_pcs.contains(&pc) {
                raw_end
            } else {
                next_chord.start_tick.saturating_sub(1).max(start_tick + 1)
            }
        }
        DisciplineMode::SlightlyPaskovich => {
            let spill = raw_end.saturating_sub(next_chord.start_tick);
            let tpb = ticks_per_beat(timing.time_sig_at_bar(timing.bar_at_tick(next_chord.start_tick)));
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let max_spill = (0.35 * tpb).round() as u64;
            if spill > max_spill
                && next_chord.confidence < 0.72
                && !next_chord.chord_pcs.contains(&pc)
            {
                next_chord.start_tick.saturating_sub(1).max(start_tick + 1)
            } else {
                raw_end
            }
        }
        DisciplineMode::TotalPaskovich => raw_end,
    }
}

struct BassPitchCtx<'a> {
    chord: &'a ResolvedChord,
    is_chord_change: bool,
    is_strong_beat: bool,
    snapped_beat_in_bar: f64,
    last_pitch: u8,
    target_hint: u8,
    bounds: (u8, u8),
    mutation: f64,
    mode: DisciplineMode,
}

fn pick_bass_pitch_conservatory(
    ev: &RhythmicEvent,
    ctx: &BassPitchCtx<'_>,
    rng: &mut ChaCha8Rng,
) -> u8 {
    let (lo, hi) = ctx.bounds;
    let m = ctx.mutation;
    let chord = ctx.chord;
    let contour = ev.contour_step.unwrap_or(0);
    let is_sustained = ev.duration_beats >= 0.75;

    if ctx.is_chord_change
        || (ctx.is_strong_beat && (ctx.snapped_beat_in_bar < 0.20 || ev.accent_weight >= 0.75))
    {
        if (contour == 12 || contour == -12) && m < 0.35 && !ctx.is_chord_change {
            let oct_target = project_chromatic_contour(ctx.last_pitch, contour, lo, hi);
            nearest_pitch_in_register(chord.bass_pc, oct_target, lo, hi)
        } else {
            nearest_pitch_in_register(chord.bass_pc, ctx.target_hint, lo, hi)
        }
    } else if ctx.is_strong_beat || ev.accent_weight >= 0.75 || is_sustained {
        let projected = if contour != 0 {
            project_chromatic_contour(ctx.last_pitch, contour, lo, hi)
        } else {
            ctx.last_pitch
        };
        if contour != 0 && chord.triad_pcs.contains(&(projected % 12)) && m < 0.35 {
            projected
        } else {
            let use_alt = m > 0.25 && rng.random_bool((m * 0.35).min(0.55));
            let pc = if use_alt && chord.triad_pcs.len() >= 3 {
                if rng.random_bool(0.7) { chord.triad_pcs[2] } else { chord.triad_pcs[1] }
            } else {
                chord.bass_pc
            };
            nearest_pitch_in_register(pc, projected.midpoint(ctx.target_hint), lo, hi)
        }
    } else {
        let safe_band = collect_safe_scale_pitches_in_band(chord, lo, hi);
        let projected = project_chromatic_contour(ctx.last_pitch, contour, lo, hi);
        let mut p_idx = safe_band
            .iter()
            .enumerate()
            .min_by_key(|(_, p)| (i16::from(**p) - i16::from(projected)).abs())
            .map_or(0, |(idx, _)| idx);
        if contour == 0 && m > 0.30 && rng.random_bool((m * 0.30).min(0.45)) {
            let step_dir: isize = if rng.random_bool(0.5) { 1 } else { -1 };
            p_idx = (p_idx.cast_signed() + step_dir)
                .clamp(0, safe_band.len().saturating_sub(1).cast_signed())
                .cast_unsigned();
        }
        let cand = safe_band[p_idx];
        if (cand % 12) == chord.bass_pc || chord.triad_pcs.contains(&(cand % 12)) {
            cand
        } else if contour == 0 && m < 0.35 {
            nearest_pitch_in_register(chord.bass_pc, cand, lo, hi)
        } else {
            cand
        }
    }
}

fn pick_bass_pitch_slightly_paskovich(
    ev: &RhythmicEvent,
    ctx: &BassPitchCtx<'_>,
    rng: &mut ChaCha8Rng,
) -> u8 {
    let (lo, hi) = ctx.bounds;
    let m = ctx.mutation;
    let chord = ctx.chord;
    let contour = ev.contour_step.unwrap_or(0);

    if ctx.is_chord_change || ev.accent_weight >= 0.75 {
        let use_alt = m > 0.2 && ev.beat_pos > 1.25 && rng.random_bool((m * 0.35).min(0.60));
        let pc = if use_alt && !ctx.is_chord_change && chord.triad_pcs.len() >= 3 {
            if rng.random_bool(0.7) { chord.triad_pcs[2] } else { chord.triad_pcs[1] }
        } else {
            chord.bass_pc
        };
        nearest_pitch_in_register(pc, ctx.target_hint, lo, hi)
    } else {
        let scale_band = collect_scale_pitches_in_band(chord.scale_pcs, lo, hi);
        let projected = project_chromatic_contour(ctx.last_pitch, contour, lo, hi);
        let mut p_idx = scale_band
            .iter()
            .enumerate()
            .min_by_key(|(_, p)| (i16::from(**p) - i16::from(projected)).abs())
            .map_or(0, |(idx, _)| idx);
        if m > 0.3 && rng.random_bool((m * 0.28).min(0.30)) {
            let step_dir: isize = if rng.random_bool(0.5) { 1 } else { -1 };
            p_idx = (p_idx.cast_signed() + step_dir)
                .clamp(0, scale_band.len().saturating_sub(1).cast_signed())
                .cast_unsigned();
        }
        let cand = scale_band[p_idx];
        if contour == 0 && m < 0.25 && !chord.chord_pcs.contains(&(cand % 12)) {
            nearest_pitch_in_register(chord.bass_pc, cand, lo, hi)
        } else {
            cand
        }
    }
}

fn pick_bass_pitch_total_paskovich(
    ev: &RhythmicEvent,
    ctx: &BassPitchCtx<'_>,
    rng: &mut ChaCha8Rng,
) -> u8 {
    let (lo, hi) = ctx.bounds;
    let m = ctx.mutation;
    let chord = ctx.chord;
    let contour = ev.contour_step.unwrap_or(0);

    if ev.accent_weight >= 0.75 {
        let use_alt = m > 0.2 && ev.beat_pos > 1.25 && rng.random_bool((m * 0.35).min(0.65));
        let pc = if use_alt && chord.chord_pcs.len() >= 3 {
            if rng.random_bool(0.7) { chord.chord_pcs[2] } else { chord.chord_pcs[1] }
        } else {
            chord.bass_pc
        };
        return nearest_pitch_in_register(pc, ctx.target_hint, lo, hi);
    }
    let scale_band = collect_scale_pitches_in_band(chord.scale_pcs, lo, hi);
    let cand = if contour == 0 {
        let mut cur_idx = scale_band
            .iter()
            .position(|&p| p >= ctx.last_pitch)
            .unwrap_or(scale_band.len().saturating_sub(1));
        if rng.random_bool((m * 0.45).min(0.6)) {
            let step_dir: isize = if rng.random_bool(0.5) { 1 } else { -1 };
            cur_idx = (cur_idx.cast_signed() + step_dir)
                .clamp(0, scale_band.len().saturating_sub(1).cast_signed())
                .cast_unsigned();
        }
        scale_band[cur_idx]
    } else {
        let projected = project_chromatic_contour(ctx.last_pitch, contour, lo, hi);
        let mut p_idx = scale_band
            .iter()
            .enumerate()
            .min_by_key(|(_, p)| (i16::from(**p) - i16::from(projected)).abs())
            .map_or(0, |(idx, _)| idx);
        if m > 0.3 && rng.random_bool((m * 0.4).min(0.6)) {
            let jitter = rng.random_range(-1_i32..=1) as isize;
            p_idx = (p_idx.cast_signed() + jitter)
                .clamp(0, scale_band.len().saturating_sub(1).cast_signed())
                .cast_unsigned();
        }
        scale_band[p_idx]
    };
    if contour == 0 && m < 0.25 && !chord.chord_pcs.contains(&(cand % 12)) {
        nearest_pitch_in_register(chord.bass_pc, cand, lo, hi)
    } else {
        cand
    }
}

fn pick_bass_pitch(ev: &RhythmicEvent, ctx: &BassPitchCtx<'_>, rng: &mut ChaCha8Rng) -> u8 {
    match ctx.mode {
        DisciplineMode::Conservatory => pick_bass_pitch_conservatory(ev, ctx, rng),
        DisciplineMode::SlightlyPaskovich => pick_bass_pitch_slightly_paskovich(ev, ctx, rng),
        DisciplineMode::TotalPaskovich => pick_bass_pitch_total_paskovich(ev, ctx, rng),
    }
}

fn synth_bass_stem(
    stem: &Stem,
    env: StemSynthEnv<'_>,
    rng: &mut ChaCha8Rng,
) -> Vec<RawNote> {
    let recipe = &env.blueprint.generation_recipe;
    let g = recipe.groove_fidelity;
    let m = recipe.melodic_mutation.clamp(0.0, 1.0);
    let mode = recipe.discipline_mode;
    let (lo, hi) = clamp_register(stem);

    let events = preprocess_stem_events(stem, env.timing, g, mode, env.dir_ctx);
    let snapped = env
        .ensemble_grid
        .snap_stem_events(stem, events, env.blueprint, env.timing, env.dir_ctx);

    let mut last_pitch =
        nearest_pitch_in_register(env.chords[0].bass_pc, robust_midpoint(stem, lo, hi), lo, hi);
    let mut last_chord_start: Option<u64> = None;
    let mut prev_pb: Option<(u64, i16)> = None;
    let mut out = Vec::with_capacity(snapped.len());

    for (idx, item) in snapped.iter().enumerate() {
        let ev = &item.event;
        let start_tick = item.start_tick;
        let dir = env.dir_ctx.resolve(start_tick);
        let chord = chord_at_tick(env.chords, start_tick);
        let is_chord_change = last_chord_start != Some(chord.start_tick);
        last_chord_start = Some(chord.start_tick);
        let sec_e = section_energy_for_tick(env.sections, env.blueprint, &stem.id, start_tick);

        let target_hint = if ev.pitch_register_norm.is_some() {
            target_pitch_from_norm(ev.pitch_register_norm, lo, hi)
        } else {
            last_pitch
        };

        let pitch = pick_bass_pitch(
            ev,
            &BassPitchCtx {
                chord,
                is_chord_change,
                is_strong_beat: item.is_strong_beat,
                snapped_beat_in_bar: item.snapped_beat_in_bar,
                last_pitch,
                target_hint,
                bounds: (lo, hi),
                mutation: m,
                mode,
            },
            rng,
        );

        let raw_end = start_tick.saturating_add(item.dur_ticks);
        let end_tick = trim_end_tick_at_chord_change(
            start_tick,
            raw_end,
            pitch,
            env.chords,
            &dir,
            mode,
            env.timing,
        );
        let tpb = ticks_per_beat(env.timing.time_sig_at_bar(ev.bar)).max(1.0);
        let filtered_pb = filter_sequence_pitch_bend(&snapped, idx, prev_pb, mode, stem.role, tpb);
        if filtered_pb != 0 {
            prev_pb = Some((start_tick, filtered_pb));
        }

        last_pitch = pitch;
        push_tonal_note_with_octave(
            &mut out,
            RawNote {
                start_tick,
                end_tick,
                pitch,
                velocity: scale_velocity(ev.velocity, sec_e),
                accent_weight: ev.accent_weight,
                pitch_bend_cents: filtered_pb,
            },
            dir.octave_shift,
        );
    }
    out
}

#[derive(Clone, Copy)]
struct StemSynthEnv<'a> {
    blueprint: &'a SongBlueprint,
    timing: &'a TimingMap,
    sections: &'a [CompiledSectionMarker],
    chords: &'a [ResolvedChord],
    dir_ctx: &'a TrackDirectionContext,
    ensemble_grid: &'a EnsembleGridContext,
}

struct ChordVoiceSpec<'a> {
    chord_pitches: &'a [u8],
    triad_pitches: &'a [u8],
    allowed_pcs: &'a [u8],
    prev_voicing: &'a [u8],
    role: StemRole,
    max_poly: u8,
    center: u8,
    hi: u8,
    mutation: f64,
    mode: DisciplineMode,
    voicing: Option<VoicingStyle>,
}

fn has_harsh_voicing_clash(pitches: &[u8]) -> bool {
    let mut sorted = pitches.to_vec();
    sorted.sort_unstable();
    for pair in sorted.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let diff = b.saturating_sub(a);
        if diff == 1 || (a < 60 && diff < 3) {
            return true;
        }
    }
    for (i, &a) in sorted.iter().enumerate() {
        for &b in &sorted[i + 1..] {
            let pc_diff = b.saturating_sub(a) % 12;
            if pc_diff == 1 || pc_diff == 11 {
                return true;
            }
        }
    }
    false
}

fn voicing_voice_leading_cost(candidate: &[u8], prev_voicing: &[u8]) -> u32 {
    if prev_voicing.is_empty() || candidate.is_empty() {
        return 0;
    }
    candidate
        .iter()
        .map(|&p| {
            prev_voicing
                .iter()
                .map(|&pv| u32::from(p.abs_diff(pv)))
                .min()
                .unwrap_or(0)
        })
        .sum()
}

fn rank_chord_candidates(pool: &[u8], spec: &ChordVoiceSpec<'_>) -> Vec<u8> {
    let mut ranked = pool.to_vec();
    ranked.sort_by_key(|&p| {
        let vl_cost = if spec.prev_voicing.is_empty() {
            0
        } else {
            spec.prev_voicing
                .iter()
                .map(|&pv| i32::from(p.abs_diff(pv)))
                .min()
                .unwrap_or(0)
        };
        let center_cost = (i32::from(p) - i32::from(spec.center)).abs();
        (vl_cost * 3 + center_cost, p)
    });
    ranked
}

fn fill_spaced_chord_voices(
    chosen: &mut Vec<u8>,
    ranked_pool: &[u8],
    desired_voices: usize,
    mode: DisciplineMode,
) {
    let min_gap = |a: u8, b: u8| -> u8 {
        if mode == DisciplineMode::Conservatory && a.min(b) < 60 { 3 } else { 2 }
    };
    for &p in ranked_pool {
        if chosen.len() >= desired_voices {
            break;
        }
        if !chosen.contains(&p)
            && chosen.iter().all(|&existing| {
                existing.abs_diff(p) >= min_gap(existing, p)
                    && (mode != DisciplineMode::Conservatory
                        || !matches!(existing.abs_diff(p) % 12, 1 | 11))
            })
        {
            chosen.push(p);
        }
    }
}

fn maybe_invert_single_voicing(
    chosen: &mut Vec<u8>,
    spec: &ChordVoiceSpec<'_>,
    rng: &mut ChaCha8Rng,
) {
    if !spec.prev_voicing.is_empty() && chosen.len() >= 2 {
        let mut alt = chosen.clone();
        let inv = alt[0].saturating_add(12);
        if inv <= spec.hi && !alt.contains(&inv) {
            alt[0] = inv;
            alt.sort_unstable();
            chosen.sort_unstable();
            let clash_ok =
                spec.mode == DisciplineMode::TotalPaskovich || !has_harsh_voicing_clash(&alt);
            if clash_ok
                && voicing_voice_leading_cost(&alt, spec.prev_voicing)
                    < voicing_voice_leading_cost(chosen, spec.prev_voicing)
            {
                *chosen = alt;
            }
        }
    }
    if spec.mode != DisciplineMode::Conservatory
        && spec.mutation > 0.4
        && rng.random_bool((spec.mutation * 0.35).min(0.5))
        && chosen.len() >= 2
    {
        let mut alt = chosen.clone();
        let inv = alt[0].saturating_add(12);
        if inv <= spec.hi && !alt.contains(&inv) {
            alt[0] = inv;
            if spec.mode == DisciplineMode::TotalPaskovich || !has_harsh_voicing_clash(&alt) {
                *chosen = alt;
            }
        }
    }
}

fn pick_single_chord_voices(spec: &ChordVoiceSpec<'_>, rng: &mut ChaCha8Rng) -> Vec<u8> {
    let desired_voices = match spec.role {
        StemRole::Other => usize::from(spec.max_poly.min(2)),
        _ => usize::from(spec.max_poly.clamp(1, 4)).min(spec.allowed_pcs.len().max(1)),
    };
    let primary_raw = if spec.mode == DisciplineMode::Conservatory && !spec.triad_pitches.is_empty() {
        spec.triad_pitches
    } else {
        spec.chord_pitches
    };
    let mut chosen = Vec::new();
    fill_spaced_chord_voices(
        &mut chosen,
        &rank_chord_candidates(primary_raw, spec),
        desired_voices,
        spec.mode,
    );
    if spec.mode == DisciplineMode::Conservatory && chosen.len() < desired_voices {
        fill_spaced_chord_voices(
            &mut chosen,
            &rank_chord_candidates(spec.chord_pitches, spec),
            desired_voices,
            spec.mode,
        );
    }
    if chosen.is_empty() {
        chosen.push(spec.chord_pitches[0]);
    }
    maybe_invert_single_voicing(&mut chosen, spec, rng);
    if spec.voicing == Some(VoicingStyle::OpenDrop2) && chosen.len() >= 3 {
        chosen.sort_unstable();
        let drop_idx = chosen.len() - 2;
        let dropped = chosen[drop_idx].saturating_sub(12);
        if dropped >= 28 && !chosen.contains(&dropped) {
            chosen[drop_idx] = dropped;
        }
    }
    chosen.sort_unstable();
    chosen
}

struct MultiStrumCtx<'a> {
    chord_pitches: &'a [u8],
    triad_pitches: &'a [u8],
    chords: &'a [ResolvedChord],
    sec_e: f64,
    bounds: (u8, u8),
    timing: &'a TimingMap,
    mutation: f64,
    mode: DisciplineMode,
    stem_role: StemRole,
    octave_shift: Option<OctaveShift>,
}

fn emit_conservatory_strum_group(
    group: &[SnappedEvent],
    ctx: &MultiStrumCtx<'_>,
    prev_voicing: &[u8],
    out: &mut Vec<RawNote>,
) -> Vec<u8> {
    let (lo, hi) = ctx.bounds;
    let core_pool = if ctx.triad_pitches.is_empty() {
        ctx.chord_pitches
    } else {
        ctx.triad_pitches
    };
    let center_hint = prev_voicing
        .first()
        .copied()
        .unwrap_or_else(|| target_pitch_from_norm(group[0].event.pitch_register_norm, lo, hi));
    let mut sorted_core = core_pool.to_vec();
    sorted_core.sort_by_key(|&p| ((i16::from(p) - i16::from(center_hint)).abs(), p));
    let mut voicing_pool: Vec<u8> = Vec::new();
    for &p in &sorted_core {
        if !voicing_pool.contains(&p)
            && voicing_pool
                .iter()
                .all(|&e| e.abs_diff(p) >= 2 && !matches!(e.abs_diff(p) % 12, 1 | 11))
        {
            voicing_pool.push(p);
            if voicing_pool.len() >= group.len().clamp(3, 6) {
                break;
            }
        }
    }
    if voicing_pool.is_empty() {
        voicing_pool.push(core_pool[0]);
    }
    voicing_pool.sort_unstable();

    let mut emitted_pitches: Vec<u8> = Vec::with_capacity(group.len());
    for (idx, item) in group.iter().enumerate() {
        let ev = &item.event;
        let pitch = voicing_pool[idx % voicing_pool.len()];
        emitted_pitches.push(pitch);
        let raw_end = item.start_tick.saturating_add(item.dur_ticks);
        let dir = ResolvedDirective::default();
        let end_tick = trim_end_tick_at_chord_change(
            item.start_tick,
            raw_end,
            pitch,
            ctx.chords,
            &dir,
            ctx.mode,
            ctx.timing,
        );
        push_tonal_note_with_octave(
            out,
            RawNote {
                start_tick: item.start_tick,
                end_tick,
                pitch,
                velocity: scale_velocity(ev.velocity, ctx.sec_e),
                accent_weight: ev.accent_weight,
                pitch_bend_cents: 0,
            },
            ctx.octave_shift,
        );
    }
    emitted_pitches.sort_unstable();
    emitted_pitches.dedup();
    emitted_pitches
}

fn emit_multi_strum_group(
    group: &[SnappedEvent],
    ctx: &MultiStrumCtx<'_>,
    prev_voicing: &[u8],
    rng: &mut ChaCha8Rng,
    out: &mut Vec<RawNote>,
) -> Vec<u8> {
    if ctx.mode == DisciplineMode::Conservatory {
        return emit_conservatory_strum_group(group, ctx, prev_voicing, out);
    }

    let (lo, hi) = ctx.bounds;
    let mut emitted_pitches: Vec<u8> = Vec::with_capacity(group.len());
    for (idx, item) in group.iter().enumerate() {
        let ev = &item.event;
        let hint = target_pitch_from_norm(ev.pitch_register_norm, lo, hi);
        let base_idx = ctx
            .chord_pitches
            .iter()
            .enumerate()
            .min_by_key(|(_, p)| (i16::from(**p) - i16::from(hint)).abs())
            .map_or(0, |(i, _)| i);
        let spread_idx = (base_idx + usize::from(ev.voice_index).max(idx)) % ctx.chord_pitches.len();
        let mut pitch = ctx.chord_pitches[spread_idx];
        if ctx.mutation > 0.35
            && rng.random_bool((ctx.mutation * 0.3).min(0.45))
            && ctx.chord_pitches.len() > 1
        {
            let cand = ctx.chord_pitches[(spread_idx + 1) % ctx.chord_pitches.len()];
            if ctx.mode == DisciplineMode::TotalPaskovich
                || !emitted_pitches.iter().any(|&ep| matches!(ep.abs_diff(cand) % 12, 1 | 11))
            {
                pitch = cand;
            }
        }
        emitted_pitches.push(pitch);
        let pb = filter_pitch_bend_cents(
            ctx.mode,
            ctx.stem_role,
            ev.pitch_bend_cents,
            ev.duration_beats,
            ev.confidence,
            None,
            99.0,
        );
        push_tonal_note_with_octave(
            out,
            RawNote {
                start_tick: item.start_tick,
                end_tick: item.start_tick.saturating_add(item.dur_ticks),
                pitch,
                velocity: scale_velocity(ev.velocity, ctx.sec_e),
                accent_weight: ev.accent_weight,
                pitch_bend_cents: pb,
            },
            ctx.octave_shift,
        );
    }
    emitted_pitches.sort_unstable();
    emitted_pitches.dedup();
    emitted_pitches
}

fn group_harmony_events(
    snapped: Vec<SnappedEvent>,
    timing: &TimingMap,
) -> Vec<Vec<SnappedEvent>> {
    let mut timed = snapped;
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
    ev: &RhythmicEvent,
    arp_ioi_limit: u64,
    dir: &ResolvedDirective,
) -> bool {
    let ev_tick = groups[g_idx][0].start_tick;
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

struct HarmonyCursor {
    prev_voicing: Vec<u8>,
    prev_arp_pitch: u8,
}

fn synth_harmony_stem(
    stem: &Stem,
    env: StemSynthEnv<'_>,
    max_poly: u8,
    rng: &mut ChaCha8Rng,
) -> Vec<RawNote> {
    let recipe = &env.blueprint.generation_recipe;
    let g = recipe.groove_fidelity;
    let m = recipe.melodic_mutation.clamp(0.0, 1.0);
    let mode = recipe.discipline_mode;
    let bounds = clamp_register(stem);

    let events = preprocess_stem_events(stem, env.timing, g, mode, env.dir_ctx);
    let snapped = env
        .ensemble_grid
        .snap_stem_events(stem, events, env.blueprint, env.timing, env.dir_ctx);
    let groups = group_harmony_events(snapped, env.timing);

    let mut out = Vec::new();
    let mut cursor = HarmonyCursor {
        prev_voicing: Vec::new(),
        prev_arp_pitch: robust_midpoint(stem, bounds.0, bounds.1),
    };

    for g_idx in 0..groups.len() {
        synth_single_harmony_group(
            stem,
            &env,
            &groups,
            g_idx,
            bounds,
            max_poly,
            m,
            &mut cursor,
            rng,
            &mut out,
        );
    }
    out
}

fn resolve_group_chord_pitches(
    chord: &ResolvedChord,
    voicing: Option<VoicingStyle>,
    (lo, hi): (u8, u8),
    fallback_pitch: u8,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut allowed_pcs: Vec<u8> = if voicing == Some(VoicingStyle::PowerFifths) {
        vec![chord.root_pc, (chord.root_pc + 7) % 12]
    } else {
        chord.chord_pcs.clone()
    };
    if allowed_pcs.is_empty() {
        allowed_pcs.push(chord.root_pc);
    }

    let triad_allowed: Vec<u8> = if voicing == Some(VoicingStyle::PowerFifths) {
        vec![chord.root_pc, (chord.root_pc + 7) % 12]
    } else if chord.triad_pcs.is_empty() {
        allowed_pcs.clone()
    } else {
        chord.triad_pcs.clone()
    };

    let mut chord_pitches: Vec<u8> = (lo..=hi)
        .filter(|&p| allowed_pcs.contains(&(p % 12)))
        .collect();
    if chord_pitches.is_empty() {
        chord_pitches.push(nearest_pitch_in_register(chord.root_pc, fallback_pitch, lo, hi));
    }
    let mut triad_pitches: Vec<u8> = (lo..=hi)
        .filter(|&p| triad_allowed.contains(&(p % 12)))
        .collect();
    if triad_pitches.is_empty() {
        triad_pitches.clone_from(&chord_pitches);
    }
    (allowed_pcs, chord_pitches, triad_pitches)
}

#[allow(clippy::too_many_arguments)]
fn synth_single_harmony_group(
    stem: &Stem,
    env: &StemSynthEnv<'_>,
    groups: &[Vec<SnappedEvent>],
    g_idx: usize,
    (lo, hi): (u8, u8),
    max_poly: u8,
    mutation: f64,
    cursor: &mut HarmonyCursor,
    rng: &mut ChaCha8Rng,
    out: &mut Vec<RawNote>,
) {
    let mode = env.blueprint.generation_recipe.discipline_mode;
    let mut group = groups[g_idx].clone();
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

    let start_tick = group
        .iter()
        .map(|item| item.start_tick)
        .min()
        .unwrap_or(group[0].start_tick);
    let dir = env.dir_ctx.resolve(start_tick);
    let chord = chord_at_tick(env.chords, start_tick);
    let sec_e = section_energy_for_tick(env.sections, env.blueprint, &stem.id, start_tick);
    let (allowed_pcs, chord_pitches, triad_pitches) =
        resolve_group_chord_pitches(chord, dir.voicing, (lo, hi), cursor.prev_arp_pitch);

    if group.len() > 1 {
        cursor.prev_voicing = emit_multi_strum_group(
            &group,
            &MultiStrumCtx {
                chord_pitches: &chord_pitches,
                triad_pitches: &triad_pitches,
                chords: env.chords,
                sec_e,
                bounds: (lo, hi),
                timing: env.timing,
                mutation,
                mode,
                stem_role: stem.role,
                octave_shift: dir.octave_shift,
            },
            &cursor.prev_voicing,
            rng,
            out,
        );
        if let Some(&top) = cursor.prev_voicing.last() {
            cursor.prev_arp_pitch = top;
        }
        return;
    }

    let item = &group[0];
    let tpb = env.timing.ticks_per_beat_at_tick(item.start_tick);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let arp_ioi_limit = (tpb * 1.05).round().max(1.0) as u64;
    let chosen = pick_harmony_single_pitches(
        stem.role,
        &item.event,
        is_sequential_arpeggio_pluck(groups, g_idx, &item.event, arp_ioi_limit, &dir),
        &allowed_pcs,
        &chord_pitches,
        &triad_pitches,
        (lo, hi),
        max_poly,
        mutation,
        mode,
        dir.voicing,
        cursor,
        rng,
    );
    let pb = filter_pitch_bend_cents(
        mode,
        stem.role,
        item.event.pitch_bend_cents,
        item.event.duration_beats,
        item.event.confidence,
        None,
        99.0,
    );
    let raw_end = item.start_tick.saturating_add(item.dur_ticks);
    for pitch in chosen {
        let end_tick = trim_end_tick_at_chord_change(
            item.start_tick,
            raw_end,
            pitch,
            env.chords,
            &dir,
            mode,
            env.timing,
        );
        push_tonal_note_with_octave(
            out,
            RawNote {
                start_tick: item.start_tick,
                end_tick,
                pitch,
                velocity: scale_velocity(item.event.velocity, sec_e),
                accent_weight: item.event.accent_weight,
                pitch_bend_cents: pb,
            },
            dir.octave_shift,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn pick_harmony_single_pitches(
    role: StemRole,
    ev: &RhythmicEvent,
    is_arp: bool,
    allowed_pcs: &[u8],
    chord_pitches: &[u8],
    triad_pitches: &[u8],
    (lo, hi): (u8, u8),
    max_poly: u8,
    mutation: f64,
    mode: DisciplineMode,
    voicing: Option<VoicingStyle>,
    cursor: &mut HarmonyCursor,
    rng: &mut ChaCha8Rng,
) -> Vec<u8> {
    if is_arp {
        let arp_pool = if mode == DisciplineMode::Conservatory {
            triad_pitches
        } else {
            chord_pitches
        };
        let contour_target = ev
            .contour_step
            .map(|c| project_chromatic_contour(cursor.prev_arp_pitch, c, lo, hi));
        let reg_target = target_pitch_from_norm(ev.pitch_register_norm, lo, hi);
        let target = contour_target.map_or(reg_target, |ct| ct.midpoint(reg_target));
        let arp_pitch = nearest_scale_pitch_to_target(arp_pool, target);
        cursor.prev_arp_pitch = arp_pitch;
        cursor.prev_voicing = vec![arp_pitch];
        return vec![arp_pitch];
    }
    let center = target_pitch_from_norm(ev.pitch_register_norm, lo, hi)
        .midpoint(cursor.prev_arp_pitch);
    let picked = pick_single_chord_voices(
        &ChordVoiceSpec {
            chord_pitches,
            triad_pitches,
            allowed_pcs,
            prev_voicing: &cursor.prev_voicing,
            role,
            max_poly,
            center,
            hi,
            mutation,
            mode,
            voicing,
        },
        rng,
    );
    cursor.prev_arp_pitch = picked[picked.len() / 2];
    cursor.prev_voicing.clone_from(&picked);
    picked
}

#[derive(Clone, Copy)]
struct LeadPitchCtx<'a> {
    chord: &'a ResolvedChord,
    is_chord_change: bool,
    is_strong_beat: bool,
    contour_proj: u8,
    bounds: (u8, u8),
    mutation: f64,
    mode: DisciplineMode,
}

fn pick_lead_pitch_conservatory(
    ev: &RhythmicEvent,
    ctx: LeadPitchCtx<'_>,
    scale_band: &[u8],
    rng: &mut ChaCha8Rng,
) -> u8 {
    let (lo, hi) = ctx.bounds;
    let m = ctx.mutation;
    let is_sustained = ev.duration_beats >= 0.75;
    let must_anchor =
        ctx.is_chord_change || ctx.is_strong_beat || ev.accent_weight >= 0.75 || is_sustained;
    if must_anchor {
        let triad_band = collect_triad_pitches_in_band(ctx.chord, lo, hi, ctx.contour_proj);
        let mut t_idx = triad_band
            .iter()
            .enumerate()
            .min_by_key(|(_, p)| (i16::from(**p) - i16::from(ctx.contour_proj)).abs())
            .map_or(0, |(i, _)| i);
        if m > 0.35 && triad_band.len() > 1 && rng.random_bool((m * 0.35).min(0.45)) {
            let d: isize = if rng.random_bool(0.5) { 1 } else { -1 };
            t_idx = (t_idx.cast_signed() + d)
                .clamp(0, triad_band.len().saturating_sub(1).cast_signed())
                .cast_unsigned();
        }
        return triad_band[t_idx];
    }
    let safe_band = collect_safe_scale_pitches_in_band(ctx.chord, lo, hi);
    let pool = if ev.duration_beats >= 0.375 { &safe_band } else { scale_band };
    let mut p_idx = pool
        .iter()
        .enumerate()
        .min_by_key(|(_, p)| (i16::from(**p) - i16::from(ctx.contour_proj)).abs())
        .map_or(0, |(i, _)| i);
    if m > 0.25 && rng.random_bool((m * 0.35).min(0.45)) {
        let d: isize = if rng.random_bool(0.5) { 1 } else { -1 };
        p_idx = (p_idx.cast_signed() + d)
            .clamp(0, pool.len().saturating_sub(1).cast_signed())
            .cast_unsigned();
    }
    pool[p_idx]
}

fn pick_lead_pitch_slightly_paskovich(
    ev: &RhythmicEvent,
    ctx: LeadPitchCtx<'_>,
    scale_band: &[u8],
    rng: &mut ChaCha8Rng,
) -> u8 {
    let (lo, hi) = ctx.bounds;
    let m = ctx.mutation;
    if ctx.is_chord_change || ev.accent_weight >= 0.75 {
        let mut c_pool: Vec<u8> = (lo..=hi)
            .filter(|&p| ctx.chord.chord_pcs.contains(&(p % 12)))
            .collect();
        if c_pool.is_empty() {
            c_pool = collect_triad_pitches_in_band(ctx.chord, lo, hi, ctx.contour_proj);
        }
        let mut c_idx = c_pool
            .iter()
            .enumerate()
            .min_by_key(|(_, p)| (i16::from(**p) - i16::from(ctx.contour_proj)).abs())
            .map_or(0, |(i, _)| i);
        if m > 0.3 && c_pool.len() > 1 && rng.random_bool((m * 0.3).min(0.4)) {
            let d: isize = if rng.random_bool(0.5) { 1 } else { -1 };
            c_idx = (c_idx.cast_signed() + d)
                .clamp(0, c_pool.len().saturating_sub(1).cast_signed())
                .cast_unsigned();
        }
        c_pool[c_idx]
    } else {
        let mut p_idx = scale_band
            .iter()
            .enumerate()
            .min_by_key(|(_, p)| (i16::from(**p) - i16::from(ctx.contour_proj)).abs())
            .map_or(0, |(i, _)| i);
        if m > 0.2 && rng.random_bool((m * 0.35).min(0.30)) {
            let d: isize = if rng.random_bool(0.5) { 1 } else { -1 };
            p_idx = (p_idx.cast_signed() + d)
                .clamp(0, scale_band.len().saturating_sub(1).cast_signed())
                .cast_unsigned();
        }
        scale_band[p_idx]
    }
}

fn pick_lead_pitch(ev: &RhythmicEvent, ctx: LeadPitchCtx<'_>, rng: &mut ChaCha8Rng) -> u8 {
    let (lo, hi) = ctx.bounds;
    let m = ctx.mutation;
    let scale_band = collect_scale_pitches_in_band(ctx.chord.scale_pcs, lo, hi);
    match ctx.mode {
        DisciplineMode::Conservatory => pick_lead_pitch_conservatory(ev, ctx, &scale_band, rng),
        DisciplineMode::SlightlyPaskovich => {
            pick_lead_pitch_slightly_paskovich(ev, ctx, &scale_band, rng)
        }
        DisciplineMode::TotalPaskovich => {
            let mut next_idx = scale_band
                .iter()
                .enumerate()
                .min_by_key(|(_, p)| (i16::from(**p) - i16::from(ctx.contour_proj)).abs())
                .map_or(0, |(i, _)| i);
            if m > 0.0 {
                if rng.random_bool((m * 0.65).min(0.85)) {
                    let mut_range = if m > 0.65 { 2_i32 } else { 1_i32 };
                    let delta = rng.random_range(-mut_range..=mut_range) as isize;
                    next_idx = (next_idx.cast_signed() + delta)
                        .clamp(0, scale_band.len().saturating_sub(1).cast_signed())
                        .cast_unsigned();
                }
                if ev.accent_weight >= 0.75 && rng.random_bool((0.4 + m * 0.5).min(0.95)) {
                    let ct_pc = ctx.chord.chord_pcs[rng.random_range(0..ctx.chord.chord_pcs.len())];
                    nearest_pitch_in_register(ct_pc, scale_band[next_idx], lo, hi)
                } else {
                    scale_band[next_idx]
                }
            } else {
                scale_band[next_idx]
            }
        }
    }
}

fn synth_lead_stem(
    stem: &Stem,
    env: StemSynthEnv<'_>,
    rng: &mut ChaCha8Rng,
) -> Vec<RawNote> {
    let recipe = &env.blueprint.generation_recipe;
    let g = recipe.groove_fidelity;
    let m = recipe.melodic_mutation.clamp(0.0, 1.0);
    let mode = recipe.discipline_mode;
    let (lo, hi) = clamp_register(stem);

    let events = preprocess_stem_events(stem, env.timing, g, mode, env.dir_ctx);
    let snapped = env
        .ensemble_grid
        .snap_stem_events(stem, events, env.blueprint, env.timing, env.dir_ctx);

    let mut last_pitch =
        nearest_pitch_in_register(env.chords[0].root_pc, robust_midpoint(stem, lo, hi), lo, hi);
    let mut last_chord_start: Option<u64> = None;
    let mut prev_end_tick: u64 = 0;
    let mut prev_pb: Option<(u64, i16)> = None;
    let mut out = Vec::with_capacity(snapped.len());

    for (idx, item) in snapped.iter().enumerate() {
        let ev = &item.event;
        let start_tick = item.start_tick;
        let dir = env.dir_ctx.resolve(start_tick);
        let chord = chord_at_tick(env.chords, start_tick);
        let is_chord_change = last_chord_start != Some(chord.start_tick);
        last_chord_start = Some(chord.start_tick);
        let sec_e = section_energy_for_tick(env.sections, env.blueprint, &stem.id, start_tick);

        let contour = ev.contour_step.unwrap_or(0);
        let tpb = ticks_per_beat(env.timing.time_sig_at_bar(ev.bar)).max(1.0);
        #[allow(clippy::cast_precision_loss)]
        let rest_beats = (start_tick.saturating_sub(prev_end_tick) as f64) / tpb;
        let reg_hint = target_pitch_from_norm(ev.pitch_register_norm, lo, hi);
        let contour_proj = if idx == 0 {
            reg_hint
        } else {
            let p = project_chromatic_contour(last_pitch, contour, lo, hi);
            if mode == DisciplineMode::Conservatory && (rest_beats > 1.5 || is_chord_change) {
                p.midpoint(reg_hint)
            } else {
                p
            }
        };

        let pitch = pick_lead_pitch(
            ev,
            LeadPitchCtx {
                chord,
                is_chord_change,
                is_strong_beat: item.is_strong_beat,
                contour_proj,
                bounds: (lo, hi),
                mutation: m,
                mode,
            },
            rng,
        );

        let raw_end = start_tick.saturating_add(item.dur_ticks);
        let end_tick = trim_end_tick_at_chord_change(
            start_tick,
            raw_end,
            pitch,
            env.chords,
            &dir,
            mode,
            env.timing,
        );
        let filtered_pb = filter_sequence_pitch_bend(&snapped, idx, prev_pb, mode, stem.role, tpb);
        if filtered_pb != 0 {
            prev_pb = Some((start_tick, filtered_pb));
        }

        last_pitch = pitch;
        prev_end_tick = prev_end_tick.max(end_tick);
        push_tonal_note_with_octave(
            &mut out,
            RawNote {
                start_tick,
                end_tick,
                pitch,
                velocity: scale_velocity(ev.velocity, sec_e),
                accent_weight: ev.accent_weight,
                pitch_bend_cents: filtered_pb,
            },
            dir.octave_shift,
        );
    }
    out
}

fn apply_polyphony_cap(
    mut raw_notes: Vec<RawNote>,
    max_polyphony: u8,
    dir_ctx: &TrackDirectionContext,
) -> Vec<CompiledNote> {
    raw_notes.sort_by(|a, b| {
        a.start_tick
            .cmp(&b.start_tick)
            .then_with(|| b.velocity.cmp(&a.velocity))
            .then_with(|| b.accent_weight.total_cmp(&a.accent_weight))
            .then_with(|| a.pitch.cmp(&b.pitch))
    });

    let base_cap = usize::from(max_polyphony.max(1));
    let mut active: Vec<CompiledNote> = Vec::new();
    let mut finalized: Vec<CompiledNote> = Vec::with_capacity(raw_notes.len());

    let mut i = 0;
    while i < raw_notes.len() {
        let tick = raw_notes[i].start_tick;
        let cap = if dir_ctx.has_octave_doubling(tick) {
            base_cap.max(2)
        } else {
            base_cap
        };
        let mut j = i + 1;
        while j < raw_notes.len() && raw_notes[j].start_tick == tick {
            j += 1;
        }

        let mut k = 0;
        while k < active.len() {
            if active[k].end_tick < tick {
                finalized.push(active.swap_remove(k));
            } else {
                k += 1;
            }
        }

        let mut seen_pitches = [false; 128];
        for cand in &raw_notes[i..j] {
            let p_idx = usize::from(cand.pitch.min(127));
            if seen_pitches[p_idx] {
                continue;
            }
            seen_pitches[p_idx] = true;

            if let Some(prev_pos) = active.iter().position(|n| n.pitch == cand.pitch) {
                let mut prev = active.swap_remove(prev_pos);
                let cut_end = tick.saturating_sub(1);
                if cut_end > prev.start_tick {
                    prev.end_tick = prev.end_tick.min(cut_end);
                    finalized.push(prev);
                }
            }

            if active.len() >= cap {
                if cap == 1 {
                    let mut prev = active.swap_remove(0);
                    let cut_end = tick.saturating_sub(1);
                    if cut_end > prev.start_tick {
                        prev.end_tick = prev.end_tick.min(cut_end);
                        finalized.push(prev);
                    }
                } else if let Some((weak_idx, weak_note)) =
                    active.iter().enumerate().min_by(|(_, a), (_, b)| {
                        a.velocity
                            .cmp(&b.velocity)
                            .then_with(|| a.accent_weight.total_cmp(&b.accent_weight))
                    })
                {
                    let cand_stronger = (cand.velocity, cand.accent_weight)
                        > (weak_note.velocity, weak_note.accent_weight);
                    if cand_stronger {
                        let mut dropped = active.swap_remove(weak_idx);
                        let cut_end = tick.saturating_sub(1);
                        if cut_end > dropped.start_tick {
                            dropped.end_tick = dropped.end_tick.min(cut_end);
                            finalized.push(dropped);
                        }
                    } else {
                        continue;
                    }
                }
            }

            let end_tick = cand.end_tick.max(tick + 1);
            active.push(CompiledNote {
                start_tick: tick,
                end_tick,
                pitch: cand.pitch.min(127),
                velocity: cand.velocity.clamp(1, 127),
                accent_weight: cand.accent_weight,
            });
        }

        i = j;
    }

    finalized.extend(active);
    finalized
}

fn apply_simplice_tie_merge(
    mut notes: Vec<CompiledNote>,
    timing: &TimingMap,
    dir_ctx: &TrackDirectionContext,
) -> Vec<CompiledNote> {
    if dir_ctx.is_empty() || notes.len() < 2 {
        return notes;
    }
    notes.sort_by(|a, b| a.start_tick.cmp(&b.start_tick).then_with(|| a.pitch.cmp(&b.pitch)));

    // Per pitch: (index in `out`, last absorbed start_tick)
    let mut last_run: [Option<(usize, u64)>; 128] = [None; 128];
    let mut out: Vec<CompiledNote> = Vec::with_capacity(notes.len());

    for note in notes {
        let p_idx = usize::from(note.pitch.min(127));
        let cur_d = dir_ctx.resolve(note.start_tick);
        if cur_d.simplice == Some(SimpliceMode::TieRepeats)
            && let Some((out_idx, prev_hit_tick)) = last_run[p_idx]
        {
            let head_d = dir_ctx.resolve(out[out_idx].start_tick);
            if head_d.simplice == Some(SimpliceMode::TieRepeats) {
                let tpb = timing.ticks_per_beat_at_tick(note.start_tick);
                let bar_ticks = timing.bar_duration_ticks_at_tick(note.start_tick);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let rapid_ioi = (tpb * 0.55).round().max(1.0) as u64;
                let since_prev = note.start_tick.saturating_sub(prev_hit_tick);
                let total_span = note.end_tick.saturating_sub(out[out_idx].start_tick);
                if since_prev <= rapid_ioi && total_span <= bar_ticks {
                    if !dir_ctx.is_drum {
                        out[out_idx].end_tick = out[out_idx].end_tick.max(note.end_tick);
                    }
                    out[out_idx].velocity = out[out_idx].velocity.max(note.velocity);
                    out[out_idx].accent_weight = out[out_idx].accent_weight.max(note.accent_weight);
                    last_run[p_idx] = Some((out_idx, note.start_tick));
                    continue;
                }
            }
        }
        let new_idx = out.len();
        let st = note.start_tick;
        out.push(note);
        last_run[p_idx] = Some((new_idx, st));
    }

    out
}

fn has_pitch_at_tick(notes: &[CompiledNote], target_tick: u64, pitch: u8) -> bool {
    let start_idx = notes.partition_point(|n| n.start_tick < target_tick);
    for n in &notes[start_idx..] {
        if n.start_tick != target_tick {
            break;
        }
        if n.pitch == pitch {
            return true;
        }
    }
    false
}

fn scale_vel_factor(vel: u8, factor: f64) -> u8 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (f64::from(vel) * factor).round().clamp(1.0, 127.0) as u8
    }
}

fn articulate_single_note(
    note: &mut CompiledNote,
    art: ArticulationMark,
    next_start: Option<u64>,
    snapshot: &[CompiledNote],
    timing: &TimingMap,
    is_drum: bool,
) {
    let tpb = timing.ticks_per_beat_at_tick(note.start_tick);
    let bar_ticks = timing.bar_duration_ticks_at_tick(note.start_tick);
    let max_phrase_gap = bar_ticks.saturating_mul(2);
    let ioi = next_start.map(|ns| ns.saturating_sub(note.start_tick));
    let raw_dur = note.end_tick.saturating_sub(note.start_tick).max(1);

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let new_dur = match art {
        ArticulationMark::Legato => {
            if !is_drum && note.accent_weight < 0.70 {
                note.velocity = scale_vel_factor(note.velocity, 0.90);
            }
            match ioi {
                Some(delta) if delta > 1 && delta <= max_phrase_gap => delta - 1,
                _ => raw_dur.max((tpb * 0.90).round() as u64),
            }
        }
        ArticulationMark::Portamento => {
            if let (Some(ns), Some(delta)) = (next_start, ioi)
                && delta > 0
                && delta <= max_phrase_gap
            {
                if has_pitch_at_tick(snapshot, ns, note.pitch) {
                    delta.saturating_sub(1).max(1)
                } else {
                    delta.saturating_add(16)
                }
            } else {
                raw_dur
            }
        }
        ArticulationMark::Tenuto => {
            note.velocity = scale_vel_factor(note.velocity, 1.08);
            let span = ioi
                .filter(|&x| x <= max_phrase_gap)
                .unwrap_or_else(|| raw_dur.max(tpb.round() as u64));
            let target = ((span as f64) * 0.94).round().max(40.0) as u64;
            match ioi {
                Some(delta) if delta > 1 => target.min(delta - 1).max(1),
                _ => target,
            }
        }
        ArticulationMark::Marcato => {
            if note.accent_weight >= 0.75 {
                note.velocity = note.velocity.saturating_add(18).min(127);
            }
            let span = ioi
                .filter(|&x| x <= max_phrase_gap)
                .unwrap_or_else(|| raw_dur.max(tpb.round() as u64));
            let cap = (tpb * 1.25).round().max(40.0) as u64;
            let target = (((span as f64) * 0.65).round() as u64).min(cap).max(35);
            match ioi {
                Some(delta) if delta > 1 => target.min(delta - 1).max(1),
                _ => target,
            }
        }
        ArticulationMark::Staccato => {
            note.velocity = scale_vel_factor(note.velocity, 1.06);
            let span = ioi.unwrap_or_else(|| raw_dur.max(tpb.round() as u64));
            let target = (((span as f64) * 0.30).round() as u64).clamp(45, 180);
            match ioi {
                Some(delta) if delta > 1 => target.min(delta - 1).max(1),
                _ => target,
            }
        }
        ArticulationMark::Staccatissimo => {
            note.velocity = scale_vel_factor(note.velocity, 1.10);
            let span = ioi.unwrap_or_else(|| raw_dur.max(tpb.round() as u64));
            let target = (((span as f64) * 0.14).round() as u64).clamp(25, 90);
            match ioi {
                Some(delta) if delta > 1 => target.min(delta - 1).max(1),
                _ => target,
            }
        }
        ArticulationMark::Choked => raw_dur.clamp(20, 70),
    };
    note.end_tick = note.start_tick.saturating_add(new_dur.max(1));
}

fn apply_articulations_and_tacet_clip(
    mut notes: Vec<CompiledNote>,
    timing: &TimingMap,
    dir_ctx: &TrackDirectionContext,
) -> Vec<CompiledNote> {
    if dir_ctx.is_empty() || notes.is_empty() {
        return notes;
    }
    notes.sort_by(|a, b| a.start_tick.cmp(&b.start_tick).then_with(|| a.pitch.cmp(&b.pitch)));

    let mut group_starts: Vec<u64> = Vec::new();
    for n in &notes {
        if group_starts.last().copied() != Some(n.start_tick) {
            group_starts.push(n.start_tick);
        }
    }
    let tacet_spans = dir_ctx.collect_presence_spans(PresenceRole::Tacet);
    let snapshot = notes.clone();
    let mut g_idx = 0usize;

    for note in &mut notes {
        while g_idx < group_starts.len() && group_starts[g_idx] < note.start_tick {
            g_idx += 1;
        }
        let next_start = group_starts.get(g_idx + 1).copied();
        if let Some(art) = dir_ctx.resolve(note.start_tick).articulation {
            articulate_single_note(note, art, next_start, &snapshot, timing, dir_ctx.is_drum);
        }
        for &(ts, _) in &tacet_spans {
            if ts > note.start_tick && ts <= note.end_tick {
                note.end_tick = ts.saturating_sub(1).max(note.start_tick + 1);
                break;
            }
        }
    }

    notes
}

fn apply_dynamics_and_soli(notes: &mut [CompiledNote], dir_ctx: &TrackDirectionContext) {
    if dir_ctx.is_empty() {
        return;
    }
    for note in notes {
        let d = dir_ctx.resolve(note.start_tick);
        let mut vel = f64::from(note.velocity);
        let has_contour = d.dynamic_contour.is_some();

        if let Some(level) = d.dynamic_level {
            vel = match level {
                DynamicLevel::Pp => {
                    let s = vel * 0.44;
                    if has_contour { s } else { s.clamp(18.0, 48.0) }
                }
                DynamicLevel::P => {
                    let s = vel * 0.60;
                    if has_contour { s } else { s.clamp(28.0, 66.0) }
                }
                DynamicLevel::Mp => {
                    let s = vel * 0.78;
                    if has_contour { s } else { s.clamp(42.0, 86.0) }
                }
                DynamicLevel::Mf => vel,
                DynamicLevel::F => {
                    let s = vel * 1.16;
                    if has_contour { s } else { s.clamp(78.0, 118.0) }
                }
                DynamicLevel::Ff => {
                    let s = vel * 1.32;
                    if has_contour { s } else { s.clamp(96.0, 127.0) }
                }
                DynamicLevel::Sfz => {
                    if note.accent_weight >= 0.75 {
                        122.0
                    } else {
                        (vel * 0.62).clamp(20.0, 76.0)
                    }
                }
            };
        }

        if let Some(contour) = d.dynamic_contour {
            let t = d.contour_t.clamp(0.0, 1.0);
            let contour_mul = match contour {
                DynamicContour::Crescendo => 0.55 + 0.75 * t,
                DynamicContour::Diminuendo => 1.22 - 0.72 * t,
                DynamicContour::Swell => 0.60 + 0.65 * (std::f64::consts::PI * t).sin(),
            };
            vel *= contour_mul;
        }

        if d.is_solo_track {
            vel = (vel + 12.0).max(88.0);
        } else if d.is_ducked_by_soli {
            vel *= 0.82;
        }

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            note.velocity = vel.round().clamp(1.0, 127.0) as u8;
        }
    }
}

#[must_use]
fn cents_to_midi_pitch_bend(cents: i16) -> u16 {
    let clamped = f64::from(cents.clamp(-200, 200));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (8192.0 + clamped * (8192.0 / 200.0)).round().clamp(0.0, 16_383.0) as u16
    }
}

fn collect_pitch_bends_for_notes(
    raw_notes: &[RawNote],
    final_notes: &[CompiledNote],
) -> Vec<CompiledPitchBend> {
    let mut bend_map: BTreeMap<(u64, u8), i16> = BTreeMap::new();
    for raw in raw_notes {
        if raw.pitch_bend_cents != 0 {
            bend_map.insert((raw.start_tick, raw.pitch.min(127)), raw.pitch_bend_cents);
        }
    }
    if bend_map.is_empty() {
        return Vec::new();
    }

    let mut events_by_tick: BTreeMap<u64, u16> = BTreeMap::new();
    for n in final_notes {
        if let Some(&cents) = bend_map.get(&(n.start_tick, n.pitch)) {
            events_by_tick.insert(n.start_tick, cents_to_midi_pitch_bend(cents));
            events_by_tick.entry(n.end_tick).or_insert(8192);
        }
    }

    let mut out = Vec::with_capacity(events_by_tick.len());
    let mut active_val = 8192u16;
    for (tick, value) in events_by_tick {
        if value != active_val {
            out.push(CompiledPitchBend { tick, value });
            active_val = value;
        }
    }
    if active_val != 8192
        && let Some(last) = final_notes.last()
    {
        out.push(CompiledPitchBend {
            tick: last.end_tick.saturating_add(1),
            value: 8192,
        });
    }
    out
}

/// Enforce per-track polyphony voice caps (retaining highest velocity/accented notes on collisions),
/// `Simplice` repeat consolidation, articulations/`Portamento`, dynamics, and strict non-overlapping
/// `(channel, pitch)` hygiene (`NoteOff` >= 1 tick before next `NoteOn`).
#[must_use]
fn enforce_polyphony_and_hygiene(
    raw_notes: Vec<RawNote>,
    max_polyphony: u8,
    timing: &TimingMap,
    dir_ctx: &TrackDirectionContext,
) -> (Vec<CompiledNote>, Vec<CompiledPitchBend>) {
    if raw_notes.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let bend_source = raw_notes.clone();
    let capped = apply_polyphony_cap(raw_notes, max_polyphony, dir_ctx);
    let simplified = apply_simplice_tie_merge(capped, timing, dir_ctx);
    let mut articulated = apply_articulations_and_tacet_clip(simplified, timing, dir_ctx);
    apply_dynamics_and_soli(&mut articulated, dir_ctx);
    let final_notes = enforce_non_overlapping_pitches(articulated);
    let bends = collect_pitch_bends_for_notes(&bend_source, &final_notes);
    (final_notes, bends)
}

fn apply_hihat_chokes(mut notes: Vec<CompiledNote>, open_hh_pitch: u8, closed_hh_pitch: u8) -> Vec<CompiledNote> {
    if open_hh_pitch == closed_hh_pitch || notes.len() < 2 {
        return notes;
    }
    let closed_starts: Vec<u64> = notes
        .iter()
        .filter(|n| n.pitch == closed_hh_pitch)
        .map(|n| n.start_tick)
        .collect();
    if closed_starts.is_empty() {
        return notes;
    }
    for n in &mut notes {
        if n.pitch == open_hh_pitch {
            let idx = closed_starts.partition_point(|&t| t <= n.start_tick);
            if let Some(&nxt_closed) = closed_starts.get(idx)
                && n.end_tick >= nxt_closed
            {
                n.end_tick = nxt_closed.saturating_sub(1).max(n.start_tick + 1);
            }
        }
    }
    notes
}

/// Synthesize all notes and pitch-bend curves belonging to a [`ReducedTrackPlan`] using a shared [`EnsembleGridContext`].
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn synthesize_track_notes_with_grid(
    plan: &ReducedTrackPlan<'_>,
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
    chords: &[ResolvedChord],
    profile: &HardwareProfile,
    dir_ctx: &TrackDirectionContext,
    ensemble_grid: &EnsembleGridContext,
) -> (Vec<CompiledNote>, Vec<CompiledPitchBend>) {
    let mut raw = Vec::new();
    let recipe = &blueprint.generation_recipe;

    let env = StemSynthEnv {
        blueprint,
        timing,
        sections,
        chords,
        dir_ctx,
        ensemble_grid,
    };

    for &stem in &plan.stems {
        let mut rng = ChaCha8Rng::seed_from_u64(derive_seed_u64(
            recipe.seed,
            recipe.seed_slot,
            &stem.id,
        ));
        let stem_notes = if plan.is_drum {
            synth_percussive_stem(
                stem,
                blueprint,
                timing,
                sections,
                profile,
                dir_ctx,
                ensemble_grid,
            )
        } else {
            match plan.kind {
                BucketKind::Bass => synth_bass_stem(stem, env, &mut rng),
                BucketKind::Lead => synth_lead_stem(stem, env, &mut rng),
                BucketKind::Harmony => synth_harmony_stem(stem, env, plan.max_polyphony, &mut rng),
                _ => synth_percussive_stem(
                    stem,
                    blueprint,
                    timing,
                    sections,
                    profile,
                    dir_ctx,
                    ensemble_grid,
                ),
            }
        };
        raw.extend(stem_notes);
    }

    let (mut notes, mut bends) =
        enforce_polyphony_and_hygiene(raw, plan.max_polyphony, timing, dir_ctx);
    if plan.is_drum
        && let (Some(&open_p), Some(&closed_p)) = (
            profile.drum_note_map.get(&StemRole::DrumOpenHh),
            profile.drum_note_map.get(&StemRole::DrumClosedHh),
        )
    {
        notes = apply_hihat_chokes(notes, open_p, closed_p);
    }
    if !plan.is_drum && plan.max_polyphony > 1 {
        // Guard against MIDI-1 channel-wide PitchBend clashes across concurrent chord notes
        bends = suppress_polyphonic_pitch_bend_clashes(bends, &notes);
    }
    (notes, bends)
}

/// Synthesize all notes and pitch-bend curves belonging to a [`ReducedTrackPlan`].
#[must_use]
pub fn synthesize_track_notes(
    plan: &ReducedTrackPlan<'_>,
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
    chords: &[ResolvedChord],
    profile: &HardwareProfile,
    dir_ctx: &TrackDirectionContext,
) -> (Vec<CompiledNote>, Vec<CompiledPitchBend>) {
    let ensemble_grid = EnsembleGridContext::build(blueprint, timing);
    synthesize_track_notes_with_grid(
        plan,
        blueprint,
        timing,
        sections,
        chords,
        profile,
        dir_ctx,
        &ensemble_grid,
    )
}

fn plan_register_bounds(plan: &ReducedTrackPlan<'_>) -> (u8, u8) {
    let mut lo = 127u8;
    let mut hi = 0u8;
    for &stem in &plan.stems {
        let (slo, shi) = clamp_register(stem);
        lo = lo.min(slo);
        hi = hi.max(shi);
    }
    if hi < lo {
        (48, 84)
    } else {
        (lo, hi)
    }
}

fn protect_harmony_from_bass(
    tracks: &mut [CompiledTrack],
    plans: &[ReducedTrackPlan<'_>],
    bass_windows: &[(u64, u64, u8)],
) {
    if bass_windows.is_empty() {
        return;
    }
    for (track, plan) in tracks.iter_mut().zip(plans.iter()) {
        if plan.kind != BucketKind::Harmony {
            continue;
        }
        let (_, plan_hi) = plan_register_bounds(plan);
        let max_ceiling = plan_hi.clamp(84, 108);
        let mut changed = false;
        for n in &mut track.notes {
            let mut cur_pitch = n.pitch;
            for &(bs, be, bp) in bass_windows {
                if bs >= n.end_tick || be <= n.start_tick {
                    continue;
                }
                let low_mud = cur_pitch <= bp
                    || (cur_pitch < 57 && cur_pitch.abs_diff(bp) % 12 <= 1);
                if low_mud {
                    while cur_pitch.saturating_add(12) <= max_ceiling
                        && (cur_pitch <= bp || cur_pitch.abs_diff(bp) % 12 == 1)
                    {
                        cur_pitch = cur_pitch.saturating_add(12);
                        changed = true;
                    }
                    if cur_pitch <= bp && bp.saturating_add(12) <= max_ceiling {
                        let target = (bp / 12) * 12 + (cur_pitch % 12);
                        let bumped = if target <= bp {
                            target.saturating_add(12)
                        } else {
                            target
                        };
                        if bumped <= max_ceiling && bumped != cur_pitch {
                            cur_pitch = bumped;
                            changed = true;
                        }
                    }
                }
            }
            n.pitch = cur_pitch;
        }
        if changed {
            let cleaned = enforce_non_overlapping_pitches(std::mem::take(&mut track.notes));
            track.notes = cleaned;
        }
    }
}

fn resolve_lead_harmony_rubs(
    tracks: &mut [CompiledTrack],
    plans: &[ReducedTrackPlan<'_>],
    chords: &[ResolvedChord],
) {
    let harmony_windows: Vec<(u64, u64, u8)> = tracks
        .iter()
        .zip(plans.iter())
        .filter(|(_, p)| p.kind == BucketKind::Harmony)
        .flat_map(|(t, _)| t.notes.iter().map(|n| (n.start_tick, n.end_tick, n.pitch)))
        .collect();
    if harmony_windows.is_empty() {
        return;
    }

    let quarter_ticks = u64::from(PPQN / 4);
    for (track, plan) in tracks.iter_mut().zip(plans.iter()) {
        if plan.kind != BucketKind::Lead {
            continue;
        }
        let (lo, hi) = plan_register_bounds(plan);
        let mut changed = false;
        for n in &mut track.notes {
            if n.end_tick.saturating_sub(n.start_tick) < quarter_ticks {
                continue;
            }
            let overlapping_h: Vec<u8> = harmony_windows
                .iter()
                .filter(|&&(hs, he, _)| hs < n.end_tick && he > n.start_tick)
                .map(|&(_, _, hp)| hp)
                .collect();
            if overlapping_h.is_empty()
                || !overlapping_h
                    .iter()
                    .any(|&hp| matches!(hp.abs_diff(n.pitch) % 12, 1 | 11))
            {
                continue;
            }
            let chord = chord_at_tick(chords, n.start_tick);
            let triad_cands: Vec<u8> = (lo..=hi)
                .filter(|&p| chord.triad_pcs.contains(&(p % 12)))
                .filter(|&p| {
                    overlapping_h
                        .iter()
                        .all(|&hp| !matches!(hp.abs_diff(p) % 12, 1 | 11))
                })
                .collect();
            if let Some(&safe_p) = triad_cands
                .iter()
                .min_by_key(|&&p| i16::from(p).abs_diff(i16::from(n.pitch)))
                && safe_p != n.pitch
            {
                n.pitch = safe_p;
                changed = true;
            }
        }
        if changed {
            let cleaned = enforce_non_overlapping_pitches(std::mem::take(&mut track.notes));
            track.notes = cleaned;
            if track.max_polyphony > 1 {
                let bends = std::mem::take(&mut track.pitch_bends);
                track.pitch_bends = suppress_polyphonic_pitch_bend_clashes(bends, &track.notes);
            }
        }
    }
}

/// Enforce deterministic cross-track harmonic hygiene between `Bass`, `Harmony`, and `Lead` tracks
/// independent of track mute state.
pub fn polish_cross_track_harmony(
    tracks: &mut [CompiledTrack],
    plans: &[ReducedTrackPlan<'_>],
    _blueprint: &SongBlueprint,
    chords: &[ResolvedChord],
    mode: DisciplineMode,
) {
    if mode == DisciplineMode::TotalPaskovich || tracks.len() < 2 || chords.is_empty() {
        return;
    }
    let bass_windows: Vec<(u64, u64, u8)> = tracks
        .iter()
        .zip(plans.iter())
        .filter(|(_, p)| p.kind == BucketKind::Bass)
        .flat_map(|(t, _)| t.notes.iter().map(|n| (n.start_tick, n.end_tick, n.pitch)))
        .collect();
    protect_harmony_from_bass(tracks, plans, &bass_windows);
    if mode == DisciplineMode::Conservatory {
        resolve_lead_harmony_rubs(tracks, plans, chords);
    }
}

fn suppress_polyphonic_pitch_bend_clashes(
    bends: Vec<CompiledPitchBend>,
    notes: &[CompiledNote],
) -> Vec<CompiledPitchBend> {
    if bends.is_empty() {
        return bends;
    }
    let mut active_end = 0u64;
    let mut poly_windows: Vec<(u64, u64)> = Vec::new();
    for (i, n) in notes.iter().enumerate() {
        let overlapped = n.start_tick < active_end
            || notes
                .get(i + 1)
                .is_some_and(|nxt| nxt.start_tick < n.end_tick);
        if overlapped {
            poly_windows.push((n.start_tick, n.end_tick));
        }
        active_end = active_end.max(n.end_tick);
    }
    if poly_windows.is_empty() {
        return bends;
    }
    let mut cleaned: Vec<CompiledPitchBend> = Vec::with_capacity(bends.len());
    let mut active_val = 8192u16;
    for pb in bends {
        if pb.value != 8192
            && poly_windows
                .iter()
                .any(|&(s, e)| pb.tick >= s && pb.tick < e)
        {
            continue;
        }
        if pb.value != active_val {
            active_val = pb.value;
            cleaned.push(pb);
        }
    }
    cleaned
}

fn enforce_non_overlapping_pitches(mut finalized: Vec<CompiledNote>) -> Vec<CompiledNote> {
    finalized.sort_by(|a, b| {
        a.start_tick
            .cmp(&b.start_tick)
            .then_with(|| a.pitch.cmp(&b.pitch))
    });

    let mut last_end_for_pitch: [Option<usize>; 128] = [None; 128];
    let mut clean: Vec<CompiledNote> = Vec::with_capacity(finalized.len());
    for note in finalized {
        let p_idx = usize::from(note.pitch);
        if let Some(prev_idx) = last_end_for_pitch[p_idx] {
            let prev = &mut clean[prev_idx];
            if prev.end_tick >= note.start_tick {
                let cut = note.start_tick.saturating_sub(1);
                if cut > prev.start_tick {
                    prev.end_tick = cut;
                } else {
                    if note.start_tick == prev.start_tick {
                        continue;
                    }
                    prev.end_tick = prev.start_tick + 1;
                    let mut shifted = note;
                    shifted.start_tick = prev.end_tick + 1;
                    shifted.end_tick = shifted.end_tick.max(shifted.start_tick + 1);
                    let new_idx = clean.len();
                    clean.push(shifted);
                    last_end_for_pitch[p_idx] = Some(new_idx);
                    continue;
                }
            }
        }
        let new_idx = clean.len();
        clean.push(note);
        last_end_for_pitch[p_idx] = Some(new_idx);
    }

    clean
}
