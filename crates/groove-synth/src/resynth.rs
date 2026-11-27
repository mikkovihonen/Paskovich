use std::collections::BTreeMap;

use groove_ir::{
    ArticulationMark, DynamicContour, DynamicLevel, HardwareProfile, MetricFeel, OctaveShift,
    PresenceRole, RhythmicEvent, SimpliceMode, SongBlueprint, Stem, StemRole, TimingFeel,
    VoicingStyle,
};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::directions::{ResolvedDirective, TrackDirectionContext};
use crate::harmony::{ResolvedChord, chord_at_tick};
use crate::reducer::{BucketKind, ReducedTrackPlan};
use crate::timing::{TimingMap, derive_seed_u64};
use crate::types::{CompiledNote, CompiledPitchBend, CompiledSectionMarker, PPQN};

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

fn event_start_with_feel(
    timing: &TimingMap,
    ev: &RhythmicEvent,
    g: f64,
    dir: &ResolvedDirective,
) -> u64 {
    if dir.timing_feel == Some(TimingFeel::Straight) {
        let snapped_beat = ((ev.beat_pos - 1.0) * 4.0).round().max(0.0) / 4.0 + 1.0;
        return timing.event_start_tick(ev.bar, snapped_beat, 0.0, 0.0);
    }
    let base = timing.event_start_tick_precise(ev, g);
    match dir.timing_feel {
        Some(TimingFeel::LaidBack) => base.saturating_add(16),
        Some(TimingFeel::Pushed) => base.saturating_sub(14),
        _ => base,
    }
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

fn preprocess_stem_events(
    stem: &Stem,
    timing: &TimingMap,
    g: f64,
    dir_ctx: &TrackDirectionContext,
) -> Vec<RhythmicEvent> {
    let mut events: Vec<&RhythmicEvent> = stem.events.iter().collect();
    events.sort_by(|a, b| a.bar.cmp(&b.bar).then_with(|| a.beat_pos.total_cmp(&b.beat_pos)));

    if dir_ctx.is_empty() {
        return events.into_iter().cloned().collect();
    }

    let mut out = Vec::with_capacity(events.len());
    for ev in events {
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
) -> Vec<RawNote> {
    let g = blueprint.generation_recipe.groove_fidelity;
    let pitch = profile.drum_note_map.get(&stem.role).copied().unwrap_or(36);
    let events = preprocess_stem_events(stem, timing, g, dir_ctx);

    events
        .into_iter()
        .map(|ev| {
            let approx_tick = timing.event_start_tick_precise(&ev, g);
            let dir = dir_ctx.resolve(approx_tick);
            let start_tick = event_start_with_feel(timing, &ev, g, &dir);
            let dur_ticks = timing.duration_ticks(ev.bar, ev.duration_beats);
            let sec_e = section_energy_for_tick(sections, blueprint, &stem.id, start_tick);
            RawNote {
                start_tick,
                end_tick: start_tick.saturating_add(dur_ticks),
                pitch,
                velocity: scale_velocity(ev.velocity, sec_e),
                accent_weight: ev.accent_weight,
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

fn synth_bass_stem(
    stem: &Stem,
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
    chords: &[ResolvedChord],
    dir_ctx: &TrackDirectionContext,
    rng: &mut ChaCha8Rng,
) -> Vec<RawNote> {
    let recipe = &blueprint.generation_recipe;
    let g = recipe.groove_fidelity;
    let m = recipe.melodic_mutation.clamp(0.0, 1.0);
    let (lo, hi) = clamp_register(stem);

    let events = preprocess_stem_events(stem, timing, g, dir_ctx);

    let mut last_pitch =
        nearest_pitch_in_register(chords[0].bass_pc, robust_midpoint(stem, lo, hi), lo, hi);
    let mut out = Vec::with_capacity(events.len());

    for ev in &events {
        let approx_tick = timing.event_start_tick_precise(ev, g);
        let dir = dir_ctx.resolve(approx_tick);
        let start_tick = event_start_with_feel(timing, ev, g, &dir);
        let dur_ticks = timing.duration_ticks(ev.bar, ev.duration_beats);
        let chord = chord_at_tick(chords, start_tick);
        let sec_e = section_energy_for_tick(sections, blueprint, &stem.id, start_tick);

        let target_hint = if ev.pitch_register_norm.is_some() {
            target_pitch_from_norm(ev.pitch_register_norm, lo, hi)
        } else {
            last_pitch
        };

        let pitch = if ev.accent_weight >= 0.75 {
            let use_alt = m > 0.2 && ev.beat_pos > 1.25 && rng.random_bool((m * 0.35).min(0.65));
            let pc = if use_alt && chord.chord_pcs.len() >= 3 {
                if rng.random_bool(0.7) {
                    chord.chord_pcs[2]
                } else {
                    chord.chord_pcs[1]
                }
            } else {
                chord.bass_pc
            };
            nearest_pitch_in_register(pc, target_hint, lo, hi)
        } else {
            let scale_band = collect_scale_pitches_in_band(chord.scale_pcs, lo, hi);
            let contour = ev.contour_step.unwrap_or(0);
            let cand = if contour == 0 {
                let mut cur_idx = scale_band
                    .iter()
                    .position(|&p| p >= last_pitch)
                    .unwrap_or(scale_band.len().saturating_sub(1));
                if rng.random_bool((m * 0.45).min(0.6)) {
                    let step_dir: isize = if rng.random_bool(0.5) { 1 } else { -1 };
                    cur_idx = (cur_idx.cast_signed() + step_dir)
                        .clamp(0, scale_band.len().saturating_sub(1).cast_signed())
                        .cast_unsigned();
                }
                scale_band[cur_idx]
            } else {
                let projected = project_chromatic_contour(last_pitch, contour, lo, hi);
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
        };

        last_pitch = pitch;
        push_tonal_note_with_octave(
            &mut out,
            RawNote {
                start_tick,
                end_tick: start_tick.saturating_add(dur_ticks),
                pitch,
                velocity: scale_velocity(ev.velocity, sec_e),
                accent_weight: ev.accent_weight,
                pitch_bend_cents: ev.pitch_bend_cents,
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
}

struct ChordVoiceSpec<'a> {
    chord_pitches: &'a [u8],
    allowed_pcs: &'a [u8],
    prev_voicing: &'a [u8],
    role: StemRole,
    max_poly: u8,
    center: u8,
    hi: u8,
    mutation: f64,
    voicing: Option<VoicingStyle>,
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

fn pick_single_chord_voices(spec: &ChordVoiceSpec<'_>, rng: &mut ChaCha8Rng) -> Vec<u8> {
    let desired_voices = match spec.role {
        StemRole::Other => usize::from(spec.max_poly.min(2)),
        _ => usize::from(spec.max_poly.clamp(1, 4)).min(spec.allowed_pcs.len().max(1)),
    };
    let mut ranked = spec.chord_pitches.to_vec();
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

    let mut chosen: Vec<u8> = Vec::new();
    for &p in &ranked {
        if !chosen.contains(&p) && chosen.iter().all(|&existing| existing.abs_diff(p) >= 2) {
            chosen.push(p);
            if chosen.len() >= desired_voices {
                break;
            }
        }
    }
    if chosen.is_empty() {
        chosen.push(spec.chord_pitches[0]);
    }
    // Check an octave-shifted inversion candidate and accept if it yields smoother voice leading
    if !spec.prev_voicing.is_empty() && chosen.len() >= 2 {
        let mut alt = chosen.clone();
        let inv = alt[0].saturating_add(12);
        if inv <= spec.hi && !alt.contains(&inv) {
            alt[0] = inv;
            alt.sort_unstable();
            chosen.sort_unstable();
            if voicing_voice_leading_cost(&alt, spec.prev_voicing)
                < voicing_voice_leading_cost(&chosen, spec.prev_voicing)
            {
                chosen = alt;
            }
        }
    }
    if spec.mutation > 0.4
        && rng.random_bool((spec.mutation * 0.35).min(0.5))
        && chosen.len() >= 2
    {
        let inv = chosen[0].saturating_add(12);
        if inv <= spec.hi && !chosen.contains(&inv) {
            chosen[0] = inv;
        }
    }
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
    bounds: (u8, u8),
    sec_e: f64,
    timing: &'a TimingMap,
    mutation: f64,
    octave_shift: Option<OctaveShift>,
}

fn emit_multi_strum_group(
    group: &[(u64, RhythmicEvent)],
    ctx: &MultiStrumCtx<'_>,
    rng: &mut ChaCha8Rng,
    out: &mut Vec<RawNote>,
) -> Vec<u8> {
    let m = ctx.mutation;
    let (lo, hi) = ctx.bounds;
    let mut emitted_pitches = Vec::with_capacity(group.len());
    for (idx, &(ev_tick, ref ev)) in group.iter().enumerate() {
        let dur_ticks = ctx.timing.duration_ticks(ev.bar, ev.duration_beats);
        let hint = target_pitch_from_norm(ev.pitch_register_norm, lo, hi);
        let base_idx = ctx
            .chord_pitches
            .iter()
            .enumerate()
            .min_by_key(|(_, p)| (i16::from(**p) - i16::from(hint)).abs())
            .map_or(0, |(i, _)| i);
        let spread_idx = (base_idx + usize::from(ev.voice_index).max(idx)) % ctx.chord_pitches.len();
        let mut pitch = ctx.chord_pitches[spread_idx];
        if m > 0.35 && rng.random_bool((m * 0.3).min(0.45)) && ctx.chord_pitches.len() > 1 {
            pitch = ctx.chord_pitches[(spread_idx + 1) % ctx.chord_pitches.len()];
        }
        emitted_pitches.push(pitch);
        push_tonal_note_with_octave(
            out,
            RawNote {
                start_tick: ev_tick,
                end_tick: ev_tick.saturating_add(dur_ticks),
                pitch,
                velocity: scale_velocity(ev.velocity, ctx.sec_e),
                accent_weight: ev.accent_weight,
                pitch_bend_cents: ev.pitch_bend_cents,
            },
            ctx.octave_shift,
        );
    }
    emitted_pitches.sort_unstable();
    emitted_pitches.dedup();
    emitted_pitches
}

fn group_harmony_events(
    events: Vec<RhythmicEvent>,
    timing: &TimingMap,
    g: f64,
    dir_ctx: &TrackDirectionContext,
) -> Vec<Vec<(u64, RhythmicEvent)>> {
    let mut timed: Vec<(u64, RhythmicEvent)> = events
        .into_iter()
        .map(|ev| {
            let approx_tick = timing.event_start_tick_precise(&ev, g);
            let dir = dir_ctx.resolve(approx_tick);
            let start_tick = event_start_with_feel(timing, &ev, g, &dir);
            (start_tick, ev)
        })
        .collect();
    timed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.voice_index.cmp(&b.1.voice_index)));

    let mut groups: Vec<Vec<(u64, RhythmicEvent)>> = Vec::new();
    for (st, ev) in timed {
        let bar_ticks = timing.bar_duration_ticks_at_tick(st);
        let merged = if let Some(last_grp) = groups.last_mut() {
            let (first_t, ref first_ev) = last_grp[0];
            let same_poly = ev.poly_group_id.is_some()
                && ev.poly_group_id == first_ev.poly_group_id
                && st.saturating_sub(first_t) <= bar_ticks / 2;
            let same_tick = ev.poly_group_id.is_none() && st == first_t;
            same_poly || same_tick
        } else {
            false
        };
        if merged {
            if let Some(last_grp) = groups.last_mut() {
                last_grp.push((st, ev));
            }
        } else {
            groups.push(vec![(st, ev)]);
        }
    }
    groups
}

fn is_sequential_arpeggio_pluck(
    groups: &[Vec<(u64, RhythmicEvent)>],
    g_idx: usize,
    ev: &RhythmicEvent,
    arp_ioi_limit: u64,
    dir: &ResolvedDirective,
) -> bool {
    let ev_tick = groups[g_idx][0].0;
    let prev_close = g_idx > 0
        && ev_tick.saturating_sub(groups[g_idx - 1][0].0) <= arp_ioi_limit
        && ev.poly_group_id.is_some()
        && groups[g_idx - 1][0].1.poly_group_id != ev.poly_group_id;
    let next_close = g_idx + 1 < groups.len()
        && groups[g_idx + 1][0].0.saturating_sub(ev_tick) <= arp_ioi_limit
        && ev.poly_group_id.is_some()
        && groups[g_idx + 1][0].1.poly_group_id != ev.poly_group_id;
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
    let g = env.blueprint.generation_recipe.groove_fidelity;
    let m = env.blueprint.generation_recipe.melodic_mutation.clamp(0.0, 1.0);
    let bounds = clamp_register(stem);

    let events = preprocess_stem_events(stem, env.timing, g, env.dir_ctx);
    let groups = group_harmony_events(events, env.timing, g, env.dir_ctx);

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
) -> (Vec<u8>, Vec<u8>) {
    let mut allowed_pcs: Vec<u8> = if voicing == Some(VoicingStyle::PowerFifths) {
        vec![chord.root_pc, (chord.root_pc + 7) % 12]
    } else {
        chord.chord_pcs.clone()
    };
    if allowed_pcs.is_empty() {
        allowed_pcs.push(chord.root_pc);
    }

    let mut chord_pitches: Vec<u8> = (lo..=hi)
        .filter(|&p| allowed_pcs.contains(&(p % 12)))
        .collect();
    if chord_pitches.is_empty() {
        chord_pitches.push(nearest_pitch_in_register(chord.root_pc, fallback_pitch, lo, hi));
    }
    (allowed_pcs, chord_pitches)
}

#[allow(clippy::too_many_arguments)]
fn synth_single_harmony_group(
    stem: &Stem,
    env: &StemSynthEnv<'_>,
    groups: &[Vec<(u64, RhythmicEvent)>],
    g_idx: usize,
    (lo, hi): (u8, u8),
    max_poly: u8,
    mutation: f64,
    cursor: &mut HarmonyCursor,
    rng: &mut ChaCha8Rng,
    out: &mut Vec<RawNote>,
) {
    let mut group = groups[g_idx].clone();
    group.sort_by(|a, b| {
        a.1.voice_index
            .cmp(&b.1.voice_index)
            .then_with(|| {
                a.1.pitch_register_norm
                    .unwrap_or(0.5)
                    .total_cmp(&b.1.pitch_register_norm.unwrap_or(0.5))
            })
            .then_with(|| b.1.velocity.cmp(&a.1.velocity))
    });

    let start_tick = group[0].0;
    let dir = env.dir_ctx.resolve(start_tick);
    let chord = chord_at_tick(env.chords, start_tick);
    let sec_e = section_energy_for_tick(env.sections, env.blueprint, &stem.id, start_tick);
    let (allowed_pcs, chord_pitches) =
        resolve_group_chord_pitches(chord, dir.voicing, (lo, hi), cursor.prev_arp_pitch);

    if group.len() > 1 {
        cursor.prev_voicing = emit_multi_strum_group(
            &group,
            &MultiStrumCtx {
                chord_pitches: &chord_pitches,
                bounds: (lo, hi),
                sec_e,
                timing: env.timing,
                mutation,
                octave_shift: dir.octave_shift,
            },
            rng,
            out,
        );
        if let Some(&top) = cursor.prev_voicing.last() {
            cursor.prev_arp_pitch = top;
        }
        return;
    }

    let (ev_tick, ref ev) = group[0];
    let tpb = env.timing.ticks_per_beat_at_tick(ev_tick);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let arp_ioi_limit = (tpb * 1.05).round().max(1.0) as u64;
    let dur_ticks = env.timing.duration_ticks(ev.bar, ev.duration_beats);

    let chosen = if is_sequential_arpeggio_pluck(groups, g_idx, ev, arp_ioi_limit, &dir) {
        let contour_target = ev
            .contour_step
            .map(|c| project_chromatic_contour(cursor.prev_arp_pitch, c, lo, hi));
        let reg_target = target_pitch_from_norm(ev.pitch_register_norm, lo, hi);
        let target = contour_target.map_or(reg_target, |ct| ct.midpoint(reg_target));
        let arp_pitch = nearest_scale_pitch_to_target(&chord_pitches, target);
        cursor.prev_arp_pitch = arp_pitch;
        cursor.prev_voicing = vec![arp_pitch];
        vec![arp_pitch]
    } else {
        let center = target_pitch_from_norm(ev.pitch_register_norm, lo, hi)
            .midpoint(cursor.prev_arp_pitch);
        let picked = pick_single_chord_voices(
            &ChordVoiceSpec {
                chord_pitches: &chord_pitches,
                allowed_pcs: &allowed_pcs,
                prev_voicing: &cursor.prev_voicing,
                role: stem.role,
                max_poly,
                center,
                hi,
                mutation,
                voicing: dir.voicing,
            },
            rng,
        );
        cursor.prev_arp_pitch = picked[picked.len() / 2];
        cursor.prev_voicing.clone_from(&picked);
        picked
    };

    for pitch in chosen {
        push_tonal_note_with_octave(
            out,
            RawNote {
                start_tick: ev_tick,
                end_tick: ev_tick.saturating_add(dur_ticks),
                pitch,
                velocity: scale_velocity(ev.velocity, sec_e),
                accent_weight: ev.accent_weight,
                pitch_bend_cents: ev.pitch_bend_cents,
            },
            dir.octave_shift,
        );
    }
}

fn synth_lead_stem(
    stem: &Stem,
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
    chords: &[ResolvedChord],
    dir_ctx: &TrackDirectionContext,
    rng: &mut ChaCha8Rng,
) -> Vec<RawNote> {
    let recipe = &blueprint.generation_recipe;
    let g = recipe.groove_fidelity;
    let m = recipe.melodic_mutation.clamp(0.0, 1.0);
    let (lo, hi) = clamp_register(stem);

    let events = preprocess_stem_events(stem, timing, g, dir_ctx);

    let mut last_pitch =
        nearest_pitch_in_register(chords[0].root_pc, robust_midpoint(stem, lo, hi), lo, hi);
    let mut out = Vec::with_capacity(events.len());

    for (idx, ev) in events.iter().enumerate() {
        let approx_tick = timing.event_start_tick_precise(ev, g);
        let dir = dir_ctx.resolve(approx_tick);
        let start_tick = event_start_with_feel(timing, ev, g, &dir);
        let dur_ticks = timing.duration_ticks(ev.bar, ev.duration_beats);
        let chord = chord_at_tick(chords, start_tick);
        let sec_e = section_energy_for_tick(sections, blueprint, &stem.id, start_tick);

        let scale_band = collect_scale_pitches_in_band(chord.scale_pcs, lo, hi);
        let contour = ev.contour_step.unwrap_or(0);

        let mut next_idx = if idx == 0 {
            let hint = target_pitch_from_norm(ev.pitch_register_norm, lo, hi);
            scale_band
                .iter()
                .enumerate()
                .min_by_key(|(_, p)| (i16::from(**p) - i16::from(hint)).abs())
                .map_or(0, |(i, _)| i)
        } else {
            let projected = project_chromatic_contour(last_pitch, contour, lo, hi);
            scale_band
                .iter()
                .enumerate()
                .min_by_key(|(_, p)| (i16::from(**p) - i16::from(projected)).abs())
                .map_or(0, |(i, _)| i)
        };

        if m > 0.0 {
            if rng.random_bool((m * 0.65).min(0.85)) {
                let mut_range = if m > 0.65 { 2_i32 } else { 1_i32 };
                let delta = rng.random_range(-mut_range..=mut_range) as isize;
                next_idx = (next_idx.cast_signed() + delta)
                    .clamp(0, scale_band.len().saturating_sub(1).cast_signed())
                    .cast_unsigned();
            }
            if ev.accent_weight >= 0.75 && rng.random_bool((0.4 + m * 0.5).min(0.95)) {
                let ct_pc = chord.chord_pcs[rng.random_range(0..chord.chord_pcs.len())];
                let anchored = nearest_pitch_in_register(ct_pc, scale_band[next_idx], lo, hi);
                last_pitch = anchored;
                push_tonal_note_with_octave(
                    &mut out,
                    RawNote {
                        start_tick,
                        end_tick: start_tick.saturating_add(dur_ticks),
                        pitch: anchored,
                        velocity: scale_velocity(ev.velocity, sec_e),
                        accent_weight: ev.accent_weight,
                        pitch_bend_cents: ev.pitch_bend_cents,
                    },
                    dir.octave_shift,
                );
                continue;
            }
        }

        let pitch = scale_band[next_idx];
        last_pitch = pitch;
        push_tonal_note_with_octave(
            &mut out,
            RawNote {
                start_tick,
                end_tick: start_tick.saturating_add(dur_ticks),
                pitch,
                velocity: scale_velocity(ev.velocity, sec_e),
                accent_weight: ev.accent_weight,
                pitch_bend_cents: ev.pitch_bend_cents,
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
    let mut raw = Vec::new();
    let recipe = &blueprint.generation_recipe;

    let env = StemSynthEnv {
        blueprint,
        timing,
        sections,
        chords,
        dir_ctx,
    };

    for &stem in &plan.stems {
        let mut rng = ChaCha8Rng::seed_from_u64(derive_seed_u64(
            recipe.seed,
            recipe.seed_slot,
            &stem.id,
        ));
        let stem_notes = if plan.is_drum {
            synth_percussive_stem(stem, blueprint, timing, sections, profile, dir_ctx)
        } else {
            match plan.kind {
                BucketKind::Bass => synth_bass_stem(
                    stem, blueprint, timing, sections, chords, dir_ctx, &mut rng,
                ),
                BucketKind::Lead => synth_lead_stem(
                    stem, blueprint, timing, sections, chords, dir_ctx, &mut rng,
                ),
                BucketKind::Harmony => synth_harmony_stem(stem, env, plan.max_polyphony, &mut rng),
                _ => synth_percussive_stem(stem, blueprint, timing, sections, profile, dir_ctx),
            }
        };
        raw.extend(stem_notes);
    }

    enforce_polyphony_and_hygiene(raw, plan.max_polyphony, timing, dir_ctx)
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
