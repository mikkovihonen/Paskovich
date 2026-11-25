use std::collections::BTreeMap;

use groove_ir::{HardwareProfile, RhythmicEvent, SongBlueprint, Stem, StemRole};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::harmony::{ResolvedChord, chord_at_tick};
use crate::reducer::{BucketKind, ReducedTrackPlan};
use crate::timing::{TimingMap, derive_seed_u64};
use crate::types::{CompiledNote, CompiledSectionMarker};

#[derive(Debug, Clone)]
struct RawNote {
    start_tick: u64,
    end_tick: u64,
    pitch: u8,
    velocity: u8,
    accent_weight: f64,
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

fn synth_percussive_stem(
    stem: &Stem,
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
    profile: &HardwareProfile,
) -> Vec<RawNote> {
    let g = blueprint.generation_recipe.groove_fidelity;
    let pitch = profile.drum_note_map.get(&stem.role).copied().unwrap_or(36);
    let mut events: Vec<&RhythmicEvent> = stem.events.iter().collect();
    events.sort_by(|a, b| a.bar.cmp(&b.bar).then_with(|| a.beat_pos.total_cmp(&b.beat_pos)));

    events
        .into_iter()
        .map(|ev| {
            let start_tick =
                timing.event_start_tick(ev.bar, ev.beat_pos, ev.microtiming_ratio, g);
            let dur_ticks = timing.duration_ticks(ev.bar, ev.duration_beats);
            let sec_e = section_energy_for_tick(sections, blueprint, &stem.id, start_tick);
            RawNote {
                start_tick,
                end_tick: start_tick.saturating_add(dur_ticks),
                pitch,
                velocity: scale_velocity(ev.velocity, sec_e),
                accent_weight: ev.accent_weight,
            }
        })
        .collect()
}

fn synth_bass_stem(
    stem: &Stem,
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
    chords: &[ResolvedChord],
    rng: &mut ChaCha8Rng,
) -> Vec<RawNote> {
    let recipe = &blueprint.generation_recipe;
    let g = recipe.groove_fidelity;
    let m = recipe.melodic_mutation.clamp(0.0, 1.0);
    let (lo, hi) = clamp_register(stem);

    let mut events: Vec<&RhythmicEvent> = stem.events.iter().collect();
    events.sort_by(|a, b| a.bar.cmp(&b.bar).then_with(|| a.beat_pos.total_cmp(&b.beat_pos)));

    let mut last_pitch = nearest_pitch_in_register(chords[0].root_pc, lo.midpoint(hi), lo, hi);
    let mut out = Vec::with_capacity(events.len());

    for ev in events {
        let start_tick = timing.event_start_tick(ev.bar, ev.beat_pos, ev.microtiming_ratio, g);
        let dur_ticks = timing.duration_ticks(ev.bar, ev.duration_beats);
        let chord = chord_at_tick(chords, start_tick);
        let sec_e = section_energy_for_tick(sections, blueprint, &stem.id, start_tick);

        let target_hint = if ev.pitch_register_norm.is_some() {
            target_pitch_from_norm(ev.pitch_register_norm, lo, hi)
        } else {
            last_pitch
        };

        let pitch = if ev.accent_weight >= 0.75 {
            // Anchor strong downbeats to chord root (or 5th/3rd at higher mutation)
            let use_alt = m > 0.2 && ev.beat_pos > 1.25 && rng.random_bool((m * 0.35).min(0.65));
            let pc = if use_alt && chord.chord_pcs.len() >= 3 {
                if rng.random_bool(0.7) {
                    chord.chord_pcs[2] // fifth
                } else {
                    chord.chord_pcs[1] // third
                }
            } else {
                chord.root_pc
            };
            nearest_pitch_in_register(pc, target_hint, lo, hi)
        } else {
            // Syncopated passing / walking tone following contour_step
            let scale_band = collect_scale_pitches_in_band(chord.scale_pcs, lo, hi);
            let cur_idx = scale_band
                .iter()
                .position(|&p| p >= last_pitch)
                .unwrap_or(scale_band.len().saturating_sub(1));
            let contour = ev.contour_step.unwrap_or(0);
            let step_dir: isize = match contour.cmp(&0) {
                std::cmp::Ordering::Greater => ((contour + 2) / 3).min(4) as isize,
                std::cmp::Ordering::Less => -(((-contour + 2) / 3).min(4) as isize),
                std::cmp::Ordering::Equal => {
                    if rng.random_bool((m * 0.45).min(0.6)) {
                        if rng.random_bool(0.5) { 1 } else { -1 }
                    } else {
                        0
                    }
                }
            };
            let mut next_idx = (cur_idx.cast_signed() + step_dir)
                .clamp(0, scale_band.len().saturating_sub(1).cast_signed())
                .cast_unsigned();
            if m > 0.3 && rng.random_bool((m * 0.4).min(0.6)) {
                let jitter = rng.random_range(-1_i32..=1) as isize;
                next_idx = (next_idx.cast_signed() + jitter)
                    .clamp(0, scale_band.len().saturating_sub(1).cast_signed())
                    .cast_unsigned();
            }
            let cand = scale_band[next_idx];
            if m < 0.25 && !chord.chord_pcs.contains(&(cand % 12)) {
                nearest_pitch_in_register(chord.root_pc, cand, lo, hi)
            } else {
                cand
            }
        };

        last_pitch = pitch;
        out.push(RawNote {
            start_tick,
            end_tick: start_tick.saturating_add(dur_ticks),
            pitch,
            velocity: scale_velocity(ev.velocity, sec_e),
            accent_weight: ev.accent_weight,
        });
    }
    out
}

fn synth_harmony_stem(
    stem: &Stem,
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
    chords: &[ResolvedChord],
    max_poly: u8,
    rng: &mut ChaCha8Rng,
) -> Vec<RawNote> {
    let recipe = &blueprint.generation_recipe;
    let g = recipe.groove_fidelity;
    let m = recipe.melodic_mutation.clamp(0.0, 1.0);
    let (lo, hi) = clamp_register(stem);

    // Group simultaneous comp/strum events by quantized start tick
    let mut by_tick: BTreeMap<u64, Vec<&RhythmicEvent>> = BTreeMap::new();
    for ev in &stem.events {
        let start_tick = timing.event_start_tick(ev.bar, ev.beat_pos, ev.microtiming_ratio, g);
        by_tick.entry(start_tick).or_default().push(ev);
    }

    let mut out = Vec::new();
    let mut prev_center = lo.midpoint(hi);

    for (start_tick, mut group) in by_tick {
        group.sort_by(|a, b| {
            a.pitch_register_norm
                .unwrap_or(0.5)
                .total_cmp(&b.pitch_register_norm.unwrap_or(0.5))
                .then_with(|| b.velocity.cmp(&a.velocity))
        });

        let chord = chord_at_tick(chords, start_tick);
        let sec_e = section_energy_for_tick(sections, blueprint, &stem.id, start_tick);

        // Build all candidate chord voicings inside [lo, hi]
        let mut chord_pitches: Vec<u8> = (lo..=hi)
            .filter(|&p| chord.chord_pcs.contains(&(p % 12)))
            .collect();
        if chord_pitches.is_empty() {
            chord_pitches.push(nearest_pitch_in_register(chord.root_pc, prev_center, lo, hi));
        }

        if group.len() > 1 {
            // Assign distinct chord voices to simultaneous source strum/comp events
            for (idx, ev) in group.iter().enumerate() {
                let dur_ticks = timing.duration_ticks(ev.bar, ev.duration_beats);
                let hint = target_pitch_from_norm(ev.pitch_register_norm, lo, hi);
                let base_idx = chord_pitches
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, p)| (i16::from(**p) - i16::from(hint)).abs())
                    .map_or(0, |(i, _)| i);
                let spread_idx = (base_idx + idx) % chord_pitches.len();
                let mut pitch = chord_pitches[spread_idx];
                if m > 0.35 && rng.random_bool((m * 0.3).min(0.45)) && chord_pitches.len() > 1 {
                    let alt = (spread_idx + 1) % chord_pitches.len();
                    pitch = chord_pitches[alt];
                }
                prev_center = pitch;
                out.push(RawNote {
                    start_tick,
                    end_tick: start_tick.saturating_add(dur_ticks),
                    pitch,
                    velocity: scale_velocity(ev.velocity, sec_e),
                    accent_weight: ev.accent_weight,
                });
            }
        } else {
            let ev = group[0];
            let dur_ticks = timing.duration_ticks(ev.bar, ev.duration_beats);
            let center = target_pitch_from_norm(ev.pitch_register_norm, lo, hi);
            let center = center.midpoint(prev_center);
            let desired_voices = match stem.role {
                StemRole::Other => usize::from(max_poly.min(2)),
                _ => usize::from(max_poly.clamp(1, 4)).min(chord.chord_pcs.len().max(1)),
            };

            // Pick closest chord voicing cluster around center
            let mut ranked = chord_pitches.clone();
            ranked.sort_by_key(|&p| (i16::from(p) - i16::from(center)).abs());
            let mut chosen: Vec<u8> = Vec::new();
            for p in ranked {
                if !chosen.contains(&p)
                    && chosen.iter().all(|&existing| existing.abs_diff(p) >= 2)
                {
                    chosen.push(p);
                    if chosen.len() >= desired_voices {
                        break;
                    }
                }
            }
            if chosen.is_empty() {
                chosen.push(chord_pitches[0]);
            }
            if m > 0.4 && rng.random_bool((m * 0.35).min(0.5)) && chosen.len() >= 2 {
                // Invert lowest note up an octave if within register
                let inv = chosen[0].saturating_add(12);
                if inv <= hi && !chosen.contains(&inv) {
                    chosen[0] = inv;
                }
            }
            prev_center = chosen[chosen.len() / 2];
            for pitch in chosen {
                out.push(RawNote {
                    start_tick,
                    end_tick: start_tick.saturating_add(dur_ticks),
                    pitch,
                    velocity: scale_velocity(ev.velocity, sec_e),
                    accent_weight: ev.accent_weight,
                });
            }
        }
    }
    out
}

fn synth_lead_stem(
    stem: &Stem,
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
    chords: &[ResolvedChord],
    rng: &mut ChaCha8Rng,
) -> Vec<RawNote> {
    let recipe = &blueprint.generation_recipe;
    let g = recipe.groove_fidelity;
    let m = recipe.melodic_mutation.clamp(0.0, 1.0);
    let (lo, hi) = clamp_register(stem);

    let mut events: Vec<&RhythmicEvent> = stem.events.iter().collect();
    events.sort_by(|a, b| a.bar.cmp(&b.bar).then_with(|| a.beat_pos.total_cmp(&b.beat_pos)));

    let mut last_pitch = nearest_pitch_in_register(chords[0].root_pc, lo.midpoint(hi), lo, hi);
    let mut out = Vec::with_capacity(events.len());

    for (idx, ev) in events.iter().enumerate() {
        let start_tick = timing.event_start_tick(ev.bar, ev.beat_pos, ev.microtiming_ratio, g);
        let dur_ticks = timing.duration_ticks(ev.bar, ev.duration_beats);
        let chord = chord_at_tick(chords, start_tick);
        let sec_e = section_energy_for_tick(sections, blueprint, &stem.id, start_tick);

        let scale_band = collect_scale_pitches_in_band(chord.scale_pcs, lo, hi);
        let cur_idx = scale_band
            .iter()
            .position(|&p| p >= last_pitch)
            .unwrap_or(scale_band.len().saturating_sub(1));

        let contour = ev.contour_step.unwrap_or(0);
        // Convert semitone leap magnitude into scale-degree steps while preserving sign
        let scale_delta: isize = match contour.cmp(&0) {
            std::cmp::Ordering::Greater => ((i32::from(contour) + 1) / 2).min(7) as isize,
            std::cmp::Ordering::Less => -(((-i32::from(contour) + 1) / 2).min(7) as isize),
            std::cmp::Ordering::Equal => 0,
        };

        let mut next_idx = if idx == 0 {
            let hint = target_pitch_from_norm(ev.pitch_register_norm, lo, hi);
            scale_band
                .iter()
                .enumerate()
                .min_by_key(|(_, p)| (i16::from(**p) - i16::from(hint)).abs())
                .map_or(0, |(i, _)| i)
        } else {
            (cur_idx.cast_signed() + scale_delta)
                .clamp(0, scale_band.len().saturating_sub(1).cast_signed())
                .cast_unsigned()
        };

        // Apply melodic mutation: interval variation & chord-tone re-anchoring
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
                out.push(RawNote {
                    start_tick,
                    end_tick: start_tick.saturating_add(dur_ticks),
                    pitch: anchored,
                    velocity: scale_velocity(ev.velocity, sec_e),
                    accent_weight: ev.accent_weight,
                });
                continue;
            }
        }

        let pitch = scale_band[next_idx];
        last_pitch = pitch;
        out.push(RawNote {
            start_tick,
            end_tick: start_tick.saturating_add(dur_ticks),
            pitch,
            velocity: scale_velocity(ev.velocity, sec_e),
            accent_weight: ev.accent_weight,
        });
    }
    out
}

fn apply_polyphony_cap(mut raw_notes: Vec<RawNote>, max_polyphony: u8) -> Vec<CompiledNote> {
    raw_notes.sort_by(|a, b| {
        a.start_tick
            .cmp(&b.start_tick)
            .then_with(|| b.velocity.cmp(&a.velocity))
            .then_with(|| b.accent_weight.total_cmp(&a.accent_weight))
            .then_with(|| a.pitch.cmp(&b.pitch))
    });

    let cap = usize::from(max_polyphony.max(1));
    let mut active: Vec<CompiledNote> = Vec::new();
    let mut finalized: Vec<CompiledNote> = Vec::with_capacity(raw_notes.len());

    let mut i = 0;
    while i < raw_notes.len() {
        let tick = raw_notes[i].start_tick;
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

/// Enforce per-track polyphony voice caps (retaining highest velocity/accented notes on collisions)
/// and strict non-overlapping `(channel, pitch)` hygiene (`NoteOff` >= 1 tick before next `NoteOn`).
#[must_use]
fn enforce_polyphony_and_hygiene(
    raw_notes: Vec<RawNote>,
    max_polyphony: u8,
) -> Vec<CompiledNote> {
    if raw_notes.is_empty() {
        return Vec::new();
    }
    let capped = apply_polyphony_cap(raw_notes, max_polyphony);
    enforce_non_overlapping_pitches(capped)
}

/// Synthesize all stems belonging to a [`ReducedTrackPlan`].
#[must_use]
pub fn synthesize_track_notes(
    plan: &ReducedTrackPlan<'_>,
    blueprint: &SongBlueprint,
    timing: &TimingMap,
    sections: &[CompiledSectionMarker],
    chords: &[ResolvedChord],
    profile: &HardwareProfile,
) -> Vec<CompiledNote> {
    let mut raw = Vec::new();
    let recipe = &blueprint.generation_recipe;

    for &stem in &plan.stems {
        let mut rng = ChaCha8Rng::seed_from_u64(derive_seed_u64(
            recipe.seed,
            recipe.seed_slot,
            &stem.id,
        ));
        let stem_notes = if plan.is_drum {
            synth_percussive_stem(stem, blueprint, timing, sections, profile)
        } else {
            match plan.kind {
                BucketKind::Bass => {
                    synth_bass_stem(stem, blueprint, timing, sections, chords, &mut rng)
                }
                BucketKind::Lead => {
                    synth_lead_stem(stem, blueprint, timing, sections, chords, &mut rng)
                }
                BucketKind::Harmony => synth_harmony_stem(
                    stem,
                    blueprint,
                    timing,
                    sections,
                    chords,
                    plan.max_polyphony,
                    &mut rng,
                ),
                _ => synth_percussive_stem(stem, blueprint, timing, sections, profile),
            }
        };
        raw.extend(stem_notes);
    }

    enforce_polyphony_and_hygiene(raw, plan.max_polyphony)
}
