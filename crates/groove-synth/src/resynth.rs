use std::collections::BTreeMap;

use groove_ir::{
    ArticulationMark, DisciplineMode, DynamicContour, DynamicLevel, MetricFeel, OctaveShift,
    PedalMode, PresenceRole, RhythmicEvent, SimpliceMode, SongBlueprint, Stem, StemRole,
};

use crate::directions::{ResolvedDirective, TrackDirectionContext};
use crate::harmony::ResolvedChord;
use crate::timing::{TimingMap, ticks_per_beat};
use crate::types::{CompiledNote, CompiledPitchBend, CompiledSectionMarker, PPQN};

#[derive(Debug, Clone)]
pub(crate) struct RawNote {
    pub start_tick: u64,
    pub end_tick: u64,
    pub pitch: u8,
    pub velocity: u8,
    pub accent_weight: f64,
    pub pitch_bend_cents: i16,
}

pub(crate) fn section_energy_for_tick(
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

pub(crate) fn scale_velocity(base_velocity: u8, section_energy: f64) -> u8 {
    // Soft section-energy preservation (0.88..1.04) around base velocity
    let factor = 0.88 + 0.16 * section_energy.clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let scaled = (f64::from(base_velocity) * factor).round().clamp(1.0, 127.0) as u8;
    scaled
}

pub(crate) fn clamp_register(stem: &Stem) -> (u8, u8) {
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

pub(crate) fn target_pitch_from_norm(norm: Option<f64>, lo: u8, hi: u8) -> u8 {
    let n = norm.unwrap_or(0.5).clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let p = (f64::from(lo) + n * f64::from(hi - lo)).round() as u8;
    p.clamp(lo, hi)
}

pub(crate) fn robust_midpoint(stem: &Stem, lo: u8, hi: u8) -> u8 {
    let r_lo = stem.robust_register_low.clamp(lo, hi);
    let r_hi = stem.robust_register_high.clamp(r_lo, hi);
    r_lo.midpoint(r_hi)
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
            let short_thresh = if role == StemRole::Bass { 0.22 } else { 0.38 };
            (ev.confidence < short_thresh && ev.duration_beats < 0.30)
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

fn apply_metric_feel_transform(
    cur: &mut RhythmicEvent,
    role: StemRole,
    metric_feel: Option<MetricFeel>,
    timing: &TimingMap,
    out: &mut Vec<RhythmicEvent>,
) -> bool {
    if metric_feel == Some(MetricFeel::HalfTime) {
        if role.is_drum() {
            if matches!(role, StemRole::DrumSnare | StemRole::DrumClap) {
                if (cur.beat_pos - 2.0).abs() <= 0.25 {
                    cur.beat_pos = 3.0;
                } else if (cur.beat_pos - 4.0).abs() <= 0.25 {
                    return false;
                }
            } else if !is_strong_beat(cur.beat_pos) && cur.accent_weight < 0.78 {
                return false;
            }
            cur.duration_beats = (cur.duration_beats * 1.5).min(6.0);
        } else {
            if !is_strong_beat(cur.beat_pos) && cur.accent_weight < 0.72 {
                return false;
            }
            cur.duration_beats = (cur.duration_beats * 2.0).min(8.0);
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            cur.tick_in_bar = ((cur.beat_pos - 1.0).max(0.0) * f64::from(PPQN))
                .round()
                .clamp(0.0, 15_360.0) as u32;
        }
    }

    if metric_feel == Some(MetricFeel::DoubleTime) && cur.duration_beats >= 0.75 {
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
            contour_step: if role.is_drum() { None } else { Some(0) },
            pitch_register_norm: cur.pitch_register_norm,
            poly_group_id: cur.poly_group_id.map(|pg| pg ^ 0x8000_0000),
        };
        out.push(cur.clone());
        out.push(second);
        false
    } else {
        true
    }
}

/// Filter low-confidence extraction bleed and apply `ScoreDirection` `Presence` & `MetricFeel`.
#[must_use]
pub(crate) fn preprocess_stem_events(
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
        if apply_metric_feel_transform(&mut cur, stem.role, d.metric_feel, timing, &mut out) {
            out.push(cur);
        }
    }

    if out.is_empty()
        && raw_count > 0
        && let Some(fb) = filtered_fallback
    {
        let approx_tick = timing.event_start_tick(fb.bar, fb.beat_pos, fb.microtiming_ratio, g);
        if dir_ctx.resolve(approx_tick).presence != Some(PresenceRole::Tacet) {
            out.push(fb);
        }
    }

    out.sort_by(|a, b| a.bar.cmp(&b.bar).then_with(|| a.beat_pos.total_cmp(&b.beat_pos)));
    out
}

pub(crate) fn push_tonal_note_with_octave(
    out: &mut Vec<RawNote>,
    mut note: RawNote,
    shift: Option<OctaveShift>,
) {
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

pub(crate) fn trim_end_tick_at_chord_change(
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
            if active[k].end_tick <= tick {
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
        && let Some(max_end_tick) = final_notes.iter().map(|n| n.end_tick).max()
    {
        out.push(CompiledPitchBend {
            tick: max_end_tick.saturating_add(1),
            value: 8192,
        });
    }
    out
}

/// Enforce per-track polyphony voice caps, `Simplice` consolidation, articulations/`Portamento`,
/// dynamics/`Soli`, and strict non-overlapping `(channel, pitch)` MIDI note hygiene.
#[must_use]
pub(crate) fn finalize_track_hygiene(
    raw_notes: Vec<RawNote>,
    is_drum: bool,
    max_polyphony: u8,
    timing: &TimingMap,
    dir_ctx: &TrackDirectionContext,
    open_hh_pitch: Option<u8>,
    closed_hh_pitch: Option<u8>,
) -> (Vec<CompiledNote>, Vec<CompiledPitchBend>) {
    if raw_notes.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let bend_source = raw_notes.clone();
    let capped = apply_polyphony_cap(raw_notes, max_polyphony, dir_ctx);
    let simplified = apply_simplice_tie_merge(capped, timing, dir_ctx);
    let mut articulated = apply_articulations_and_tacet_clip(simplified, timing, dir_ctx);
    apply_dynamics_and_soli(&mut articulated, dir_ctx);
    let mut final_notes = enforce_non_overlapping_pitches(articulated);
    if is_drum
        && let (Some(open_p), Some(closed_p)) = (open_hh_pitch, closed_hh_pitch)
    {
        final_notes = apply_hihat_chokes(final_notes, open_p, closed_p);
    }
    let mut bends = collect_pitch_bends_for_notes(&bend_source, &final_notes);
    if !is_drum && max_polyphony > 1 {
        bends = suppress_polyphonic_pitch_bend_clashes(bends, &final_notes, dir_ctx);
    }
    (final_notes, bends)
}

fn apply_hihat_chokes(
    mut notes: Vec<CompiledNote>,
    open_hh_pitch: u8,
    closed_hh_pitch: u8,
) -> Vec<CompiledNote> {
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

fn suppress_polyphonic_pitch_bend_clashes(
    bends: Vec<CompiledPitchBend>,
    notes: &[CompiledNote],
    dir_ctx: &TrackDirectionContext,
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
        let is_portamento = dir_ctx.resolve(pb.tick).articulation == Some(ArticulationMark::Portamento);
        if !is_portamento
            && pb.value != 8192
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
    let mut shifted_any = false;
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
                    shifted_any = true;
                    continue;
                }
            }
        }
        let new_idx = clean.len();
        clean.push(note);
        last_end_for_pitch[p_idx] = Some(new_idx);
    }

    if shifted_any {
        clean.sort_by(|a, b| {
            a.start_tick
                .cmp(&b.start_tick)
                .then_with(|| a.pitch.cmp(&b.pitch))
        });
    }

    clean
}
