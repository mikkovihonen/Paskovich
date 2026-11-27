use std::collections::BTreeMap;

use groove_ir::{EnergyTier, RhythmicEvent, Section, SongBlueprint, TempoMode, TempoPoint};
use sha2::{Digest, Sha256};

use crate::error::SynthError;
use crate::types::{CompiledSectionMarker, CompiledTempoPoint, PPQN};

/// Deterministically derive a 64-bit PRNG seed from `(recipe_seed, seed_slot, tag)`
/// using SHA-256 so seeding is identical across processes, OS updates, and restarts.
#[must_use]
pub fn derive_seed_u64(seed: u64, seed_slot: u8, tag: &str) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(b"paskovich-v1");
    hasher.update(seed.to_le_bytes());
    hasher.update([seed_slot]);
    hasher.update(tag.as_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(bytes)
}

/// Precomputed bar-to-tick lookup table respecting changing time signatures.
#[derive(Debug, Clone)]
pub struct TimingMap {
    /// `bar_start_ticks[bar - 1]` gives the tick at beat `1.0` of `bar`.
    bar_start_ticks: Vec<u64>,
    /// `bar_time_sigs[bar - 1]` gives `[num, den]` active in `bar`.
    bar_time_sigs: Vec<[u8; 2]>,
    /// Total arrangement span in ticks across sections and events.
    pub total_ticks: u64,
}

impl TimingMap {
    /// Build a deterministic [`TimingMap`] from a validated [`SongBlueprint`].
    ///
    /// # Errors
    /// Returns [`SynthError::NoTempoMap`] if `tempo_map` is empty.
    pub fn build(blueprint: &SongBlueprint) -> Result<Self, SynthError> {
        if blueprint.tempo_map.is_empty() {
            return Err(SynthError::NoTempoMap);
        }

        let mut sorted_tempo: Vec<&TempoPoint> = blueprint.tempo_map.iter().collect();
        sorted_tempo.sort_by(|a, b| a.bar.cmp(&b.bar).then_with(|| a.beat.total_cmp(&b.beat)));

        let max_tempo_bar = sorted_tempo.last().map_or(1, |t| t.bar);
        let max_section_end = blueprint
            .sections
            .iter()
            .map(|s| s.end_bar)
            .max()
            .unwrap_or(2);
        let max_chord_bar = blueprint
            .harmonic_grid
            .iter()
            .map(|c| c.bar + 1)
            .max()
            .unwrap_or(1);
        let max_event_bar = blueprint
            .stems
            .iter()
            .flat_map(|st| st.events.iter())
            .map(|ev| ev.bar + 1)
            .max()
            .unwrap_or(1);

        let max_bar = max_tempo_bar
            .max(max_section_end)
            .max(max_chord_bar)
            .max(max_event_bar)
            .max(2);

        let capacity = usize::try_from(max_bar).unwrap_or(1024).saturating_add(1);
        let mut bar_start_ticks = Vec::with_capacity(capacity);
        let mut bar_time_sigs = Vec::with_capacity(capacity);

        let mut active_sig = sorted_tempo[0].time_sig;
        let mut tp_idx = 0usize;
        let mut cumulative_ticks = 0u64;

        for bar in 1..=max_bar {
            while tp_idx < sorted_tempo.len() && sorted_tempo[tp_idx].bar <= bar {
                active_sig = sorted_tempo[tp_idx].time_sig;
                tp_idx += 1;
            }
            bar_start_ticks.push(cumulative_ticks);
            bar_time_sigs.push(active_sig);
            cumulative_ticks = cumulative_ticks.saturating_add(bar_duration_ticks(active_sig));
        }

        let arrangement_end_bar = blueprint
            .sections
            .iter()
            .map(|s| s.end_bar)
            .max()
            .unwrap_or(2)
            .max(max_chord_bar)
            .max(max_event_bar);
        let mut map = Self {
            bar_start_ticks,
            bar_time_sigs,
            total_ticks: 0,
        };
        map.total_ticks = map.bar_start_tick(arrangement_end_bar);
        Ok(map)
    }

    /// Tick at beat 1.0 of 1-based `bar`.
    #[must_use]
    pub fn bar_start_tick(&self, bar: u32) -> u64 {
        let idx = usize::try_from(bar.saturating_sub(1)).unwrap_or(0);
        if let Some(&tick) = self.bar_start_ticks.get(idx) {
            return tick;
        }
        let Some(&last_tick) = self.bar_start_ticks.last() else {
            return 0;
        };
        let last_sig = self.bar_time_sigs.last().copied().unwrap_or([4, 4]);
        let extra_bars = idx.saturating_sub(self.bar_start_ticks.len() - 1);
        last_tick.saturating_add(
            u64::try_from(extra_bars)
                .unwrap_or(u64::MAX)
                .saturating_mul(bar_duration_ticks(last_sig)),
        )
    }

    /// Active `[num, den]` time signature for 1-based `bar`.
    #[must_use]
    pub fn time_sig_at_bar(&self, bar: u32) -> [u8; 2] {
        let idx = usize::try_from(bar.saturating_sub(1)).unwrap_or(0);
        self.bar_time_sigs
            .get(idx)
            .copied()
            .unwrap_or([4, 4])
    }

    /// Compute event start tick blending grid `(bar, beat_pos)` and raw 960-PPQN `tick_in_bar` with `groove_fidelity`.
    #[must_use]
    pub fn event_start_tick_precise(&self, ev: &RhythmicEvent, groove_fidelity: f64) -> u64 {
        let g = groove_fidelity.clamp(0.0, 1.0);
        let sig = self.time_sig_at_bar(ev.bar);
        let tpb = ticks_per_beat(sig);
        let raw_beats = f64::from(ev.tick_in_bar) / f64::from(PPQN);
        let signed_expected_beats = (ev.beat_pos - 1.0) + ev.microtiming_ratio;
        // Negative beat anticipations (e.g. bar >= 2 at beat 1.0 with micro < 0) have clamped tick_in_bar = 0;
        // resolve them through `event_start_tick` so negative microtiming subtracts from `bar_tick` cleanly.
        if signed_expected_beats >= 0.0 && (raw_beats - signed_expected_beats).abs() <= 0.02 {
            #[allow(clippy::cast_precision_loss)]
            let bar_tick = self.bar_start_tick(ev.bar) as f64;
            let grid_in_bar = (ev.beat_pos - 1.0).max(0.0) * tpb;
            let human_in_bar = f64::from(ev.tick_in_bar) * (tpb / f64::from(PPQN));
            let blended = bar_tick + grid_in_bar + g * (human_in_bar - grid_in_bar);
            if blended <= 0.0 || !blended.is_finite() {
                0
            } else {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    blended.round() as u64
                }
            }
        } else {
            self.event_start_tick(ev.bar, ev.beat_pos, ev.microtiming_ratio, g)
        }
    }

    /// Convert `(bar, beat_pos)` with `groove_fidelity * microtiming_ratio` to absolute tick.
    #[must_use]
    pub fn event_start_tick(
        &self,
        bar: u32,
        beat_pos: f64,
        microtiming_ratio: f64,
        groove_fidelity: f64,
    ) -> u64 {
        #[allow(clippy::cast_precision_loss)]
        let bar_tick = self.bar_start_tick(bar) as f64;
        let tpb = ticks_per_beat(self.time_sig_at_bar(bar));
        let effective_beat = beat_pos + groove_fidelity * microtiming_ratio;
        let tick_f = bar_tick + (effective_beat - 1.0) * tpb;
        if tick_f <= 0.0 || !tick_f.is_finite() {
            0
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                tick_f.round() as u64
            }
        }
    }

    /// Convert `(bar, duration_beats)` to a positive tick duration (`>= 1`).
    #[must_use]
    pub fn duration_ticks(&self, bar: u32, duration_beats: f64) -> u64 {
        let tpb = ticks_per_beat(self.time_sig_at_bar(bar));
        let raw = (duration_beats * tpb).round();
        if !raw.is_finite() || raw < 1.0 {
            1
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                raw as u64
            }
        }
    }

    /// Approximate 1-based bar index containing `tick`.
    #[must_use]
    pub fn bar_at_tick(&self, tick: u64) -> u32 {
        let count = self.bar_start_ticks.partition_point(|&start| start <= tick);
        u32::try_from(count.max(1)).unwrap_or(1)
    }

    /// Ticks per quarter/signature beat active at `tick`.
    #[must_use]
    pub fn ticks_per_beat_at_tick(&self, tick: u64) -> f64 {
        ticks_per_beat(self.time_sig_at_bar(self.bar_at_tick(tick)))
    }

    /// Total ticks in one full measure at `tick`.
    #[must_use]
    pub fn bar_duration_ticks_at_tick(&self, tick: u64) -> u64 {
        bar_duration_ticks(self.time_sig_at_bar(self.bar_at_tick(tick)))
    }

    /// Active tempo (quarter BPM) at 1-based `bar` respecting [`TempoMode`].
    #[must_use]
    pub fn effective_bpm_at_bar(&self, blueprint: &SongBlueprint, bar: u32) -> f64 {
        let recipe = &blueprint.generation_recipe;
        match recipe.tempo_mode {
            TempoMode::HostSync => recipe.target_bpm.clamp(20.0, 300.0),
            TempoMode::SourceTempoMap => blueprint
                .tempo_map
                .iter()
                .filter(|t| t.bar <= bar)
                .max_by(|a, b| a.bar.cmp(&b.bar).then_with(|| a.beat.total_cmp(&b.beat)))
                .map_or(blueprint.source_meta.median_bpm, |t| t.bpm)
                .clamp(20.0, 300.0),
        }
    }
}

/// Number of MIDI ticks per time-signature beat (`[num, den]` at `PPQN = 960`).
#[must_use]
pub fn ticks_per_beat(time_sig: [u8; 2]) -> f64 {
    f64::from(PPQN) * (4.0 / f64::from(time_sig[1].max(1)))
}

/// Total ticks in one full bar of `time_sig`.
#[must_use]
pub fn bar_duration_ticks(time_sig: [u8; 2]) -> u64 {
    let beats = f64::from(time_sig[0].max(1));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (beats * ticks_per_beat(time_sig)).round().max(1.0) as u64
    }
}

/// Precompute monotonic `(cumulative_sec, tick_fp)` segments across `tempo_events`.
#[must_use]
pub fn build_tempo_curve(tempo_events: &[CompiledTempoPoint], total_ticks: u64) -> Vec<(f64, f64)> {
    let ppqn_f = f64::from(PPQN);
    if tempo_events.is_empty() {
        #[allow(clippy::cast_precision_loss)]
        let end_tick_f = total_ticks.max(1) as f64;
        return vec![(0.0, 0.0), (end_tick_f / (2.0 * ppqn_f), end_tick_f)];
    }
    let mut curve = Vec::with_capacity(tempo_events.len() + 1);
    let mut cum_sec = 0.0_f64;
    let mut prev_tick = 0.0_f64;
    let mut cur_bpm = tempo_events[0].bpm.clamp(20.0, 300.0);
    curve.push((0.0, 0.0));

    for tp in tempo_events {
        #[allow(clippy::cast_precision_loss)]
        let tick_f = tp.tick as f64;
        if tick_f > prev_tick {
            let tps = (cur_bpm / 60.0) * ppqn_f;
            cum_sec += (tick_f - prev_tick) / tps;
            curve.push((cum_sec, tick_f));
            prev_tick = tick_f;
        }
        cur_bpm = tp.bpm.clamp(20.0, 300.0);
    }

    #[allow(clippy::cast_precision_loss)]
    let end_tick_f = total_ticks.max(1) as f64;
    if end_tick_f > prev_tick {
        let tps = (cur_bpm / 60.0) * ppqn_f;
        cum_sec += (end_tick_f - prev_tick) / tps;
        curve.push((cum_sec, end_tick_f));
    }
    curve
}

/// Build Conductor Track 0 tempo & time-signature events.
#[must_use]
pub fn build_tempo_events(
    blueprint: &SongBlueprint,
    timing: &TimingMap,
) -> Vec<CompiledTempoPoint> {
    let mut sorted: Vec<&TempoPoint> = blueprint.tempo_map.iter().collect();
    sorted.sort_by(|a, b| a.bar.cmp(&b.bar).then_with(|| a.beat.total_cmp(&b.beat)));

    let mut out = Vec::new();
    match blueprint.generation_recipe.tempo_mode {
        TempoMode::HostSync => {
            let target_bpm = blueprint.generation_recipe.target_bpm;
            let first_sig = sorted.first().map_or([4, 4], |t| t.time_sig);
            out.push(CompiledTempoPoint {
                tick: 0,
                bpm: target_bpm,
                time_sig: first_sig,
            });
            let mut last_sig = first_sig;
            for tp in sorted {
                if tp.time_sig != last_sig {
                    let tick = timing.event_start_tick(tp.bar, tp.beat, 0.0, 0.0);
                    if tick > 0 {
                        out.push(CompiledTempoPoint {
                            tick,
                            bpm: target_bpm,
                            time_sig: tp.time_sig,
                        });
                        last_sig = tp.time_sig;
                    }
                }
            }
        }
        TempoMode::SourceTempoMap => {
            for tp in sorted {
                let tick = timing.event_start_tick(tp.bar, tp.beat, 0.0, 0.0);
                if let Some(prev) = out.last_mut()
                    && prev.tick == tick
                {
                    *prev = CompiledTempoPoint {
                        tick,
                        bpm: tp.bpm,
                        time_sig: tp.time_sig,
                    };
                } else {
                    out.push(CompiledTempoPoint {
                        tick,
                        bpm: tp.bpm,
                        time_sig: tp.time_sig,
                    });
                }
            }
            if out.first().is_none_or(|t| t.tick != 0)
                && let Some(first) = out.first().cloned()
            {
                out.insert(
                    0,
                    CompiledTempoPoint {
                        tick: 0,
                        bpm: first.bpm,
                        time_sig: first.time_sig,
                    },
                );
            }
        }
    }
    out
}

/// Build compiled section markers plus a deterministic `section_id -> "{Label}_{Index}"` map.
#[must_use]
pub fn build_section_markers(
    blueprint: &SongBlueprint,
    timing: &TimingMap,
) -> (Vec<CompiledSectionMarker>, BTreeMap<String, String>) {
    let mut sorted: Vec<&Section> = blueprint.sections.iter().collect();
    sorted.sort_by(|a, b| {
        a.start_bar
            .cmp(&b.start_bar)
            .then_with(|| a.end_bar.cmp(&b.end_bar))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut label_counts: BTreeMap<groove_ir::SectionLabel, usize> = BTreeMap::new();
    let mut markers = Vec::with_capacity(sorted.len());
    let mut id_to_short = BTreeMap::new();

    for sec in sorted {
        let count = label_counts.entry(sec.label).or_insert(0);
        *count += 1;
        let short_name = format!("{}_{}", sec.label.display_title(), *count);
        let tier = EnergyTier::from_score(sec.energy_score);
        let marker_text = format!("{short_name} [E:{tier}]");
        let start_tick = timing.bar_start_tick(sec.start_bar);
        let end_tick = timing.bar_start_tick(sec.end_bar).max(start_tick + 1);

        id_to_short.insert(sec.id.clone(), short_name.clone());
        markers.push(CompiledSectionMarker {
            start_tick,
            end_tick,
            section_id: sec.id.clone(),
            short_name,
            marker_text,
            label: sec.label,
            energy_score: sec.energy_score,
            energy_tier: tier,
            cue_tokens: Vec::new(),
            has_explicit_tutti: false,
            detail_lines: Vec::new(),
        });
    }

    (markers, id_to_short)
}
