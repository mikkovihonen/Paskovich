use std::collections::BTreeMap;

use groove_ir::{EnergyTier, Section, SongBlueprint, TempoMode, TempoPoint};
use sha2::{Digest, Sha256};

use crate::error::SynthError;
use crate::types::{CompiledSectionMarker, CompiledTempoPoint, PPQN};

/// Deterministically derive a 64-bit PRNG seed from `(recipe_seed, seed_slot, tag)`
/// using SHA-256 so seeding is identical across processes, OS updates, and restarts.
#[must_use]
pub fn derive_seed_u64(seed: u64, seed_slot: u8, tag: &str) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(b"grooveblueprint-v1");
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
            .unwrap_or(2);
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
        self.bar_start_ticks
            .get(idx)
            .copied()
            .unwrap_or_else(|| *self.bar_start_ticks.last().unwrap_or(&0))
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
        });
    }

    (markers, id_to_short)
}
