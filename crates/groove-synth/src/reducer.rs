use std::collections::BTreeMap;

use groove_ir::{
    DrumLayout, EnergyTier, HardwareProfile, SongBlueprint, Stem, StemDomain, StemRole,
    TrackRouteConfig,
};

use crate::types::CompiledSectionMarker;

/// Functional reduction group enforcing domain separation and compatible tonal merges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BucketKind {
    DrumsKit,
    DrumKick,
    DrumSnare,
    DrumHiHat,
    DrumToms,
    DrumCymbals,
    DrumPerc,
    Bass,
    Harmony,
    Lead,
}

/// Logical track produced by deterministic track reduction before note synthesis.
#[derive(Debug, Clone)]
pub struct ReducedTrackPlan<'a> {
    pub track_index: u8,
    pub midi_channel: u8,
    pub kind: BucketKind,
    pub role_label: String,
    pub midi_track_name: String,
    pub is_drum: bool,
    pub overall_energy: f64,
    pub energy_tier: EnergyTier,
    pub peak_section_label: String,
    pub max_polyphony: u8,
    pub muted: bool,
    pub stems: Vec<&'a Stem>,
}

#[derive(Debug, Clone)]
struct TrackBucket<'a> {
    kind: BucketKind,
    role_label: String,
    is_drum: bool,
    protected: bool,
    stems: Vec<&'a Stem>,
}

impl TrackBucket<'_> {
    fn overall_energy(&self) -> f64 {
        if self.stems.is_empty() {
            return 0.0;
        }
        let max_e = self
            .stems
            .iter()
            .map(|s| s.overall_energy)
            .fold(0.0_f64, f64::max);
        #[allow(clippy::cast_precision_loss)]
        let mean_e = self.stems.iter().map(|s| s.overall_energy).sum::<f64>()
            / (self.stems.len() as f64);
        (0.65 * max_e + 0.35 * mean_e).clamp(0.0, 1.0)
    }

    fn sort_key(&self) -> String {
        self.stems
            .iter()
            .map(|s| s.id.as_str())
            .min()
            .unwrap_or("")
            .to_string()
    }
}

fn stem_role_sort_rank(role: StemRole) -> u8 {
    match role {
        StemRole::DrumKick => 0,
        StemRole::DrumSnare => 1,
        StemRole::DrumClap => 2,
        StemRole::DrumClosedHh => 3,
        StemRole::DrumOpenHh => 4,
        StemRole::DrumTomLow => 5,
        StemRole::DrumTomMid => 6,
        StemRole::DrumTomHi => 7,
        StemRole::DrumPerc => 8,
        StemRole::DrumCrash => 9,
        StemRole::DrumRide => 10,
        StemRole::Bass => 11,
        StemRole::HarmonyKeys => 12,
        StemRole::HarmonyPad => 13,
        StemRole::HarmonyGuitar => 14,
        StemRole::LeadMelody => 15,
        StemRole::VocalMelody => 16,
        StemRole::Other => 17,
    }
}

fn shared_instrument_tag<'a>(stems: &[&'a Stem]) -> Option<&'a str> {
    let first = stems.first()?.instrument_tag.as_deref()?;
    if first.is_empty() {
        return None;
    }
    stems
        .iter()
        .all(|s| s.instrument_tag.as_deref() == Some(first))
        .then_some(first)
}

fn single_stem_role_label(role: StemRole) -> &'static str {
    match role {
        StemRole::Bass => "Bass",
        StemRole::HarmonyKeys => "Harmony_Keys",
        StemRole::HarmonyGuitar => "Harmony_Guitar",
        StemRole::HarmonyPad => "Harmony_Pad",
        StemRole::LeadMelody => "Lead_Melody",
        StemRole::VocalMelody => "Vocal_Melody",
        StemRole::Other => "Other",
        _ => "Drums_Kit",
    }
}

fn split_kit_bucket_kind(role: StemRole) -> (BucketKind, &'static str) {
    match role {
        StemRole::DrumKick => (BucketKind::DrumKick, "Kick"),
        StemRole::DrumSnare | StemRole::DrumClap => (BucketKind::DrumSnare, "Snare"),
        StemRole::DrumClosedHh | StemRole::DrumOpenHh => (BucketKind::DrumHiHat, "HiHat"),
        StemRole::DrumCrash | StemRole::DrumRide => (BucketKind::DrumCymbals, "Cymbals"),
        StemRole::DrumPerc => (BucketKind::DrumPerc, "Perc"),
        _ => (BucketKind::DrumToms, "Toms"),
    }
}

fn collapse_drum_step(drum_buckets: &mut Vec<TrackBucket<'_>>) -> bool {
    if drum_buckets.len() <= 1 {
        return false;
    }

    let find_kind = |list: &[TrackBucket<'_>], k: BucketKind| list.iter().position(|b| b.kind == k);

    // 1. Cymbals -> HiHat (or Snare/Toms/Perc/Kick if HiHat absent)
    if let Some(cym_idx) = find_kind(drum_buckets, BucketKind::DrumCymbals) {
        let target_idx = find_kind(drum_buckets, BucketKind::DrumHiHat)
            .or_else(|| find_kind(drum_buckets, BucketKind::DrumSnare))
            .or_else(|| find_kind(drum_buckets, BucketKind::DrumToms))
            .or_else(|| find_kind(drum_buckets, BucketKind::DrumPerc))
            .or_else(|| find_kind(drum_buckets, BucketKind::DrumKick));
        if let Some(dst_idx) = target_idx
            && dst_idx != cym_idx
        {
            let removed = drum_buckets.remove(cym_idx);
            let adj_dst = if cym_idx < dst_idx { dst_idx - 1 } else { dst_idx };
            drum_buckets[adj_dst].stems.extend(removed.stems);
            return true;
        }
    }

    // 2. Toms -> Snare (or HiHat/Perc/Kick if Snare absent)
    if let Some(tom_idx) = find_kind(drum_buckets, BucketKind::DrumToms) {
        let target_idx = find_kind(drum_buckets, BucketKind::DrumSnare)
            .or_else(|| find_kind(drum_buckets, BucketKind::DrumHiHat))
            .or_else(|| find_kind(drum_buckets, BucketKind::DrumPerc))
            .or_else(|| find_kind(drum_buckets, BucketKind::DrumKick));
        if let Some(dst_idx) = target_idx
            && dst_idx != tom_idx
        {
            let removed = drum_buckets.remove(tom_idx);
            let adj_dst = if tom_idx < dst_idx { dst_idx - 1 } else { dst_idx };
            drum_buckets[adj_dst].stems.extend(removed.stems);
            return true;
        }
    }

    // 3. Dedicated Perc -> HiHat (or Snare) before HiHat + Snare merge so no duplicate Perc buckets form
    if let Some(perc_idx) = find_kind(drum_buckets, BucketKind::DrumPerc) {
        let target_idx = find_kind(drum_buckets, BucketKind::DrumHiHat)
            .or_else(|| find_kind(drum_buckets, BucketKind::DrumSnare));
        if let Some(dst_idx) = target_idx
            && dst_idx != perc_idx
        {
            let removed = drum_buckets.remove(perc_idx);
            let adj_dst = if perc_idx < dst_idx { dst_idx - 1 } else { dst_idx };
            drum_buckets[adj_dst].stems.extend(removed.stems);
            return true;
        }
    }

    // 4. HiHat + Snare -> Perc
    if let (Some(hh_idx), Some(sn_idx)) = (
        find_kind(drum_buckets, BucketKind::DrumHiHat),
        find_kind(drum_buckets, BucketKind::DrumSnare),
    ) {
        let removed = drum_buckets.remove(hh_idx);
        let adj_sn = if hh_idx < sn_idx { sn_idx - 1 } else { sn_idx };
        drum_buckets[adj_sn].stems.extend(removed.stems);
        drum_buckets[adj_sn].kind = BucketKind::DrumPerc;
        drum_buckets[adj_sn].role_label = "Perc".to_string();
        return true;
    }

    // 5. All remaining drum tracks into Drums_Kit
    let mut all_stems = Vec::new();
    for b in drum_buckets.drain(..) {
        all_stems.extend(b.stems);
    }
    drum_buckets.push(TrackBucket {
        kind: BucketKind::DrumsKit,
        role_label: "Drums_Kit".to_string(),
        is_drum: true,
        protected: true,
        stems: all_stems,
    });
    true
}

fn find_lowest_non_protected(tonal: &[TrackBucket<'_>], filter_kind: Option<BucketKind>) -> Option<usize> {
    tonal
        .iter()
        .enumerate()
        .filter(|(_, b)| !b.protected && filter_kind.is_none_or(|k| b.kind == k))
        .min_by(|(_, a), (_, b)| {
            a.overall_energy()
                .total_cmp(&b.overall_energy())
                .then_with(|| a.sort_key().cmp(&b.sort_key()))
        })
        .map(|(idx, _)| idx)
}

fn merge_lowest_compatible_tonal(tonal_buckets: &mut Vec<TrackBucket<'_>>) -> bool {
    // Try merging within same compatible group first (Harmony -> Harmony, Lead -> Lead)
    for group in [BucketKind::Harmony, BucketKind::Lead] {
        let group_count = tonal_buckets
            .iter()
            .filter(|b| !b.protected && b.kind == group)
            .count();
        if group_count >= 2
            && let Some(src_idx) = find_lowest_non_protected(tonal_buckets, Some(group))
        {
            let target_idx = tonal_buckets
                .iter()
                .enumerate()
                .filter(|(idx, b)| *idx != src_idx && !b.protected && b.kind == group)
                .max_by(|(_, a), (_, b)| {
                    a.overall_energy()
                        .total_cmp(&b.overall_energy())
                        .then_with(|| b.sort_key().cmp(&a.sort_key()))
                })
                .map(|(idx, _)| idx);
            if let Some(dst_idx) = target_idx {
                let removed = tonal_buckets.remove(src_idx);
                let adj_dst = if src_idx < dst_idx { dst_idx - 1 } else { dst_idx };
                tonal_buckets[adj_dst].stems.extend(removed.stems);
                tonal_buckets[adj_dst].role_label =
                    if let Some(shared) = shared_instrument_tag(&tonal_buckets[adj_dst].stems) {
                        shared.to_string()
                    } else {
                        match group {
                            BucketKind::Harmony => "Harmony".to_string(),
                            BucketKind::Lead => "Lead".to_string(),
                            _ => tonal_buckets[adj_dst].role_label.clone(),
                        }
                    };
                return true;
            }
        }
    }

    // Next, if multiple non-protected tonal buckets across Harmony/Lead remain, merge lowest into highest non-protected
    let non_protected_count = tonal_buckets.iter().filter(|b| !b.protected).count();
    if non_protected_count >= 2
        && let Some(src_idx) = find_lowest_non_protected(tonal_buckets, None)
    {
        let target_idx = tonal_buckets
            .iter()
            .enumerate()
            .filter(|(idx, b)| *idx != src_idx && !b.protected)
            .max_by(|(_, a), (_, b)| a.overall_energy().total_cmp(&b.overall_energy()))
            .map(|(idx, _)| idx);
        if let Some(dst_idx) = target_idx {
            let removed = tonal_buckets.remove(src_idx);
            let adj_dst = if src_idx < dst_idx { dst_idx - 1 } else { dst_idx };
            tonal_buckets[adj_dst].stems.extend(removed.stems);
            tonal_buckets[adj_dst].kind = BucketKind::Harmony;
            tonal_buckets[adj_dst].role_label = shared_instrument_tag(&tonal_buckets[adj_dst].stems)
                .map_or_else(|| "Harmony".to_string(), str::to_string);
            return true;
        }
    }

    // Finally, only protected Bass + at most 1 non-protected tonal track remain (e.g. N == 2 with Drums + Bass + Harmony):
    // preserve priority-protected Drums_Kit + Bass by dropping the non-protected tonal track.
    if let Some(src_idx) = find_lowest_non_protected(tonal_buckets, None) {
        tonal_buckets.remove(src_idx);
        return true;
    }

    false
}

/// Resolve the active [`HardwareProfile`] based on `custom_profile`, `drum_layout`, and `hardware_profile`.
#[must_use]
pub fn resolve_hardware_profile(blueprint: &SongBlueprint) -> HardwareProfile {
    let recipe = &blueprint.generation_recipe;
    if let Some(custom) = &recipe.custom_profile {
        return custom.clone();
    }
    match recipe.drum_layout {
        DrumLayout::ConsolidatedGm => HardwareProfile::gm_standard(),
        DrumLayout::ConsolidatedMc707 => HardwareProfile::roland_mc707(),
        DrumLayout::SplitKit => {
            if recipe.hardware_profile.to_ascii_lowercase().contains("gm") {
                HardwareProfile::gm_standard()
            } else {
                HardwareProfile::roland_mc707()
            }
        }
    }
}

fn peak_section_for_bucket(
    stems: &[&Stem],
    sections: &[CompiledSectionMarker],
    blueprint: &SongBlueprint,
    id_to_short: &BTreeMap<String, String>,
) -> String {
    if !blueprint.sections.is_empty() {
        let mut best: Option<(&str, f64)> = None;
        for sec in &blueprint.sections {
            let score = stems
                .iter()
                .map(|s| sec.per_stem_energy.get(&s.id).copied().unwrap_or(0.0))
                .sum::<f64>();
            if score > 0.0
                && best.is_none_or(|(_, best_score)| score > best_score)
            {
                best = Some((sec.id.as_str(), score));
            }
        }
        if let Some((sec_id, _)) = best
            && let Some(short) = id_to_short.get(sec_id)
        {
            return short.clone();
        }
    }

    if let Some(top_stem) = stems
        .iter()
        .max_by(|a, b| a.overall_energy.total_cmp(&b.overall_energy))
        && let Some(short) = id_to_short.get(&top_stem.peak_section_id)
    {
        return short.clone();
    }

    sections
        .first()
        .map_or_else(|| "Section_1".to_string(), |s| s.short_name.clone())
}

fn assign_default_channel(
    track_idx: u8,
    bucket: &TrackBucket<'_>,
    profile: &HardwareProfile,
    used_channels: &mut [bool; 17],
) -> u8 {
    let is_gm = profile.profile_id.contains("gm");
    if bucket.is_drum && is_gm {
        used_channels[10] = true;
        return 10;
    }

    // Prefer profile's default channel if it hasn't been claimed yet
    if let Some(def) = profile
        .default_channels
        .iter()
        .find(|d| d.track_index == track_idx)
        && (1..=16).contains(&def.midi_channel)
        && !used_channels[usize::from(def.midi_channel)]
        && !(is_gm && !bucket.is_drum && def.midi_channel == 10)
    {
        used_channels[usize::from(def.midi_channel)] = true;
        return def.midi_channel;
    }

    for ch in 1..=16u8 {
        if is_gm && !bucket.is_drum && ch == 10 {
            continue;
        }
        if !used_channels[usize::from(ch)] {
            used_channels[usize::from(ch)] = true;
            return ch;
        }
    }

    // Wrap deterministically if > 16 channels requested (won't happen for N <= 16)
    (track_idx % 16) + 1
}

fn build_initial_buckets<'a>(blueprint: &'a SongBlueprint) -> (Vec<TrackBucket<'a>>, Vec<TrackBucket<'a>>) {
    let mut percussive: Vec<&Stem> = blueprint
        .stems
        .iter()
        .filter(|s| s.domain == StemDomain::Percussive || s.role.is_drum())
        .collect();
    percussive.sort_by(|a, b| {
        stem_role_sort_rank(a.role)
            .cmp(&stem_role_sort_rank(b.role))
            .then_with(|| b.overall_energy.total_cmp(&a.overall_energy))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut tonal: Vec<&Stem> = blueprint
        .stems
        .iter()
        .filter(|s| s.domain == StemDomain::Tonal && !s.role.is_drum())
        .collect();
    tonal.sort_by(|a, b| {
        stem_role_sort_rank(a.role)
            .cmp(&stem_role_sort_rank(b.role))
            .then_with(|| b.overall_energy.total_cmp(&a.overall_energy))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut drum_buckets = Vec::new();
    if !percussive.is_empty() {
        match blueprint.generation_recipe.drum_layout {
            DrumLayout::ConsolidatedGm | DrumLayout::ConsolidatedMc707 => {
                drum_buckets.push(TrackBucket {
                    kind: BucketKind::DrumsKit,
                    role_label: "Drums_Kit".to_string(),
                    is_drum: true,
                    protected: true,
                    stems: percussive,
                });
            }
            DrumLayout::SplitKit => {
                let mut grouped: BTreeMap<BucketKind, (&'static str, Vec<&'a Stem>)> =
                    BTreeMap::new();
                for stem in percussive {
                    let (kind, label) = split_kit_bucket_kind(stem.role);
                    grouped
                        .entry(kind)
                        .or_insert_with(|| (label, Vec::new()))
                        .1
                        .push(stem);
                }
                for (kind, (label, stems)) in grouped {
                    drum_buckets.push(TrackBucket {
                        kind,
                        role_label: label.to_string(),
                        is_drum: true,
                        protected: kind == BucketKind::DrumKick,
                        stems,
                    });
                }
            }
        }
    }

    let tonal_buckets = tonal
        .into_iter()
        .map(|stem| {
            let (kind, protected) = match stem.role {
                StemRole::Bass => (BucketKind::Bass, true),
                StemRole::LeadMelody | StemRole::VocalMelody => (BucketKind::Lead, false),
                _ => (BucketKind::Harmony, false),
            };
            let role_label = stem
                .instrument_tag
                .as_deref()
                .filter(|t| !t.is_empty())
                .unwrap_or_else(|| single_stem_role_label(stem.role))
                .to_string();
            TrackBucket {
                kind,
                role_label,
                is_drum: false,
                protected,
                stems: vec![stem],
            }
        })
        .collect();

    (drum_buckets, tonal_buckets)
}

fn reduce_buckets_to_target(
    drum_buckets: &mut Vec<TrackBucket<'_>>,
    tonal_buckets: &mut Vec<TrackBucket<'_>>,
    target_n: usize,
) {
    if target_n == 1 {
        if !drum_buckets.is_empty() {
            while drum_buckets.len() > 1 {
                collapse_drum_step(drum_buckets);
            }
            if let Some(d) = drum_buckets.first_mut() {
                d.kind = BucketKind::DrumsKit;
                d.role_label = "Drums_Kit".to_string();
            }
            tonal_buckets.clear();
        } else if tonal_buckets.len() > 1 {
            let best_idx = tonal_buckets
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    a.overall_energy()
                        .total_cmp(&b.overall_energy())
                        .then_with(|| b.sort_key().cmp(&a.sort_key()))
                })
                .map_or(0, |(i, _)| i);
            let best = tonal_buckets.swap_remove(best_idx);
            *tonal_buckets = vec![best];
        }
        return;
    }

    while drum_buckets.len() + tonal_buckets.len() > target_n && drum_buckets.len() > 1 {
        if !collapse_drum_step(drum_buckets) {
            break;
        }
    }
    while drum_buckets.len() + tonal_buckets.len() > target_n {
        if !merge_lowest_compatible_tonal(tonal_buckets) {
            break;
        }
    }
    while drum_buckets.len() + tonal_buckets.len() > target_n && !tonal_buckets.is_empty() {
        tonal_buckets.pop();
    }
}

fn resolve_bucket_max_polyphony(
    bucket: &TrackBucket<'_>,
    track_index: u8,
    profile: &HardwareProfile,
) -> u8 {
    let profile_poly = profile
        .default_channels
        .iter()
        .find(|c| {
            let hint = c.role_hint.as_str();
            match bucket.kind {
                BucketKind::DrumsKit
                | BucketKind::DrumKick
                | BucketKind::DrumSnare
                | BucketKind::DrumHiHat
                | BucketKind::DrumToms
                | BucketKind::DrumCymbals
                | BucketKind::DrumPerc => hint.starts_with("drum"),
                BucketKind::Bass => hint == "bass",
                BucketKind::Lead => {
                    bucket.stems.iter().any(|s| {
                        (s.role == StemRole::VocalMelody && hint == "vocal_melody")
                            || (s.role == StemRole::LeadMelody && hint == "lead_melody")
                    }) || hint == "lead_melody"
                }
                BucketKind::Harmony => bucket.stems.iter().any(|s| {
                    (s.role == StemRole::HarmonyKeys && hint == "harmony_keys")
                        || (s.role == StemRole::HarmonyPad && hint == "harmony_pad")
                        || (s.role == StemRole::HarmonyGuitar && hint == "harmony_guitar")
                        || (s.role == StemRole::Other && hint == "other")
                }),
            }
        })
        .or_else(|| {
            profile
                .default_channels
                .iter()
                .find(|c| c.track_index == track_index)
        })
        .map(|c| c.max_polyphony);

    match bucket.kind {
        BucketKind::DrumsKit
        | BucketKind::DrumKick
        | BucketKind::DrumSnare
        | BucketKind::DrumHiHat
        | BucketKind::DrumToms
        | BucketKind::DrumCymbals
        | BucketKind::DrumPerc => profile_poly.unwrap_or(12).max(4),
        BucketKind::Bass | BucketKind::Lead => profile_poly.unwrap_or(1).max(1),
        BucketKind::Harmony => profile_poly.unwrap_or(4).max(1),
    }
}

/// Deterministically reduce source stems into `1..=16` output track plans obeying:
/// - Domain separation (never merge percussive and tonal stems)
/// - `SplitKit` fixed drum collapse order before touching tonal tracks
/// - Priority protection for `Drums_Kit` and `Bass`
/// - Lowest-energy compatible tonal merges + voice caps
#[must_use]
pub fn reduce_tracks<'a>(
    blueprint: &'a SongBlueprint,
    sections: &[CompiledSectionMarker],
    id_to_short: &BTreeMap<String, String>,
    profile: &HardwareProfile,
    track_routing: &[TrackRouteConfig],
) -> Vec<ReducedTrackPlan<'a>> {
    let target_n = usize::from(blueprint.generation_recipe.target_track_count.clamp(1, 16));
    let (mut drum_buckets, mut tonal_buckets) = build_initial_buckets(blueprint);
    reduce_buckets_to_target(&mut drum_buckets, &mut tonal_buckets, target_n);

    let combined: Vec<TrackBucket<'a>> = drum_buckets.into_iter().chain(tonal_buckets).collect();
    let mut used_channels = [false; 17];

    for ov in &blueprint.generation_recipe.track_overrides {
        let overridden_by_rt = track_routing.iter().any(|r| r.track_index == ov.track_index);
        if !overridden_by_rt
            && usize::from(ov.track_index) < combined.len()
            && (1..=16).contains(&ov.midi_channel)
        {
            used_channels[usize::from(ov.midi_channel)] = true;
        }
    }
    for tr in track_routing {
        if usize::from(tr.track_index) < combined.len() && (1..=16).contains(&tr.midi_channel) {
            used_channels[usize::from(tr.midi_channel)] = true;
        }
    }

    let any_solo = track_routing.iter().any(|r| r.solo);

    combined
        .into_iter()
        .enumerate()
        .map(|(idx, bucket)| {
            #[allow(clippy::cast_possible_truncation)]
            let track_index = idx as u8;
            let ov = blueprint
                .generation_recipe
                .track_overrides
                .iter()
                .find(|o| o.track_index == track_index);
            let rt = track_routing.iter().find(|r| r.track_index == track_index);

            let midi_channel = rt
                .map(|r| r.midi_channel)
                .or_else(|| ov.map(|o| o.midi_channel))
                .unwrap_or_else(|| {
                    assign_default_channel(track_index, &bucket, profile, &mut used_channels)
                });

            let muted = if any_solo {
                rt.is_none_or(|r| !r.solo || r.muted)
            } else {
                rt.map(|r| r.muted)
                    .or_else(|| ov.map(|o| o.muted))
                    .unwrap_or(false)
            };

            let role_label = rt
                .and_then(|r| r.custom_label.as_ref())
                .or_else(|| ov.and_then(|o| o.custom_label.as_ref()))
                .filter(|s| !s.trim().is_empty())
                .cloned()
                .unwrap_or(bucket.role_label.clone());

            let overall_energy = bucket.overall_energy();
            let energy_tier = EnergyTier::from_score(overall_energy);
            let peak_section_label =
                peak_section_for_bucket(&bucket.stems, sections, blueprint, id_to_short);
            let track_num = track_index + 1;
            let midi_track_name = format!(
                "{track_num:02}_{role_label} [E:{energy_tier} | Peak@{peak_section_label}]"
            );

            let max_polyphony = resolve_bucket_max_polyphony(&bucket, track_index, profile);

            ReducedTrackPlan {
                track_index,
                midi_channel,
                kind: bucket.kind,
                role_label,
                midi_track_name,
                is_drum: bucket.is_drum,
                overall_energy,
                energy_tier,
                peak_section_label,
                max_polyphony,
                muted,
                stems: bucket.stems,
            }
        })
        .collect()
}
