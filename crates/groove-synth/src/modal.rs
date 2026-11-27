use groove_ir::{ChordQuality, DisciplineMode, ScaleKind};

/// Semantic harmonic role of a pitch class inside the active chord and scale mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ToneRole {
    /// Active bass pitch class (`chord.bass_pc`).
    BassAnchor,
    /// Core triad or power fifth pitch class (`1`, `3`/`sus`, `5`).
    ChordTriad,
    /// Mode-defining color pitch class safe to highlight over this chord (e.g. Dorian `♮6`, Phrygian `♭2`, Lydian `♯4`).
    ModalColor,
    /// Chord extension (`7th` / `9th`) present in `chord_pcs`.
    ChordExtension,
    /// Diatonic passing tone safe on weak/short metric placements.
    PassingSafe,
    /// Chromatic note or sustained avoid tension against the chord triad.
    HarshAvoid,
}

/// Static theoretical profile characterizing each [`ScaleKind`].
#[derive(Debug, Clone, Copy)]
pub struct ModalProfile {
    pub scale: ScaleKind,
    pub intervals: [u8; 7],
    pub tonic_quality: ChordQuality,
    /// Characteristic 1-based modal degrees giving this mode its unmistakable identity.
    pub color_degrees: &'static [u8],
    /// Idiomatic 1-based pre-tonic cadential roots (`Cadence` bar targets).
    pub cadential_degrees: &'static [u8],
    /// Idiomatic 1-based opening anchor roots (`Opening` bar targets).
    pub opening_degrees: &'static [u8],
    /// Idiomatic 1-based continuation roots (`Continuation` / `PreCadence` slots).
    pub mid_phrase_degrees: &'static [u8],
    /// 1-based scale degree carrying a diminished triad in this mode (`None` for harmonic/melodic edge cases where secondary dims exist).
    pub diminished_degree: Option<u8>,
}

/// Borrowed chord tone sets evaluated by [`ModalProfile::classify_tone_role`].
#[derive(Debug, Clone, Copy)]
pub struct ChordToneSet<'a> {
    pub bass_pc: u8,
    pub root_pc: u8,
    pub triad_pcs: &'a [u8],
    pub chord_pcs: &'a [u8],
    pub color_pcs: &'a [u8],
    pub scale_pcs: [u8; 7],
}

impl ModalProfile {
    /// Return the static modal theory profile for `scale`.
    #[must_use]
    pub const fn for_scale(scale: ScaleKind) -> Self {
        let intervals = scale.intervals();
        match scale {
            ScaleKind::Major => Self {
                scale,
                intervals,
                tonic_quality: ChordQuality::Maj,
                color_degrees: &[7, 6],
                cadential_degrees: &[5, 4],
                opening_degrees: &[1, 6, 4],
                mid_phrase_degrees: &[4, 6, 2, 5, 3],
                diminished_degree: Some(7),
            },
            ScaleKind::Minor => Self {
                scale,
                intervals,
                tonic_quality: ChordQuality::Min,
                color_degrees: &[6, 7],
                cadential_degrees: &[5, 7, 4],
                opening_degrees: &[1, 6, 3],
                mid_phrase_degrees: &[6, 4, 7, 3, 5],
                diminished_degree: Some(2),
            },
            ScaleKind::Dorian => Self {
                scale,
                intervals,
                tonic_quality: ChordQuality::Min,
                color_degrees: &[6],
                cadential_degrees: &[4, 7, 5],
                opening_degrees: &[1, 4, 7],
                mid_phrase_degrees: &[4, 7, 2, 3, 5],
                diminished_degree: Some(6),
            },
            ScaleKind::Phrygian => Self {
                scale,
                intervals,
                tonic_quality: ChordQuality::Min,
                color_degrees: &[2, 7],
                cadential_degrees: &[2, 7, 4],
                opening_degrees: &[1, 2, 7],
                mid_phrase_degrees: &[2, 7, 4, 6, 3],
                diminished_degree: Some(5),
            },
            ScaleKind::Lydian => Self {
                scale,
                intervals,
                tonic_quality: ChordQuality::Maj,
                color_degrees: &[4],
                cadential_degrees: &[2, 7, 5],
                opening_degrees: &[1, 2, 7],
                mid_phrase_degrees: &[2, 5, 7, 3, 6],
                diminished_degree: Some(4),
            },
            ScaleKind::Mixolydian => Self {
                scale,
                intervals,
                tonic_quality: ChordQuality::Maj,
                color_degrees: &[7],
                cadential_degrees: &[7, 4, 5],
                opening_degrees: &[1, 7, 4],
                mid_phrase_degrees: &[7, 4, 5, 2, 6],
                diminished_degree: Some(3),
            },
            ScaleKind::Locrian => Self {
                scale,
                intervals,
                tonic_quality: ChordQuality::Dim,
                color_degrees: &[2, 5],
                cadential_degrees: &[2, 7, 4],
                opening_degrees: &[1, 2, 4],
                mid_phrase_degrees: &[2, 4, 6, 7, 3],
                diminished_degree: Some(1),
            },
            ScaleKind::HarmonicMinor => Self {
                scale,
                intervals,
                tonic_quality: ChordQuality::Min,
                color_degrees: &[7, 6],
                cadential_degrees: &[5, 7, 4],
                opening_degrees: &[1, 4, 6],
                mid_phrase_degrees: &[4, 6, 5, 3],
                diminished_degree: Some(2),
            },
            ScaleKind::MelodicMinor => Self {
                scale,
                intervals,
                tonic_quality: ChordQuality::Min,
                color_degrees: &[6, 7],
                cadential_degrees: &[5, 4, 7],
                opening_degrees: &[1, 4, 2],
                mid_phrase_degrees: &[4, 2, 5, 6],
                diminished_degree: Some(6),
            },
        }
    }

    /// Stabilize weak/diminished modal roots when strict harmonic discipline is enabled.
    #[must_use]
    pub fn stabilize_degree(self, degree: u8, confidence: f64, mode: DisciplineMode) -> u8 {
        if mode != DisciplineMode::Conservatory || confidence >= 0.88 {
            return degree;
        }
        if self.diminished_degree == Some(degree) && degree != 1 {
            match self.scale {
                ScaleKind::Phrygian | ScaleKind::Lydian => 2,
                ScaleKind::Dorian
                | ScaleKind::Minor
                | ScaleKind::HarmonicMinor
                | ScaleKind::MelodicMinor => 4,
                ScaleKind::Mixolydian => 1,
                _ => 5,
            }
        } else {
            degree
        }
    }

    /// Mode-aware functional substitution preserving harmonic contrast without violating modal color.
    #[must_use]
    pub fn substitute_degree(self, degree: u8, mode: DisciplineMode) -> u8 {
        let sub = match self.scale {
            ScaleKind::Major | ScaleKind::Minor | ScaleKind::HarmonicMinor => match degree {
                1 => 6,
                6 | 3 => 1,
                4 => 2,
                2 => 4,
                5 => 7,
                7 => 5,
                other => other,
            },
            ScaleKind::Dorian => match degree {
                1 => 3,
                3 => 1,
                2 | 6 => 4,
                4 => 2,
                7 => 5,
                5 => 7,
                other => other,
            },
            ScaleKind::Phrygian | ScaleKind::Locrian => match degree {
                1 => 3,
                3 | 6 => 1,
                2 => 7,
                7 | 5 => 2,
                4 => 6,
                other => other,
            },
            ScaleKind::Lydian => match degree {
                1 => 3,
                3 | 6 => 1,
                2 => 5,
                5 | 4 | 7 => 2,
                other => other,
            },
            ScaleKind::Mixolydian => match degree {
                1 => 6,
                6 | 3 => 1,
                7 | 2 => 4,
                4 | 5 => 7,
                other => other,
            },
            ScaleKind::MelodicMinor => match degree {
                1 => 3,
                3 => 1,
                4 => 2,
                2 | 6 => 4,
                5 => 7,
                7 => 5,
                other => other,
            },
        };
        if mode == DisciplineMode::Conservatory && self.diminished_degree == Some(sub) && sub != 1 {
            degree
        } else {
            sub
        }
    }

    /// Compute pitch classes belonging to this mode's defining color degrees that complement the chord.
    #[must_use]
    pub fn compute_color_pcs(
        self,
        scale_pcs: [u8; 7],
        degree: u8,
        triad_pcs: &[u8],
        bass_pc: u8,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let root_pc = triad_pcs.first().copied().unwrap_or(scale_pcs[0]);
        for &deg in self.color_degrees {
            let idx = usize::from(deg.saturating_sub(1)) % 7;
            let pc = scale_pcs[idx];
            if triad_pcs.contains(&pc) || pc == bass_pc {
                continue;
            }
            // Characteristic modal tones define color even at a minor 2nd from tonic (Phrygian b2, HarmMin #7)
            // or tritone from tonic (Lydian #4); keep those safe when on tonic or supporting chords.
            let is_primary_char = matches!(
                (self.scale, deg),
                (ScaleKind::Phrygian | ScaleKind::Locrian, 2 | 7)
                    | (ScaleKind::Dorian, 6)
                    | (ScaleKind::Lydian, 4)
                    | (ScaleKind::Mixolydian, 7)
                    | (ScaleKind::HarmonicMinor | ScaleKind::MelodicMinor, 6 | 7)
            );
            let clashes_non_root = triad_pcs
                .iter()
                .skip(1)
                .any(|&tp| ((pc + 12) - (tp % 12)) % 12 == 1);
            if is_primary_char || !clashes_non_root || degree == deg {
                let _ = root_pc;
                if !out.contains(&pc) {
                    out.push(pc);
                }
            }
        }
        out
    }

    /// Classify a candidate pitch class semantically inside `(tones, modal_profile)`.
    #[must_use]
    pub fn classify_tone_role(self, pc: u8, tones: &ChordToneSet<'_>) -> ToneRole {
        let m = pc % 12;
        if m == tones.bass_pc % 12 {
            return ToneRole::BassAnchor;
        }
        if tones.triad_pcs.iter().any(|&p| p % 12 == m) {
            return ToneRole::ChordTriad;
        }
        if tones.color_pcs.iter().any(|&p| p % 12 == m) {
            return ToneRole::ModalColor;
        }
        if tones.chord_pcs.iter().any(|&p| p % 12 == m) {
            return ToneRole::ChordExtension;
        }
        if !tones.scale_pcs.contains(&m) {
            return ToneRole::HarshAvoid;
        }

        // Standard Major/Ionian/Mixolydian natural 4th above a Major 3rd creates an avoid rub unless fleeting.
        let semi_above_triad = tones
            .triad_pcs
            .iter()
            .any(|&tp| (m + 12 - (tp % 12)) % 12 == 1);
        let has_p5 = tones.triad_pcs.contains(&((tones.root_pc + 7) % 12));
        let tritone_above_root = has_p5 && ((m + 12 - (tones.root_pc % 12)) % 12 == 6);
        if semi_above_triad || tritone_above_root {
            ToneRole::HarshAvoid
        } else {
            ToneRole::PassingSafe
        }
    }
}

/// Seven pitch classes in `0..12` for `(root_pc, scale)`.
#[must_use]
pub fn scale_pitch_classes(root_pc: u8, scale: ScaleKind) -> [u8; 7] {
    let intervals = scale.intervals();
    let mut pcs = [0u8; 7];
    for (i, &iv) in intervals.iter().enumerate() {
        pcs[i] = (root_pc + iv) % 12;
    }
    pcs
}

/// Diatonic triad pitch classes in `scale_pcs` for 1-based `degree`.
#[must_use]
pub fn diatonic_triad_pcs(scale_pcs: [u8; 7], degree: u8) -> Vec<u8> {
    let idx = usize::from(degree.saturating_sub(1)) % 7;
    vec![
        scale_pcs[idx],
        scale_pcs[(idx + 2) % 7],
        scale_pcs[(idx + 4) % 7],
    ]
}

/// Diatonic triad + optional 7th/9th pitch classes in `scale_pcs` for 1-based `degree`.
#[must_use]
pub fn diatonic_chord_pcs(scale_pcs: [u8; 7], degree: u8, add_7th: bool, add_9th: bool) -> Vec<u8> {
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

/// All MIDI pitches in `[lo, hi]` belonging to `scale_pcs`.
#[must_use]
pub fn collect_scale_pitches(scale_pcs: [u8; 7], lo: u8, hi: u8) -> Vec<u8> {
    let mut out = Vec::new();
    for p in lo..=hi {
        if scale_pcs.contains(&(p % 12)) {
            out.push(p);
        }
    }
    if out.is_empty() {
        out.push(lo);
    }
    out
}

/// Nearest MIDI pitch in `[lo, hi]` matching pitch class `pc` around `target_mid`.
#[must_use]
pub fn nearest_pitch_in_register(pc: u8, target_mid: u8, lo: u8, hi: u8) -> u8 {
    let mut best = None::<(i16, u8)>;
    let target_pc = pc % 12;
    for p in lo..=hi {
        if p % 12 == target_pc {
            let dist = (i16::from(p) - i16::from(target_mid)).abs();
            if best.is_none_or(|(bd, _)| dist < bd) {
                best = Some((dist, p));
            }
        }
    }
    if let Some((_, pitch)) = best {
        return pitch;
    }
    let mut c = (target_mid / 12) * 12 + target_pc;
    while c < lo && c + 12 <= 127 {
        c += 12;
    }
    while c > hi && c >= 12 {
        c -= 12;
    }
    c.clamp(lo, hi)
}

/// Convert a source chromatic `contour_step` (in semitones) to signed diatonic steps (`±0..=14`)
/// aligned with `source_scale`, preserving exact octave (`±12 -> ±7`) and fifth (`±7 -> ±4`) leaps.
#[must_use]
pub fn semitones_to_diatonic_steps(delta_st: i8, source_scale: ScaleKind) -> i8 {
    if delta_st == 0 {
        return 0;
    }
    let sign = delta_st.signum();
    let abs_st = i16::from(delta_st).abs();
    if abs_st == 12 {
        return sign * 7;
    }
    if abs_st == 7 {
        return sign * 4;
    }
    if abs_st == 5 {
        return sign * 3;
    }
    if abs_st >= 24 {
        return sign * 14;
    }

    let intervals = source_scale.intervals();
    let mut best_steps = 1i16;
    let mut best_err = 999i16;
    for steps in 1..=14i16 {
        let octs = steps / 7;
        let rem = usize::try_from(steps % 7).unwrap_or(0);
        // Average semitone distance across all 7 starting degrees of `source_scale`
        let sum_span: i16 = (0..7)
            .map(|deg| {
                let d0 = i16::from(intervals[deg]);
                let raw1 = intervals[(deg + rem) % 7];
                let wrap = if deg + rem >= 7 { 12 } else { 0 };
                let d1 = i16::from(raw1) + wrap + octs * 12;
                d1 - d0
            })
            .sum();
        let mean_x2 = (sum_span * 2) / 7;
        let err = (mean_x2 - abs_st * 2).abs();
        if err < best_err {
            best_err = err;
            best_steps = steps;
        }
    }
    i8::try_from((i16::from(sign) * best_steps).clamp(-14, 14)).unwrap_or(0)
}

/// Step `base_pitch` along `scale_pcs` by `step_delta` diatonic degrees inside `[lo, hi]`.
#[must_use]
pub fn shift_pitch_by_diatonic_steps(
    base_pitch: u8,
    step_delta: i8,
    scale_pcs: [u8; 7],
    lo: u8,
    hi: u8,
) -> u8 {
    let band = collect_scale_pitches(scale_pcs, lo, hi);
    let idx = band
        .iter()
        .enumerate()
        .min_by_key(|&(_, &p)| (i16::from(p) - i16::from(base_pitch)).abs())
        .map_or(0, |(i, _)| i);
    let target_idx = (idx.cast_signed() + isize::from(step_delta))
        .clamp(0, band.len().saturating_sub(1).cast_signed())
        .cast_unsigned();
    band[target_idx]
}

/// Signed number of diatonic scale steps from `from_pitch` to `to_pitch` in `scale_pcs`.
#[must_use]
pub fn scale_degree_distance(from_pitch: u8, to_pitch: u8, scale_pcs: [u8; 7]) -> i16 {
    if from_pitch == to_pitch {
        return 0;
    }
    let lo = from_pitch.min(to_pitch);
    let hi = from_pitch.max(to_pitch);
    let count = i16::try_from(
        (lo + 1..=hi)
            .filter(|&p| scale_pcs.contains(&(p % 12)))
            .count()
            .max(usize::from(hi.abs_diff(lo) >= 2)),
    )
    .unwrap_or(14);
    if to_pitch >= from_pitch { count } else { -count }
}

/// Collect key voice-leading target pitch classes (`3rd`, `7th`, `ModalColor`, and `5th` fallback)
/// for smoothly resolving across a barline or chord change into the next chord.
#[must_use]
pub fn collect_next_guide_pcs(
    next_triad: &[u8],
    next_chord: &[u8],
    next_color: &[u8],
    next_root_pc: u8,
) -> Vec<u8> {
    let mut guides = Vec::new();
    if let Some(&third) = next_triad.get(1) {
        guides.push(third);
    }
    for &p in next_chord {
        if p != next_root_pc && !next_triad.contains(&p) && !guides.contains(&p) {
            guides.push(p);
        }
    }
    for &p in next_color {
        if !guides.contains(&p) {
            guides.push(p);
        }
    }
    if guides.is_empty() {
        for &p in next_triad {
            if !guides.contains(&p) {
                guides.push(p);
            }
        }
    }
    guides
}
