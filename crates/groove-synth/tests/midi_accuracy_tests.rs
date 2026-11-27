use std::collections::BTreeMap;

use groove_ir::{
    ArticulationMark, ChordEvent, ChordQuality, DirectionScope, DirectionTarget, DrumLayout,
    DynamicContour, EnergyTier, GenerationRecipe, PitchClass, PrngAlgo, RhythmicEvent,
    SCHEMA_VERSION, ScaleKind, ScoreDirection, Section, SectionLabel, SongBlueprint, SourceMeta,
    Stem, StemDomain, StemRole, SubdivisionKind, TempoMode, TempoPoint,
};
use groove_synth::compile_arrangement;

fn bench_chords() -> Vec<ChordEvent> {
    vec![
        ChordEvent {
            bar: 1,
            beat: 1.0,
            duration_beats: 4.0,
            degree: 1,
            accidental: 0,
            quality: ChordQuality::Maj7,
            bass_degree: None,
            bass_accidental: 0,
            confidence: 0.95,
            tension: 0.30,
        },
        ChordEvent {
            bar: 2,
            beat: 1.0,
            duration_beats: 4.0,
            degree: 4,
            accidental: 0,
            quality: ChordQuality::Maj7,
            bass_degree: None,
            bass_accidental: 0,
            confidence: 0.95,
            tension: 0.45,
        },
        ChordEvent {
            bar: 3,
            beat: 1.0,
            duration_beats: 4.0,
            degree: 5,
            accidental: 0,
            quality: ChordQuality::Dom7,
            bass_degree: None,
            bass_accidental: 0,
            confidence: 0.95,
            tension: 0.72,
        },
        ChordEvent {
            bar: 4,
            beat: 1.0,
            duration_beats: 4.0,
            degree: 1,
            accidental: 0,
            quality: ChordQuality::Maj,
            bass_degree: None,
            bass_accidental: 0,
            confidence: 0.95,
            tension: 0.20,
        },
    ]
}

fn base_arp_blueprint(guitar_events: Vec<RhythmicEvent>, bass_events: Vec<RhythmicEvent>) -> SongBlueprint {
    let mut per_stem = BTreeMap::new();
    per_stem.insert("guitar_1".to_string(), 0.72);
    per_stem.insert("bass_1".to_string(), 0.80);

    SongBlueprint {
        schema_version: SCHEMA_VERSION.to_string(),
        source_meta: SourceMeta {
            filename: "accuracy_bench.wav".to_string(),
            sha256: "c".repeat(64),
            duration_sec: 8.0,
            sample_rate: 44100,
            detected_key: PitchClass::C,
            detected_scale: ScaleKind::Major,
            median_bpm: 120.0,
            tempo_stability: 1.0,
            integrated_lufs: Some(-12.0),
        },
        tempo_map: vec![TempoPoint {
            bar: 1,
            beat: 1.0,
            time_sec: 0.0,
            bpm: 120.0,
            time_sig: [4, 4],
        }],
        sections: vec![Section {
            id: "verse_1".to_string(),
            label: SectionLabel::Verse,
            start_bar: 1,
            end_bar: 5,
            energy_score: 0.76,
            energy_tier: EnergyTier::High,
            per_stem_energy: per_stem,
        }],
        harmonic_grid: bench_chords(),
        stems: vec![
            Stem {
                id: "bass_1".to_string(),
                role: StemRole::Bass,
                domain: StemDomain::Tonal,
                overall_energy: 0.80,
                energy_tier: EnergyTier::High,
                peak_section_id: "verse_1".to_string(),
                register_midi_low: 28,
                register_midi_high: 55,
                robust_register_low: 28,
                robust_register_high: 55,
                swing_ratio: 0.5,
                events: bass_events,
            },
            Stem {
                id: "guitar_1".to_string(),
                role: StemRole::HarmonyGuitar,
                domain: StemDomain::Tonal,
                overall_energy: 0.72,
                energy_tier: EnergyTier::High,
                peak_section_id: "verse_1".to_string(),
                register_midi_low: 48,
                register_midi_high: 76,
                robust_register_low: 48,
                robust_register_high: 76,
                swing_ratio: 0.5,
                events: guitar_events,
            },
        ],
        generation_recipe: GenerationRecipe {
            prng_algo: PrngAlgo::ChaCha8,
            seed: 42,
            seed_slot: 0,
            target_track_count: 4,
            drum_layout: DrumLayout::ConsolidatedMc707,
            tempo_mode: TempoMode::HostSync,
            target_bpm: 120.0,
            target_key: PitchClass::C,
            target_scale: ScaleKind::Major,
            groove_fidelity: 1.0,
            harmonic_divergence: 0.0,
            melodic_mutation: 0.0,
            hardware_profile: "roland_mc707_8ch".to_string(),
            custom_profile: None,
            track_overrides: Vec::new(),
            directions: Vec::new(),
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn make_test_ev(
    bar: u32,
    beat_pos: f64,
    duration_beats: f64,
    velocity: u8,
    accent_weight: f64,
    contour_step: Option<i8>,
    norm: Option<f64>,
    poly_group_id: Option<u32>,
) -> RhythmicEvent {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let tick_in_bar = ((beat_pos - 1.0).max(0.0) * 960.0).round() as u32;
    RhythmicEvent {
        bar,
        beat_pos,
        tick_in_bar,
        subdivision_hint: SubdivisionKind::Sixteenth,
        microtiming_ratio: 0.0,
        duration_beats,
        velocity,
        accent_weight,
        voice_index: 0,
        pitch_bend_cents: 0,
        confidence: 0.95,
        contour_step,
        pitch_register_norm: norm,
        poly_group_id,
    }
}

#[test]
fn benchmark_arpeggio_poly_group_contour_and_hash_metrics() {
    // 8 sequential single-note guitar arpeggio plucks (each its own poly_group_id)
    let guitar_events: Vec<RhythmicEvent> = (0..8u32)
        .map(|i| {
            make_test_ev(
                1 + (i / 8),
                1.0 + f64::from(i % 8) * 0.5,
                0.45,
                92,
                if i.is_multiple_of(4) { 0.85 } else { 0.45 },
                Some(if i.is_multiple_of(2) { 4 } else { 3 }),
                Some(f64::from(i % 4) * 0.25 + 0.15),
                Some(i),
            )
        })
        .collect();

    // Bass with explicit octave (+12) and fifth (+7) leaps
    let bass_events = vec![
        make_test_ev(1, 1.0, 0.9, 110, 0.95, Some(0), Some(0.2), Some(0)),
        make_test_ev(1, 2.0, 0.9, 96, 0.45, Some(12), Some(0.65), Some(1)),
        make_test_ev(1, 3.0, 0.9, 96, 0.45, Some(7), Some(0.9), Some(2)),
    ];

    let bp = base_arp_blueprint(guitar_events, bass_events);
    let arr = compile_arrangement(&bp, &[]).expect("compile benchmark");

    let gtr_notes = arr
        .tracks
        .iter()
        .find(|t| t.role_label == "Harmony_Guitar")
        .unwrap()
        .notes
        .len();
    let bass_notes = &arr
        .tracks
        .iter()
        .find(|t| t.role_label == "Bass")
        .unwrap()
        .notes;
    assert_eq!(bass_notes.len(), 3);

    let leap_oct = i16::from(bass_notes[1].pitch) - i16::from(bass_notes[0].pitch);
    let leap_fifth = i16::from(bass_notes[2].pitch) - i16::from(bass_notes[1].pitch);

    // Measure f32 -> f64 recipe hash divergence baseline
    let mut r_json = bp.generation_recipe.clone();
    r_json.groove_fidelity = 0.90_f64;
    let mut r_param = bp.generation_recipe;
    r_param.groove_fidelity = f64::from(0.90_f32);
    let hash_matches = r_json.deterministic_hash().unwrap() == r_param.deterministic_hash().unwrap();
    assert!(hash_matches, "f32 and f64 recipe values must quantize identically");

    assert_eq!(gtr_notes, 8, "8 sequential pluck events must yield 8 notes");
    assert_eq!(
        (leap_oct, leap_fifth),
        (12, 7),
        "bass must track exact +12 and +7 semitone leaps"
    );

    eprintln!(
        "[rust-bench] guitar_arp_notes={gtr_notes}/8 bass_leaps=({leap_oct}, {leap_fifth}) f32_f64_hash_match={hash_matches}"
    );
    assert!(!arr.timeline_events.is_empty());
}

#[test]
fn satb_l1_voice_leading_keeps_chord_voicings_compact() {
    let mut keys_events = Vec::new();
    for bar in 1..=4u32 {
        keys_events.push(RhythmicEvent {
            bar,
            beat_pos: 1.0,
            tick_in_bar: 0,
            subdivision_hint: SubdivisionKind::Sixteenth,
            microtiming_ratio: 0.0,
            duration_beats: 3.5,
            velocity: 96,
            accent_weight: 0.9,
            voice_index: 0,
            pitch_bend_cents: 0,
            confidence: 0.95,
            contour_step: None,
            pitch_register_norm: Some(0.5),
            poly_group_id: None,
        });
    }

    let mut per_stem = BTreeMap::new();
    per_stem.insert("keys_1".to_string(), 0.78);
    let mut bp = base_arp_blueprint(Vec::new(), Vec::new());
    bp.stems = vec![Stem {
        id: "keys_1".to_string(),
        role: StemRole::HarmonyKeys,
        domain: StemDomain::Tonal,
        overall_energy: 0.78,
        energy_tier: EnergyTier::High,
        peak_section_id: "verse_1".to_string(),
        register_midi_low: 48,
        register_midi_high: 79,
        robust_register_low: 48,
        robust_register_high: 79,
        swing_ratio: 0.5,
        events: keys_events,
    }];
    bp.sections[0].per_stem_energy = per_stem;
    bp.generation_recipe.target_track_count = 1;

    let arr = compile_arrangement(&bp, &[]).expect("compile keys");
    let keys_tr = arr
        .tracks
        .iter()
        .find(|t| t.role_label == "Harmony_Keys")
        .expect("Harmony_Keys track");

    // Group emitted notes by start tick and inspect sorted SATB voices across bars.
    let mut by_tick: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    for n in &keys_tr.notes {
        by_tick.entry(n.start_tick).or_default().push(n.pitch);
    }
    let mut voicings: Vec<Vec<u8>> = by_tick.into_values().collect();
    for v in &mut voicings {
        v.sort_unstable();
    }
    assert_eq!(voicings.len(), 4);
    for pair in voicings.windows(2) {
        let max_step = pair[1]
            .iter()
            .map(|&b| {
                pair[0]
                    .iter()
                    .map(|&a| i16::from(a).abs_diff(i16::from(b)))
                    .min()
                    .unwrap_or(99)
            })
            .max()
            .unwrap_or(0);
        assert!(
            max_step <= 4,
            "SATB L1 voice leading should move voices compactly (<=4 st), got {:?} -> {:?} (max_step={max_step})",
            pair[0],
            pair[1]
        );
    }
}

#[test]
fn pitch_bend_emission_and_center_reset_on_lead_events() {
    let lead_events = vec![
        RhythmicEvent {
            bar: 1,
            beat_pos: 1.0,
            tick_in_bar: 0,
            subdivision_hint: SubdivisionKind::Sixteenth,
            microtiming_ratio: 0.0,
            duration_beats: 1.0,
            velocity: 100,
            accent_weight: 0.9,
            voice_index: 0,
            pitch_bend_cents: -45,
            confidence: 0.95,
            contour_step: Some(0),
            pitch_register_norm: Some(0.5),
            poly_group_id: Some(0),
        },
        RhythmicEvent {
            bar: 1,
            beat_pos: 2.0,
            tick_in_bar: 960,
            subdivision_hint: SubdivisionKind::Sixteenth,
            microtiming_ratio: 0.0,
            duration_beats: 1.0,
            velocity: 96,
            accent_weight: 0.6,
            voice_index: 0,
            pitch_bend_cents: 0,
            confidence: 0.95,
            contour_step: Some(2),
            pitch_register_norm: Some(0.6),
            poly_group_id: Some(1),
        },
    ];

    let mut per_stem = BTreeMap::new();
    per_stem.insert("lead_1".to_string(), 0.85);
    let mut bp = base_arp_blueprint(Vec::new(), Vec::new());
    bp.stems = vec![Stem {
        id: "lead_1".to_string(),
        role: StemRole::LeadMelody,
        domain: StemDomain::Tonal,
        overall_energy: 0.85,
        energy_tier: EnergyTier::High,
        peak_section_id: "verse_1".to_string(),
        register_midi_low: 60,
        register_midi_high: 84,
        robust_register_low: 60,
        robust_register_high: 84,
        swing_ratio: 0.5,
        events: lead_events,
    }];
    bp.sections[0].per_stem_energy = per_stem;
    bp.generation_recipe.target_track_count = 1;

    let arr = compile_arrangement(&bp, &[]).expect("compile lead");
    let lead_tr = arr
        .tracks
        .iter()
        .find(|t| t.role_label == "Lead_Melody")
        .expect("Lead_Melody track");

    assert!(
        lead_tr
            .pitch_bends
            .iter()
            .any(|pb| (6250..=6450).contains(&pb.value)),
        "expected -45 cents pitch bend near 6349, got {:?}",
        lead_tr.pitch_bends
    );
    assert_eq!(
        lead_tr.pitch_bends.last().map(|pb| pb.value),
        Some(8192),
        "pitch bend must reset back to center 8192 after bent note"
    );
    assert!(arr.timeline_events.iter().any(|ev| matches!(
        ev.kind,
        groove_synth::MidiEventKind::PitchBend { value } if value < 8192
    )));
}

fn make_test_dir(
    id: &str,
    section_id: &str,
    articulation: Option<ArticulationMark>,
    dynamic_contour: Option<DynamicContour>,
) -> ScoreDirection {
    ScoreDirection {
        id: id.to_string(),
        target: DirectionTarget::TonalSection,
        scope: DirectionScope::Section {
            section_id: section_id.to_string(),
        },
        enabled: true,
        articulation,
        dynamic_level: None,
        dynamic_contour,
        sustain_pedal: None,
        timing_feel: None,
        metric_feel: None,
        octave_shift: None,
        voicing: None,
        presence: None,
        simplice: None,
    }
}

#[test]
fn expression_cc11_curve_and_bpm_scaled_portamento_cc5() {
    let guitar_events: Vec<RhythmicEvent> = (1..=2u32)
        .map(|bar| make_test_ev(bar, 1.0, 3.5, 95, 0.85, Some(0), Some(0.5), Some(bar)))
        .collect();

    let mut per_sec_1 = BTreeMap::new();
    per_sec_1.insert("guitar_1".to_string(), 0.72);
    let per_sec_2 = per_sec_1.clone();

    let mut bp = base_arp_blueprint(guitar_events, Vec::new());
    bp.stems.retain(|s| s.id == "guitar_1");
    bp.source_meta.duration_sec = 4.266_667;
    bp.source_meta.median_bpm = 90.0;
    bp.tempo_map = vec![
        TempoPoint { bar: 1, beat: 1.0, time_sec: 0.0, bpm: 90.0, time_sig: [4, 4] },
        TempoPoint { bar: 2, beat: 1.0, time_sec: 2.666_667, bpm: 150.0, time_sig: [4, 4] },
    ];
    bp.sections = vec![
        Section {
            id: "sec_slow".to_string(),
            label: SectionLabel::Verse,
            start_bar: 1,
            end_bar: 2,
            energy_score: 0.65,
            energy_tier: EnergyTier::Mid,
            per_stem_energy: per_sec_1,
        },
        Section {
            id: "sec_fast".to_string(),
            label: SectionLabel::Chorus,
            start_bar: 2,
            end_bar: 3,
            energy_score: 0.85,
            energy_tier: EnergyTier::High,
            per_stem_energy: per_sec_2,
        },
    ];
    bp.harmonic_grid.truncate(2);
    bp.generation_recipe.tempo_mode = TempoMode::SourceTempoMap;
    bp.generation_recipe.target_track_count = 1;
    bp.generation_recipe.directions = vec![
        make_test_dir("dir_slow", "sec_slow", Some(ArticulationMark::Portamento), Some(DynamicContour::Crescendo)),
        make_test_dir("dir_fast", "sec_fast", Some(ArticulationMark::Portamento), None),
    ];

    let arr = compile_arrangement(&bp, &[]).expect("compile multi-tempo");
    let gtr = arr.tracks.iter().find(|t| t.role_label == "Harmony_Guitar").expect("guitar track");

    let cc5_vals: Vec<(u64, u8)> = gtr.control_changes.iter().filter(|c| c.cc == 5).map(|c| (c.tick, c.value)).collect();
    assert_eq!(cc5_vals.len(), 2, "expected CC 5 portamento time in both sections, got {cc5_vals:?}");
    assert!(
        cc5_vals[0].1 > cc5_vals[1].1 && cc5_vals[0].1 == 45 && cc5_vals[1].1 == 27,
        "CC 5 should scale inversely with BPM (90 BPM -> 45, 150 BPM -> 27), got {cc5_vals:?}"
    );

    let cc11_vals: Vec<u8> = gtr.control_changes.iter().filter(|c| c.cc == 11).map(|c| c.value).collect();
    assert!(
        cc11_vals.len() >= 8 && cc11_vals.first().copied() == Some(48),
        "expected multi-step crescendo CC 11 starting around 48, got {cc11_vals:?}"
    );
    assert_eq!(cc11_vals.last().copied(), Some(127), "expected final CC 11 = 127 reset after crescendo");
}

#[test]
fn source_tempo_curve_roundtrips_and_slash_chord_bass_degree_guides_root() {
    let bass_events = vec![
        make_test_ev(1, 1.0, 1.0, 112, 0.95, Some(0), Some(0.25), Some(0)),
        make_test_ev(2, 1.0, 1.0, 112, 0.95, Some(0), Some(0.25), Some(1)),
    ];

    let mut per_sec = BTreeMap::new();
    per_sec.insert("bass_1".to_string(), 0.85);
    let mut bp = base_arp_blueprint(Vec::new(), bass_events);
    bp.stems.retain(|s| s.id == "bass_1");
    bp.source_meta.duration_sec = 4.0;
    bp.source_meta.median_bpm = 90.0;
    bp.tempo_map = vec![
        TempoPoint { bar: 1, beat: 1.0, time_sec: 0.0, bpm: 90.0, time_sig: [4, 4] },
        TempoPoint { bar: 2, beat: 1.0, time_sec: 2.666_667, bpm: 180.0, time_sig: [4, 4] },
    ];
    bp.sections = vec![Section {
        id: "verse_1".to_string(),
        label: SectionLabel::Verse,
        start_bar: 1,
        end_bar: 3,
        energy_score: 0.80,
        energy_tier: EnergyTier::High,
        per_stem_energy: per_sec,
    }];
    // Bar 1: C/E slash chord (degree 1, bass_degree 3 -> E = pc 4)
    bp.harmonic_grid = vec![
        ChordEvent {
            bar: 1, beat: 1.0, duration_beats: 4.0, degree: 1, accidental: 0,
            quality: ChordQuality::Maj, bass_degree: Some(3), bass_accidental: 0,
            confidence: 0.95, tension: 0.2,
        },
        ChordEvent {
            bar: 2, beat: 1.0, duration_beats: 4.0, degree: 4, accidental: 0,
            quality: ChordQuality::Maj, bass_degree: None, bass_accidental: 0,
            confidence: 0.95, tension: 0.3,
        },
    ];
    bp.generation_recipe.tempo_mode = TempoMode::SourceTempoMap;
    bp.generation_recipe.target_track_count = 1;

    let arr = compile_arrangement(&bp, &[]).expect("compile slash + tempo curve");
    assert!((arr.source_tick_at_sec(2.666_667) - 3840.0).abs() < 2.0);
    assert!((arr.source_sec_at_tick(3840.0) - 2.666_667).abs() < 0.002);
    assert!((arr.source_tick_at_sec(4.0) - 7680.0).abs() < 2.0);
    assert!((arr.source_sec_at_tick(7680.0) - 4.0).abs() < 0.002);

    let bass_tr = arr.tracks.iter().find(|t| t.role_label == "Bass").expect("Bass track");
    assert_eq!(
        bass_tr.notes[0].pitch % 12,
        4,
        "accented downbeat under C/E slash chord must play E (pc 4), got midi {}",
        bass_tr.notes[0].pitch
    );
}
