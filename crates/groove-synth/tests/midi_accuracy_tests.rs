use std::collections::BTreeMap;

use groove_ir::{
    ArticulationMark, ChordEvent, ChordQuality, DirectionScope, DirectionTarget, DisciplineMode,
    DrumLayout, DynamicContour, EnergyTier, GenerationRecipe, PitchClass, PrngAlgo, RhythmicEvent,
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
        instrument_tag: None,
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
        instrument_tag: None,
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
            discipline_mode: DisciplineMode::Conservatory,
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
        instrument_tag: None,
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
        instrument_tag: None,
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

#[test]
fn drum_hihat_chokes_open_before_closed_and_suppresses_poly_bends() {
    let open_ev = make_test_ev(1, 1.0, 2.0, 108, 0.9, None, None, Some(0));
    let closed_ev = make_test_ev(1, 2.0, 0.25, 96, 0.7, None, None, Some(1));
    let mut chord_ev1 = make_test_ev(1, 1.0, 1.0, 90, 0.8, Some(0), Some(0.4), Some(0));
    chord_ev1.pitch_bend_cents = 33;
    chord_ev1.voice_index = 0;
    let mut chord_ev2 = make_test_ev(1, 1.0, 1.0, 90, 0.8, Some(4), Some(0.6), Some(0));
    chord_ev2.pitch_bend_cents = -28;
    chord_ev2.voice_index = 1;

    let mut per_sec = BTreeMap::new();
    per_sec.insert("open_hh_1".to_string(), 0.75);
    per_sec.insert("closed_hh_1".to_string(), 0.70);
    per_sec.insert("guitar_1".to_string(), 0.72);
    let mut bp = base_arp_blueprint(vec![chord_ev1, chord_ev2], Vec::new());
    bp.sections[0].per_stem_energy = per_sec;
    bp.stems.retain(|s| s.id == "guitar_1");
    bp.stems.push(Stem {
        id: "open_hh_1".to_string(),
        role: StemRole::DrumOpenHh,
        domain: StemDomain::Percussive,
        overall_energy: 0.75,
        energy_tier: EnergyTier::High,
        peak_section_id: "verse_1".to_string(),
        register_midi_low: 46,
        register_midi_high: 46,
        robust_register_low: 46,
        robust_register_high: 46,
        swing_ratio: 0.5,
        instrument_tag: None,
        events: vec![open_ev],
    });
    bp.stems.push(Stem {
        id: "closed_hh_1".to_string(),
        role: StemRole::DrumClosedHh,
        domain: StemDomain::Percussive,
        overall_energy: 0.70,
        energy_tier: EnergyTier::High,
        peak_section_id: "verse_1".to_string(),
        register_midi_low: 42,
        register_midi_high: 42,
        robust_register_low: 42,
        robust_register_high: 42,
        swing_ratio: 0.5,
        instrument_tag: None,
        events: vec![closed_ev],
    });
    bp.generation_recipe.drum_layout = DrumLayout::ConsolidatedGm;
    bp.generation_recipe.target_track_count = 4;

    let arr = compile_arrangement(&bp, &[]).expect("compile choke + poly bend");
    let drums = arr.tracks.iter().find(|t| t.is_drum).expect("drum track");
    let open_note = drums.notes.iter().find(|n| n.pitch == 46).expect("open hh note");
    let closed_note = drums.notes.iter().find(|n| n.pitch == 42).expect("closed hh note");
    assert!(
        open_note.end_tick < closed_note.start_tick,
        "open hh (end {}) must choke before closed hh (start {})",
        open_note.end_tick,
        closed_note.start_tick
    );

    let gtr = arr
        .tracks
        .iter()
        .find(|t| t.role_label == "Harmony_Guitar")
        .expect("guitar track");
    let non_center_bends = gtr.pitch_bends.iter().filter(|pb| pb.value != 8192).count();
    assert_eq!(
        non_center_bends, 0,
        "concurrent chord notes must suppress non-center MIDI pitch bends"
    );
}

#[test]
fn grid_snap_preserves_62_percent_swing_and_real_triplets_while_cleaning_slop() {
    let mut gtr_events = vec![
        make_test_ev(1, 1.0, 0.45, 95, 0.90, Some(0), Some(0.5), Some(1)),
        make_test_ev(1, 1.62, 0.35, 85, 0.45, Some(2), Some(0.5), Some(2)),
        make_test_ev(1, 2.0, 0.45, 95, 0.85, Some(0), Some(0.5), Some(3)),
        make_test_ev(1, 2.62, 0.35, 85, 0.45, Some(2), Some(0.5), Some(4)),
        // Honest 8th-note triplet on beat 3 (beat_pos 3.0, 3.333, 3.667)
        make_test_ev(1, 3.0, 0.30, 92, 0.80, Some(0), Some(0.5), Some(5)),
        make_test_ev(1, 3.333, 0.30, 82, 0.40, Some(2), Some(0.5), Some(6)),
        make_test_ev(1, 3.667, 0.30, 82, 0.40, Some(2), Some(0.5), Some(7)),
        // Rushed/sloppy beat 4: sluggish 4.11 + rushed 4.29
        make_test_ev(1, 4.11, 0.18, 86, 0.70, Some(0), Some(0.5), Some(8)),
        make_test_ev(1, 4.29, 0.22, 86, 0.40, Some(2), Some(0.5), Some(9)),
    ];
    for ev in &mut gtr_events {
        ev.microtiming_ratio = 0.0;
    }

    let mut bp = base_arp_blueprint(gtr_events, vec![]);
    bp.generation_recipe.groove_fidelity = 0.90;
    bp.generation_recipe.discipline_mode = DisciplineMode::Conservatory;
    let arr = compile_arrangement(&bp, &[]).expect("compile swing+triplet+slop");
    let gtr = arr
        .tracks
        .iter()
        .find(|t| t.role_label == "Harmony_Guitar")
        .expect("guitar");
    let starts: Vec<u64> = gtr.notes.iter().map(|n| n.start_tick).collect();
    assert_eq!(starts.len(), 9, "all 9 plucked events must survive");

    assert!(
        (560..=620).contains(&starts[1]) && (1520..=1580).contains(&starts[3]),
        "62% swing upbeats must preserve ~0.62 timing (595 / 1555 ticks), got {starts:?}"
    );
    assert!(
        starts[4].abs_diff(1920) <= 18
            && starts[5].abs_diff(2240) <= 22
            && starts[6].abs_diff(2560) <= 22,
        "honest 3-note triplet run must remain on triplet grid (1920/2240/2560), got {starts:?}"
    );
    assert!(
        starts[7].abs_diff(2880) <= 25 && starts[8].abs_diff(3120) <= 28,
        "sloppy 4.11 & 4.29 must snap tightly toward 4.00 (2880) & 4.25 (3120), got {starts:?}"
    );
}

#[test]
fn grid_snap_ensemble_bias_correction_and_kick_bass_pocket_lock() {
    let kick_events = vec![
        make_test_ev(1, 1.04, 0.45, 112, 0.95, None, None, None),
        make_test_ev(1, 3.04, 0.45, 108, 0.90, None, None, None),
    ];
    let snare_events = vec![
        make_test_ev(1, 2.04, 0.45, 106, 0.85, None, None, None),
        make_test_ev(1, 4.04, 0.45, 106, 0.85, None, None, None),
    ];
    let bass_events = vec![
        make_test_ev(1, 1.01, 0.85, 104, 0.90, Some(0), Some(0.25), Some(1)),
        make_test_ev(1, 2.07, 0.85, 98, 0.80, Some(0), Some(0.25), Some(2)),
        make_test_ev(1, 3.01, 0.85, 102, 0.85, Some(0), Some(0.25), Some(3)),
        make_test_ev(1, 4.07, 0.85, 98, 0.80, Some(0), Some(0.25), Some(4)),
    ];

    let mut bp = base_arp_blueprint(vec![], bass_events);
    bp.sections[0].per_stem_energy.insert("kick_1".into(), 0.9);
    bp.sections[0].per_stem_energy.insert("snare_1".into(), 0.85);
    bp.stems.retain(|s| s.id == "bass_1");
    bp.stems.push(Stem {
        id: "kick_1".into(),
        role: StemRole::DrumKick,
        domain: StemDomain::Percussive,
        overall_energy: 0.9,
        energy_tier: EnergyTier::High,
        peak_section_id: "verse_1".into(),
        register_midi_low: 36,
        register_midi_high: 36,
        robust_register_low: 36,
        robust_register_high: 36,
        swing_ratio: 0.5,
        instrument_tag: None,
        events: kick_events,
    });
    bp.stems.push(Stem {
        id: "snare_1".into(),
        role: StemRole::DrumSnare,
        domain: StemDomain::Percussive,
        overall_energy: 0.85,
        energy_tier: EnergyTier::High,
        peak_section_id: "verse_1".into(),
        register_midi_low: 38,
        register_midi_high: 38,
        robust_register_low: 38,
        robust_register_high: 38,
        swing_ratio: 0.5,
        instrument_tag: None,
        events: snare_events,
    });
    bp.generation_recipe.groove_fidelity = 0.85;
    bp.generation_recipe.target_track_count = 4;
    bp.generation_recipe.discipline_mode = DisciplineMode::Conservatory;

    let arr_cons = compile_arrangement(&bp, &[]).expect("conservatory pocket lock");
    let drums_c = arr_cons.tracks.iter().find(|t| t.is_drum).expect("drums");
    let bass_c = arr_cons.tracks.iter().find(|t| t.role_label == "Bass").expect("bass");
    let mut drum_anchors: Vec<u64> = drums_c.notes.iter().map(|n| n.start_tick).collect();
    drum_anchors.sort_unstable();

    assert!(
        drum_anchors[0] <= 18,
        "global ensemble +0.04 beat bias should pull downbeat kick near 0, got {}",
        drum_anchors[0]
    );
    for (bn, dn) in bass_c.notes.iter().zip(drum_anchors.iter()) {
        assert!(
            bn.start_tick.abs_diff(*dn) <= 20,
            "bass note ({}) must pocket-lock to kick/snare anchor ({dn})",
            bn.start_tick
        );
    }

    bp.generation_recipe.groove_fidelity = 1.0;
    bp.generation_recipe.discipline_mode = DisciplineMode::TotalPaskovich;
    let arr_total = compile_arrangement(&bp, &[]).expect("total paskovich raw");
    let drums_t = arr_total.tracks.iter().find(|t| t.is_drum).expect("drums raw");
    assert!(drums_t.notes[0].start_tick >= 30);
    assert_ne!(arr_cons.content_hash(), arr_total.content_hash());
}

#[test]
fn grid_snap_tempo_adaptive_bounds_75bpm_vs_174bpm() {
    let make_bp = |bpm: f64| {
        let mut gtr = vec![
            make_test_ev(1, 1.0, 0.8, 95, 0.90, Some(0), Some(0.5), Some(1)),
            make_test_ev(1, 2.06, 0.45, 86, 0.45, Some(2), Some(0.5), Some(2)),
            make_test_ev(1, 3.0, 0.8, 95, 0.85, Some(0), Some(0.5), Some(3)),
            make_test_ev(1, 4.0, 0.8, 95, 0.85, Some(0), Some(0.5), Some(4)),
        ];
        for e in &mut gtr {
            e.microtiming_ratio = 0.0;
        }
        let mut bp = base_arp_blueprint(gtr, vec![]);
        bp.source_meta.median_bpm = bpm;
        bp.tempo_map[0].bpm = bpm;
        bp.generation_recipe.target_bpm = bpm;
        bp.generation_recipe.groove_fidelity = 0.88;
        bp.generation_recipe.discipline_mode = DisciplineMode::Conservatory;
        bp
    };

    let arr_slow = compile_arrangement(&make_bp(75.0), &[]).expect("75 BPM");
    let arr_fast = compile_arrangement(&make_bp(174.0), &[]).expect("174 BPM");
    let dev_slow = arr_slow
        .tracks
        .iter()
        .find(|t| t.role_label == "Harmony_Guitar")
        .unwrap()
        .notes[1]
        .start_tick
        .abs_diff(960);
    let dev_fast = arr_fast
        .tracks
        .iter()
        .find(|t| t.role_label == "Harmony_Guitar")
        .unwrap()
        .notes[1]
        .start_tick
        .abs_diff(960);
    assert!(
        dev_slow < dev_fast && dev_slow <= 15,
        "at 75 BPM, +0.06 beat (~48ms) must tighten harder than at 174 BPM (~20.7ms): slow={dev_slow} vs fast={dev_fast}"
    );
}

#[test]
fn grid_snap_merges_drum_flams_and_preserves_guitar_strum_spread() {
    let mut ghost_kick = make_test_ev(1, 1.042, 0.25, 48, 0.35, None, None, None);
    ghost_kick.confidence = 0.55;
    let kick_events = vec![make_test_ev(1, 1.0, 0.5, 114, 0.95, None, None, None), ghost_kick];

    let strum_events = vec![
        make_test_ev(1, 1.0, 1.5, 92, 0.85, None, Some(0.25), Some(77)),
        make_test_ev(1, 1.025, 1.5, 88, 0.65, None, Some(0.50), Some(77)),
        make_test_ev(1, 1.050, 1.5, 90, 0.65, None, Some(0.75), Some(77)),
    ];

    let mut bp = base_arp_blueprint(strum_events, vec![]);
    bp.sections[0].per_stem_energy.insert("kick_1".into(), 0.9);
    bp.stems.retain(|s| s.id == "guitar_1");
    bp.stems.push(Stem {
        id: "kick_1".into(),
        role: StemRole::DrumKick,
        domain: StemDomain::Percussive,
        overall_energy: 0.9,
        energy_tier: EnergyTier::High,
        peak_section_id: "verse_1".into(),
        register_midi_low: 36,
        register_midi_high: 36,
        robust_register_low: 36,
        robust_register_high: 36,
        swing_ratio: 0.5,
        instrument_tag: None,
        events: kick_events,
    });
    bp.generation_recipe.target_track_count = 4;
    bp.generation_recipe.discipline_mode = DisciplineMode::Conservatory;

    let arr_c = compile_arrangement(&bp, &[]).expect("conservatory flam + strum");
    let kick_c = &arr_c.tracks.iter().find(|t| t.is_drum).unwrap().notes;
    assert_eq!(kick_c.len(), 1, "sub-32ms drum flam must merge into strongest trigger");
    assert!(kick_c[0].velocity >= 110, "kept primary hit must preserve strong velocity");

    let gtr_c = &arr_c
        .tracks
        .iter()
        .find(|t| t.role_label == "Harmony_Guitar")
        .unwrap()
        .notes;
    assert_eq!(gtr_c.len(), 3);
    assert!(
        gtr_c[0].start_tick < gtr_c[1].start_tick && gtr_c[1].start_tick < gtr_c[2].start_tick,
        "guitar poly_group_id strum spread must remain ordered and non-flattened: {gtr_c:?}"
    );
    assert!(gtr_c[2].start_tick.saturating_sub(gtr_c[0].start_tick) <= 60);

    bp.generation_recipe.discipline_mode = DisciplineMode::TotalPaskovich;
    let arr_t = compile_arrangement(&bp, &[]).expect("total flam");
    assert_eq!(arr_t.tracks.iter().find(|t| t.is_drum).unwrap().notes.len(), 2);
}

fn build_jazz_drift_test_blueprint(mode: DisciplineMode) -> SongBlueprint {
    let mut keys_ev = make_test_ev(1, 1.0, 3.8, 92, 0.85, None, Some(0.05), Some(1));
    keys_ev.pitch_bend_cents = 40;
    let mut lead_events = vec![
        make_test_ev(1, 1.0, 1.5, 96, 0.90, Some(0), Some(0.55), None),
        make_test_ev(2, 1.0, 1.0, 96, 0.80, Some(2), Some(0.60), None),
        make_test_ev(3, 1.0, 1.0, 94, 0.70, Some(1), Some(0.60), None),
        make_test_ev(3, 1.25, 0.5, 90, 0.50, Some(-1), Some(0.58), None),
        make_test_ev(4, 1.0, 0.30, 90, 0.60, Some(0), Some(0.55), None),
    ];
    lead_events[0].pitch_bend_cents = -45; // intentional 1.5 beat bend (survives)
    lead_events[1].pitch_bend_cents = 150; // extreme spike (muted)
    lead_events[2].pitch_bend_cents = 75;  // whip +75c followed closely by -75c
    lead_events[3].pitch_bend_cents = -75;
    lead_events[4].pitch_bend_cents = 22;  // deadzone < 35c (muted)

    let bass_events = vec![make_test_ev(1, 1.0, 3.8, 108, 0.95, Some(0), Some(0.25), None)];
    let mut bp = base_arp_blueprint(vec![keys_ev], bass_events);
    bp.stems[1].id = "keys_1".into();
    bp.stems[1].role = StemRole::HarmonyKeys;
    bp.stems[1].register_midi_low = 36;
    bp.stems[1].register_midi_high = 64;
    bp.stems[1].robust_register_low = 36;
    bp.stems[1].robust_register_high = 64;
    bp.stems.push(Stem {
        id: "lead_1".into(),
        role: StemRole::LeadMelody,
        domain: StemDomain::Tonal,
        overall_energy: 0.85,
        energy_tier: EnergyTier::High,
        peak_section_id: "verse_1".into(),
        register_midi_low: 60,
        register_midi_high: 76,
        robust_register_low: 60,
        robust_register_high: 76,
        swing_ratio: 0.5,
        instrument_tag: None,
        events: lead_events,
    });
    bp.sections[0].per_stem_energy.clear();
    bp.sections[0].per_stem_energy.insert("bass_1".into(), 0.85);
    bp.sections[0].per_stem_energy.insert("keys_1".into(), 0.78);
    bp.sections[0].per_stem_energy.insert("lead_1".into(), 0.85);
    for ch in &mut bp.harmonic_grid {
        ch.quality = ChordQuality::Min7;
        ch.tension = 0.82;
    }
    bp.generation_recipe.harmonic_divergence = 0.80;
    bp.generation_recipe.melodic_mutation = 0.70;
    bp.generation_recipe.target_track_count = 4;
    bp.generation_recipe.discipline_mode = mode;
    bp
}

#[test]
fn conservatory_mode_eliminates_jazz_drift_cross_track_clashes_and_glitches() {
    let arr_cons =
        compile_arrangement(&build_jazz_drift_test_blueprint(DisciplineMode::Conservatory), &[])
            .expect("compile conservatory");
    let arr_total = compile_arrangement(
        &build_jazz_drift_test_blueprint(DisciplineMode::TotalPaskovich),
        &[],
    )
    .expect("compile total");

    assert_ne!(arr_cons.content_hash(), arr_total.content_hash());

    let bass = arr_cons.tracks.iter().find(|t| t.role_label == "Bass").unwrap();
    let keys = arr_cons
        .tracks
        .iter()
        .find(|t| t.role_label == "Harmony_Keys")
        .unwrap();
    let lead = arr_cons
        .tracks
        .iter()
        .find(|t| t.role_label == "Lead_Melody")
        .unwrap();

    for hn in &keys.notes {
        for bn in &bass.notes {
            if hn.start_tick < bn.end_tick && hn.end_tick > bn.start_tick {
                assert!(
                    hn.pitch > bn.pitch,
                    "conservatory harmony pitch {} must clear bass {}",
                    hn.pitch,
                    bn.pitch
                );
            }
        }
    }
    for ln in &lead.notes {
        if ln.end_tick.saturating_sub(ln.start_tick) >= 240 {
            for hn in &keys.notes {
                if hn.start_tick < ln.end_tick && hn.end_tick > ln.start_tick {
                    assert!(
                        !matches!(hn.pitch.abs_diff(ln.pitch) % 12, 1 | 11),
                        "sustained lead {} vs harmony {} must avoid semitone rub",
                        ln.pitch,
                        hn.pitch
                    );
                }
            }
        }
    }
    assert!(
        keys.pitch_bends.iter().all(|pb| pb.value == 8192),
        "conservatory must suppress harmony pitch bends"
    );
    assert!(
        lead.pitch_bends.iter().any(|pb| pb.value < 8192),
        "intentional sustained -45c bend must be preserved on Lead"
    );
    assert!(
        lead.pitch_bends.iter().all(|pb| pb.value <= 8192),
        "conservatory must mute >85c spikes and +75c whip bends on Lead: {:?}",
        lead.pitch_bends
    );
}

#[test]
fn compound_6_8_quarter_bpm_matches_wall_clock_and_preserves_negative_bar2_anticipation() {
    let mut bp = build_jazz_drift_test_blueprint(DisciplineMode::TotalPaskovich);
    bp.source_meta.median_bpm = 135.0;
    bp.generation_recipe.target_bpm = 135.0;
    bp.generation_recipe.tempo_mode = TempoMode::SourceTempoMap;
    bp.generation_recipe.groove_fidelity = 1.0;
    bp.tempo_map = vec![TempoPoint {
        bar: 1,
        beat: 1.0,
        time_sec: 0.0,
        bpm: 135.0,
        time_sig: [6, 8],
    }];
    bp.sections[0].start_bar = 1;
    bp.sections[0].end_bar = 3;
    bp.harmonic_grid = vec![
        ChordEvent {
            bar: 1,
            beat: 1.0,
            duration_beats: 6.0,
            degree: 1,
            accidental: 0,
            quality: ChordQuality::Maj,
            bass_degree: None,
            bass_accidental: 0,
            confidence: 0.95,
            tension: 0.15,
        },
        ChordEvent {
            bar: 2,
            beat: 1.0,
            duration_beats: 6.0,
            degree: 4,
            accidental: 0,
            quality: ChordQuality::Maj,
            bass_degree: None,
            bass_accidental: 0,
            confidence: 0.95,
            tension: 0.25,
        },
    ];
    let mut ev1 = make_test_ev(1, 1.0, 1.0, 100, 0.95, None, Some(0.25), None);
    ev1.pitch_register_norm = Some(0.25);
    let mut ant_ev = make_test_ev(2, 1.0, 0.5, 100, 0.95, None, Some(0.25), None);
    ant_ev.tick_in_bar = 0; // clamped in JSON, must still anticipate via negative microtiming_ratio
    ant_ev.microtiming_ratio = -0.08;
    bp.stems.retain(|s| s.id == "bass_1");
    bp.stems[0].events = vec![ev1, ant_ev];
    bp.sections[0].per_stem_energy.clear();
    bp.sections[0].per_stem_energy.insert("bass_1".into(), 0.85);
    bp.generation_recipe.target_track_count = 1;

    let arr = compile_arrangement(&bp, &[]).expect("compile 6/8");
    // In 6/8 at 135 quarter-note BPM (90 dotted-quarter BPM), 1 bar = 2880 ticks = 1.333333 s
    assert!(
        (arr.source_tick_at_sec(4.0 / 3.0) - 2880.0).abs() < 2.0,
        "expected bar 2 at 1.3333s -> 2880 ticks, got {}",
        arr.source_tick_at_sec(4.0 / 3.0)
    );
    let bass = arr.tracks.iter().find(|t| t.role_label == "Bass").expect("bass track");
    assert_eq!(bass.notes.len(), 2);
    assert_eq!(bass.notes[0].start_tick, 0);
    // 2880 - 0.08 * 480 = 2842 ticks (strictly before bar 2 downbeat!)
    assert!(
        bass.notes[1].start_tick < 2880 && bass.notes[1].start_tick >= 2838,
        "expected preserved negative bar-2 anticipation before 2880 ticks, got {}",
        bass.notes[1].start_tick
    );
}

#[test]
fn triplet_fills_in_drums_do_not_corrupt_straight_swing_ratio() {
    let mut bp = build_jazz_drift_test_blueprint(DisciplineMode::Conservatory);
    bp.stems[0].events = vec![
        make_test_ev(1, 1.0, 0.5, 110, 0.95, None, Some(0.0), None),
        make_test_ev(1, 1.3333, 0.33, 92, 0.92, None, Some(0.0), None),
        make_test_ev(1, 1.6667, 0.33, 95, 0.92, None, Some(0.0), None),
        make_test_ev(1, 2.0, 0.5, 110, 0.95, None, Some(0.0), None),
        make_test_ev(1, 2.3333, 0.33, 92, 0.92, None, Some(0.0), None),
        make_test_ev(1, 2.6667, 0.33, 95, 0.92, None, Some(0.0), None),
    ];
    bp.stems[0].role = StemRole::DrumClosedHh;
    bp.stems[0].domain = StemDomain::Percussive;
    bp.stems[0].swing_ratio = 0.667;
    let ratio = groove_synth::grid_snap::infer_song_swing_ratio(&bp);
    assert!(
        (ratio - 0.50).abs() < 1e-6,
        "triplet fills must not masquerade as heavy eighth swing, got {ratio}"
    );
}

#[test]
fn conservatory_vocal_asymmetric_latency_bias_pulls_late_vocals_back_onto_beat() {
    let mut bp = build_jazz_drift_test_blueprint(DisciplineMode::Conservatory);
    bp.source_meta.median_bpm = 120.0;
    bp.generation_recipe.target_bpm = 120.0;
    bp.tempo_map = vec![TempoPoint {
        bar: 1,
        beat: 1.0,
        time_sec: 0.0,
        bpm: 120.0,
        time_sig: [4, 4],
    }];
    // Simulate uniformly +75ms (+0.15 beats at 120 BPM) delayed lead vocal downbeat entries
    let late_vocals: Vec<RhythmicEvent> = (1_u32..=4)
        .map(|b| {
            let mut ev = make_test_ev(1, f64::from(b) + 0.15, 0.75, 96, 0.90, None, Some(0.45), None);
            ev.microtiming_ratio = 0.0;
            ev.tick_in_bar = (b - 1) * 960 + 144;
            ev
        })
        .collect();
    bp.stems.retain(|s| s.id == "lead_1");
    bp.stems[0].role = StemRole::VocalMelody;
    bp.stems[0].events = late_vocals;
    bp.sections[0].per_stem_energy.clear();
    bp.sections[0].per_stem_energy.insert("lead_1".into(), 0.90);
    bp.generation_recipe.target_track_count = 1;

    let bias = groove_synth::grid_snap::estimate_stem_downbeat_bias_beats(&bp.stems[0]);
    assert!(
        (bias - 0.15).abs() <= 0.02,
        "expected asymmetric vocal bias ~+0.15 beats, got {bias}"
    );

    let arr = compile_arrangement(&bp, &[]).expect("compile late vocals");
    let voc_tr = arr
        .tracks
        .iter()
        .find(|t| t.role_label == "Vocal_Melody" || t.role_label == "Lead_Melody")
        .expect("vocal track");
    assert_eq!(voc_tr.notes.len(), 4);
    for (idx, n) in voc_tr.notes.iter().enumerate() {
        let expected_beat_tick = (idx as u64) * 960;
        let diff = n.start_tick.abs_diff(expected_beat_tick);
        assert!(
            diff <= 25,
            "conservatory vocal note {idx} must pull onto beat tick {expected_beat_tick}, got {}",
            n.start_tick
        );
    }
}

#[test]
fn grid_snap_eliminates_deadband_inversion_and_widens_non_vocal_bias() {
    let mut bp = build_jazz_drift_test_blueprint(DisciplineMode::Conservatory);
    bp.source_meta.median_bpm = 120.0;
    bp.generation_recipe.target_bpm = 120.0;
    bp.tempo_map = vec![TempoPoint {
        bar: 1,
        beat: 1.0,
        time_sec: 0.0,
        bpm: 120.0,
        time_sig: [4, 4],
    }];
    bp.generation_recipe.groove_fidelity = 0.90;
    bp.generation_recipe.target_track_count = 4;

    // 1. Sub-deadband opposite-sign drift: drums @ -0.015 beats, guitar @ +0.009 beats (|rel| = 0.024 < 0.025)
    let kick_evs: Vec<RhythmicEvent> = [1.0_f64, 2.0, 3.0, 4.0]
        .iter()
        .map(|&b| {
            let mut ev = make_test_ev(1, b, 0.5, 112, 0.95, None, Some(0.0), None);
            ev.microtiming_ratio = -0.015;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                ev.tick_in_bar = ((b - 1.0 - 0.015).max(0.0) * 960.0).round() as u32;
            }
            ev
        })
        .collect();
    let gtr_evs: Vec<RhythmicEvent> = [1_u32, 2, 3, 4]
        .iter()
        .map(|&b| make_test_ev(1, f64::from(b) + 0.009, 0.5, 96, 0.90, Some(0), Some(0.45), Some(b)))
        .collect();
    bp.stems = vec![
        Stem {
            id: "kick_1".into(),
            role: StemRole::DrumKick,
            domain: StemDomain::Percussive,
            overall_energy: 0.9,
            energy_tier: EnergyTier::High,
            peak_section_id: "verse_1".into(),
            register_midi_low: 36,
            register_midi_high: 36,
            robust_register_low: 36,
            robust_register_high: 36,
            swing_ratio: 0.5,
        instrument_tag: None,
            events: kick_evs,
        },
        Stem {
            id: "guitar_1".into(),
            role: StemRole::HarmonyGuitar,
            domain: StemDomain::Tonal,
            overall_energy: 0.85,
            energy_tier: EnergyTier::High,
            peak_section_id: "verse_1".into(),
            register_midi_low: 48,
            register_midi_high: 72,
            robust_register_low: 48,
            robust_register_high: 72,
            swing_ratio: 0.5,
        instrument_tag: None,
            events: gtr_evs,
        },
    ];
    bp.sections[0].per_stem_energy.clear();
    bp.sections[0].per_stem_energy.insert("kick_1".into(), 0.9);
    bp.sections[0].per_stem_energy.insert("guitar_1".into(), 0.85);

    let arr = compile_arrangement(&bp, &[]).expect("deadband removal compile");
    let drums = arr.tracks.iter().find(|t| t.is_drum).unwrap();
    let gtr = arr.tracks.iter().find(|t| t.role_label == "Harmony_Guitar").unwrap();
    assert_eq!(drums.notes.len(), 4);
    assert_eq!(gtr.notes.len(), 4);
    for (dn, gn) in drums.notes.iter().zip(gtr.notes.iter()) {
        assert!(
            dn.start_tick.abs_diff(gn.start_tick) <= 6,
            "drums ({}) and guitar ({}) must converge on grid rather than diverging",
            dn.start_tick,
            gn.start_tick
        );
    }

    // 2. Non-vocal tonal lag +0.13 beats must pull cleanly inside [0.11..0.16] just like vocals
    let late_keys: Vec<RhythmicEvent> = [1.0, 2.0, 3.0, 4.0]
        .iter()
        .map(|&b| make_test_ev(1, b + 0.13, 0.5, 96, 0.90, Some(0), Some(0.5), None))
        .collect();
    let mut keys_stem = bp.stems[1].clone();
    keys_stem.id = "keys_1".into();
    keys_stem.role = StemRole::HarmonyKeys;
    keys_stem.events = late_keys;
    let bias_k = groove_synth::grid_snap::estimate_stem_downbeat_bias_beats(&keys_stem);
    assert!((bias_k - 0.13).abs() <= 0.015, "expected non-vocal bias ~+0.13, got {bias_k}");
}

fn pocket_stem(id: &str, role: StemRole, domain: StemDomain, lo: u8, hi: u8, events: Vec<RhythmicEvent>) -> Stem {
    Stem {
        id: id.into(),
        role,
        domain,
        overall_energy: 0.85,
        energy_tier: EnergyTier::High,
        peak_section_id: "verse_1".into(),
        register_midi_low: lo,
        register_midi_high: hi,
        robust_register_low: lo,
        robust_register_high: hi,
        swing_ratio: 0.5,
        instrument_tag: None,
        events,
    }
}

#[test]
fn rhythm_section_locks_2_and_4_backbeats_with_kick_snare_priority_and_min_tick_chord_head() {
    let mut bp = build_jazz_drift_test_blueprint(DisciplineMode::Conservatory);
    bp.source_meta.median_bpm = 120.0;
    bp.generation_recipe.target_bpm = 120.0;
    bp.tempo_map = vec![TempoPoint { bar: 1, beat: 1.0, time_sec: 0.0, bpm: 120.0, time_sig: [4, 4] }];
    bp.generation_recipe.groove_fidelity = 0.95;
    bp.generation_recipe.target_track_count = 8;

    let kick_evs = [1.0, 3.0].into_iter().flat_map(|b| [1_u32, 2].map(move |bar| (bar, b)))
        .map(|(bar, b)| make_test_ev(bar, b, 0.5, 118, 0.96, None, None, None))
        .collect();
    let snare_evs = vec![
        make_test_ev(1, 2.045, 0.5, 116, 0.95, None, None, None),
        make_test_ev(1, 4.045, 0.5, 116, 0.95, None, None, None),
    ];
    let hh_evs = vec![
        make_test_ev(1, 1.0, 0.25, 85, 0.90, None, None, None),
        make_test_ev(1, 2.0, 0.25, 85, 0.90, None, None, None),
    ];
    let gtr_evs = vec![
        make_test_ev(1, 1.025, 0.75, 92, 0.90, None, Some(0.25), Some(55)),
        make_test_ev(1, 1.0, 0.75, 96, 0.92, None, Some(0.75), Some(55)),
        make_test_ev(1, 2.0, 0.75, 96, 0.92, None, Some(0.50), None),
    ];
    let voc_evs = (1..=4)
        .map(|b| make_test_ev(1, f64::from(b), 0.75, 96, 0.90, None, Some(0.5), None))
        .collect();

    bp.stems = vec![
        pocket_stem("kick_1", StemRole::DrumKick, StemDomain::Percussive, 36, 36, kick_evs),
        pocket_stem("snare_1", StemRole::DrumSnare, StemDomain::Percussive, 38, 38, snare_evs),
        pocket_stem("hh_1", StemRole::DrumClosedHh, StemDomain::Percussive, 42, 42, hh_evs),
        pocket_stem("guitar_1", StemRole::HarmonyGuitar, StemDomain::Tonal, 48, 72, gtr_evs),
        pocket_stem("vocals_1", StemRole::VocalMelody, StemDomain::Tonal, 60, 79, voc_evs),
    ];
    bp.sections[0].per_stem_energy = bp.stems.iter().map(|s| (s.id.clone(), s.overall_energy)).collect();

    let arr = compile_arrangement(&bp, &[]).expect("2&4 pocket + min-tick chord compile");
    let drums = arr.tracks.iter().find(|t| t.is_drum).unwrap();
    let gtr = arr.tracks.iter().find(|t| t.role_label == "Harmony_Guitar").unwrap();
    let voc = arr
        .tracks
        .iter()
        .find(|t| t.role_label == "Vocal_Melody" || t.role_label == "Lead_Melody")
        .unwrap();

    let snare_b2 = drums.notes.iter().find(|n| n.pitch == 38 && n.start_tick > 480 && n.start_tick < 1500).unwrap().start_tick;
    assert!(snare_b2 >= 980, "expected snare beat 2 residual visibly > 980, got {snare_b2}");

    let gtr_b2 = gtr.notes.iter().find(|n| n.start_tick > 480).unwrap().start_tick;
    assert!(
        gtr_b2.abs_diff(snare_b2) < gtr_b2.abs_diff(960),
        "expected rhythm-section guitar b2 ({gtr_b2}) pulled toward snare_b2 ({snare_b2}) over hi-hat (960)"
    );

    let voc_b2 = voc.notes.iter().find(|n| n.start_tick > 480 && n.start_tick < 1500).unwrap().start_tick;
    assert!(
        voc_b2.abs_diff(960) <= 6,
        "expected VocalMelody beat 2 ({voc_b2}) free of hard 2&4 snare pull ({snare_b2})"
    );

    let mut b1_starts: Vec<u64> = gtr.notes.iter().filter(|n| n.start_tick < 200).map(|n| n.start_tick).collect();
    b1_starts.sort_unstable();
    assert_eq!(b1_starts.len(), 2);
    assert!(
        b1_starts[1] > b1_starts[0],
        "expected earliest top-note chord head preserved before delayed bottom voice: {b1_starts:?}"
    );
}

#[test]
fn grid_snap_carries_pushed_downbeats_across_beats_and_bars_and_keeps_low_conf_bass() {
    let mut bp = build_jazz_drift_test_blueprint(DisciplineMode::Conservatory);
    bp.source_meta.median_bpm = 120.0;
    bp.generation_recipe.target_bpm = 120.0;
    bp.generation_recipe.groove_fidelity = 1.0;
    bp.generation_recipe.harmonic_divergence = 0.0;
    bp.generation_recipe.melodic_mutation = 0.0;
    bp.generation_recipe.target_track_count = 4;
    bp.tempo_map = vec![TempoPoint {
        bar: 1,
        beat: 1.0,
        time_sec: 0.0,
        bpm: 120.0,
        time_sig: [4, 4],
    }];
    bp.sections = vec![Section {
        id: "verse_1".into(),
        label: SectionLabel::Verse,
        start_bar: 1,
        end_bar: 3,
        energy_score: 0.85,
        energy_tier: EnergyTier::High,
        per_stem_energy: BTreeMap::new(),
    }];

    // Quarter-note kick + snare anchoring all 4 beats of bars 1 and 2
    let kick_evs: Vec<RhythmicEvent> = [1, 2]
        .into_iter()
        .flat_map(|bar| [1.0, 2.0, 3.0, 4.0].map(move |b| make_test_ev(bar, b, 0.4, 110, 0.95, None, None, None)))
        .collect();
    // Pushed hit at 1.87 (bar 1 beat 1.87) and late-bar pushed downbeat at 4.88 (bar 1 beat 4.88 -> bar 2 beat 1.0)
    // Plus a short 0.20-beat low-confidence (0.30) bass note on bar 2 beat 3.0 that must survive Conservatory bleed gating
    let bass_evs = vec![
        make_test_ev(1, 1.87, 0.4, 102, 0.90, Some(0), Some(0.5), None),
        make_test_ev(1, 4.88, 0.4, 104, 0.92, Some(0), Some(0.5), None),
        make_test_ev(2, 3.00, 0.20, 88, 0.30, Some(0), Some(0.5), None),
    ];
    // Separate bias-compensated stem: events lagged at +0.16 on beats 1,3,4 while beat 2 sits at 2.02 (-> cont_raw 0.86)
    let mut keys_lag = vec![
        make_test_ev(1, 1.16, 0.5, 96, 0.90, Some(0), Some(0.5), None),
        make_test_ev(1, 2.02, 0.5, 96, 0.90, Some(0), Some(0.5), None),
        make_test_ev(1, 3.16, 0.5, 96, 0.90, Some(0), Some(0.5), None),
        make_test_ev(1, 4.16, 0.5, 96, 0.90, Some(0), Some(0.5), None),
    ];
    keys_lag[1].confidence = 0.48; // excluded from bias median estimator (> 0.50 needed) so bias = +0.16

    bp.stems = vec![
        pocket_stem("kick_1", StemRole::DrumKick, StemDomain::Percussive, 36, 36, kick_evs),
        pocket_stem("bass_1", StemRole::Bass, StemDomain::Tonal, 36, 52, bass_evs),
        pocket_stem("keys_1", StemRole::HarmonyKeys, StemDomain::Tonal, 48, 72, keys_lag),
    ];
    bp.sections[0].per_stem_energy = bp.stems.iter().map(|s| (s.id.clone(), 0.85)).collect();

    let arr = compile_arrangement(&bp, &[]).expect("forward carry compile");
    let bass = arr.tracks.iter().find(|t| t.role_label == "Bass").unwrap();
    let keys = arr.tracks.iter().find(|t| t.role_label == "Harmony_Keys").unwrap();

    // Pushed 1.87 -> beat 2.0 (960 ticks), pushed 4.88 -> bar 2 beat 1.0 (3840 ticks), low-conf 0.30 survives @ bar 2 beat 3.0 (5760 ticks)
    assert!(
        bass.notes.iter().any(|n| n.start_tick.abs_diff(960) <= 60),
        "expected pushed 1.87 bass note carried forward to ~960 ticks, got {:?}",
        bass.notes.iter().map(|n| n.start_tick).collect::<Vec<_>>()
    );
    assert!(
        bass.notes.iter().any(|n| n.start_tick.abs_diff(3840) <= 60),
        "expected late-bar 4.88 bass note wrapped to bar 2 beat 1.0 (~3840 ticks), got {:?}",
        bass.notes.iter().map(|n| n.start_tick).collect::<Vec<_>>()
    );
    assert!(
        bass.notes.iter().any(|n| n.start_tick.abs_diff(5760) <= 30),
        "expected 0.30-conf short bass note preserved in Conservatory, got {:?}",
        bass.notes.iter().map(|n| n.start_tick).collect::<Vec<_>>()
    );
    // Bias-shifted downbeat at 2.02 - 0.16 = 0.86 -> carried forward to beat 2.0 (960 ticks) rather than backward to 1.75 (720) or 1.50 (480)
    assert!(
        keys.notes.iter().any(|n| n.start_tick.abs_diff(960) <= 60),
        "expected bias-shifted keys downbeat (0.86) carried forward to ~960 ticks, got {:?}",
        keys.notes.iter().map(|n| n.start_tick).collect::<Vec<_>>()
    );
}
