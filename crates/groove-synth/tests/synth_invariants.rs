use std::collections::{BTreeMap, BTreeSet};

use groove_ir::{
    ChordEvent, ChordQuality, DrumLayout, EnergyTier, GenerationRecipe, PitchClass, PrngAlgo,
    RhythmicEvent, SCHEMA_VERSION, ScaleKind, Section, SectionLabel, SongBlueprint, SourceMeta,
    Stem, StemRole, TempoMode, TempoPoint,
};
use groove_synth::{MidiEventKind, compile_arrangement};

fn make_stem(id: &str, role: StemRole, energy: f64, lo: u8, hi: u8, events: Vec<RhythmicEvent>) -> Stem {
    Stem {
        id: id.to_string(),
        role,
        domain: role.expected_domain(),
        overall_energy: energy,
        energy_tier: EnergyTier::from_score(energy),
        peak_section_id: "drop_1".to_string(),
        register_midi_low: lo,
        register_midi_high: hi,
        events,
    }
}

fn ev(bar: u32, beat_pos: f64, vel: u8, accent: f64, contour: Option<i8>) -> RhythmicEvent {
    RhythmicEvent {
        bar,
        beat_pos,
        microtiming_ratio: 0.015,
        duration_beats: 0.5,
        velocity: vel,
        accent_weight: accent,
        contour_step: contour,
        pitch_register_norm: Some(0.5),
        poly_group_id: Some(0),
    }
}

type StemSpec<'a> = (&'a str, StemRole, f64, u8, u8, Vec<RhythmicEvent>);

fn build_rich_stems() -> (Vec<Stem>, BTreeMap<String, f64>, BTreeMap<String, f64>) {
    let mut per_stem_intro = BTreeMap::new();
    let mut per_stem_drop = BTreeMap::new();
    let stem_specs: Vec<StemSpec<'_>> = vec![
        ("kick", StemRole::DrumKick, 0.90, 36, 36, vec![ev(1, 1.0, 110, 0.95, None), ev(5, 1.0, 124, 1.0, None)]),
        ("snare", StemRole::DrumSnare, 0.82, 38, 38, vec![ev(1, 2.0, 96, 0.85, None), ev(5, 2.0, 116, 0.95, None)]),
        ("clap", StemRole::DrumClap, 0.70, 39, 39, vec![ev(5, 4.0, 108, 0.85, None)]),
        ("chh", StemRole::DrumClosedHh, 0.76, 42, 42, vec![ev(1, 1.5, 82, 0.5, None), ev(5, 1.5, 96, 0.6, None)]),
        ("ohh", StemRole::DrumOpenHh, 0.58, 46, 46, vec![ev(5, 3.5, 92, 0.65, None)]),
        ("tom", StemRole::DrumTomMid, 0.44, 45, 45, vec![ev(4, 4.5, 88, 0.6, None)]),
        ("cym", StemRole::DrumCrash, 0.40, 49, 49, vec![ev(5, 1.0, 114, 0.95, None)]),
        ("bass", StemRole::Bass, 0.84, 30, 50, vec![ev(1, 1.0, 108, 0.92, Some(0)), ev(1, 2.5, 92, 0.5, Some(7)), ev(5, 1.0, 118, 0.96, Some(-5))]),
        ("keys", StemRole::HarmonyKeys, 0.62, 48, 72, vec![ev(1, 1.0, 88, 0.75, Some(2)), ev(5, 1.0, 100, 0.85, Some(3))]),
        ("pad", StemRole::HarmonyPad, 0.46, 48, 76, vec![ev(1, 1.0, 76, 0.65, Some(0))]),
        ("guitar", StemRole::HarmonyGuitar, 0.35, 50, 74, vec![ev(5, 2.5, 84, 0.6, Some(-2))]),
        ("lead", StemRole::LeadMelody, 0.72, 60, 84, vec![ev(5, 1.5, 106, 0.85, Some(4)), ev(5, 2.5, 112, 0.9, Some(-3))]),
        ("vocal", StemRole::VocalMelody, 0.52, 58, 82, vec![ev(5, 3.0, 98, 0.8, Some(2))]),
    ];

    let stems = stem_specs
        .into_iter()
        .map(|(id, role, e, lo, hi, evs)| {
            per_stem_intro.insert(id.to_string(), (e * 0.55).min(1.0));
            per_stem_drop.insert(id.to_string(), e);
            make_stem(id, role, e, lo, hi, evs)
        })
        .collect();

    (stems, per_stem_intro, per_stem_drop)
}

fn rich_12_stem_blueprint(target_tracks: u8, layout: DrumLayout) -> SongBlueprint {
    let (stems, per_stem_intro, per_stem_drop) = build_rich_stems();

    SongBlueprint {
        schema_version: SCHEMA_VERSION.to_string(),
        source_meta: SourceMeta {
            filename: "rich_12_stem_fixture.wav".to_string(),
            sha256: "b".repeat(64),
            duration_sec: 16.0,
            sample_rate: 44100,
            detected_key: PitchClass::A,
            detected_scale: ScaleKind::Minor,
            median_bpm: 126.0,
            tempo_stability: 0.97,
            integrated_lufs: Some(-10.5),
        },
        tempo_map: vec![TempoPoint {
            bar: 1,
            beat: 1.0,
            time_sec: 0.0,
            bpm: 126.0,
            time_sig: [4, 4],
        }],
        sections: vec![
            Section {
                id: "intro_1".to_string(),
                label: SectionLabel::Intro,
                start_bar: 1,
                end_bar: 5,
                energy_score: 0.28,
                energy_tier: EnergyTier::Low,
                per_stem_energy: per_stem_intro,
            },
            Section {
                id: "drop_1".to_string(),
                label: SectionLabel::Drop,
                start_bar: 5,
                end_bar: 9,
                energy_score: 0.90,
                energy_tier: EnergyTier::Peak,
                per_stem_energy: per_stem_drop,
            },
        ],
        harmonic_grid: vec![
            ChordEvent {
                bar: 1,
                beat: 1.0,
                duration_beats: 4.0,
                degree: 1,
                accidental: 0,
                quality: ChordQuality::Min7,
                tension: 0.28,
            },
            ChordEvent {
                bar: 5,
                beat: 1.0,
                duration_beats: 4.0,
                degree: 5,
                accidental: 0,
                quality: ChordQuality::Dom7,
                tension: 0.80,
            },
        ],
        stems,
        generation_recipe: GenerationRecipe {
            prng_algo: PrngAlgo::ChaCha8,
            seed: 987_654_321,
            seed_slot: 2,
            target_track_count: target_tracks,
            drum_layout: layout,
            tempo_mode: TempoMode::HostSync,
            target_bpm: 126.0,
            target_key: PitchClass::D,
            target_scale: ScaleKind::Dorian,
            groove_fidelity: 0.9,
            harmonic_divergence: 0.65,
            melodic_mutation: 0.8,
            hardware_profile: "roland_mc707_8ch".to_string(),
            track_overrides: Vec::new(),
        },
    }
}

#[test]
fn track_reduction_invariants_across_target_counts() {
    for target_n in [1u8, 2, 4, 8, 12] {
        let bp = rich_12_stem_blueprint(target_n, DrumLayout::SplitKit);
        let arr = compile_arrangement(&bp, &[]).expect("compile arrangement");

        assert!(
            arr.tracks.len() <= usize::from(target_n),
            "target N={target_n}, got {} tracks",
            arr.tracks.len()
        );

        let stem_domains: BTreeMap<&str, bool> = bp
            .stems
            .iter()
            .map(|s| (s.id.as_str(), s.role.is_drum()))
            .collect();

        // Domain separation invariant: no track mixes percussive and tonal stems
        for tr in &arr.tracks {
            let kinds: BTreeSet<bool> = tr
                .source_stem_ids
                .iter()
                .map(|id| *stem_domains.get(id.as_str()).expect("stem domain"))
                .collect();
            assert_eq!(kinds.len(), 1, "mixed domains in track {}", tr.midi_track_name);
        }

        // Priority protection invariants
        if target_n == 1 {
            assert_eq!(arr.tracks.len(), 1);
            assert!(arr.tracks[0].is_drum);
            assert_eq!(arr.tracks[0].role_label, "Drums_Kit");
        } else {
            assert!(arr.tracks.iter().any(|t| t.is_drum), "missing drum track at N={target_n}");
            assert!(
                arr.tracks.iter().any(|t| t.role_label == "Bass"),
                "missing protected Bass track at N={target_n}"
            );
        }

        // Check SplitKit collapse order at N=8:
        // 5 drum buckets + 6 tonal = 11 tracks -> requires 3 drum collapses (Cymbals->HiHat, Toms->Snare, HiHat+Snare->Perc) -> 2 drum + 6 tonal = 8 tracks
        if target_n == 8 {
            assert_eq!(arr.tracks.len(), 8);
            let drum_labels: Vec<&str> = arr
                .tracks
                .iter()
                .filter(|t| t.is_drum)
                .map(|t| t.role_label.as_str())
                .collect();
            assert_eq!(drum_labels, vec!["Kick", "Perc"]);
        }

        // Check N=4: all drums collapse to Drums_Kit (1) + Bass (1) + Harmony (1) + Lead (1) = 4 tracks
        if target_n == 4 {
            assert_eq!(arr.tracks.len(), 4);
            let labels: Vec<&str> = arr.tracks.iter().map(|t| t.role_label.as_str()).collect();
            assert_eq!(labels, vec!["Drums_Kit", "Bass", "Harmony", "Lead"]);
        }

        // Check N=2: Drums_Kit + Bass
        if target_n == 2 {
            assert_eq!(arr.tracks.len(), 2);
            let labels: Vec<&str> = arr.tracks.iter().map(|t| t.role_label.as_str()).collect();
            assert_eq!(labels, vec!["Drums_Kit", "Bass"]);
        }

        // Check track name formatting
        for (i, tr) in arr.tracks.iter().enumerate() {
            let prefix = format!("{:02}_", i + 1);
            assert!(
                tr.midi_track_name.starts_with(&prefix)
                    && tr.midi_track_name.contains("[E:")
                    && tr.midi_track_name.contains("| Peak@"),
                "bad track name: {}",
                tr.midi_track_name
            );
        }
    }
}

#[test]
fn consolidated_gm_uses_channel_10_and_mc707_uses_channel_1() {
    let bp_gm = rich_12_stem_blueprint(8, DrumLayout::ConsolidatedGm);
    let arr_gm = compile_arrangement(&bp_gm, &[]).expect("compile GM");
    assert_eq!(arr_gm.tracks[0].role_label, "Drums_Kit");
    assert_eq!(arr_gm.tracks[0].midi_channel, 10);

    let bp_mc = rich_12_stem_blueprint(8, DrumLayout::ConsolidatedMc707);
    let arr_mc = compile_arrangement(&bp_mc, &[]).expect("compile MC707");
    assert_eq!(arr_mc.tracks[0].role_label, "Drums_Kit");
    assert_eq!(arr_mc.tracks[0].midi_channel, 1);
    assert_eq!(arr_mc.tracks[1].role_label, "Bass");
    assert_eq!(arr_mc.tracks[1].midi_channel, 2);
}

#[test]
fn parameter_controls_deterministically_vary_timing_harmony_and_melody() {
    let mut bp_tight = rich_12_stem_blueprint(8, DrumLayout::ConsolidatedMc707);
    bp_tight.generation_recipe.groove_fidelity = 0.0;
    bp_tight.generation_recipe.harmonic_divergence = 0.0;
    bp_tight.generation_recipe.melodic_mutation = 0.0;

    let mut bp_loose = bp_tight.clone();
    bp_loose.generation_recipe.groove_fidelity = 1.0;
    bp_loose.generation_recipe.harmonic_divergence = 0.9;
    bp_loose.generation_recipe.melodic_mutation = 0.95;

    let arr_tight = compile_arrangement(&bp_tight, &[]).expect("tight");
    let arr_loose = compile_arrangement(&bp_loose, &[]).expect("loose");

    assert_ne!(arr_tight.content_hash(), arr_loose.content_hash());
    // Tick slicing works cleanly with zero allocations
    let slice = arr_loose.events_in_tick_range(0, 3840 * 4);
    assert!(!slice.is_empty());
    assert!(slice.windows(2).all(|w| w[0].tick <= w[1].tick));
}

#[test]
fn three_tom_stems_group_and_emit_distinct_midi_notes() {
    let mut bp = rich_12_stem_blueprint(14, DrumLayout::SplitKit);
    bp.stems.retain(|s| s.role != StemRole::DrumTomMid);
    bp.stems.extend([
        make_stem(
            "tom_hi_1",
            StemRole::DrumTomHi,
            0.60,
            48,
            48,
            vec![ev(4, 3.0, 96, 0.7, None)],
        ),
        make_stem(
            "tom_mid_1",
            StemRole::DrumTomMid,
            0.55,
            45,
            45,
            vec![ev(4, 3.5, 92, 0.6, None)],
        ),
        make_stem(
            "tom_low_1",
            StemRole::DrumTomLow,
            0.62,
            41,
            41,
            vec![ev(4, 4.0, 102, 0.8, None)],
        ),
    ]);
    for sec in &mut bp.sections {
        sec.per_stem_energy.insert("tom_hi_1".to_string(), 0.60);
        sec.per_stem_energy.insert("tom_mid_1".to_string(), 0.55);
        sec.per_stem_energy.insert("tom_low_1".to_string(), 0.62);
    }

    let arr_split = compile_arrangement(&bp, &[]).expect("compile split toms");
    let toms_track = arr_split
        .tracks
        .iter()
        .find(|t| t.role_label == "Toms")
        .expect("SplitKit Toms track");
    let pitches: BTreeSet<u8> = arr_split
        .events_in_tick_range(0, 3840 * 8)
        .iter()
        .filter(|e| e.track_index == toms_track.track_index)
        .filter_map(|e| match e.kind {
            MidiEventKind::NoteOn { note, .. } => Some(note),
            _ => None,
        })
        .collect();
    assert_eq!(pitches, BTreeSet::from([41, 45, 48]));
}
