use std::collections::{BTreeMap, BTreeSet};

use groove_ir::{
    ArticulationMark, ChordEvent, ChordQuality, DirectionScope, DirectionTarget, DisciplineMode,
    DrumLayout, DynamicContour, DynamicLevel, EnergyTier, GenerationRecipe, MetricFeel, OctaveShift,
    PedalMode, PitchClass, PresenceRole, PrngAlgo, RhythmicEvent, SCHEMA_VERSION, ScaleKind,
    ScoreDirection, Section, SectionLabel, SimpliceMode, SongBlueprint, SourceMeta, Stem,
    StemRole, SubdivisionKind, TempoMode, TempoPoint, TimingFeel, VoicingStyle,
};
use groove_synth::{MidiEventKind, compile_arrangement, prune_directions_for_blueprint};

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
        robust_register_low: lo,
        robust_register_high: hi,
        swing_ratio: 0.5,
        events,
    }
}

fn ev(bar: u32, beat_pos: f64, vel: u8, accent: f64, contour: Option<i8>) -> RhythmicEvent {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let tick_in_bar = ((beat_pos - 1.0).max(0.0) * 960.0).round() as u32;
    RhythmicEvent {
        bar,
        beat_pos,
        tick_in_bar,
        subdivision_hint: SubdivisionKind::Sixteenth,
        microtiming_ratio: 0.015,
        duration_beats: 0.5,
        velocity: vel,
        accent_weight: accent,
        voice_index: 0,
        pitch_bend_cents: 0,
        confidence: 0.95,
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
                bass_degree: None,
                bass_accidental: 0,
                confidence: 0.95,
                tension: 0.28,
            },
            ChordEvent {
                bar: 5,
                beat: 1.0,
                duration_beats: 4.0,
                degree: 5,
                accidental: 0,
                quality: ChordQuality::Dom7,
                bass_degree: None,
                bass_accidental: 0,
                confidence: 0.95,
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
            discipline_mode: DisciplineMode::Conservatory,
            hardware_profile: "roland_mc707_8ch".to_string(),
            custom_profile: None,
            track_overrides: Vec::new(),
            directions: Vec::new(),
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

fn track_dir(id: &str, stems: &[&str], track_index: u8, art: ArticulationMark) -> ScoreDirection {
    ScoreDirection {
        id: id.to_string(),
        target: DirectionTarget::Track {
            stem_ids: stems.iter().map(|s| (*s).to_string()).collect(),
            track_index,
        },
        scope: DirectionScope::WholeSong,
        enabled: true,
        articulation: Some(art),
        dynamic_level: None,
        dynamic_contour: None,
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
fn resize_prunes_affected_track_directions_and_keeps_unaffected_and_tutti() {
    // At SplitKit N=8: drum collapse yields [Kick(0), Perc(1), Bass(2), Keys(3), Pad(4), Lead(5), Vocal(6), Guitar(7)] (no, sorted by role+energy!)
    // Actually inspect reduce_tracks first at N=8 SplitKit:
    let mut bp = rich_12_stem_blueprint(8, DrumLayout::SplitKit);
    let arr8 = compile_arrangement(&bp, &[]).expect("compile N=8");
    let bass8 = arr8.tracks.iter().find(|t| t.role_label == "Bass").unwrap();
    let pad8 = arr8
        .tracks
        .iter()
        .find(|t| t.source_stem_ids == vec!["pad".to_string()])
        .unwrap();
    let bass_idx8 = bass8.track_index;
    let pad_idx8 = pad8.track_index;

    let mut tutti_dir = track_dir("d_tutti", &["unused"], 0, ArticulationMark::Tenuto);
    tutti_dir.target = DirectionTarget::Tutti;

    bp.generation_recipe.directions = vec![
        tutti_dir,
        track_dir("d_bass", &["bass"], bass_idx8, ArticulationMark::Legato),
        track_dir("d_pad", &["pad"], pad_idx8, ArticulationMark::Staccato),
    ];

    // Resize SplitKit from N=8 down to N=4:
    // - Drums collapse to Drums_Kit (track 0) -> Bass shifts track_index from 2 -> 1, yet stems == ["bass"] untouched!
    // - Pad merges into Harmony -> ["pad"] no longer matches any track -> d_pad MUST be pruned!
    bp.generation_recipe.target_track_count = 4;
    prune_directions_for_blueprint(&mut bp);

    let remaining_ids: Vec<&str> = bp
        .generation_recipe
        .directions
        .iter()
        .map(|d| d.id.as_str())
        .collect();
    assert_eq!(remaining_ids, vec!["d_tutti", "d_bass"]);
    match &bp.generation_recipe.directions[1].target {
        DirectionTarget::Track { track_index, stem_ids } => {
            assert_eq!(*track_index, 1, "unaffected Bass track should update shifted row index");
            assert_eq!(stem_ids, &vec!["bass".to_string()]);
        }
        other => panic!("expected Track target, got {other:?}"),
    }

    // Even if user resizes back to N=8, pruned d_pad remains lost.
    bp.generation_recipe.target_track_count = 8;
    prune_directions_for_blueprint(&mut bp);
    let after_expand_ids: Vec<&str> = bp
        .generation_recipe
        .directions
        .iter()
        .map(|d| d.id.as_str())
        .collect();
    assert_eq!(after_expand_ids, vec!["d_tutti", "d_bass"]);
}

fn empty_dir(id: &str, target: DirectionTarget, scope: DirectionScope) -> ScoreDirection {
    ScoreDirection {
        id: id.to_string(),
        target,
        scope,
        enabled: true,
        articulation: None,
        dynamic_level: None,
        dynamic_contour: None,
        sustain_pedal: None,
        timing_feel: None,
        metric_feel: None,
        octave_shift: None,
        voicing: None,
        presence: None,
        simplice: None,
    }
}

fn blueprint_with_repeated_lead_and_bass() -> SongBlueprint {
    let mut bp = rich_12_stem_blueprint(8, DrumLayout::ConsolidatedMc707);
    bp.generation_recipe.melodic_mutation = 0.0;
    bp.generation_recipe.harmonic_divergence = 0.0;
    if let Some(lead) = bp.stems.iter_mut().find(|s| s.id == "lead") {
        let rep = |beat: f64, vel: u8, acc: f64, step: i8, norm: f64| {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let tick_in_bar = ((beat - 1.0).max(0.0) * 960.0).round() as u32;
            RhythmicEvent {
                bar: 5,
                beat_pos: beat,
                tick_in_bar,
                subdivision_hint: SubdivisionKind::Sixteenth,
                microtiming_ratio: 0.0,
                duration_beats: 0.25,
                velocity: vel,
                accent_weight: acc,
                voice_index: 0,
                pitch_bend_cents: 0,
                confidence: 0.95,
                contour_step: Some(step),
                pitch_register_norm: Some(norm),
                poly_group_id: Some(0),
            }
        };
        lead.events = vec![
            rep(1.0, 92, 0.9, 0, 0.5),
            rep(1.5, 88, 0.5, 0, 0.5),
            rep(2.0, 94, 0.6, 0, 0.5),
            rep(3.0, 96, 0.85, 4, 0.75), // Quarter gap > 0.55 beats -> stays separate
        ];
    }
    if let Some(bass) = bp.stems.iter_mut().find(|s| s.id == "bass") {
        bass.events = vec![
            ev(1, 1.0, 100, 0.9, Some(0)),
            ev(1, 2.0, 96, 0.5, Some(5)),
            ev(5, 1.0, 110, 0.95, Some(-5)),
        ];
    }
    bp
}

#[test]
fn simplice_tie_repeats_and_staccato_gate_lengths_work() {
    let mut bp = blueprint_with_repeated_lead_and_bass();
    let baseline = compile_arrangement(&bp, &[]).expect("baseline");
    let lead_base = baseline
        .tracks
        .iter()
        .find(|t| t.role_label == "Lead_Melody")
        .unwrap();
    assert_eq!(lead_base.notes.len(), 4);

    let mut d_lead = empty_dir(
        "d_lead",
        DirectionTarget::Track {
            stem_ids: vec!["lead".to_string()],
            track_index: lead_base.track_index,
        },
        DirectionScope::WholeSong,
    );
    d_lead.simplice = Some(SimpliceMode::TieRepeats);
    d_lead.articulation = Some(ArticulationMark::Staccato);
    bp.generation_recipe.directions = vec![d_lead];

    let arr_simp = compile_arrangement(&bp, &[]).expect("simplice + staccato");
    let lead_simp = arr_simp
        .tracks
        .iter()
        .find(|t| t.role_label == "Lead_Melody")
        .unwrap();
    assert_eq!(lead_simp.notes.len(), 2);
    assert!(lead_simp.notes[0].end_tick - lead_simp.notes[0].start_tick <= 180);
}

#[test]
fn portamento_pedal_voicing_soli_and_tacet_work_deterministically() {
    let mut bp = blueprint_with_repeated_lead_and_bass();
    let baseline = compile_arrangement(&bp, &[]).expect("baseline");
    let bass_idx = baseline.tracks.iter().find(|t| t.role_label == "Bass").unwrap().track_index;
    let keys_idx = baseline
        .tracks
        .iter()
        .find(|t| t.role_label == "Harmony_Keys")
        .unwrap()
        .track_index;
    let lead_idx = baseline
        .tracks
        .iter()
        .find(|t| t.role_label == "Lead_Melody")
        .unwrap()
        .track_index;

    let mut d_bass_porta = empty_dir(
        "d_bass_porta",
        DirectionTarget::Track {
            stem_ids: vec!["bass".to_string()],
            track_index: bass_idx,
        },
        DirectionScope::Section {
            section_id: "intro_1".to_string(),
        },
    );
    d_bass_porta.articulation = Some(ArticulationMark::Portamento);
    d_bass_porta.timing_feel = Some(TimingFeel::LaidBack);
    d_bass_porta.octave_shift = Some(OctaveShift::OctaveUp);

    let mut d_bass_tacet = empty_dir(
        "d_bass_tacet",
        DirectionTarget::Track {
            stem_ids: vec!["bass".to_string()],
            track_index: bass_idx,
        },
        DirectionScope::Section {
            section_id: "drop_1".to_string(),
        },
    );
    d_bass_tacet.presence = Some(PresenceRole::Tacet);

    let mut d_keys = empty_dir(
        "d_keys",
        DirectionTarget::Track {
            stem_ids: vec!["keys".to_string()],
            track_index: keys_idx,
        },
        DirectionScope::WholeSong,
    );
    d_keys.articulation = Some(ArticulationMark::Legato);
    d_keys.sustain_pedal = Some(PedalMode::ConPedale);
    d_keys.voicing = Some(VoicingStyle::PowerFifths);
    d_keys.metric_feel = Some(MetricFeel::DoubleTime);
    d_keys.dynamic_level = Some(DynamicLevel::P);
    d_keys.dynamic_contour = Some(DynamicContour::Crescendo);

    let mut d_lead_soli = empty_dir(
        "d_lead_soli",
        DirectionTarget::Track {
            stem_ids: vec!["lead".to_string()],
            track_index: lead_idx,
        },
        DirectionScope::BarRange {
            start_bar: 5,
            end_bar: 7,
        },
    );
    d_lead_soli.presence = Some(PresenceRole::Soli);
    d_lead_soli.octave_shift = Some(OctaveShift::OctaveDoubling);

    bp.generation_recipe.directions = vec![d_bass_porta, d_bass_tacet, d_keys, d_lead_soli];
    let arr_full = compile_arrangement(&bp, &[]).expect("full directions");
    let drop_start = arr_full.section_bounds("drop_1").unwrap().0;

    let bass_full = arr_full.tracks.iter().find(|t| t.role_label == "Bass").unwrap();
    assert!(bass_full.notes.iter().all(|n| n.end_tick < drop_start));
    assert!(bass_full.notes.len() >= 2 && bass_full.notes[0].end_tick > bass_full.notes[1].start_tick);
    assert!(
        bass_full.control_changes.iter().any(|c| c.cc == 65 && c.value == 127)
            && bass_full.control_changes.iter().any(|c| c.cc == 65 && c.value == 0)
    );

    let keys_full = arr_full
        .tracks
        .iter()
        .find(|t| t.role_label == "Harmony_Keys")
        .unwrap();
    assert!(
        keys_full.control_changes.iter().any(|c| c.cc == 64 && c.value == 127)
            && keys_full.control_changes.iter().any(|c| c.cc == 64 && c.value == 0)
    );
    let keys_clip = keys_full
        .clip_cues
        .iter()
        .find(|c| c.section_id == "intro_1")
        .expect("clip cue present");
    assert!(keys_clip.badge_tokens.contains(&"Legato".to_string()));
    assert!(keys_clip.midi_cue_text.is_some());

    let lead_full = arr_full
        .tracks
        .iter()
        .find(|t| t.role_label == "Lead_Melody")
        .unwrap();
    assert!(lead_full.notes.len() > 4);
    assert_ne!(arr_full.content_hash(), baseline.content_hash());
}

#[test]
fn discipline_mode_switch_is_deterministic_and_anchors_bass_under_conservatory() {
    let modes = [
        DisciplineMode::Conservatory,
        DisciplineMode::SlightlyPaskovich,
        DisciplineMode::TotalPaskovich,
    ];
    let mut mode_hashes = Vec::new();
    for mode in modes {
        let mut bp = rich_12_stem_blueprint(8, DrumLayout::ConsolidatedMc707);
        bp.generation_recipe.harmonic_divergence = 0.75;
        bp.generation_recipe.melodic_mutation = 0.85;
        bp.generation_recipe.discipline_mode = mode;

        let arr_a = compile_arrangement(&bp, &[]).expect("first compile");
        let arr_b = compile_arrangement(&bp, &[]).expect("second compile");
        assert_eq!(arr_a.content_hash(), arr_b.content_hash());
        mode_hashes.push(arr_a.content_hash());

        if mode == DisciplineMode::Conservatory {
            let bass = arr_a.tracks.iter().find(|t| t.role_label == "Bass").unwrap();
            assert!(!bass.notes.is_empty());
            assert_eq!(
                bass.notes[0].pitch % 12,
                2,
                "downbeat Bass under Conservatory D-dorian target_key must anchor on tonic D (2)"
            );
        }
    }
    let unique: BTreeSet<String> = mode_hashes.into_iter().collect();
    assert_eq!(unique.len(), 3, "each DisciplineMode must produce a distinct deterministic arrangement");
}
