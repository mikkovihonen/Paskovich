use std::collections::{BTreeMap, BTreeSet};

use groove_ir::{
    ArticulationMark, ChordEvent, ChordQuality, DirectionScope, DirectionTarget, DisciplineMode,
    DrumLayout, DynamicContour, DynamicLevel, EnergyTier, GenerationRecipe, MetricFeel, OctaveShift,
    PedalMode, PitchClass, PresenceRole, PrngAlgo, RhythmicEvent, SCHEMA_VERSION, ScaleKind,
    ScoreDirection, Section, SectionLabel, SimpliceMode, SongBlueprint, SourceMeta, Stem,
    StemRole, SubdivisionKind, TempoMode, TempoPoint, TimingFeel, TrackRouteConfig, VoicingStyle,
};
use groove_synth::{
    ChordToneSet, CompiledNote, MidiEventKind, ModalProfile, ToneRole, compile_arrangement,
    modal::scale_pitch_classes, prune_directions_for_blueprint, reduce_tracks,
    resolve_hardware_profile,
};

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
        instrument_tag: None,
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

    let keys_full = arr_full.tracks.iter().find(|t| t.role_label == "Harmony_Keys").unwrap();
    assert!(
        keys_full.control_changes.iter().any(|c| c.cc == 64 && c.value == 127)
            && keys_full.control_changes.iter().any(|c| c.cc == 64 && c.value == 0)
    );
    let keys_clip = keys_full.clip_cues.iter().find(|c| c.section_id == "intro_1").expect("clip cue present");
    assert!(keys_clip.badge_tokens.contains(&"Legato".to_string()));
    assert!(keys_clip.midi_cue_text.is_some());

    let lead_full = arr_full.tracks.iter().find(|t| t.role_label == "Lead_Melody").unwrap();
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

fn ev_conf(bar: u32, beat_pos: f64, vel: u8, conf: f64, contour: Option<i8>, poly: Option<u32>) -> RhythmicEvent {
    let mut item = ev(bar, beat_pos, vel, f64::from(vel) / 127.0, contour);
    item.confidence = conf;
    item.poly_group_id = poly;
    item.duration_beats = 0.75;
    item
}

fn push_triad_strike(out: &mut Vec<RhythmicEvent>, bar: u32, beat_pos: f64, vel: u8, poly_id: u32) {
    for (voice_idx, norm) in [0.25_f64, 0.50, 0.75].into_iter().enumerate() {
        let mut item = ev_conf(bar, beat_pos, vel, 0.95, Some(2), Some(poly_id));
        #[allow(clippy::cast_possible_truncation)]
        {
            item.voice_index = voice_idx as u8;
        }
        item.pitch_register_norm = Some(norm);
        out.push(item);
    }
}

fn chord_ev(bar: u32, beat: f64, dur: f64, degree: u8, quality: ChordQuality) -> ChordEvent {
    ChordEvent {
        bar,
        beat,
        duration_beats: dur,
        degree,
        accidental: 0,
        quality,
        bass_degree: None,
        bass_accidental: 0,
        confidence: 0.95,
        tension: 0.35,
    }
}

fn sec_block(id: &str, label: SectionLabel, start: u32, end: u32, energy: f64, stem_e: BTreeMap<String, f64>) -> Section {
    Section {
        id: id.to_string(),
        label,
        start_bar: start,
        end_bar: end,
        energy_score: energy,
        energy_tier: EnergyTier::from_score(energy),
        per_stem_energy: stem_e,
    }
}

fn build_modal_bp(key: PitchClass, scale: ScaleKind, chords: Vec<ChordEvent>, heresy: f64) -> SongBlueprint {
    let mut kick_evs = Vec::new();
    let mut bass_evs = Vec::new();
    let mut lead_evs = Vec::new();
    let mut keys_evs = Vec::new();
    for bar in 1..=4 {
        kick_evs.push(ev_conf(bar, 1.0, 112, 0.95, None, Some(0)));
        kick_evs.push(ev_conf(bar, 3.0, 108, 0.95, None, Some(0)));
        bass_evs.push(ev_conf(bar, 1.0, 108, 0.95, Some(0), Some(0)));
        bass_evs.push(ev_conf(bar, 3.0, 96, 0.95, Some(4), Some(0)));
        for (idx, step) in [(1.0, 0), (2.0, 1), (3.0, 2), (4.0, 1)] {
            lead_evs.push(ev_conf(bar, idx, 100, 0.95, Some(step), Some(0)));
        }
        push_triad_strike(&mut keys_evs, bar, 1.0, 88, bar);
    }
    let stems = vec![
        make_stem("kick", StemRole::DrumKick, 0.85, 36, 36, kick_evs),
        make_stem("bass", StemRole::Bass, 0.82, 33, 55, bass_evs),
        make_stem("keys", StemRole::HarmonyKeys, 0.68, 48, 74, keys_evs),
        make_stem("lead", StemRole::LeadMelody, 0.78, 60, 84, lead_evs),
    ];
    let mut sec_e = BTreeMap::new();
    for st in &stems {
        sec_e.insert(st.id.clone(), st.overall_energy);
    }
    SongBlueprint {
        schema_version: SCHEMA_VERSION.to_string(),
        source_meta: SourceMeta {
            filename: "modal_test.wav".to_string(),
            sha256: "a".repeat(64),
            duration_sec: 8.0,
            sample_rate: 44100,
            detected_key: key,
            detected_scale: scale,
            median_bpm: 120.0,
            tempo_stability: 0.98,
            integrated_lufs: Some(-11.0),
        },
        tempo_map: vec![TempoPoint { bar: 1, beat: 1.0, time_sec: 0.0, bpm: 120.0, time_sig: [4, 4] }],
        sections: vec![sec_block("verse_1", SectionLabel::Verse, 1, 5, 0.65, sec_e)],
        harmonic_grid: chords,
        stems,
        generation_recipe: GenerationRecipe {
            prng_algo: PrngAlgo::ChaCha8,
            seed: 4242,
            seed_slot: 0,
            target_track_count: 8,
            drum_layout: DrumLayout::ConsolidatedMc707,
            tempo_mode: TempoMode::HostSync,
            target_bpm: 120.0,
            target_key: key,
            target_scale: scale,
            groove_fidelity: 0.95,
            harmonic_divergence: heresy,
            melodic_mutation: 0.25,
            discipline_mode: DisciplineMode::Conservatory,
            hardware_profile: "roland_mc707_8ch".to_string(),
            custom_profile: None,
            track_overrides: Vec::new(),
            directions: Vec::new(),
        },
    }
}

#[test]
fn modal_grammar_honors_dorian_phrygian_lydian_mixolydian_colors_and_cadences() {
    let cases = [
        (PitchClass::E, ScaleKind::Phrygian, 5u8, vec![chord_ev(1, 1.0, 4.0, 1, ChordQuality::Min), chord_ev(2, 1.0, 4.0, 2, ChordQuality::Maj), chord_ev(3, 1.0, 4.0, 2, ChordQuality::Maj), chord_ev(4, 1.0, 4.0, 1, ChordQuality::Min)]),
        (PitchClass::F, ScaleKind::Lydian, 11u8, vec![chord_ev(1, 1.0, 4.0, 1, ChordQuality::Maj), chord_ev(2, 1.0, 4.0, 2, ChordQuality::Maj), chord_ev(3, 1.0, 4.0, 2, ChordQuality::Maj), chord_ev(4, 1.0, 4.0, 1, ChordQuality::Maj)]),
        (PitchClass::D, ScaleKind::Dorian, 11u8, vec![chord_ev(1, 1.0, 4.0, 1, ChordQuality::Min), chord_ev(2, 1.0, 4.0, 4, ChordQuality::Maj), chord_ev(3, 1.0, 4.0, 4, ChordQuality::Maj), chord_ev(4, 1.0, 4.0, 1, ChordQuality::Min)]),
        (PitchClass::G, ScaleKind::Mixolydian, 5u8, vec![chord_ev(1, 1.0, 4.0, 1, ChordQuality::Maj), chord_ev(2, 1.0, 4.0, 7, ChordQuality::Maj), chord_ev(3, 1.0, 4.0, 7, ChordQuality::Maj), chord_ev(4, 1.0, 4.0, 1, ChordQuality::Maj)]),
    ];
    for (key, scale, char_pc, chords) in cases {
        let profile = ModalProfile::for_scale(scale);
        let scale_pcs = scale_pitch_classes(key.semitone(), scale);
        let tonic_triad = [scale_pcs[0], scale_pcs[2], scale_pcs[4]];
        let tonic_colors = profile.compute_color_pcs(scale_pcs, 1, &tonic_triad, scale_pcs[0]);
        assert!(tonic_colors.contains(&char_pc), "{scale:?} must keep characteristic pc {char_pc} in color_pcs={tonic_colors:?}");
        let tones = ChordToneSet { bass_pc: scale_pcs[0], root_pc: scale_pcs[0], triad_pcs: &tonic_triad, chord_pcs: &tonic_triad, color_pcs: &tonic_colors, scale_pcs };
        assert_ne!(profile.classify_tone_role(char_pc, &tones), ToneRole::HarshAvoid);

        let arr_modal = compile_arrangement(&build_modal_bp(key, scale, chords.clone(), 0.0), &[]).unwrap();
        let all_pcs: BTreeSet<u8> = arr_modal.tracks.iter().filter(|t| !t.is_drum).flat_map(|t| t.notes.iter().map(|n| n.pitch % 12)).collect();
        assert!(all_pcs.contains(&char_pc), "{scale:?} compiled arrangement missed color pc {char_pc}");

        let arr_heretic = compile_arrangement(&build_modal_bp(key, scale, chords, 0.70), &[]).unwrap();
        for tr in arr_heretic.tracks.iter().filter(|t| !t.is_drum) {
            for note in &tr.notes {
                assert!(scale_pcs.contains(&(note.pitch % 12)), "{scale:?} heretic note {} leaked outside mode", note.pitch % 12);
            }
        }
    }
}

fn collect_mean_pitch_vel(notes: &[CompiledNote], lo_tick: u64, hi_tick: u64) -> (f64, f64, usize) {
    let slice: Vec<&CompiledNote> = notes.iter().filter(|n| n.start_tick >= lo_tick && n.start_tick < hi_tick).collect();
    let count = slice.len().max(1);
    #[allow(clippy::cast_precision_loss)]
    let mean_p = slice.iter().map(|n| f64::from(n.pitch)).sum::<f64>() / (count as f64);
    #[allow(clippy::cast_precision_loss)]
    let mean_v = slice.iter().map(|n| f64::from(n.velocity)).sum::<f64>() / (count as f64);
    (mean_p, mean_v, slice.len())
}

fn build_rearranger_blueprint() -> SongBlueprint {
    let mut kick_evs = Vec::new();
    let mut bass_evs = Vec::new();
    let mut lead_evs = Vec::new();
    let mut keys_evs = Vec::new();
    let mut chords = Vec::new();
    for bar in 1..=16 {
        kick_evs.push(ev_conf(bar, 1.0, 114, 0.96, None, Some(0)));
        kick_evs.push(ev_conf(bar, 3.0, 110, 0.96, None, Some(0)));
        bass_evs.push(ev_conf(bar, 1.0, 108, 0.95, Some(0), Some(0)));
        bass_evs.push(ev_conf(bar, 3.0, 96, 0.95, Some(4), Some(0)));
        let steps = if bar <= 4 || (9..=12).contains(&bar) { [0, 2, -1, 1] } else { [0, 3, -2, 2] };
        for (beat_idx, step) in steps.into_iter().enumerate() {
            let vel = if beat_idx == 0 { 104 } else { 88 };
            let beat_pos = f64::from(u8::try_from(beat_idx + 1).unwrap_or(1));
            let mut item = ev_conf(bar, beat_pos, vel, 0.95, Some(step), Some(0));
            if beat_idx > 0 {
                item.duration_beats = 0.5;
            }
            item.pitch_register_norm = Some(0.5);
            lead_evs.push(item);
        }
        push_triad_strike(&mut keys_evs, bar, 1.0, 90, bar);
        chords.push(chord_ev(bar, 1.0, 4.0, if bar % 4 == 0 { 5 } else { 1 }, ChordQuality::Min));
    }
    let stems = vec![
        make_stem("kick", StemRole::DrumKick, 0.90, 36, 36, kick_evs),
        make_stem("bass", StemRole::Bass, 0.84, 33, 55, bass_evs),
        make_stem("keys", StemRole::HarmonyKeys, 0.70, 48, 76, keys_evs),
        make_stem("lead", StemRole::LeadMelody, 0.80, 58, 86, lead_evs),
    ];
    let stem_energy = |val: f64| -> BTreeMap<String, f64> {
        stems.iter().map(|s| (s.id.clone(), val)).collect()
    };
    SongBlueprint {
        schema_version: SCHEMA_VERSION.to_string(),
        source_meta: SourceMeta {
            filename: "rearranger_fixture.wav".to_string(),
            sha256: "c".repeat(64),
            duration_sec: 32.0,
            sample_rate: 44100,
            detected_key: PitchClass::A,
            detected_scale: ScaleKind::Minor,
            median_bpm: 120.0,
            tempo_stability: 0.98,
            integrated_lufs: Some(-10.0),
        },
        tempo_map: vec![TempoPoint { bar: 1, beat: 1.0, time_sec: 0.0, bpm: 120.0, time_sig: [4, 4] }],
        sections: vec![
            sec_block("verse_1", SectionLabel::Verse, 1, 5, 0.50, stem_energy(0.50)),
            sec_block("chorus_1", SectionLabel::Chorus, 5, 9, 0.72, stem_energy(0.72)),
            sec_block("verse_2", SectionLabel::Verse, 9, 13, 0.52, stem_energy(0.52)),
            sec_block("chorus_2", SectionLabel::Chorus, 13, 17, 0.95, stem_energy(0.95)),
        ],
        harmonic_grid: chords,
        stems,
        generation_recipe: GenerationRecipe {
            prng_algo: PrngAlgo::ChaCha8,
            seed: 7777,
            seed_slot: 0,
            target_track_count: 8,
            drum_layout: DrumLayout::ConsolidatedMc707,
            tempo_mode: TempoMode::HostSync,
            target_bpm: 120.0,
            target_key: PitchClass::A,
            target_scale: ScaleKind::Minor,
            groove_fidelity: 0.95,
            harmonic_divergence: 0.0,
            melodic_mutation: 0.35,
            discipline_mode: DisciplineMode::Conservatory,
            hardware_profile: "roland_mc707_8ch".to_string(),
            custom_profile: None,
            track_overrides: Vec::new(),
            directions: Vec::new(),
        },
    }
}

#[test]
fn rearranger_locks_motifs_across_bars_and_develops_chorus2_cleanly() {
    let mut bp = build_rearranger_blueprint();
    let arr_base = compile_arrangement(&bp, &[]).expect("compile base");
    let lead_base = arr_base.tracks.iter().find(|t| t.role_label == "Lead_Melody").unwrap();
    let bar1: Vec<i16> = lead_base.notes.iter().filter(|n| n.start_tick < 3840).map(|n| i16::from(n.pitch)).collect();
    let bar2: Vec<i16> = lead_base.notes.iter().filter(|n| (3840..7680).contains(&n.start_tick)).map(|n| i16::from(n.pitch)).collect();
    let dirs1: Vec<i16> = bar1.windows(2).map(|w| (w[1] - w[0]).signum()).collect();
    let dirs2: Vec<i16> = bar2.windows(2).map(|w| (w[1] - w[0]).signum()).collect();
    assert_eq!(dirs1, dirs2, "repeating Verse 1 bars must lock motif contour");

    let (c1_p, c1_v, c1_n) = collect_mean_pitch_vel(&lead_base.notes, 4 * 3840, 8 * 3840);
    let (c2_p, c2_v, c2_n) = collect_mean_pitch_vel(&lead_base.notes, 12 * 3840, 16 * 3840);
    assert_eq!(c1_n, c2_n);
    assert!(c2_p >= c1_p && c2_v >= c1_v, "Chorus 2 must lift over Chorus 1: c1=({c1_p:.1},{c1_v:.1}), c2=({c2_p:.1},{c2_v:.1})");

    let lead_idx = lead_base.track_index;
    let mut d_tacet = empty_dir(
        "d_lead_v2_tacet",
        DirectionTarget::Track { stem_ids: vec!["lead".to_string()], track_index: lead_idx },
        DirectionScope::Section { section_id: "verse_2".to_string() },
    );
    d_tacet.presence = Some(PresenceRole::Tacet);
    bp.generation_recipe.directions.push(d_tacet);
    let arr_tacet = compile_arrangement(&bp, &[]).expect("compile verse_2 tacet");
    let chorus1_end = 8 * 3840;
    for tr_b in &arr_base.tracks {
        let tr_t = arr_tacet.tracks.iter().find(|t| t.role_label == tr_b.role_label).unwrap();
        let before_b: Vec<_> = tr_b.notes.iter().filter(|n| n.start_tick < chorus1_end).collect();
        let before_t: Vec<_> = tr_t.notes.iter().filter(|n| n.start_tick < chorus1_end).collect();
        assert_eq!(before_b, before_t, "Verse 2 Tacet must not scramble earlier {} notes", tr_b.role_label);
    }
}

#[test]
fn dropout_repair_fixes_partial_ostinato_gap_while_preserving_breakdown_tacet() {
    let mut kick_evs = Vec::new();
    let mut bass_evs = Vec::new();
    let mut keys_evs = Vec::new();
    let mut chords = Vec::new();
    for bar in 1..=12 {
        chords.push(chord_ev(bar, 1.0, 4.0, 1, ChordQuality::Min));
        let in_breakdown = (5..=8).contains(&bar);
        if in_breakdown {
            continue;
        }
        for beat in [1.0, 2.0, 3.0, 4.0] {
            kick_evs.push(ev_conf(bar, beat, 110, 0.95, None, Some(0)));
        }
        if bar == 3 {
            bass_evs.push(ev_conf(3, 1.0, 90, 0.40, Some(0), Some(0)));
        } else {
            for (b_idx, beat) in [1.0, 2.0, 3.0, 4.0].into_iter().enumerate() {
                bass_evs.push(ev_conf(bar, beat, 108, 0.95, Some(0), Some(0)));
                let poly_id = bar * 10 + u32::try_from(b_idx).unwrap_or(0);
                push_triad_strike(&mut keys_evs, bar, beat, 88, poly_id);
            }
        }
    }
    let stems = vec![
        make_stem("kick", StemRole::DrumKick, 0.90, 36, 36, kick_evs),
        make_stem("bass", StemRole::Bass, 0.85, 33, 55, bass_evs),
        make_stem("keys", StemRole::HarmonyKeys, 0.72, 48, 74, keys_evs),
    ];
    let mut intro_e = BTreeMap::new();
    let mut brk_e = BTreeMap::new();
    let mut drop_e = BTreeMap::new();
    for st in &stems {
        intro_e.insert(st.id.clone(), 0.78);
        brk_e.insert(st.id.clone(), 0.05);
        drop_e.insert(st.id.clone(), 0.90);
    }
    let mut bp = SongBlueprint {
        schema_version: SCHEMA_VERSION.to_string(),
        source_meta: SourceMeta {
            filename: "dropout_fixture.wav".to_string(),
            sha256: "d".repeat(64),
            duration_sec: 24.0,
            sample_rate: 44100,
            detected_key: PitchClass::D,
            detected_scale: ScaleKind::Dorian,
            median_bpm: 124.0,
            tempo_stability: 0.98,
            integrated_lufs: Some(-10.5),
        },
        tempo_map: vec![TempoPoint { bar: 1, beat: 1.0, time_sec: 0.0, bpm: 124.0, time_sig: [4, 4] }],
        sections: vec![
            sec_block("intro_1", SectionLabel::Intro, 1, 5, 0.78, intro_e),
            sec_block("breakdown_1", SectionLabel::Breakdown, 5, 9, 0.12, brk_e),
            sec_block("drop_1", SectionLabel::Drop, 9, 13, 0.92, drop_e),
        ],
        harmonic_grid: chords,
        stems,
        generation_recipe: GenerationRecipe {
            prng_algo: PrngAlgo::ChaCha8,
            seed: 5150,
            seed_slot: 0,
            target_track_count: 8,
            drum_layout: DrumLayout::ConsolidatedMc707,
            tempo_mode: TempoMode::HostSync,
            target_bpm: 124.0,
            target_key: PitchClass::D,
            target_scale: ScaleKind::Dorian,
            groove_fidelity: 0.95,
            harmonic_divergence: 0.0,
            melodic_mutation: 0.25,
            discipline_mode: DisciplineMode::Conservatory,
            hardware_profile: "roland_mc707_8ch".to_string(),
            custom_profile: None,
            track_overrides: Vec::new(),
            directions: Vec::new(),
        },
    };
    let arr = compile_arrangement(&bp, &[]).expect("compile dropout repair");
    let bass = arr.tracks.iter().find(|t| t.role_label == "Bass").unwrap();
    let keys = arr.tracks.iter().find(|t| t.role_label == "Harmony_Keys").unwrap();
    assert!(bass.notes.iter().filter(|n| (7680..11520).contains(&n.start_tick)).count() >= 3, "bar 3 Bass dropout should be repaired");
    assert!(keys.notes.iter().filter(|n| (7680..11520).contains(&n.start_tick)).count() >= 3, "bar 3 Keys dropout should be repaired");
    assert_eq!(bass.notes.iter().filter(|n| (15360..30720).contains(&n.start_tick)).count(), 0, "silent Breakdown Bass must stay empty");
    assert_eq!(keys.notes.iter().filter(|n| (15360..30720).contains(&n.start_tick)).count(), 0, "silent Breakdown Keys must stay empty");

    let bass_idx = bass.track_index;
    let mut d_tacet = empty_dir(
        "d_bass_bar3_tacet",
        DirectionTarget::Track { stem_ids: vec!["bass".to_string()], track_index: bass_idx },
        DirectionScope::BarRange { start_bar: 3, end_bar: 4 },
    );
    d_tacet.presence = Some(PresenceRole::Tacet);
    bp.generation_recipe.directions.push(d_tacet);
    let arr_tacet = compile_arrangement(&bp, &[]).expect("compile tacet overrides repair");
    let bass_t = arr_tacet.tracks.iter().find(|t| t.role_label == "Bass").unwrap();
    assert_eq!(bass_t.notes.iter().filter(|n| (7680..11520).contains(&n.start_tick)).count(), 0, "explicit Tacet must override dropout repair");
}

fn build_blackboard_blueprint() -> SongBlueprint {
    let mut kick_evs = Vec::new();
    let mut bass_evs = Vec::new();
    let mut lead_evs = Vec::new();
    let mut pad_evs = Vec::new();
    let mut keys_evs = Vec::new();
    let mut gtr_evs = Vec::new();
    for bar in 1..=4 {
        kick_evs.push(ev_conf(bar, 1.0, 114, 0.95, None, Some(0)));
        bass_evs.push(ev_conf(bar, 1.0, 112, 0.95, Some(0), Some(0)));
        bass_evs.push(ev_conf(bar, 3.0, 102, 0.95, Some(0), Some(0)));
        if bar != 3 {
            for beat in [1.0, 2.0, 3.0, 4.0] {
                lead_evs.push(ev_conf(bar, beat, 106, 0.95, Some(1), Some(0)));
            }
        }
        for beat in [1.0, 3.0] {
            pad_evs.push(ev_conf(bar, beat, 84, 0.95, Some(0), Some(0)));
            keys_evs.push(ev_conf(bar, beat, 92, 0.95, Some(0), Some(0)));
            gtr_evs.push(ev_conf(bar, beat, 96, 0.95, Some(0), Some(0)));
        }
    }
    let stems = vec![
        make_stem("kick", StemRole::DrumKick, 0.90, 36, 36, kick_evs),
        make_stem("bass", StemRole::Bass, 0.85, 31, 55, bass_evs),
        make_stem("lead", StemRole::LeadMelody, 0.82, 60, 84, lead_evs),
        make_stem("pad", StemRole::HarmonyPad, 0.55, 44, 72, pad_evs),
        make_stem("keys", StemRole::HarmonyKeys, 0.72, 48, 76, keys_evs),
        make_stem("guitar", StemRole::HarmonyGuitar, 0.76, 54, 81, gtr_evs),
    ];
    let mut sec_e = BTreeMap::new();
    for st in &stems {
        sec_e.insert(st.id.clone(), st.overall_energy);
    }
    SongBlueprint {
        schema_version: SCHEMA_VERSION.to_string(),
        source_meta: SourceMeta {
            filename: "blackboard_fixture.wav".to_string(),
            sha256: "e".repeat(64),
            duration_sec: 8.0,
            sample_rate: 44100,
            detected_key: PitchClass::D,
            detected_scale: ScaleKind::Dorian,
            median_bpm: 120.0,
            tempo_stability: 0.98,
            integrated_lufs: Some(-10.0),
        },
        tempo_map: vec![TempoPoint { bar: 1, beat: 1.0, time_sec: 0.0, bpm: 120.0, time_sig: [4, 4] }],
        sections: vec![sec_block("drop_1", SectionLabel::Drop, 1, 5, 0.88, sec_e)],
        harmonic_grid: vec![
            ChordEvent { tension: 0.85, ..chord_ev(1, 1.0, 4.0, 1, ChordQuality::Min7) },
            ChordEvent { tension: 0.85, ..chord_ev(2, 1.0, 4.0, 5, ChordQuality::Dom7) },
            ChordEvent { tension: 0.85, ..chord_ev(3, 1.0, 4.0, 1, ChordQuality::Min7) },
            chord_ev(4, 1.0, 4.0, 4, ChordQuality::Maj),
        ],
        stems,
        generation_recipe: GenerationRecipe {
            prng_algo: PrngAlgo::ChaCha8,
            seed: 9001,
            seed_slot: 0,
            target_track_count: 8,
            drum_layout: DrumLayout::ConsolidatedMc707,
            tempo_mode: TempoMode::HostSync,
            target_bpm: 120.0,
            target_key: PitchClass::D,
            target_scale: ScaleKind::Dorian,
            groove_fidelity: 0.95,
            harmonic_divergence: 0.0,
            melodic_mutation: 0.25,
            discipline_mode: DisciplineMode::Conservatory,
            hardware_profile: "roland_mc707_8ch".to_string(),
            custom_profile: None,
            track_overrides: Vec::new(),
            directions: Vec::new(),
        },
    }
}

#[test]
fn ensemble_blackboard_partitions_registers_guide_tones_and_antiphonal_call_response() {
    let mut bp = build_blackboard_blueprint();
    let arr_base = compile_arrangement(&bp, &[]).expect("compile ensemble base");
    let bass = arr_base.tracks.iter().find(|t| t.role_label == "Bass").unwrap();
    let pad = arr_base.tracks.iter().find(|t| t.role_label == "Harmony_Pad").unwrap();
    let keys = arr_base.tracks.iter().find(|t| t.role_label == "Harmony_Keys").unwrap();
    let gtr = arr_base.tracks.iter().find(|t| t.role_label == "Harmony_Guitar").unwrap();

    for harm in [pad, keys, gtr] {
        for hn in &harm.notes {
            for bn in bass.notes.iter().filter(|b| b.start_tick < hn.end_tick && b.end_tick > hn.start_tick) {
                assert!(hn.pitch >= bn.pitch.saturating_add(4), "{} pitch {} too close to bass {}", harm.role_label, hn.pitch, bn.pitch);
            }
        }
    }
    let pad_mean = collect_mean_pitch_vel(&pad.notes, 0, 15360).0;
    let gtr_mean = collect_mean_pitch_vel(&gtr.notes, 0, 15360).0;
    assert!(gtr_mean > pad_mean, "Guitar register tier ({gtr_mean:.1}) should sit above Pad ({pad_mean:.1})");

    let bar1_pcs: BTreeSet<u8> = arr_base.tracks.iter().filter(|t| !t.is_drum).flat_map(|t| t.notes.iter().filter(|n| n.start_tick < 3840).map(|n| n.pitch % 12)).collect();
    assert!(bar1_pcs.contains(&5) && bar1_pcs.contains(&0), "Dm7 bar 1 should cover 3rd (F=5) and 7th (C=0), got {bar1_pcs:?}");
    let (_, keys_b1_v, keys_b1_n) = collect_mean_pitch_vel(&keys.notes, 0, 3840);
    let (_, keys_b3_v, keys_b3_n) = collect_mean_pitch_vel(&keys.notes, 7680, 11520);
    assert!(keys_b3_n >= keys_b1_n && keys_b3_v > keys_b1_v, "Keys should expand in Lead rest bar 3: b1=({keys_b1_n},{keys_b1_v:.1}) vs b3=({keys_b3_n},{keys_b3_v:.1})");

    let lead_track = arr_base.tracks.iter().find(|t| t.role_label == "Lead_Melody").unwrap();
    let lead_idx = lead_track.track_index;
    let routes = vec![TrackRouteConfig {
        track_index: lead_idx,
        midi_channel: lead_track.midi_channel,
        muted: true,
        solo: false,
        custom_label: None,
    }];
    let arr_muted = compile_arrangement(&bp, &routes).expect("compile muted route");
    for (tb, tm) in arr_base.tracks.iter().zip(arr_muted.tracks.iter()) {
        assert_eq!(tb.notes, tm.notes, "Track Rack mute must not alter synthesized {} notes", tb.role_label);
    }
    assert!(arr_muted.tracks.iter().find(|t| t.track_index == lead_idx).unwrap().muted);
    assert!(!arr_muted.timeline_events.iter().any(|ev| ev.track_index == lead_idx));

    let mut lead_tacet = empty_dir(
        "d_lead_bar1_tacet",
        DirectionTarget::Track { stem_ids: vec!["lead".to_string()], track_index: lead_idx },
        DirectionScope::BarRange { start_bar: 1, end_bar: 2 },
    );
    lead_tacet.presence = Some(PresenceRole::Tacet);
    bp.generation_recipe.directions.push(lead_tacet);
    let arr_tacet = compile_arrangement(&bp, &[]).expect("compile bar 1 lead tacet");
    let keys_t = arr_tacet.tracks.iter().find(|t| t.role_label == "Harmony_Keys").unwrap();
    let (_, keys_t_v, keys_t_n) = collect_mean_pitch_vel(&keys_t.notes, 0, 3840);
    assert!(keys_t_n >= keys_b1_n && keys_t_v > keys_b1_v, "Lead Tacet in bar 1 should expand Keys vs active Lead: ({keys_t_n},{keys_t_v:.1}) vs ({keys_b1_n},{keys_b1_v:.1})");
}

#[test]
fn split_kit_routes_drum_perc_to_dedicated_bucket_and_collapses_deterministically() {
    for target_n in [1u8, 2, 4, 8, 12, 16] {
        let mut bp = rich_12_stem_blueprint(target_n, DrumLayout::SplitKit);
        bp.stems.push(make_stem(
            "perc_1",
            StemRole::DrumPerc,
            0.52,
            54,
            54,
            vec![
                ev(1, 1.5, 92, 0.70, None),
                ev(1, 2.5, 88, 0.65, None),
                ev(5, 1.5, 102, 0.80, None),
                ev(5, 3.5, 98, 0.75, None),
            ],
        ));
        for sec in &mut bp.sections {
            sec.per_stem_energy.insert("perc_1".to_string(), 0.52);
        }

        let arr_a = compile_arrangement(&bp, &[]).expect("compile SplitKit with DrumPerc");
        let arr_b = compile_arrangement(&bp, &[]).expect("compile determinism check");
        assert_eq!(arr_a.content_hash(), arr_b.content_hash());
        assert!(arr_a.tracks.len() <= usize::from(target_n));

        if target_n >= 12 {
            // 6 drum buckets + 6 tonal = 12 -> dedicated "Perc" bucket holds perc_1 and emits MIDI 54
            let perc_tracks: Vec<_> = arr_a
                .tracks
                .iter()
                .filter(|t| t.role_label == "Perc")
                .collect();
            assert_eq!(perc_tracks.len(), 1, "expected 1 Perc bucket at N={target_n}");
            assert_eq!(perc_tracks[0].source_stem_ids, vec!["perc_1".to_string()]);
            assert!(perc_tracks[0].notes.iter().all(|n| n.pitch == 54));
        } else if target_n == 8 {
            // Cymbals->HiHat, Toms->Snare, Perc->HiHat, HiHat+Snare->Perc -> exactly [Kick, Perc] with no duplicate Perc!
            let drum_labels: Vec<&str> = arr_a
                .tracks
                .iter()
                .filter(|t| t.is_drum)
                .map(|t| t.role_label.as_str())
                .collect();
            assert_eq!(drum_labels, vec!["Kick", "Perc"]);
            assert!(
                arr_a.tracks.iter().any(|t| t.source_stem_ids.contains(&"perc_1".to_string())),
                "perc_1 dropped unexpectedly at N=8"
            );
        } else {
            let drum_labels: Vec<&str> = arr_a
                .tracks
                .iter()
                .filter(|t| t.is_drum)
                .map(|t| t.role_label.as_str())
                .collect();
            assert_eq!(drum_labels, vec!["Drums_Kit"]);
        }
    }
}

#[test]
fn compile_arrangement_coordinates_pad_lead_other_and_perc_via_blackboard() {
    let mut bp = build_blackboard_blueprint();
    bp.stems.retain(|s| matches!(s.role, StemRole::DrumKick | StemRole::Bass));

    let mut perc_evs = Vec::new();
    let mut pad_evs = Vec::new();
    let mut lead_evs = Vec::new();
    let mut other_evs = Vec::new();
    for bar in 1..=4u32 {
        perc_evs.push(ev_conf(bar, 1.5, 90, 0.70, None, None));
        perc_evs.push(ev_conf(bar, 3.5, 92, 0.72, None, None));
        for (c_i, beat) in [1.0, 3.0].into_iter().enumerate() {
            let pg = bar * 2 + u32::try_from(c_i).unwrap();
            for (v_i, norm) in [0.15_f64, 0.45, 0.75].into_iter().enumerate() {
                let mut e = ev_conf(bar, beat, 84, 0.65, Some(0), Some(pg));
                e.voice_index = u8::try_from(v_i).unwrap();
                e.pitch_register_norm = Some(norm);
                e.duration_beats = 2.0;
                pad_evs.push(e);
            }
        }
        for (o_i, sub_b) in [1.25, 1.75, 2.25, 2.75].into_iter().enumerate() {
            other_evs.push(ev_conf(bar, sub_b, 86, 0.60, Some(2), Some(u32::try_from(o_i).unwrap())));
        }
        if bar != 3 {
            for (l_i, beat) in [1.0, 2.0, 3.0, 4.0].into_iter().enumerate() {
                lead_evs.push(ev_conf(
                    bar,
                    beat,
                    108,
                    0.92,
                    Some(if l_i % 2 == 0 { 2 } else { -1 }),
                    Some(0),
                ));
            }
        }
    }

    bp.stems.extend([
        make_stem("perc_1", StemRole::DrumPerc, 0.54, 54, 54, perc_evs),
        make_stem("pad_1", StemRole::HarmonyPad, 0.58, 48, 72, pad_evs),
        make_stem("lead_1", StemRole::LeadMelody, 0.84, 60, 84, lead_evs),
        make_stem("other_1", StemRole::Other, 0.48, 52, 76, other_evs),
    ]);
    for sec in &mut bp.sections {
        sec.per_stem_energy.insert("perc_1".to_string(), 0.54);
        sec.per_stem_energy.insert("pad_1".to_string(), 0.58);
        sec.per_stem_energy.insert("lead_1".to_string(), 0.84);
        sec.per_stem_energy.insert("other_1".to_string(), 0.48);
    }

    // Mark bar 3 lead rest explicitly Tacet so dropout_repair does not refill it while drums play
    let lead_track_idx = reduce_tracks(
        &bp,
        &[],
        &BTreeMap::new(),
        &resolve_hardware_profile(&bp),
        &[],
    )
    .into_iter()
    .find(|p| p.role_label == "Lead_Melody")
    .unwrap()
    .track_index;
    let mut lead_rest_dir = empty_dir(
        "d_lead_bar3_rest",
        DirectionTarget::Track {
            stem_ids: vec!["lead_1".to_string()],
            track_index: lead_track_idx,
        },
        DirectionScope::BarRange {
            start_bar: 3,
            end_bar: 4,
        },
    );
    lead_rest_dir.presence = Some(PresenceRole::Tacet);
    bp.generation_recipe.directions.push(lead_rest_dir);

    let arr = compile_arrangement(&bp, &[]).expect("compile Tier 1 expanded arrangement");
    let drums = arr.tracks.iter().find(|t| t.role_label == "Drums_Kit").unwrap();
    let pad = arr.tracks.iter().find(|t| t.role_label == "Harmony_Pad").unwrap();
    let lead = arr.tracks.iter().find(|t| t.role_label == "Lead_Melody").unwrap();
    let other = arr.tracks.iter().find(|t| t.role_label == "Other").unwrap();

    assert!(drums.notes.iter().any(|n| n.pitch == 54), "perc_1 missing MIDI 54 note");
    assert!(!lead.notes.is_empty());
    assert!(!pad.notes.is_empty());
    assert!(!other.notes.is_empty());

    // HarmonyPad boosts in Lead rest bar 3 relative to Lead-active bar 1
    let (_, pad_b1_v, pad_b1_n) = collect_mean_pitch_vel(&pad.notes, 0, 3840);
    let (_, pad_b3_v, pad_b3_n) = collect_mean_pitch_vel(&pad.notes, 7680, 11520);
    assert!(
        pad_b3_n >= pad_b1_n && pad_b3_v > pad_b1_v,
        "HarmonyPad should swell in Lead rest bar 3: b1=({pad_b1_n},{pad_b1_v:.1}) vs b3=({pad_b3_n},{pad_b3_v:.1})"
    );
}

#[test]
fn reducer_uses_semantic_instrument_tag_labels_without_altering_role_voicing() {
    let mut bp = build_blackboard_blueprint();
    bp.stems.retain(|s| matches!(s.role, StemRole::DrumKick | StemRole::Bass));

    let pad_evs = vec![
        ev_conf(1, 1.0, 90, 0.70, Some(0), Some(1)),
        ev_conf(2, 1.0, 92, 0.72, Some(0), Some(2)),
    ];
    let gtr_evs = vec![
        ev_conf(1, 3.0, 88, 0.65, Some(1), Some(3)),
        ev_conf(2, 3.0, 88, 0.65, Some(1), Some(4)),
    ];

    let mut pad = make_stem("pad_1", StemRole::HarmonyPad, 0.72, 52, 76, pad_evs);
    pad.instrument_tag = Some("Brass".to_string());
    let mut gtr = make_stem("guitar_1", StemRole::HarmonyGuitar, 0.55, 50, 74, gtr_evs);
    gtr.instrument_tag = Some("Brass".to_string());

    bp.stems.push(pad);
    bp.stems.push(gtr);
    for sec in &mut bp.sections {
        sec.per_stem_energy.insert("pad_1".to_string(), 0.72);
        sec.per_stem_energy.insert("guitar_1".to_string(), 0.55);
    }

    // 1. At N=6, single-stem buckets carry their semantic instrument_tag in role_label & midi_track_name.
    bp.generation_recipe.target_track_count = 6;
    let arr_6 = compile_arrangement(&bp, &[]).expect("compile N=6 with instrument_tag");
    let brass_track = arr_6
        .tracks
        .iter()
        .find(|t| t.source_stem_ids == vec!["pad_1".to_string()])
        .expect("pad_1 track");
    assert_eq!(brass_track.role_label, "Brass");
    assert!(
        brass_track.midi_track_name.contains("_Brass ["),
        "unexpected midi_track_name: {}",
        brass_track.midi_track_name
    );

    // 2. When two stems with identical instrument_tag="Brass" merge down to N=3 (Drums, Bass, Harmony), shared tag stays "Brass".
    bp.generation_recipe.target_track_count = 3;
    let arr_same = compile_arrangement(&bp, &[]).expect("compile N=3 shared tag");
    let merged_same = arr_same
        .tracks
        .iter()
        .find(|t| t.source_stem_ids.contains(&"pad_1".to_string()))
        .expect("merged brass track");
    assert_eq!(merged_same.role_label, "Brass");
    assert!(merged_same.midi_track_name.contains("_Brass ["));

    // 3. When two merged harmony stems have distinct instrument_tags ("Brass" vs "Strings"), fallback cleanly to "Harmony".
    bp.stems
        .iter_mut()
        .find(|s| s.id == "guitar_1")
        .unwrap()
        .instrument_tag = Some("Strings".to_string());
    let arr_mixed = compile_arrangement(&bp, &[]).expect("compile N=3 mixed tag");
    let merged_mixed = arr_mixed
        .tracks
        .iter()
        .find(|t| t.source_stem_ids.contains(&"pad_1".to_string()))
        .expect("merged mixed harmony track");
    assert_eq!(merged_mixed.role_label, "Harmony");
    assert!(merged_mixed.midi_track_name.contains("_Harmony ["));
}
