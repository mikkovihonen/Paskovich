use groove_ir::{EnergyTier, SectionLabel, TempoMode};
use groove_synth::{
    CompiledArrangement, CompiledCc, CompiledNote, CompiledSectionMarker, CompiledTempoPoint,
    CompiledTrack, Mrt2DrumMode, Mrt2ExportOptions, Mrt2OutputFormat, Mrt2RenderSpec, PPQN,
};

#[allow(clippy::too_many_lines)]
fn build_synthetic_arrangement() -> CompiledArrangement {
    // Tempo 120 BPM from tick 0..1920 (0.0s .. 1.0s), then 60 BPM from tick 1920..3840 (1.0s .. 3.0s).
    let tempo_events = vec![
        CompiledTempoPoint {
            tick: 0,
            bpm: 120.0,
            time_sig: [4, 4],
        },
        CompiledTempoPoint {
            tick: 1920,
            bpm: 60.0,
            time_sig: [4, 4],
        },
    ];
    let total_ticks = 3840;
    // Piecewise linear curve matching TimingMap/CompiledArrangement semantics:
    // tick 0 -> 0.0s, tick 1920 -> 1.0s (at 120 BPM = 2 beats/sec = 1920 ticks/sec),
    // tick 3840 -> 3.0s (at 60 BPM = 1 beat/sec = 960 ticks/sec).
    let tempo_curve = vec![(0.0, 0.0), (1.0, 1920.0), (3.0, 3840.0)];

    CompiledArrangement {
        ppqn: PPQN,
        total_ticks,
        energy_cc: 74,
        tempo_mode: TempoMode::SourceTempoMap,
        tempo_events,
        tempo_curve,
        section_markers: vec![
            CompiledSectionMarker {
                start_tick: 0,
                end_tick: 1920,
                section_id: "sec_1".to_string(),
                short_name: "Verse_1".to_string(),
                marker_text: "Verse_1 [E:Low]".to_string(),
                label: SectionLabel::Verse,
                energy_score: 0.22,
                energy_tier: EnergyTier::Low,
                cue_tokens: vec!["pp".to_string()],
                has_explicit_tutti: false,
                detail_lines: Vec::new(),
            },
            CompiledSectionMarker {
                start_tick: 1920,
                end_tick: 3840,
                section_id: "sec_2".to_string(),
                short_name: "Drop_1".to_string(),
                marker_text: "Drop_1 [E:Peak]".to_string(),
                label: SectionLabel::Drop,
                energy_score: 0.90,
                energy_tier: EnergyTier::Peak,
                cue_tokens: vec!["ff".to_string(), "Legato".to_string()],
                has_explicit_tutti: true,
                detail_lines: Vec::new(),
            },
        ],
        tracks: vec![
            // Track 0: Active drums (kick 36, ghost hat 42 low accent, accented ride 51 high accent)
            CompiledTrack {
                track_index: 0,
                midi_channel: 1,
                role_label: "Drums_Kit".to_string(),
                midi_track_name: "01_Drums_Kit".to_string(),
                is_drum: true,
                overall_energy: 0.85,
                energy_tier: EnergyTier::Peak,
                peak_section_label: "Drop_1".to_string(),
                max_polyphony: 8,
                muted: false,
                source_stem_ids: vec!["kick_1".to_string()],
                notes: vec![
                    CompiledNote {
                        start_tick: 0,
                        end_tick: 120,
                        pitch: 36,
                        velocity: 110,
                        accent_weight: 0.95,
                    },
                    CompiledNote {
                        start_tick: 480,
                        end_tick: 600,
                        pitch: 42,
                        velocity: 60,
                        accent_weight: 0.30,
                    },
                    CompiledNote {
                        start_tick: 1920,
                        end_tick: 2040,
                        pitch: 51,
                        velocity: 100,
                        accent_weight: 0.80,
                    },
                ],
                control_changes: Vec::new(),
                pitch_bends: Vec::new(),
                clip_cues: Vec::new(),
            },
            // Track 1: Muted drum track (MUST be excluded from drum_hits)
            CompiledTrack {
                track_index: 1,
                midi_channel: 2,
                role_label: "Perc".to_string(),
                midi_track_name: "02_Perc".to_string(),
                is_drum: true,
                overall_energy: 0.4,
                energy_tier: EnergyTier::Mid,
                peak_section_label: "Drop_1".to_string(),
                max_polyphony: 4,
                muted: true,
                source_stem_ids: vec!["perc_1".to_string()],
                notes: vec![CompiledNote {
                    start_tick: 960,
                    end_tick: 1080,
                    pitch: 38,
                    velocity: 120,
                    accent_weight: 0.9,
                }],
                control_changes: Vec::new(),
                pitch_bends: Vec::new(),
                clip_cues: Vec::new(),
            },
            // Track 2: Active tonal track with Con Pedale CC 64 sustain & same-pitch retrigger
            CompiledTrack {
                track_index: 2,
                midi_channel: 3,
                role_label: "Harmony_Pad".to_string(),
                midi_track_name: "03_Harmony_Pad".to_string(),
                is_drum: false,
                overall_energy: 0.72,
                energy_tier: EnergyTier::High,
                peak_section_label: "Drop_1".to_string(),
                max_polyphony: 4,
                muted: false,
                source_stem_ids: vec!["pad_1".to_string()],
                notes: vec![
                    // Note A (pitch 60): released at tick 480, but CC64 is down 0..1918 and next C4 starts at tick 960 -> caps at 959!
                    CompiledNote {
                        start_tick: 0,
                        end_tick: 480,
                        pitch: 60,
                        velocity: 92,
                        accent_weight: 0.75,
                    },
                    // Note B (pitch 64): released at tick 480, no other E4 follows -> extends cleanly to pedal lift tick 1918!
                    CompiledNote {
                        start_tick: 0,
                        end_tick: 480,
                        pitch: 64,
                        velocity: 88,
                        accent_weight: 0.70,
                    },
                    // Note C (pitch 60): re-triggered at tick 960
                    CompiledNote {
                        start_tick: 960,
                        end_tick: 1440,
                        pitch: 60,
                        velocity: 95,
                        accent_weight: 0.80,
                    },
                ],
                control_changes: vec![
                    CompiledCc {
                        tick: 0,
                        cc: 64,
                        value: 127,
                    },
                    CompiledCc {
                        tick: 1918,
                        cc: 64,
                        value: 0,
                    },
                ],
                pitch_bends: Vec::new(),
                clip_cues: Vec::new(),
            },
            // Track 3: Muted tonal track (MUST be excluded from tonal_notes)
            CompiledTrack {
                track_index: 3,
                midi_channel: 4,
                role_label: "Lead_Melody".to_string(),
                midi_track_name: "04_Lead_Melody".to_string(),
                is_drum: false,
                overall_energy: 0.5,
                energy_tier: EnergyTier::Mid,
                peak_section_label: "Verse_1".to_string(),
                max_polyphony: 1,
                muted: true,
                source_stem_ids: vec!["lead_1".to_string()],
                notes: vec![CompiledNote {
                    start_tick: 2400,
                    end_tick: 2880,
                    pitch: 72,
                    velocity: 110,
                    accent_weight: 0.9,
                }],
                control_changes: Vec::new(),
                pitch_bends: Vec::new(),
                clip_cues: Vec::new(),
            },
        ],
        timeline_events: Vec::new(),
    }
}

#[test]
fn mrt2_render_spec_filters_drums_and_muted_tracks_extends_cc64_and_follows_tempo_curve() {
    let arr = build_synthetic_arrangement();
    let opts = Mrt2ExportOptions {
        style_name: "baroque".to_string(),
        style_prompt: "baroque chamber ensemble".to_string(),
        drum_mode: Mrt2DrumMode::FullNeural,
        follow_movements: true,
        output_format: Mrt2OutputFormat::Flac,
        seed: 42,
    };

    let spec = Mrt2RenderSpec::from_arrangement(&arr, &opts);

    // 1. Exact tempo-curved timeline & section timestamps (0..1s @ 120 BPM, 1..3s @ 60 BPM).
    assert!((spec.duration_sec - 3.0).abs() < 1e-6);
    assert_eq!(spec.sections.len(), 2);
    assert!((spec.sections[0].start_sec - 0.0).abs() < 1e-6);
    assert!((spec.sections[0].end_sec - 1.0).abs() < 1e-6);
    assert_eq!(spec.sections[0].energy_tier, "Low");
    assert!((spec.sections[1].start_sec - 1.0).abs() < 1e-6);
    assert!((spec.sections[1].end_sec - 3.0).abs() < 1e-6);
    assert_eq!(spec.sections[1].energy_tier, "Peak");
    assert_eq!(spec.sections[1].cue_tokens, vec!["ff", "Legato"]);

    // 2. Muted tonal & drum tracks strictly excluded; ZERO drum notes (`pitch 36/42/51/38`) in `tonal_notes`.
    assert_eq!(spec.tonal_notes.len(), 3);
    assert!(
        spec.tonal_notes
            .iter()
            .all(|n| n.role_label == "Harmony_Pad" && n.pitch != 36 && n.pitch != 42 && n.pitch != 51)
    );
    assert!(spec.tonal_notes.iter().all(|n| n.pitch != 72));

    // 3. Con Pedale CC 64 extension:
    // - pitch 60 at t=0s extends from 0.25s up to tick 959 (just before re-triggered C4 at 0.50s), NEVER overlapping tick 960!
    // - pitch 64 at t=0s extends to tick 1918 (~0.999s) without restriction.
    let c4_first = spec
        .tonal_notes
        .iter()
        .find(|n| n.pitch == 60 && n.start_sec < 0.1)
        .expect("first C4");
    let c4_second = spec
        .tonal_notes
        .iter()
        .find(|n| n.pitch == 60 && n.start_sec >= 0.49)
        .expect("second C4");
    assert!(c4_first.end_sec > 0.45 && c4_first.end_sec < c4_second.start_sec);

    let e4_note = spec
        .tonal_notes
        .iter()
        .find(|n| n.pitch == 64)
        .expect("sustained E4");
    assert!((e4_note.end_sec - arr.source_sec_at_tick(1918.0)).abs() < 1e-6);

    // 4. Drum hits include only unmuted Track 0 (`3` hits), never muted Track 1 (`pitch 38`),
    //    and mark kick (36) + accented ride (51) as `is_primary_pulse = true` while ghost hat (42) is false.
    assert_eq!(spec.drum_hits.len(), 3);
    assert_eq!(spec.drum_hits[0].pitch, 36);
    assert!(spec.drum_hits[0].is_primary_pulse);
    assert_eq!(spec.drum_hits[1].pitch, 42);
    assert!(!spec.drum_hits[1].is_primary_pulse);
    assert_eq!(spec.drum_hits[2].pitch, 51);
    assert!((spec.drum_hits[2].time_sec - 1.0).abs() < 1e-6);
    assert!(spec.drum_hits[2].is_primary_pulse);
}
