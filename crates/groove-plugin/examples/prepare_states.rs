//! Generates deterministic `.pluginstate` blobs for `cargo truce screenshot`
//! and `truce_test::screenshot!` baselines (`loaded_blueprint` & `mc707_8track`).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use groove_ir::{
    ArticulationMark, ChordEvent, ChordQuality, DirectionScope, DirectionTarget, DisciplineMode,
    DrumLayout, DynamicContour, EnergyTier, GenerationRecipe, PitchClass, PrngAlgo, RhythmicEvent,
    SCHEMA_VERSION, ScaleKind, ScoreDirection, Section, SectionLabel, SimpliceMode, SongBlueprint,
    SourceMeta, Stem, StemRole, SubdivisionKind, TempoMode, TempoPoint,
};
use groove_plugin::Plugin;
use truce::core::PluginRuntime as _;
use truce::prelude::*;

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

fn stem(
    id: &str,
    role: StemRole,
    energy: f64,
    lo: u8,
    hi: u8,
    events: Vec<RhythmicEvent>,
) -> Stem {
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

#[allow(clippy::too_many_lines)]
fn mc707_8track_blueprint() -> SongBlueprint {
    let mut e_intro = BTreeMap::new();
    let mut e_build = BTreeMap::new();
    let mut e_drop = BTreeMap::new();
    let mut e_outro = BTreeMap::new();

    let specs = [
        (
            "kick_1",
            StemRole::DrumKick,
            0.91_f64,
            36u8,
            36u8,
            vec![ev(1, 1.0, 112, 0.95, None), ev(5, 1.0, 124, 1.0, None)],
        ),
        (
            "snare_1",
            StemRole::DrumSnare,
            0.82,
            38,
            38,
            vec![ev(1, 2.0, 96, 0.85, None), ev(5, 2.0, 118, 0.95, None)],
        ),
        (
            "chh_1",
            StemRole::DrumClosedHh,
            0.76,
            42,
            42,
            vec![ev(1, 1.5, 84, 0.55, None), ev(5, 1.5, 96, 0.65, None)],
        ),
        (
            "bass_1",
            StemRole::Bass,
            0.85,
            30,
            49,
            vec![
                ev(1, 1.0, 108, 0.92, Some(0)),
                ev(5, 1.0, 120, 0.96, Some(7)),
            ],
        ),
        (
            "keys_1",
            StemRole::HarmonyKeys,
            0.66,
            48,
            72,
            vec![ev(3, 1.0, 90, 0.78, Some(2)), ev(5, 1.0, 104, 0.85, Some(3))],
        ),
        (
            "pad_1",
            StemRole::HarmonyPad,
            0.48,
            48,
            76,
            vec![ev(1, 1.0, 78, 0.65, Some(0)), ev(9, 1.0, 72, 0.6, Some(-2))],
        ),
        (
            "guitar_1",
            StemRole::HarmonyGuitar,
            0.41,
            50,
            74,
            vec![ev(5, 2.5, 88, 0.65, Some(-2))],
        ),
        (
            "lead_1",
            StemRole::LeadMelody,
            0.74,
            60,
            84,
            vec![ev(5, 1.5, 108, 0.88, Some(4)), ev(5, 2.5, 114, 0.92, Some(-3))],
        ),
        (
            "vocal_1",
            StemRole::VocalMelody,
            0.55,
            58,
            82,
            vec![ev(3, 3.0, 96, 0.82, Some(2)), ev(5, 3.0, 102, 0.86, Some(-2))],
        ),
        (
            "other_1",
            StemRole::Other,
            0.34,
            52,
            72,
            vec![ev(3, 2.0, 76, 0.55, Some(1))],
        ),
    ];

    let stems = specs
        .into_iter()
        .map(|(id, role, e, lo, hi, evs)| {
            e_intro.insert(id.to_string(), (e * 0.35).min(1.0));
            e_build.insert(id.to_string(), (e * 0.72).min(1.0));
            e_drop.insert(id.to_string(), e);
            e_outro.insert(id.to_string(), (e * 0.25).min(1.0));
            stem(id, role, e, lo, hi, evs)
        })
        .collect();

    SongBlueprint {
        schema_version: SCHEMA_VERSION.to_string(),
        source_meta: SourceMeta {
            filename: "mc707_club_demo_128bpm.wav".to_string(),
            sha256: "c".repeat(64),
            duration_sec: 22.5,
            sample_rate: 44_100,
            detected_key: PitchClass::FSharp,
            detected_scale: ScaleKind::Minor,
            median_bpm: 128.0,
            tempo_stability: 0.99,
            integrated_lufs: Some(-9.8),
        },
        tempo_map: vec![TempoPoint {
            bar: 1,
            beat: 1.0,
            time_sec: 0.0,
            bpm: 128.0,
            time_sig: [4, 4],
        }],
        sections: vec![
            Section {
                id: "intro_1".to_string(),
                label: SectionLabel::Intro,
                start_bar: 1,
                end_bar: 3,
                energy_score: 0.24,
                energy_tier: EnergyTier::Low,
                per_stem_energy: e_intro,
            },
            Section {
                id: "build_1".to_string(),
                label: SectionLabel::PreChorus,
                start_bar: 3,
                end_bar: 5,
                energy_score: 0.64,
                energy_tier: EnergyTier::High,
                per_stem_energy: e_build,
            },
            Section {
                id: "drop_1".to_string(),
                label: SectionLabel::Drop,
                start_bar: 5,
                end_bar: 9,
                energy_score: 0.91,
                energy_tier: EnergyTier::Peak,
                per_stem_energy: e_drop,
            },
            Section {
                id: "outro_1".to_string(),
                label: SectionLabel::Outro,
                start_bar: 9,
                end_bar: 11,
                energy_score: 0.42,
                energy_tier: EnergyTier::Mid,
                per_stem_energy: e_outro,
            },
        ],
        harmonic_grid: vec![
            ChordEvent {
                bar: 1,
                beat: 1.0,
                duration_beats: 8.0,
                degree: 1,
                accidental: 0,
                quality: ChordQuality::Min7,
                bass_degree: None,
                bass_accidental: 0,
                confidence: 0.95,
                tension: 0.25,
            },
            ChordEvent {
                bar: 3,
                beat: 1.0,
                duration_beats: 8.0,
                degree: 5,
                accidental: 0,
                quality: ChordQuality::Dom7,
                bass_degree: None,
                bass_accidental: 0,
                confidence: 0.95,
                tension: 0.74,
            },
            ChordEvent {
                bar: 5,
                beat: 1.0,
                duration_beats: 16.0,
                degree: 6,
                accidental: 0,
                quality: ChordQuality::Maj7,
                bass_degree: None,
                bass_accidental: 0,
                confidence: 0.95,
                tension: 0.88,
            },
            ChordEvent {
                bar: 9,
                beat: 1.0,
                duration_beats: 8.0,
                degree: 1,
                accidental: 0,
                quality: ChordQuality::Min,
                bass_degree: None,
                bass_accidental: 0,
                confidence: 0.95,
                tension: 0.20,
            },
        ],
        stems,
        generation_recipe: GenerationRecipe {
            prng_algo: PrngAlgo::ChaCha8,
            seed: 0x1070_7070,
            seed_slot: 0,
            target_track_count: 8,
            drum_layout: DrumLayout::ConsolidatedMc707,
            tempo_mode: TempoMode::HostSync,
            target_bpm: 128.0,
            target_key: PitchClass::FSharp,
            target_scale: ScaleKind::Minor,
            groove_fidelity: 0.92,
            harmonic_divergence: 0.65,
            melodic_mutation: 0.80,
            discipline_mode: DisciplineMode::Conservatory,
            hardware_profile: "roland_mc707_8ch".to_string(),
            custom_profile: None,
            track_overrides: Vec::new(),
            directions: vec![
                ScoreDirection {
                    id: "demo_bass_stacc".to_string(),
                    enabled: true,
                    target: DirectionTarget::Track {
                        stem_ids: vec!["bass_1".to_string()],
                        track_index: 1,
                    },
                    scope: DirectionScope::WholeSong,
                    articulation: Some(ArticulationMark::Staccato),
                    dynamic_level: None,
                    dynamic_contour: None,
                    sustain_pedal: None,
                    timing_feel: None,
                    metric_feel: None,
                    octave_shift: None,
                    voicing: None,
                    presence: None,
                    simplice: None,
                },
                ScoreDirection {
                    id: "demo_keys_drop_leg".to_string(),
                    enabled: true,
                    target: DirectionTarget::Track {
                        stem_ids: vec!["keys_1".to_string()],
                        track_index: 2,
                    },
                    scope: DirectionScope::Section {
                        section_id: "drop_1".to_string(),
                    },
                    articulation: Some(ArticulationMark::Legato),
                    dynamic_level: None,
                    dynamic_contour: None,
                    sustain_pedal: None,
                    timing_feel: None,
                    metric_feel: None,
                    octave_shift: None,
                    voicing: None,
                    presence: None,
                    simplice: Some(SimpliceMode::TieRepeats),
                },
                ScoreDirection {
                    id: "demo_tutti_drop_cresc".to_string(),
                    enabled: true,
                    target: DirectionTarget::Tutti,
                    scope: DirectionScope::Section {
                        section_id: "drop_1".to_string(),
                    },
                    articulation: None,
                    dynamic_level: None,
                    dynamic_contour: Some(DynamicContour::Crescendo),
                    sustain_pedal: None,
                    timing_feel: None,
                    metric_feel: None,
                    octave_shift: None,
                    voicing: None,
                    presence: None,
                    simplice: None,
                },
            ],
        },
    }
}

fn monophonic_1track_blueprint() -> SongBlueprint {
    let mut bp = mc707_8track_blueprint();
    bp.source_meta.filename = "Nokia_1998_Sketch.wav".to_string();
    bp.generation_recipe.seed = 0x3310_0001;
    bp.generation_recipe.target_track_count = 1;
    bp.generation_recipe.hardware_profile = "custom".to_string();
    bp.generation_recipe.directions.clear();
    bp
}

fn save_plugin_state(bp: SongBlueprint, out_path: &PathBuf) {
    let mut plugin = Plugin::create();
    plugin.init();
    plugin
        .params()
        .load_blueprint_and_compile(bp, Vec::new(), true)
        .expect("compile blueprint");
    let blob = truce::core::state::snapshot_plugin(&plugin);
    fs::write(out_path, blob).expect("write pluginstate file");
}

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out_dir = manifest_dir.join("test_states");
    fs::create_dir_all(&out_dir).expect("create test_states dir");

    let golden_json = include_str!("../../../tests/fixtures/golden_blueprint.json");
    let golden_bp = SongBlueprint::from_json_str(golden_json).expect("valid golden_blueprint");
    save_plugin_state(golden_bp, &out_dir.join("loaded_blueprint.pluginstate"));
    save_plugin_state(
        mc707_8track_blueprint(),
        &out_dir.join("mc707_8track.pluginstate"),
    );
    save_plugin_state(
        monophonic_1track_blueprint(),
        &out_dir.join("monophonic_1track.pluginstate"),
    );

    println!("Wrote test_states into {}", out_dir.display());
}
