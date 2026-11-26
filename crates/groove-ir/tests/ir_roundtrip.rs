use std::path::PathBuf;

use groove_ir::{
    EnergyTier, GBIR_MAGIC, GBIR_VERSION, GenerationRecipe, HardwareProfile, IrError,
    PersistedPluginState, SongBlueprint, TrackRouteConfig, decode_gbir, encode_gbir,
};
use serde_json::Value;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn load_schema_validator() -> jsonschema::Validator {
    let schema_path = workspace_root().join("schema/song_blueprint.schema.json");
    let schema_str = std::fs::read_to_string(&schema_path).expect("read schema");
    let schema_json: Value = serde_json::from_str(&schema_str).expect("parse schema JSON");
    jsonschema::draft202012::new(&schema_json).expect("compile draft 2020-12 schema")
}

fn load_golden_json_str() -> String {
    let golden_path = workspace_root().join("tests/fixtures/golden_blueprint.json");
    std::fs::read_to_string(&golden_path).expect("read golden fixture")
}

#[test]
fn golden_blueprint_validates_against_schema_and_roundtrips_json() {
    let validator = load_schema_validator();
    let golden_str = load_golden_json_str();
    let golden_val: Value = serde_json::from_str(&golden_str).expect("parse golden JSON");
    assert!(
        validator.is_valid(&golden_val),
        "golden fixture failed JSON schema validation: {:?}",
        validator
            .iter_errors(&golden_val)
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
    );

    let bp = SongBlueprint::from_json_str(&golden_str).expect("deserialize golden blueprint");
    let re_json = bp.to_json_string().expect("serialize golden blueprint");
    let re_val: Value = serde_json::from_str(&re_json).expect("parse re-serialized JSON");
    assert!(
        validator.is_valid(&re_val),
        "re-serialized blueprint failed JSON schema validation: {:?}",
        validator
            .iter_errors(&re_val)
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
    );

    let bp_again = SongBlueprint::from_json_str(&re_json).expect("re-parse JSON");
    assert_eq!(bp, bp_again);
}

#[test]
fn gbir_roundtrip_with_and_without_blueprint() {
    let golden = SongBlueprint::from_json_str(&load_golden_json_str()).expect("golden");
    let state_with_bp = PersistedPluginState {
        recipe: golden.generation_recipe.clone(),
        blueprint: Some(golden.clone()),
        track_routing: vec![
            TrackRouteConfig {
                track_index: 0,
                midi_channel: 1,
                muted: false,
                solo: false,
                custom_label: Some("MC707_Drums".to_string()),
            },
            TrackRouteConfig {
                track_index: 1,
                midi_channel: 2,
                muted: true,
                solo: false,
                custom_label: None,
            },
        ],
    };

    let bytes = encode_gbir(&state_with_bp).expect("encode GBIR with blueprint");
    assert_eq!(&bytes[0..4], GBIR_MAGIC);
    assert_eq!(u16::from_le_bytes([bytes[4], bytes[5]]), GBIR_VERSION);

    let decoded = decode_gbir(&bytes).expect("decode GBIR with blueprint");
    assert_eq!(decoded, state_with_bp);

    let bytes_again = encode_gbir(&decoded).expect("re-encode GBIR");
    assert_eq!(bytes, bytes_again, "GBIR encoding must be deterministic");

    let empty_state = PersistedPluginState {
        blueprint: None,
        recipe: GenerationRecipe::default(),
        track_routing: Vec::new(),
    };
    let empty_bytes = encode_gbir(&empty_state).expect("encode empty state");
    let decoded_empty = decode_gbir(&empty_bytes).expect("decode empty state");
    assert_eq!(decoded_empty, empty_state);
}

#[test]
fn gbir_rejects_corrupt_magic_version_and_payload() {
    assert!(matches!(
        decode_gbir(b"GBIR"),
        Err(IrError::InvalidHeader(_))
    ));
    assert!(matches!(
        decode_gbir(b"NOPE\x01\x00abc"),
        Err(IrError::InvalidHeader(_))
    ));
    assert!(matches!(
        decode_gbir(b"GBIR\x02\x00abc"),
        Err(IrError::UnsupportedVersion(2))
    ));
    assert!(matches!(
        decode_gbir(b"GBIR\x01\x00not_valid_zstd"),
        Err(IrError::Io(_))
    ));
}

#[test]
fn hardware_profiles_load_cleanly() {
    let profile_path = workspace_root().join("profiles/roland_mc707.json");
    let raw = std::fs::read_to_string(&profile_path).expect("read roland_mc707.json");
    let parsed = HardwareProfile::from_json_str(&raw).expect("parse roland_mc707.json");
    let embedded = HardwareProfile::roland_mc707();
    assert_eq!(parsed, embedded);
    assert_eq!(parsed.profile_id, "roland_mc707_8ch");
    assert_eq!(parsed.default_track_count, 8);
    assert_eq!(parsed.max_tracks, 8);
    assert!(parsed.send_midi_clock);
    assert_eq!(parsed.energy_cc, 74);
    assert_eq!(parsed.drum_note_map.len(), 11);
    assert_eq!(parsed.default_channels.len(), 8);

    let gm = HardwareProfile::gm_standard();
    assert_eq!(gm.profile_id, "gm_standard_16ch");
    assert_eq!(gm.default_channels[0].midi_channel, 10);
}

#[test]
fn validation_rejects_unknown_fields_and_invalid_ranges() {
    let base_val: Value = serde_json::from_str(&load_golden_json_str()).expect("parse golden");

    // Unknown field
    let mut with_extra = base_val.clone();
    with_extra["extra"] = Value::Bool(true);
    assert!(SongBlueprint::from_json_str(&with_extra.to_string()).is_err());

    // Invalid sha256
    let mut bad_sha = base_val.clone();
    bad_sha["source_meta"]["sha256"] = Value::String("abc".to_string());
    assert!(SongBlueprint::from_json_str(&bad_sha.to_string()).is_err());

    // Invalid time_sig denominator
    let mut bad_sig = base_val.clone();
    bad_sig["tempo_map"][0]["time_sig"] = serde_json::json!([4, 3]);
    assert!(SongBlueprint::from_json_str(&bad_sig.to_string()).is_err());

    // Section end_bar <= start_bar
    let mut bad_sec = base_val.clone();
    bad_sec["sections"][0]["start_bar"] = serde_json::json!(5);
    bad_sec["sections"][0]["end_bar"] = serde_json::json!(5);
    assert!(SongBlueprint::from_json_str(&bad_sec.to_string()).is_err());

    // Invalid velocity = 0
    let mut bad_vel = base_val.clone();
    bad_vel["stems"][0]["events"][0]["velocity"] = serde_json::json!(0);
    assert!(SongBlueprint::from_json_str(&bad_vel.to_string()).is_err());

    // NaN check via direct struct validation
    let mut bp = SongBlueprint::from_json_str(&base_val.to_string()).expect("valid bp");
    bp.generation_recipe.groove_fidelity = f64::NAN;
    assert!(bp.validate().is_err());
}

#[test]
fn energy_tier_thresholds_and_recipe_hash_are_deterministic() {
    assert_eq!(EnergyTier::from_score(0.0), EnergyTier::Low);
    assert_eq!(EnergyTier::from_score(0.299), EnergyTier::Low);
    assert_eq!(EnergyTier::from_score(0.30), EnergyTier::Mid);
    assert_eq!(EnergyTier::from_score(0.599), EnergyTier::Mid);
    assert_eq!(EnergyTier::from_score(0.60), EnergyTier::High);
    assert_eq!(EnergyTier::from_score(0.819), EnergyTier::High);
    assert_eq!(EnergyTier::from_score(0.82), EnergyTier::Peak);
    assert_eq!(EnergyTier::from_score(1.0), EnergyTier::Peak);

    let r1 = GenerationRecipe::default();
    let r2 = GenerationRecipe::default();
    assert_eq!(
        r1.deterministic_hash().expect("hash1"),
        r2.deterministic_hash().expect("hash2")
    );
}

fn wrap_gbir_json_as_msgpack(val: &Value) -> Vec<u8> {
    let msgpack = rmp_serde::to_vec_named(val).expect("encode msgpack");
    let compressed = zstd::stream::encode_all(msgpack.as_slice(), 3).expect("compress zstd");
    let mut out = Vec::with_capacity(6 + compressed.len());
    out.extend_from_slice(GBIR_MAGIC);
    out.extend_from_slice(&GBIR_VERSION.to_le_bytes());
    out.extend_from_slice(&compressed);
    out
}

#[test]
fn gbir_rejects_unknown_or_missing_state_fields_while_schema_defaults_work() {
    let golden = SongBlueprint::from_json_str(&load_golden_json_str()).expect("golden");
    let full_state = PersistedPluginState {
        blueprint: Some(golden),
        recipe: GenerationRecipe::default(),
        track_routing: vec![TrackRouteConfig {
            track_index: 0,
            midi_channel: 1,
            muted: false,
            solo: false,
            custom_label: None,
        }],
    };
    let full_val = serde_json::to_value(&full_state).expect("state to value");

    // 1. PersistedPluginState rejects unknown fields and missing required non-Option fields.
    let mut with_extra = full_val.clone();
    with_extra["legacy_field"] = Value::Bool(true);
    assert!(matches!(
        decode_gbir(&wrap_gbir_json_as_msgpack(&with_extra)),
        Err(IrError::MsgPackDecode(_))
    ));

    for missing_key in ["recipe", "track_routing"] {
        let mut partial = full_val.clone();
        partial.as_object_mut().unwrap().remove(missing_key);
        assert!(
            matches!(
                decode_gbir(&wrap_gbir_json_as_msgpack(&partial)),
                Err(IrError::MsgPackDecode(_))
            ),
            "expected decode_gbir to reject missing PersistedPluginState.{missing_key}"
        );
    }

    // 2. TrackRouteConfig rejects unknown fields and missing required non-Option fields.
    let mut route_extra = full_val.clone();
    route_extra["track_routing"][0]["legacy_route"] = Value::Bool(true);
    assert!(matches!(
        decode_gbir(&wrap_gbir_json_as_msgpack(&route_extra)),
        Err(IrError::MsgPackDecode(_))
    ));

    for missing_route_key in ["track_index", "midi_channel", "muted", "solo"] {
        let mut route_partial = full_val.clone();
        route_partial["track_routing"][0]
            .as_object_mut()
            .unwrap()
            .remove(missing_route_key);
        assert!(
            matches!(
                decode_gbir(&wrap_gbir_json_as_msgpack(&route_partial)),
                Err(IrError::MsgPackDecode(_))
            ),
            "expected decode_gbir to reject missing TrackRouteConfig.{missing_route_key}"
        );
    }

    // 3. Schema-defined optional fields on SongBlueprint remain accepted when omitted.
    let mut bp_val: Value = serde_json::from_str(&load_golden_json_str()).expect("parse golden");
    bp_val["source_meta"]
        .as_object_mut()
        .unwrap()
        .remove("integrated_lufs");
    bp_val["harmonic_grid"][0]
        .as_object_mut()
        .unwrap()
        .remove("accidental");
    bp_val["stems"][0]["events"][0]
        .as_object_mut()
        .unwrap()
        .remove("contour_step");
    bp_val["generation_recipe"]
        .as_object_mut()
        .unwrap()
        .remove("track_overrides");

    let validator = load_schema_validator();
    assert!(validator.is_valid(&bp_val));
    assert!(SongBlueprint::from_json_str(&bp_val.to_string()).is_ok());
}
