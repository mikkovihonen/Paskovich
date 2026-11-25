use std::io::{self, Read};

use groove_ir::{PersistedPluginState, SongBlueprint, decode_gbir, encode_gbir};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;

    let blueprint = SongBlueprint::from_json_str(&input)?;
    let state = PersistedPluginState {
        recipe: blueprint.generation_recipe.clone(),
        blueprint: Some(blueprint),
        track_routing: Vec::new(),
    };

    let gbir = encode_gbir(&state)?;
    let decoded = decode_gbir(&gbir)?;
    let bp = decoded
        .blueprint
        .ok_or("decoded GBIR missing blueprint after round-trip")?;
    println!("{}", bp.to_json_string()?);
    Ok(())
}
