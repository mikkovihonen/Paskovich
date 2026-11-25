# AGENTS.md — GrooveBlueprint Engineering Guardrails

Read `SPEC.md`, `truce.toml`, `schema/song_blueprint.schema.json`, and `profiles/roland_mc707.json` before writing any code.

## Target Platform & Toolchain
- **OS / Hardware:** macOS on Apple Silicon (M2 Max, 64 GB unified RAM). Do not add Windows, Linux, or iOS workarounds.
- **Rust:** Rust 1.92+ workspace managed with Cargo and `cargo-truce`.
- **Python:** Python 3.14 managed strictly with `uv` (`python/analyzer`).
- **100% Offline Runtime:** No cloud LLM or remote API calls at runtime. Set `HF_HUB_OFFLINE=1` inside the analyzer runtime once local model checkpoints are downloaded and SHA-256 verified.

## Mandatory Toolchain Inspection Before Scaffolding
1. Run `cargo truce --version` and `cargo truce doctor` before editing `Cargo.toml`.
2. Scaffold `crates/groove-plugin` or inspect `cargo truce new` in a temporary directory to match the exact `truce` / `truce-egui` / `truce-test` crate versions and `PluginLogic` trait signatures installed on this machine (do not guess crate major versions).
3. Ensure per-format Cargo features (`clap`, `vst3`, `au`, `standalone`) propagate to `truce/<format>` so `truce::plugin!` emits every host entry-point symbol.

## Hard Real-Time Safety Rules (Zero Exceptions)
1. **No allocations, deallocations, locks, or syscalls in `process()`.** Never create `Vec`, `String`, `Box`, format strings, log to stdout/stderr, spawn threads, or acquire `std::sync::Mutex` inside `process()`.
2. **Off-thread drops only:** Whenever a newly compiled arrangement replaces an old one via lock-free handoff (`crossbeam-queue` or `arc-swap`), send the replaced structure back to a worker thread to be dropped — never drop heap structures on the audio thread.
3. **Do NOT run Python ML on `truce`'s shared `BackgroundTask` pool.** The shared pool serves all `truce` plugin instances in the host and must never block on disk/subprocess I/O. Spawn a dedicated, cancellable plugin-owned OS thread inside `groove-analyzer-bridge` for the `uv` Python sidecar. Use `truce`'s `BackgroundTask` (`const SERIALIZED: bool = true`) strictly for fast, CPU-bound Rust arrangement recompilation.
4. **Verify with `rt-paranoid`:** Include `truce::enable_rt_paranoid!()` gated behind a `rt-paranoid` Cargo feature, enable `truce::rt::set_check_dealloc(true)` in tests, and pass `cargo test --features rt-paranoid` covering steady-state playback, parameter automation, transport seek/loop jumps, and `load_state`.

## Determinism & Anti-Hardcoding Rules
1. **Byte-identical MIDI guarantee:** Given the same `SongBlueprint` + `GenerationRecipe`, `groove-synth` + `groove-midi` MUST emit byte-identical `.mid` files and identical event streams across runs, across restarts, and after DAW state save/reload (`snapshot_into` -> `load_state`).
2. **No nondeterministic iteration:** Never iterate `HashMap` or `HashSet` when generating notes, ordering tracks, or computing hashes. Always use `BTreeMap`, `BTreeSet`, or explicitly sorted `Vec`s, and use `ChaCha8Rng` with explicit seeds.
3. **No fake stubs or hardcoded music:** Never hardcode BPMs, fake beat grids, dummy drum patterns, or mock ML results in production code paths. Test fixtures belong strictly under `tests/fixtures/`.
4. **Exact schema authority:** `schema/song_blueprint.schema.json` is the single source of truth. Both Rust `groove-ir` and Python `analyzer` models must validate cleanly against it in automated tests.

## Apple Silicon ML Guardrails (`python/analyzer`)
1. **Isolate `allin1-mlx` basenames:** `allin1-mlx` keys intermediate byproducts by input file basename. Every analysis job MUST run inside its own unique UUID temp directory with a unique sanitized input filename to prevent artifact collisions.
2. **PyTorch MPS memory hygiene:** On unified memory, always configure `num_workers=0` and `pin_memory=False` to avoid macOS `spawn` memory duplication.
3. **Deterministic demixing:** Pass `--demix-seed` to `allin1-mlx` and fixed seeds where supported, while treating the saved `SongBlueprint` JSON as the immutable ground truth for downstream determinism.

## macOS Drag-and-Drop Guardrails (`crates/groove-macos-drag`)
1. Write materialized `.mid` files to `~/Library/Caches/io.local.grooveblueprint/drag/<recipe_hash>_<scope>.mid` and initiate `NSDraggingSession` with real file `NSURL` pasteboard writers (not lazy `NSFilePromiseProvider`, which some DAWs reject).
2. Suppress audio-file drop handling on the plugin's own `NSView` while an outbound MIDI `NSDraggingSession` is active.

## Execution Discipline
- Complete **one phase at a time** (Phase 0 -> Phase 5 in `SPEC.md`).
- Do NOT advance to the next phase until every verification command for the current phase passes with zero warnings or skipped tests.
- Report exact command outputs, hashes, and validation results after each phase.