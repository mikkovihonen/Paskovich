# SPEC.md — Paskovich Architecture & Implementation Specification

## 1. Product Goal
Paskovich is a local-first macOS MIDI plugin (**VST3, CLAP, AU v2/v3, and Standalone**) built in pure Rust (`truce`) with an offline Python Apple Silicon ML analysis sidecar. It takes any audio track, extracts its structural layout, tempo map, swing, syncopation, percussive accents, harmonic rhythm, and energy profile into a serializable **Song Blueprint IR**, and deterministically synthesizes fresh multi-track MIDI output that preserves the source's rhythmic pocket and energy arc without copying its exact melodies or chords.

### Core Capabilities
- **Any audio in -> multi-track MIDI out** with user-selectable track count (`1..=16`).
- **Dual drum routing:** Consolidated 1-track kit (GM or Roland MC-707 pad mapping) OR split multi-track drum stems (`Kick`, `Snare/Clap`, `Hi-Hats`, `Toms/Perc`, `Cymbals`).
- **Per-track & per-section energy labeling** (`Low`, `Mid`, `High`, `Peak`) embedded in MIDI Track Names (`0xFF 0x03`) and Section Markers (`0xFF 0x06`).
- **Dual output engine:**
  1. Offline SMF Type 1 `.mid` export (full arrangement, single track, or per-section clips via native macOS drag-and-drop and file export).
  2. Live sample-accurate host MIDI output + simultaneous **CoreMIDI virtual port & hardware MIDI output** (for multi-channel DAW routing in Ableton Live / FL Studio and direct Roland MC-707 clock-synced playback).
- **Deterministic state persistence:** Reloading a saved DAW session (`snapshot_into` / `load_state`) or an external `.pasko.json` file reproduces byte-identical MIDI without re-running ML analysis.

---

## 2. Workspace Layout

```text
groove-blueprint/
├── Cargo.toml                         # Rust workspace (resolver = "2")
├── truce.toml                         # Vendor, bundle_id, MIDI FX descriptor
├── AGENTS.md                          # Agent engineering guardrails
├── SPEC.md                            # This specification
├── schema/
│   └── song_blueprint.schema.json     # Canonical SongBlueprint + GenerationRecipe schema
├── profiles/
│   └── roland_mc707.json              # Hardware routing & drum pad map preset
├── crates/
│   ├── groove-ir/                     # Serde IR types, JSON & GBIR (zstd+MsgPack) codec
│   ├── groove-synth/                  # ChaCha8 contour resynth, track reducer, energy labeler
│   ├── groove-midi/                   # midly SMF exporter + midir CoreMIDI dispatcher thread
│   ├── groove-analyzer-bridge/        # Dedicated OS thread spawning uv Python worker + NDJSON IPC
│   ├── groove-macos-drag/             # objc2-app-kit NSDraggingSession MIDI file drag-out
│   └── groove-plugin/                 # truce PluginLogic, Params, state hooks, truce-egui UI
├── python/
│   └── analyzer/                      # uv project (Python 3.14): BS-RoFormer, LarsNet, Beat This!, allin1-mlx, Basic Pitch
└── tests/
    ├── fixtures/                      # Golden JSON blueprints + CC0 electronic & live-drum audio loops
    └── integration_determinism.rs     # End-to-end determinism & state round-trip tests
```

---

## 3. Execution Contexts & Threading Model

| Thread / Process | Owner | Responsibilities | Handoff Mechanism |
|---|---|---|---|
| **Audio Thread (`process`)** | Host / `truce` | Reads `ProcessContext::transport` (`f64`); emits host MIDI into `output_events`; pushes fixed-size `CoreMidiMsg` events to SPSC ring; checks atomic recipe epoch and triggers coalesced rebuilds | Wait-free `ArcSwap` / `crossbeam-queue::ArrayQueue`; zero alloc/free/lock/syscall |
| **CoreMIDI Dispatcher** | `groove-midi` OS Thread | Drains SPSC ring; paces Note On/Off, energy CCs, and 24 PPQN MIDI Clock (`0xF8`/`0xFA`/`0xFC`) via `mach_wait_until`; tracks active notes per channel and flushes All Notes Off on stop/seek | Dedicated high-priority macOS thread using `midir` (`0.11+`) CoreMIDI virtual + hardware ports |
| **Arrangement Compiler** | `truce` `BackgroundTask` (`SERIALIZED = true`) | Runs deterministic `groove-synth` reduction + resynthesis into an immutable `CompiledArrangement` (sorted tick-indexed event table); drops retired arrangements off-thread | Coalesced `spawn_coalescing`; swaps compiled arrangement lock-free to audio thread |
| **ML Analysis Worker** | `groove-analyzer-bridge` OS Thread | Spawns `uv run groove-analyzer analyze ...`, parses NDJSON progress/errors, validates JSON against schema, sends completed `SongBlueprint` to GUI/state layer | Dedicated cancellable OS thread (`std::thread`); NEVER on `truce` shared pool |
| **GUI Thread** | `truce-egui` (`baseview` + `wgpu`) | Draws section energy timeline, track rack, channel/drum routing, knobs; triggers native macOS `NSDraggingSession` drag-out and audio file drop-in | Reads atomic `Params`, `PluginContext`, and immutable UI snapshot |

---

## 4. State Persistence & Wire Format

### 4.1 Automatable Parameters (`#[derive(Params)]`)
All live performance parameters must be atomic and DAW-automatable:
- `groove_fidelity`: float `0.0..=1.0` (default `0.90`)
- `harmonic_divergence`: float `0.0..=1.0` (default `0.65`)
- `melodic_mutation`: float `0.0..=1.0` (default `0.80`)
- `target_track_count`: int `1..=16` (default `8`)
- `drum_layout`: enum (`ConsolidatedGM`, `ConsolidatedMC707`, `SplitKit`)
- `tempo_mode`: enum (`HostSync`, `SourceTempoMap`)
- `seed_slot`: int `0..=127` (combined with base recipe seed so DAW automation can trigger repeatable groove variations)
- `output_mode`: enum (`HostAndCoreMidi`, `HostOnly`, `CoreMidiOnly`)

### 4.2 Embedded DAW Extra Blob (`snapshot_into` / `load_state`)
Use `truce`'s off-thread snapshot publisher pattern (`snapshot_into` / `load_state`) so saving sessions never stalls the audio thread:
- **Binary Envelope:**
  - Bytes `0..4`: ASCII magic `b"GBIR"`
  - Bytes `4..6`: `u16` little-endian format version (`1`)
  - Bytes `6..`: `zstd`-compressed MessagePack (`rmp-serde`) payload of `PersistedPluginState { blueprint: Option<SongBlueprint>, recipe: GenerationRecipe, track_routing: Vec<TrackRouteConfig> }`
- **Hooks:**
  - `PluginLogic::state_changed`: bumps atomic epoch and schedules a `BackgroundTask` arrangement recompile.
  - `EditorUi::state_changed`: refreshes UI section/track caches and repaints.
- **External `.pasko.json`:** Import/Export actions serialize the exact same `SongBlueprint` + `GenerationRecipe` JSON matching `schema/song_blueprint.schema.json`.

---

## 5. Offline Python ML Pipeline (`python/analyzer`)

### 5.1 CLI Contract
```bash
uv run groove-analyzer analyze <input_audio> \
  --out <output_blueprint.json> \
  --work-dir <unique_uuid_dir> \
  --models-dir "$HOME/Library/Application Support/Paskovich/models" \
  --progress-ndjson
```

Stdout emits strictly one JSON object per line (`{"stage": "...", "progress": 0.0..1.0, "message": "..."}`). All library logs go to stderr.

### 5.2 Model Stages (Apple Silicon M2 Max, 100% Offline)
1. **Ingest & Normalize:** Decode via `ffmpeg` to 44.1 kHz stereo float32 WAV inside `<work-dir>/<uuid>.wav`; compute SHA-256 of source file and EBU R128 loudness stats.
2. **Full-Mix 6-Stem Separation:** `BS-RoFormer` 6-stem (`vocals`, `drums`, `bass`, `guitar`, `piano`, `other`) via `bs-roformer-infer` or `audio-separator` on PyTorch MPS (`num_workers=0`, `pin_memory=False`). Fallback option: `htdemucs_6s` if explicitly selected via `--fast`.
3. **Drum Sub-Stem Demixing:** Run `LarsNet` (5-stem drum U-Net) on the isolated `drums` stem to yield `kick`, `snare`, `hihat`, `toms`, `cymbals`.
4. **Beat, Downbeat & Tempo Drift Tracking:** Run `Beat This!` (`beat_this`, `checkpoint_path="final0"`, `dbn=False`) on the full mix to capture both tight electronic grids and expressive live rubato. Derive:
   - `tempo_map`: bar/beat-indexed local BPM entries + time signature (`[4, 4]`, `[3, 4]`, etc.).
   - `tempo_stability`: `1.0 - normalized_iqr(local_bpms)` clamped to `[0.0, 1.0]`.
5. **Functional Structure Analysis:** Run `allin1-mlx` inside `<work-dir>` with `--demix-seed 42` and `--mlx-weights-dir` to predict section boundaries and labels (`intro`, `verse`, `pre_chorus`, `chorus`, `drop`, `bridge`, `breakdown`, `outro`). Snap section boundaries to nearest downbeat.
6. **Per-Stem Onset, Contour, Chords & Energy Extraction:**
   - **Drum sub-stems:** High-resolution onset detection (`librosa.onset.onset_detect` with backtrack + peak RMS velocity + gate length). Classify `closed_hh` vs `open_hh` by decay time (> 140 ms = open). Map each onset to `(bar, beat_pos, microtiming_ratio)` relative to the local beat grid.
   - **Melodic/Bass/Vocal stems:** Run `Basic Pitch` on each isolated stem to extract onset timing, velocity, duration, register bounds (`pitch_register_norm` in `[0.0, 1.0]`), and signed relative `contour_step` (semitone delta direction/magnitude between consecutive events — never emit raw copyrighted melodies directly to MIDI).
   - **Harmonic Grid:** Compute beat-synchronous chroma on non-drum stems to detect chord change timestamps, global `detected_key`/`detected_scale`, functional Roman numeral abstraction, and harmonic `tension` (`0.0..1.0`).
   - **Energy Scoring:** For every `(stem, section)` pair and overall stem/section, compute:
     `energy_score = clamp(0.45 * norm_rms + 0.35 * norm_onset_density + 0.20 * norm_spectral_flux, 0.0, 1.0)`
     Map to tiers: `Low` (`< 0.30`), `Mid` (`0.30..0.60`), `High` (`0.60..0.82`), `Peak` (`>= 0.82`).

---

## 6. Deterministic Synthesis, Track Reduction & Energy Labeling (`groove-synth`)

### 6.1 Rhythm-Locked Contour Resynthesis
All randomness derives exclusively from `ChaCha8Rng::seed_from_u64(hash(recipe.seed, recipe.seed_slot, stem_id))`.

1. **Timing & Groove Fidelity (`g = groove_fidelity`):**
   - For every event, compute effective beat position:
     `effective_beat = beat_pos + g * microtiming_ratio`
   - Preserve `duration_beats`, `velocity`, and `accent_weight` verbatim (scaled softly by section energy preservation).
2. **Harmonic Divergence (`h = harmonic_divergence`):**
   - Retain exact chord change timestamps (`bar`, `beat`, `duration_beats`) and `tension` curve from `harmonic_grid`.
   - Transpose/remap into `target_key` + `target_scale`.
   - At `h = 0.0`: keep functional Roman numeral progression verbatim in target key.
   - At `0.0 < h <= 0.5`: apply diatonic functional substitutions (e.g., `I <-> vi`, `IV <-> ii`, `V <-> vii°`) and 7th/9th extensions proportional to `tension`.
   - At `h > 0.5`: generate a fresh tension-matched chord progression in `target_key` (preferring voice-leading smoothness and resolving at section downbeats) while keeping exact harmonic rhythm.
3. **Melodic & Bass Mutation (`m = melodic_mutation`):**
   - **Bass:** Anchor strong downbeats (`accent_weight >= 0.75`) to chord root (or 5th/3rd at higher `m`), using passing scale tones on off-beat syncopations while preserving exact rhythmic attacks and rests.
   - **Harmony / Keys / Guitar:** Voice current chord tones across the stem's register band, re-triggering on every source percussive strum/comp onset.
   - **Lead / Vocal-derived Melodies:** Walk the target scale/chord tones following the sign and relative leap magnitude of each event's `contour_step`. Higher `m` increases chord-tone re-anchoring freedom and interval mutation probability, guaranteeing fresh melodies that preserve the exact syncopation, phrasing, and percussive bounce.

### 6.2 Deterministic Track Count Reduction
Given source stems and target track count `N` (`1..=16`):
1. **Domain Separation Invariant:** Never merge drum/percussive stems with tonal/melodic stems.
2. **Drum Track Allocation:**
   - If `drum_layout` is `ConsolidatedGM` or `ConsolidatedMC707`: all drum sub-stems merge onto Track 1 (`Drums_Kit`), mapped to GM or MC-707 note numbers.
   - If `drum_layout` is `SplitKit`: start with up to 5 drum tracks (`Kick`, `Snare`, `HiHat`, `Toms`, `Cymbals`). If total tracks exceed `N`, collapse drum tracks in fixed order first: `Cymbals -> HiHat`, then `Toms -> Snare`, then `HiHat + Snare -> Perc`, then all into `Drums_Kit` before touching tonal tracks.
3. **Priority Protection:** Preserve `Drums_Kit` (Track 1) and `Bass` (Track 2) whenever `N >= 2`. (If `N == 1`, output `Drums_Kit` if drums exist, else highest-energy stem.)
4. **Lowest-Energy Compatible Tonal Merges:** While active tracks > `N`, find the lowest `overall_energy` non-protected tonal track and merge it into the closest compatible harmonic group (`Pad/Piano/Guitar/Other -> Harmony`, `Vocal/Lead -> Lead`) with a per-track polyphony voice cap (default `4` voices for harmony, `1` for bass/lead) that keeps highest-velocity/accented notes on collisions.

### 6.3 MIDI Labeling & Export Conventions (`groove-midi`)
- **Resolution:** SMF Type 1, `960` ticks per quarter note (PPQN).
- **Track 0 (Conductor):** Tempo meta-events (`0xFF 0x51`), Time Signature (`0xFF 0x58`), and Section Markers (`0xFF 0x06`) formatted as:
  `{SectionLabel}_{Index} [E:{EnergyTier}]` (e.g., `Drop_1 [E:Peak]`).
- **Instrument Tracks (`1..=N`):** Track Name meta-event (`0xFF 0x03`) formatted as:
  `{TrackNum:02}_{InstrumentRole} [E:{OverallTier} | Peak@{PeakSection}]`
  Example: `01_Drums_Kit [E:High | Peak@Drop_1]`, `02_Bass [E:High | Peak@Chorus_1]`, `04_Harmony [E:Low | Peak@Bridge_1]`.
- **Note Hygiene:** Enforce strict non-overlapping notes per `(channel, pitch)` — emit `NoteOff` at least 1 tick prior to any re-triggered identical pitch, and close all notes cleanly at clip/song end.

---

## 7. `truce-egui` UI & Native macOS Drag-Out

- **Window Size:** Default `1040 x 680` logical points (`760 x 560` minimum), resizable, Concert Hall Noir & Tarnished Brass theme via `truce_egui`.
- **Top Bar:** Portrait emblem + `PASKOVICH` wordmark, source subject summary, **Claim Masterpiece >>** full-song drag chip, audio browse (`Feed the Maestro...`), `.pasko.json` `Open Score` / `Archive Score`, `Ensemble` hardware profile selector (`Roland MC-707`, `GM Standard`, `Custom Routing`), `MIDI Out` CoreMIDI destination dropdown, and `Silence!` MIDI panic button.
- **Three-Row Main Workspace (between Top Bar and Status Bar):**
  1. **Top Row — Movements & Dynamics:** Full-width horizontal section strip color-coded by `energy_tier` (`Low` slate, `Mid` teal, `High` amber, `Peak` crimson) with live playhead indicator, zoom controls (`- / + / Fit`), and a vertically bounded clip matrix where each `(Section, Track)` cell supports drag-out and Score Direction cues.
  2. **Middle Row — Orchestra Roster:** Full-width vertically scrollable track list (`ScrollBarVisibility::VisibleWhenNeeded`, solid scrollbar) filling remaining vertical space between Movements & Dynamics and Maestro's Discretion, with `Score Cues...` modal button and one row per output track showing:
     - `Drag .mid` handle (single-track `.mid` drag-out)
     - Energy dot, track label (`E:High | Peak@Drop_1`), and source stem tags
     - Per-track `Art` articulation dropdown, `+ Cue` modal trigger, MIDI channel selector (`1..=16`), and Mute (`M`) / Solo (`S`) toggles
  3. **Bottom Row — Maestro's Discretion:** Full-width 3-zone control strip docked above the status bar with header `Manuscript` seed + `New Opus` re-roll button:
     - **Zone 1 (Knobs):** `Pocket` (`Groove Fidelity`), `Heresy` (`Harmonic Divergence`), `Hubris` (`Melodic Mutation`)
     - **Zone 2 (Restraint & Size):** `Maestro Restraint` segmented selector (`Conservatory`, `Slightly Paskovich`, `Total Paskovich`), `Orchestra Size (1..16)`, and `Opus Variation (0..127)`
     - **Zone 3 (Routing & Harmony):** `Percussion Seating`, `Conductor Clock`, `Signal Routing`, and `Concert Key & Mode`
- **Status Bar:** Live status line, analysis `ProgressBar` + `Cancel` button while analyzing, and `Op. 3310` About trigger.

---

## 8. Phased Implementation Plan & Empirical Verification Gates

Do not skip phases. Every phase must pass its verification gate before proceeding.

### Phase 0 — Workspace, Schema & IR Codec
- **Tasks:** Initialize Cargo workspace; verify `truce` toolchain versions; implement `crates/groove-ir` (`serde`, JSON, `GBIR` zstd+MsgPack codec); initialize `python/analyzer` with `uv` + Pydantic v2 models matching `schema/song_blueprint.schema.json`.
- **Gate:**
  - `cargo test -p groove-ir` passes JSON + `GBIR` round-trip golden tests.
  - `uv run --directory python/analyzer pytest tests/test_schema_contract.py` validates bidirectional Python <-> Rust JSON parity against `schema/song_blueprint.schema.json`.

### Phase 1 — Pure-Rust Synth, Track Reduction & SMF Export
- **Tasks:** Implement `crates/groove-synth` (rhythm-locked resynth, track reducer, energy labeler, GM & MC-707 drum maps) and SMF Type 1 exporter in `crates/groove-midi` (`midly`).
- **Gate:**
  - `cargo test -p groove-synth -p groove-midi` passes:
    - Determinism hash test: 10 repeated exports + reload produce identical SHA-256 digests.
    - Reduction invariant tests across `N = 1, 2, 4, 8, 12`.
    - SMF validation: valid Track 0 markers, `0xFF 0x03` track labels with energy tags, zero overlapping same-pitch notes, zero unclosed notes.

### Phase 2 — Offline Python ML Sidecar & Rust Bridge
- **Tasks:** Implement `python/analyzer` pipeline (`BS-RoFormer`, `LarsNet`, `Beat This!`, `allin1-mlx`, `Basic Pitch`, unique UUID workdirs, `HF_HUB_OFFLINE=1` mode, model downloader CLI `groove-analyzer fetch-models`) and `crates/groove-analyzer-bridge` (dedicated cancellable OS thread + NDJSON progress parser).
- **Gate:**
  - Generate or include two real short audio fixtures in `tests/fixtures/` (one 124 BPM electronic loop, one acoustic drum loop with tempo drift).
  - Run `groove-analyzer analyze` on both and verify schema-valid blueprints with non-empty drum sub-stems, beat/tempo maps, and section energy labels.
  - `cargo test -p groove-analyzer-bridge` verifies progress streaming, cancellation, and error propagation.

### Phase 3 — Headless `truce` Plugin Core, State & CoreMIDI Engine
- **Tasks:** Implement `crates/groove-plugin` (`PluginLogic`, `Params`, `snapshot_into`/`load_state`, `state_changed`, serialized `BackgroundTask` compiler) and `crates/groove-midi` live CoreMIDI thread (`midir` virtual port + hardware port + 24 PPQN clock + panic/All Notes Off).
- **Gate:**
  - `cargo test -p groove-plugin` using `truce_test::driver!` verifies sample-accurate host MIDI output, transport loop/seek note cleanup, and `assert_state_round_trip` producing identical output events.
  - `cargo test -p groove-plugin --features rt-paranoid` passes `assert_no_audio_alloc` with dealloc checks enabled across playback, param automation, and `load_state`.

### Phase 4 — `truce-egui` UI & Native macOS Drag-Out
- **Tasks:** Build `EditorUi` timeline, track rack, and control panel in `crates/groove-plugin`; implement `crates/groove-macos-drag` (`objc2-app-kit` `NSDraggingSession` + materialized `.mid` `NSURL` writer + self-drop suppression).
- **Gate:**
  - `cargo truce screenshot` / `truce_test::screenshot!` passes for empty, loaded-blueprint, and 8-track MC-707 states.
  - `cargo truce run` launches standalone cleanly on macOS with interactive UI, CoreMIDI virtual port visible in macOS Audio MIDI Setup, and working `.mid` drag-out to Finder/Desktop.

### Phase 5 — Multi-Format Build & DAW Validation
- **Tasks:** Enable `clap`, `vst3`, `au`, `standalone` release builds and verify installation paths.
- **Gate:**
  - `cargo truce build --vst3 --clap --au --standalone` succeeds cleanly.
  - `cargo truce validate` passes `auval`, `pluginval`, and `clap-validator` with zero errors.