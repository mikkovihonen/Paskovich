# PASKOVICH

<p align="center">
  <img src="assets/paskovich_mono.svg" />
</p>

**Keep the pocket. Butcher the notes. Claim the publishing.**

A local-first macOS MIDI plugin (**VST3, CLAP, AU v2/v3, and Standalone**) built in pure Rust (`truce`) with an offline Apple Silicon ML analysis engine. Feed it any audio recording; it extracts the tempo drift, swing, syncopation, percussive accents, and dynamic arc—then systematically replaces the harmony and melody with deterministic multi-track MIDI for your DAW or hardware groovebox.

---

## The Paskovich Method

Most musicians spend decades practicing so they can faithfully reproduce a song they admire. Maestro Pyotr Paskovich discovered a far more efficient shortcut: if you butcher a composition thoroughly enough—keeping the pulse, the swing, and the sheer audacity of the arrangement while missing every chord and melody by a comfortable margin—you are no longer committing a bad cover. You are a composer.

**Paskovich** automates years of unsuccessful rehearsal. It treats modern studio production as an adequate rhythmic skeleton ruined by pedestrian chords, strips out the original pitches, and renders a fresh multi-track score ready for Ableton Live, FL Studio, or a Roland MC-707.

---

## Capabilities

<p align="center">
  <img src="assets/screenshot.png" />
</p>

- **Rhythm-Locked Contour Resynthesis:** Preserves beat-relative micro-timing, swing, syncopation, velocity envelopes, and note durations from the source stems while deterministically generating fresh chord progressions and melodies via `ChaCha8Rng`.
- **Selectable Orchestra Size (`1..=16` Tracks):** Priority-preserving track reduction protects drums and bass first, collapses split percussion before touching tonal layers, and merges lowest-energy compatible melodic parts without crossing percussive and tonal domains.
- **Dual Drum Routing:** Toggle instantly between a consolidated single-track kit (**GM Standard** or **Roland MC-707** pad mapping) and split multi-track drum stems (`Kick`, `Snare/Clap`, `Hi-Hats`, `Toms`, `Cymbals`).
- **Movement & Part Energy Labeling:** Every exported MIDI track (`0xFF 0x03`) and conductor section marker (`0xFF 0x06`) carries normalized energy tiers (`Low`, `Mid`, `High`, `Peak`)—for example, `01_Drums_Kit [E:High | Peak@Drop_1]`.
- **Dual Output Engine:**
  - **Live Host + Direct CoreMIDI:** Sample-accurate host MIDI output alongside a built-in macOS virtual CoreMIDI port (`Paskovich Out`) and direct hardware MIDI output with 24 PPQN MIDI Clock (`0xF8`/`0xFA`/`0xFC`).
  - **Native macOS Drag-and-Drop:** Drag the full arrangement, any single track, or any individual `(Movement × Part)` cell straight from the plugin window onto Ableton Live, FL Studio, or Finder as a 960 PPQN SMF Type 1 `.mid` file.
- **Deterministic Score Persistence:** Saves both the analyzed blueprint and generation recipe directly inside DAW session files (`zstd`-compressed MessagePack) and external `.pasko.json` files. Reopening a project reproduces byte-identical MIDI without re-running ML analysis.

---

## Architecture & Offline ML Stack (Apple Silicon)

Paskovich runs **100% offline** on macOS Apple Silicon (designed for M2 Max / 64 GB unified memory) with zero cloud APIs. Expensive audio analysis runs once on an isolated background worker; all synthesis, track reduction, and live MIDI scheduling run in real-time-safe Rust with zero audio-thread allocations.

| Stage | Engine / Model | Role |
|---|---|---|
| **Full-Mix Stems** | `htdemucs_6s` (`MIT`) / optional `BS-RoFormer` | 6-stem separation (`vocals`, `drums`, `bass`, `guitar`, `piano`, `other`) |
| **Drum Demixing** | Clean-room 6-stem `DrumMaskNet6` (`StemGMD`) | Isolates `kick`, `snare`, `toms`, `hihat`, `ride`, and `crash` |
| **Beat & Tempo Drift** | `Beat This!` (DBN-free) | Tracks rigid electronic grids and expressive live acoustic rubato |
| **Song Structure** | `all-in-one-mlx` (Apple MLX) | Detects movement boundaries (`intro`, `verse`, `chorus`, `drop`, `bridge`, `outro`) |
| **Pitch Contour & Chords** | `Basic Pitch` + Chroma | Extracts harmonic rhythm, tension arcs, and relative pitch contours (discarding raw melodies) |
| **Synthesis & MIDI Core** | Rust (`truce`, `midly`, `midir`) | Deterministic resynthesis, real-time host playback, CoreMIDI clock, and SMF export |

---

## DAW & Hardware Routing

### Ableton Live (Bypassing Single-Channel VST MIDI Limits)
Ableton Live collapses standard plugin MIDI outputs to a single channel. To drive multiple instruments simultaneously while staying locked to Live's transport:
1. Load **Paskovich** on a MIDI track and set **Signal Routing** to `Host + CoreMIDI`.
2. In Ableton Preferences → *Link, Tempo & MIDI*, enable **Track** input on **`Paskovich Out`**.
3. Set each destination instrument track's *MIDI From* to `Paskovich Out` and select Channels `1` through `8`.

### Roland MC-707 (8-Track Groovebox)
1. Select **Ensemble: Roland MC-707 (8ch)** and **Percussion Seating: Consolidated MC-707**.
2. Choose your MC-707 USB MIDI port in **MIDI Out** and set **Conductor Clock** to `Host Sync` (or `Source Tempo Map` in Standalone).
3. Tracks 1–8 route automatically to MIDI Channels 1–8 with MC-707 pad note numbers on Channel 1 and 24 PPQN clock sync.

---

## Building & Validation

### Prerequisites
- macOS on Apple Silicon
- Rust 1.92+ and `cargo-truce`
- Python 3.14 managed via `uv` (`ffmpeg` is built cleanly from pinned sources for packaging)

### License
Paskovich is licensed under the **Mozilla Public License Version 2.0 (`MPL-2.0`)** (see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)).

### Setup & Build
```bash
# 1. Fetch and SHA-256 verify local ML checkpoints (one-time, offline thereafter)
uv run --directory python/analyzer groove-analyzer fetch-models

# 2. Run unit, determinism, and zero-allocation real-time safety tests
cargo test
cargo test -p groove-plugin --features rt-paranoid

# 3. Build all macOS formats (VST3, CLAP, AU v2/v3, Standalone)
cargo truce build --vst3 --clap --au --standalone

# 4. Validate against auval, pluginval, and clap-validator
cargo truce validate

# 5. Launch Standalone
cargo truce run
```

---

*Maestro Pyotr Paskovich — Opus 3310. Industrialized creative incompetence since 1889. Bringing questionable MIDI to mobile and desktop since 1999.*