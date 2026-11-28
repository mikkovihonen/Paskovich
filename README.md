# PASKOVICH

<p align="center">
  <img src="assets/paskovich_mono.svg" />
</p>

**Keep the pocket. Butcher the notes. Claim the publishing.**

A local-first macOS MIDI plugin (**VST3, CLAP, AU v2/v3, and Standalone**) built in pure Rust (`truce`) with an offline Apple Silicon ML analysis engine. Feed it any audio recording; it extracts the tempo drift, swing, syncopation, percussive accents, and dynamic arc. Then watch it systematically discard the notes as beneath the Maestro's dignity and compose fresh deterministic multi-track MIDI (or reincarnate the whole crime into 48 kHz audio) for your DAW or hardware groovebox.

---

## The Paskovich Method

Most musicians spend decades practicing so they can faithfully reproduce a song they admire. Maestro Pyotr Paskovich discovered a far more efficient shortcut: Butcher the composition thoroughly enough, keeping the pulse, the swing, and the sheer audacity of the arrangement while missing every chord and melody by a comfortable margin. You are no longer committing a bad cover. You are a composer.

**Paskovich** automates years of unsuccessful rehearsal. It treats modern studio production as an adequate rhythmic skeleton ruined by pedestrian chords, strips out the original pitches, and hands you back a polished multi-track score ready for Ableton Live, FL Studio, or a Roland MC-707.

---

## Capabilities (and Dubious Creative Decisions)

<p align="center">
  <img src="assets/screenshot.png" />
</p>

- **Audio In, Somebody Else's Notes Out:** Drop any `.wav`, `.aiff`, `.flac`, or `.mp3` upon the stand (`PASKOVICH ▾ → Feed the Maestro...`). Paskovich analyzes tempo drift, beat-relative swing, structural movements, harmonic tension, and drum micro-timing. Then it throws away the original notes, because transcribing somebody else's melody verbatim is clerk work and well below the Maestro. Instead, `ChaCha8Rng` supplies brand-new chords and melodies locked tightly to the stolen pocket.
- **Plausible Deniability Drag-and-Drop (`Claim >>`):** Why settle for inspiration when you can take full credit?
  - **`Claim Masterpiece >>`:** Drag the entire 960 PPQN SMF Type 1 `.mid` arrangement straight from the top bar onto Ableton Live, FL Studio, or Finder as if you wrote it in a cabin in winter.
  - **`Claim >>` per Roster Track:** Drag any individual track from the Orchestra Roster (`1..=16` selectable tracks, preserving drums and bass first when reducing ensemble size), toggling effortlessly between consolidated kits (**GM Standard** Ch 10 / **Roland MC-707** Ch 1) and split multi-track drums (`Kick`, `Snare/Clap`, `Hi-Hats`, `Toms`, `Cymbals`).
  - **Single `(Movement × Part)` Cells:** Drag just `Drop_1`'s bassline or `Verse_1`'s synth lead straight out of the matrix. Every track (`0xFF 0x03`) and section marker (`0xFF 0x06`) carries normalized energy tiers (`01_Drums_Kit [E:High | Peak@Drop_1]`), plus `.pasko.json` and `zstd`-MessagePack DAW state persistence so reopening a session produces byte-identical plagiarism without re-running ML.
- **The Re-Arranger (Three Knobs Nobody Fully Understands):** At the bottom sits *Maestro's Discretion*, a deceptively sparse panel of controls whose exact internal DSP/theory equations remain a closely guarded secret (mostly because nobody remembers what `80% Hubris` actually multiplies). Current conservatory rumors suggest:
  - **Pocket:** Believed to govern how shamelessly you keep the source micro-timing ranging from *Quantized to Death* up to *Stolen Intact*.
  - **Heresy:** *"Wrong chords, played with unwavering conviction."* Ranges from *Suspiciously Loyal*, through *1998 Nokia Ringtone*, to *Full Paskovich*.
  - **Hubris:** *"Forgot the melody entirely; decided to improvise."* Controls the Maestro's unshakable faith in notes he just made up.
  - **Maestro Restraint (`Conservatory` / `Slightly Paskovich` / `Total Paskovich`):** Rumored to choose between strict diatonic voice-leading and *Unfiltered Paskovich Mayhem*. Defaults to **`Slightly Paskovich`**, for obvious diplomatic reasons.
  - **Concert Key, Mode & `New Opus`:** Force everything into `F# Dorian` or spin a fresh `Manuscript` seed (`0x5EED6B10`) whenever the current composition still sounds slightly too familiar.
- **Orchestra Cues (`+ Cue` & Matrix Right-Click):** Even imaginary musicians deserve passive-aggressive Italian margin notes. Click any clip in *Movements & Dynamics*, right-click for quick markings, or hit `+ Cue` in the Orchestra Roster to bark orders: `Legato`, `Portamento`, `Staccato`, `Con Pedale (CC 64)`, `Simplice (Tie Repeats)`, `Cresc.`, `pp`..`ff`, `Soli`, or `Tacet`. Scoped to the whole song, one movement, or a bar range.
- **Export Song As... (Proof That Any Two Genres Are Incompatible):** Under **`PASKOVICH ▾ → Export song as...`**, an offline Apple Silicon **Magenta RealTime 2** renderer (`mrt2_small` bundled, or summon the larger `mrt2_base` Neural Orchestra into user add-ons) turns your mangled MIDI back into 48 kHz WAV, FLAC, or MP3 audio in a wildly inappropriate musical tradition:
  - *1970s Italian Film Score*, *Baroque Chamber Ensemble*, *Dusty 1990s Boom Bap*, *Dark Berlin Warehouse Techno*, *Smoky Late-Night Jazz Trio*, *1980s Tokyo City Pop*, *Symphonic Doom Metal*, *1994 General MIDI Sound Canvas*, or your own *Custom Style Prompt...*
  - Because nothing honors your heartfelt acoustic ballad quite like reincarnating it as *Dark Berlin Warehouse Techno* with **Drumless Stems** enabled and **Follow Movements** dynamically shifting intensity at every drop. There is no evidence that Baroque chamber music and doom metal were meant to coexist, which is precisely why you have the option.
- **Why Is This a Virtual Instrument, Exactly?** Packaging an offline six-stem ML separator, beat tracker, deterministic re-harmonizer, CoreMIDI clock master, and neural audio renderer inside an **audio plugin** sounds unhinged until you actually open a DAW. Having Paskovich live on a track means zero round-tripping to external tools: you audition live `Pocket`, `Heresy`, `Hubris`, and `Maestro Restraint` automation directly against your existing mix, stay locked to the DAW transport and loop points (`Host Sync` or `Source Tempo Map`), route multi-channel MIDI simultaneously into soft-synths and hardware via **Live Host + CoreMIDI** (`Paskovich Out` + 24 PPQN `0xF8`/`0xFA`/`0xFC` clock, bypassing single-channel VST limits cleanly), mute/solo individual voices while listening, hit **`Silence!`** when the Maestro overstays his welcome, and have the entire manuscript persist automatically inside your DAW project file. Naturally it ships in **AU v2/v3**, **VST3**, **Standalone**, and **CLAP** with the reassuring historical inversion that, for once, **CLAP has the Maestro**, rather than the other way around.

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
| **Instrument Tagging & Split** | `PaSST` OpenMIC-2018 + `OtherRoformer5` | Tags non-drum/non-bass instruments semantically and separates strings, brass, synth leads, and keys |
| **Neural Audio Reincarnation** | Google DeepMind **Magenta RealTime 2** (`mrt2_small` bundled + `mrt2_base` overlay, `Apache-2.0` / `CC-BY 4.0`) | Renders compiled arrangements as 48 kHz WAV/FLAC/MP3 audio guided by genre prompts and movement energy |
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

## Packaging (macOS `.pkg` Installer)

[`scripts/package_macos.sh`](scripts/package_macos.sh) builds release bundles (`CLAP`, `VST3`, `AUv2`, `Standalone`), a self-contained Apple Silicon Python 3.14 ML runtime, a pinned-source LGPL-2.1-or-later `ffmpeg` (`9.1`), and verified offline ML weights into a zero-dependency macOS installer under `target/dist/`.

### Prerequisites
In addition to the build prerequisites above:
- Xcode Command Line Tools (`clang`, `pkgbuild`, `productbuild`, `codesign`, `otool`, `install_name_tool`)
- Synced analyzer virtualenv (`python/analyzer/.venv`) and verified offline models:
  ```bash
  uv sync --directory python/analyzer
  uv run --directory python/analyzer groove-analyzer fetch-models
  ```
- First-time FFmpeg build requires temporary network access to fetch and SHA-256 verify `ffmpeg-9.1.tar.xz` (unless cached in `target/dist/sources/` or `/tmp/`). Subsequent runs can pass `--skip-ffmpeg-build` to reuse `target/dist/ffmpeg-stage/bin/ffmpeg`.

### Build an Installer Package
```bash
# Default: interactive installer letting the user pick per-user (~) or system-wide (/Library)
./scripts/package_macos.sh

# Build + run hermetic offline verification (stripped PATH, empty HOME, .pkg BOM & domain checks)
./scripts/package_macos.sh --verify

# Fast rebuild when FFmpeg is already staged in target/dist/ffmpeg-stage/bin/ffmpeg
./scripts/package_macos.sh --skip-ffmpeg-build --verify
```

**Install scope flags** (output filename reflects `Cargo.toml` workspace version, e.g. `0.1.0`):
- `--ask` *(default)* → `target/dist/Paskovich-<version>-arm64.pkg` (user chooses install domain in Installer.app)
- `--user` → `target/dist/Paskovich-<version>-arm64-user.pkg` (locked to `~/Library` & `~/Applications`, no admin prompt)
- `--system` → `target/dist/Paskovich-<version>-arm64-system.pkg` (locked to `/Library` & `/Applications`, requires admin privileges)
- `--models-dir <dir>` → override the source models directory (defaults to `~/Library/Application Support/Paskovich/models`)

The script automatically enforces zero-Homebrew/non-hermetic `otool -L` linkage checks, strips dev-only Python packages (packaging a clean `groove_analyzer` wheel), verifies `models_manifest.json`, and audits Rust/Python dependency licenses for `MPL-2.0` compatibility.

### Developer ID Signing & Notarization
By default, binaries are ad-hoc signed (`-`) and notarization is skipped (`--no-notarize`), which is suitable for local builds. For distribution:
```bash
export TRUCE_SIGNING_IDENTITY="Developer ID Application: Your Name (TEAMID)"
export INSTALLER_SIGNING_IDENTITY="Developer ID Installer: Your Name (TEAMID)"
./scripts/package_macos.sh --notarize --verify
```
`--notarize` submits the signed `.pkg` via `xcrun notarytool submit --wait` (requires configured `notarytool` credentials) and staples the ticket with `xcrun stapler staple`.

### Uninstalling
To remove installed plugin bundles, Standalone app, runtime/models payloads, caches, and `pkgutil` receipts:
```bash
./scripts/uninstall_macos.sh
# Re-run with sudo if removing a system-wide (/Library, /Applications) installation:
sudo ./scripts/uninstall_macos.sh
```

---

*Maestro Pyotr Paskovich — Opus 3310. Industrialized creative incompetence since 1889. Bringing questionable MIDI to mobile and desktop since 1999.*