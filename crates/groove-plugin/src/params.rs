//! Parameter definitions and lock-free RT <-> background shared state bridge
//! for the `Paskovich` plugin.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crossbeam_queue::ArrayQueue;
use groove_ir::{
    ArticulationMark, DirectionScope, DirectionTarget, DisciplineMode, DrumLayout, DynamicContour,
    DynamicLevel, GenerationRecipe, HardwareProfile, MetricFeel, OctaveShift, PedalMode,
    PersistedPluginState, PitchClass, PresenceRole, ScaleKind, ScoreDirection, SimpliceMode,
    SongBlueprint, TempoMode, TimingFeel, TrackOverride, TrackRouteConfig, VoicingStyle,
    encode_gbir,
};
use groove_midi::{CoreMidiEngine, CoreMidiPortTarget, CoreMidiSender, DEFAULT_VIRTUAL_PORT_NAME};
use groove_synth::{CompiledArrangement, compile_arrangement, prune_directions_for_blueprint};
use truce::prelude::*;

/// Drum mapping & MIDI channel layout modes exposed to the DAW and UI.
#[derive(ParamEnum, Debug)]
pub enum DrumLayoutParam {
    #[name = "Consolidated GM"]
    ConsolidatedGM,
    #[name = "Consolidated MC-707"]
    ConsolidatedMC707,
    #[name = "Split Kit"]
    SplitKit,
}

impl From<DrumLayoutParam> for DrumLayout {
    #[inline]
    fn from(value: DrumLayoutParam) -> Self {
        match value {
            DrumLayoutParam::ConsolidatedGM => Self::ConsolidatedGm,
            DrumLayoutParam::ConsolidatedMC707 => Self::ConsolidatedMc707,
            DrumLayoutParam::SplitKit => Self::SplitKit,
        }
    }
}

impl From<DrumLayout> for DrumLayoutParam {
    #[inline]
    fn from(value: DrumLayout) -> Self {
        match value {
            DrumLayout::ConsolidatedGm => Self::ConsolidatedGM,
            DrumLayout::ConsolidatedMc707 => Self::ConsolidatedMC707,
            DrumLayout::SplitKit => Self::SplitKit,
        }
    }
}

/// Transport clock synchronization strategy.
#[derive(ParamEnum, Debug)]
pub enum TempoModeParam {
    #[name = "Host Sync"]
    HostSync,
    #[name = "Source Tempo Map"]
    SourceTempoMap,
}

impl From<TempoModeParam> for TempoMode {
    #[inline]
    fn from(value: TempoModeParam) -> Self {
        match value {
            TempoModeParam::HostSync => Self::HostSync,
            TempoModeParam::SourceTempoMap => Self::SourceTempoMap,
        }
    }
}

impl From<TempoMode> for TempoModeParam {
    #[inline]
    fn from(value: TempoMode) -> Self {
        match value {
            TempoMode::HostSync => Self::HostSync,
            TempoMode::SourceTempoMap => Self::SourceTempoMap,
        }
    }
}

/// Output routing destinations for generated MIDI events.
#[derive(ParamEnum, Debug)]
pub enum OutputModeParam {
    #[name = "Host + CoreMIDI"]
    HostAndCoreMidi,
    #[name = "Host MIDI Only"]
    HostOnly,
    #[name = "CoreMIDI Only"]
    CoreMidiOnly,
}

/// Musical restraint / coherence policy governing harmonic discipline and intelligent grid snap.
#[derive(ParamEnum, Debug)]
pub enum DisciplineParam {
    #[name = "Conservatory"]
    Conservatory,
    #[name = "Slightly Paskovich"]
    SlightlyPaskovich,
    #[name = "Total Paskovich"]
    TotalPaskovich,
}

impl From<DisciplineParam> for DisciplineMode {
    #[inline]
    fn from(value: DisciplineParam) -> Self {
        match value {
            DisciplineParam::Conservatory => Self::Conservatory,
            DisciplineParam::SlightlyPaskovich => Self::SlightlyPaskovich,
            DisciplineParam::TotalPaskovich => Self::TotalPaskovich,
        }
    }
}

impl From<DisciplineMode> for DisciplineParam {
    #[inline]
    fn from(value: DisciplineMode) -> Self {
        match value {
            DisciplineMode::Conservatory => Self::Conservatory,
            DisciplineMode::SlightlyPaskovich => Self::SlightlyPaskovich,
            DisciplineMode::TotalPaskovich => Self::TotalPaskovich,
        }
    }
}

/// POD copy of all generation-relevant parameters inspected lock-free in `process()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamRecipeKey {
    pub groove_fidelity_q: u32,
    pub harmonic_divergence_q: u32,
    pub melodic_mutation_q: u32,
    pub target_track_count: u8,
    pub drum_layout: DrumLayout,
    pub tempo_mode: TempoMode,
    pub discipline_mode: DisciplineMode,
    pub seed_slot: u8,
    pub blueprint_epoch: u64,
}

/// Off-audio shared coordination state stored behind `#[skip]` inside [`GrooveParams`].
///
/// The audio thread touches ONLY `ready_queue` (`pop`), `retire_queue` (`push`),
/// and atomic epoch flags — never `Mutex`es or heap allocations.
pub struct SharedPluginBridge {
    /// Master persisted document state owned/mutated ONLY off the audio thread.
    pub host_state: Mutex<PersistedPluginState>,
    /// Lock-free producer -> audio queue carrying `(key, arrangement)` pairs.
    pub ready_queue: ArrayQueue<(ParamRecipeKey, Arc<CompiledArrangement>)>,
    /// Lock-free audio -> worker retirement queue so old `Arc<CompiledArrangement>` drops off-thread.
    pub retire_queue: ArrayQueue<Arc<CompiledArrangement>>,
    /// Non-RT publisher lane into `truce::SnapshotSlot` so DAW state saves never stall audio.
    pub snapshot_publisher: Mutex<Option<SnapshotPublisher>>,
    /// Live `CoreMIDI` output engine (initialized on `init`, dropped cleanly off-thread).
    pub coremidi_engine: Mutex<Option<CoreMidiEngine>>,
    /// Optional explicit hardware destination target requested off-thread.
    pub desired_port_target: Mutex<CoreMidiPortTarget>,
    /// Last compiled arrangement kept off-thread for UI timeline visualization & inspection.
    pub latest_arrangement: Mutex<Option<Arc<CompiledArrangement>>>,
    /// Bumped whenever `SongBlueprint`, `track_routing`, or base recipe metadata changes off-thread.
    pub blueprint_epoch: AtomicU64,
    /// Bumped whenever a fresh compilation finishes off-thread.
    pub compiled_seq: AtomicU64,
    /// Lock-free indicator telling `process()` whether a valid blueprint exists.
    pub has_blueprint: AtomicBool,
}

impl Default for SharedPluginBridge {
    fn default() -> Self {
        Self {
            host_state: Mutex::new(PersistedPluginState::default()),
            ready_queue: ArrayQueue::new(16),
            retire_queue: ArrayQueue::new(64),
            snapshot_publisher: Mutex::new(None),
            coremidi_engine: Mutex::new(None),
            desired_port_target: Mutex::new(CoreMidiPortTarget::VirtualDefault),
            latest_arrangement: Mutex::new(None),
            blueprint_epoch: AtomicU64::new(0),
            compiled_seq: AtomicU64::new(0),
            has_blueprint: AtomicBool::new(false),
        }
    }
}

impl SharedPluginBridge {
    /// Reclaim any retired `Arc<CompiledArrangement>` off the audio thread.
    pub fn drain_retired(&self) {
        while let Some(retired) = self.retire_queue.pop() {
            drop(retired);
        }
    }

    /// Push a compiled arrangement to both the audio queue and UI preview cache, off the audio thread.
    pub fn publish_arrangement(&self, key: ParamRecipeKey, arr: Arc<CompiledArrangement>) {
        if let Ok(mut latest) = self.latest_arrangement.lock() {
            *latest = Some(Arc::clone(&arr));
        }
        // Keep ready_queue non-congested: if an unconsumed intermediate build is waiting,
        // pop it off-thread and drop it off-thread before pushing the newer build.
        while let Some(stale) = self.ready_queue.pop() {
            drop(stale);
        }
        if let Err(unpushed) = self.ready_queue.push((key, arr)) {
            drop(unpushed);
        }
        self.compiled_seq.fetch_add(1, Ordering::Release);
        self.drain_retired();
    }

    /// Publish pre-compressed `GBIR` bytes via `truce::SnapshotPublisher` off the audio thread.
    pub fn publish_gbir_snapshot(&self, state: &PersistedPluginState) {
        if let Ok(bytes) = encode_gbir(state)
            && let Ok(guard) = self.snapshot_publisher.lock()
            && let Some(publisher) = guard.as_ref()
        {
            publisher.publish(bytes);
        }
    }
}

/// Complete DAW-automatable parameter surface declared per `SPEC.md` 4.1.
#[derive(Params)]
pub struct GrooveParams {
    #[param(
        name = "Groove Fidelity",
        range = "linear(0.0, 1.0)",
        default = 0.90,
        unit = "%"
    )]
    pub groove_fidelity: FloatParam,

    #[param(
        name = "Harmonic Divergence",
        range = "linear(0.0, 1.0)",
        default = 0.65,
        unit = "%"
    )]
    pub harmonic_divergence: FloatParam,

    #[param(
        name = "Melodic Mutation",
        range = "linear(0.0, 1.0)",
        default = 0.80,
        unit = "%"
    )]
    pub melodic_mutation: FloatParam,

    #[param(name = "Tracks", range = "discrete(1, 16)", default = 8)]
    pub target_track_count: IntParam,

    #[param(name = "Drum Layout", default = 1)]
    pub drum_layout: EnumParam<DrumLayoutParam>,

    #[param(name = "Tempo Mode", default = 0)]
    pub tempo_mode: EnumParam<TempoModeParam>,

    #[param(name = "Seed Slot", range = "discrete(0, 127)", default = 0)]
    pub seed_slot: IntParam,

    #[param(name = "Maestro Restraint", default = 0)]
    pub discipline_mode: EnumParam<DisciplineParam>,

    #[param(name = "Output Mode", default = 0)]
    pub output_mode: EnumParam<OutputModeParam>,

    #[skip]
    pub shared: Arc<SharedPluginBridge>,
}

use GrooveParamsParamId as P;

impl GrooveParams {
    /// Wait-free snapshot of generation parameters read directly inside `process()`.
    #[inline]
    #[must_use]
    pub fn snapshot_key(&self) -> ParamRecipeKey {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q = |v: f64| (v.clamp(0.0, 1.0) * 10_000.0).round() as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let tracks = self.target_track_count.value_i32().clamp(1, 16) as u8;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let slot = self.seed_slot.value_i32().clamp(0, 127) as u8;
        ParamRecipeKey {
            groove_fidelity_q: q(f64::from(self.groove_fidelity.value())),
            harmonic_divergence_q: q(f64::from(self.harmonic_divergence.value())),
            melodic_mutation_q: q(f64::from(self.melodic_mutation.value())),
            target_track_count: tracks,
            drum_layout: self.drum_layout.value().into(),
            tempo_mode: self.tempo_mode.value().into(),
            discipline_mode: self.discipline_mode.value().into(),
            seed_slot: slot,
            blueprint_epoch: self.shared.blueprint_epoch.load(Ordering::Acquire),
        }
    }

    /// Overlay live DAW parameter values onto a base [`GenerationRecipe`].
    #[must_use]
    pub fn apply_params_to_recipe(&self, base: &GenerationRecipe) -> GenerationRecipe {
        let mut out = base.clone();
        out.groove_fidelity =
            GenerationRecipe::round_unit_control(f64::from(self.groove_fidelity.value()));
        out.harmonic_divergence =
            GenerationRecipe::round_unit_control(f64::from(self.harmonic_divergence.value()));
        out.melodic_mutation =
            GenerationRecipe::round_unit_control(f64::from(self.melodic_mutation.value()));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            out.target_track_count = self.target_track_count.value_i32().clamp(1, 16) as u8;
            out.seed_slot = self.seed_slot.value_i32().clamp(0, 127) as u8;
        }
        out.drum_layout = self.drum_layout.value().into();
        out.tempo_mode = self.tempo_mode.value().into();
        out.discipline_mode = self.discipline_mode.value().into();
        out.canonicalize();
        out
    }

    /// Copy non-empty recipe settings into live DAW parameters (used on initial import).
    pub fn write_recipe_to_params(&self, recipe: &GenerationRecipe) {
        self.set_plain(P::GrooveFidelity.into(), recipe.groove_fidelity.clamp(0.0, 1.0));
        self.set_plain(
            P::HarmonicDivergence.into(),
            recipe.harmonic_divergence.clamp(0.0, 1.0),
        );
        self.set_plain(P::MelodicMutation.into(), recipe.melodic_mutation.clamp(0.0, 1.0));
        self.set_plain(
            P::TargetTrackCount.into(),
            f64::from(recipe.target_track_count.clamp(1, 16)),
        );
        self.set_plain(
            P::DrumLayout.into(),
            f64::from(u32::try_from(DrumLayoutParam::from(recipe.drum_layout).to_index()).unwrap_or(0)),
        );
        self.set_plain(
            P::TempoMode.into(),
            f64::from(u32::try_from(TempoModeParam::from(recipe.tempo_mode).to_index()).unwrap_or(0)),
        );
        self.set_plain(
            P::DisciplineMode.into(),
            f64::from(
                u32::try_from(DisciplineParam::from(recipe.discipline_mode).to_index()).unwrap_or(0),
            ),
        );
        self.set_plain(P::SeedSlot.into(), f64::from(recipe.seed_slot.clamp(0, 127)));
        self.snap_smoothers();
    }

    /// Import a [`SongBlueprint`] and track routing off the audio thread, immediately compiling
    /// its arrangement into `ready_queue` and publishing its `GBIR` snapshot.
    ///
    /// # Errors
    /// Returns a human-readable error if validation or compilation fails.
    pub fn load_blueprint_and_compile(
        &self,
        mut blueprint: SongBlueprint,
        track_routing: Vec<TrackRouteConfig>,
        sync_params_from_recipe: bool,
    ) -> Result<Arc<CompiledArrangement>, String> {
        blueprint.validate().map_err(|e| e.to_string())?;

        if sync_params_from_recipe {
            self.write_recipe_to_params(&blueprint.generation_recipe);
        } else {
            blueprint.generation_recipe =
                self.apply_params_to_recipe(&blueprint.generation_recipe);
        }

        blueprint.generation_recipe.track_overrides = overrides_from_routing(&track_routing);

        prune_directions_for_blueprint(&mut blueprint);

        let compiled = Arc::new(
            compile_arrangement(&blueprint, &track_routing).map_err(|e| e.to_string())?,
        );

        let persisted = PersistedPluginState {
            blueprint: Some(blueprint.clone()),
            recipe: compiled_recipe_from_params(self, &blueprint.generation_recipe, &track_routing),
            track_routing,
        };

        {
            let mut host = self
                .shared
                .host_state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *host = persisted.clone();
        }
        self.shared.has_blueprint.store(true, Ordering::Release);
        self.shared.blueprint_epoch.fetch_add(1, Ordering::Release);
        let key = self.snapshot_key();
        self.shared.publish_gbir_snapshot(&persisted);
        self.shared.publish_arrangement(key, Arc::clone(&compiled));

        Ok(compiled)
    }

    /// Ensure the `CoreMIDI` engine is started and return a clone of its lock-free [`CoreMidiSender`].
    #[must_use]
    pub fn ensure_coremidi_sender(&self, headless_test: bool) -> CoreMidiSender {
        let mut guard = self
            .shared
            .coremidi_engine
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let engine = guard.get_or_insert_with(|| {
            if headless_test {
                CoreMidiEngine::start_headless_for_test()
            } else {
                CoreMidiEngine::start(DEFAULT_VIRTUAL_PORT_NAME)
            }
        });
        if let Ok(target) = self.shared.desired_port_target.lock()
            && *target != CoreMidiPortTarget::VirtualDefault
        {
            engine.select_output_target(target.clone());
        }
        engine.sender()
    }

    /// Update the live `CoreMIDI` destination target off the audio thread.
    pub fn set_coremidi_target(&self, target: CoreMidiPortTarget) {
        if let Ok(mut desired) = self.shared.desired_port_target.lock() {
            *desired = target.clone();
        }
        if let Ok(guard) = self.shared.coremidi_engine.lock()
            && let Some(engine) = guard.as_ref()
        {
            engine.select_output_target(target);
        }
    }

    /// Trigger an immediate All-Notes-Off panic flush on `CoreMIDI` off the audio thread.
    pub fn panic_coremidi(&self) {
        if let Ok(guard) = self.shared.coremidi_engine.lock()
            && let Some(engine) = guard.as_ref()
        {
            engine.panic();
        }
    }

    /// Clone the currently loaded compiled arrangement (for GUI timeline / inspection).
    #[must_use]
    pub fn latest_arrangement(&self) -> Option<Arc<CompiledArrangement>> {
        self.shared
            .latest_arrangement
            .lock()
            .ok()
            .and_then(|g| g.clone())
    }

    /// Import freshly analyzed audio [`SongBlueprint`] while preserving the user's current
    /// `Ensemble` hardware profile, `Percussion Seating`, `Orchestra Size`, and Maestro knobs.
    ///
    /// # Errors
    /// Returns a human-readable error if validation or compilation fails.
    pub fn load_analyzed_blueprint(
        &self,
        blueprint: SongBlueprint,
    ) -> Result<Arc<CompiledArrangement>, String> {
        let mut blueprint = blueprint;
        let preferred_profile = self.active_hardware_profile();
        blueprint.generation_recipe =
            self.apply_params_to_recipe(&blueprint.generation_recipe);
        blueprint.generation_recipe.hardware_profile = preferred_profile;
        blueprint.generation_recipe.track_overrides.clear();
        self.load_blueprint_and_compile(blueprint, Vec::new(), false)
    }

    /// Return the currently selected ensemble hardware profile ID (`roland_mc707_8ch`,
    /// `gm_standard_16ch`, or `custom`), whether or not a blueprint has been loaded yet.
    #[must_use]
    pub fn active_hardware_profile(&self) -> String {
        self.shared
            .host_state
            .lock()
            .ok()
            .map(|h| {
                h.blueprint
                    .as_ref()
                    .map_or_else(
                        || h.recipe.hardware_profile.clone(),
                        |bp| bp.generation_recipe.hardware_profile.clone(),
                    )
            })
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "roland_mc707_8ch".to_string())
    }

    /// Snapshot off-audio UI inspection data cleanly without locking inside `process()`.
    #[must_use]
    pub fn ui_snapshot(&self) -> Option<UiBlueprintSnapshot> {
        let host = self.shared.host_state.lock().ok()?;
        let bp = host.blueprint.as_ref()?;
        let arrangement = self.latest_arrangement();
        let recipe = bp.generation_recipe.clone();
        let recipe_hash = recipe.deterministic_hash().unwrap_or_default();
        Some(UiBlueprintSnapshot {
            filename: bp.source_meta.filename.clone(),
            detected_key: bp.source_meta.detected_key,
            detected_scale: bp.source_meta.detected_scale,
            median_bpm: bp.source_meta.median_bpm,
            tempo_stability: bp.source_meta.tempo_stability,
            recipe,
            recipe_hash,
            track_routing: host.track_routing.clone(),
            arrangement,
        })
    }

    /// Return current `CoreMIDI` port display name cleanly off the audio thread.
    #[must_use]
    pub fn connected_coremidi_port(&self) -> String {
        self.shared
            .coremidi_engine
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(CoreMidiEngine::connected_port_name))
            .unwrap_or_else(|| DEFAULT_VIRTUAL_PORT_NAME.to_string())
    }

    /// Mutate the non-DAW-param recipe fields or track routing off-thread and recompile immediately.
    ///
    /// # Errors
    /// Returns a human-readable error if no blueprint is loaded or compilation fails.
    pub fn update_recipe_and_recompile(
        &self,
        mutate: impl FnOnce(&mut GenerationRecipe, &mut Vec<TrackRouteConfig>),
    ) -> Result<Arc<CompiledArrangement>, String> {
        let (mut blueprint, mut routing) = {
            let host = self
                .shared
                .host_state
                .lock()
                .map_err(|_| "state lock poisoned".to_string())?;
            let Some(bp) = host.blueprint.clone() else {
                return Err("No blueprint loaded".to_string());
            };
            (bp, host.track_routing.clone())
        };

        blueprint.generation_recipe =
            self.apply_params_to_recipe(&blueprint.generation_recipe);
        mutate(&mut blueprint.generation_recipe, &mut routing);
        self.load_blueprint_and_compile(blueprint, routing, true)
    }

    /// Apply a hardware routing profile (`roland_mc707_8ch`, `gm_standard_16ch`, or `custom`).
    ///
    /// Works both before and after a blueprint is loaded: switching back to a hardware preset
    /// resets per-track overrides, whereas switching to `custom` preserves active routes (or
    /// snapshots the current compiled channel assignment into editable custom routes).
    ///
    /// # Errors
    /// Returns an error if compilation fails.
    pub fn apply_hardware_profile(&self, profile_id: &str) -> Result<(), String> {
        if !self.shared.has_blueprint.load(Ordering::Acquire) {
            let updated_recipe = {
                let mut host = self
                    .shared
                    .host_state
                    .lock()
                    .map_err(|_| "state lock poisoned".to_string())?;
                host.recipe = self.apply_params_to_recipe(&host.recipe);
                host.recipe.hardware_profile = profile_id.to_string();
                match profile_id {
                    "roland_mc707_8ch" => {
                        let profile = HardwareProfile::roland_mc707();
                        host.recipe.drum_layout = DrumLayout::ConsolidatedMc707;
                        host.recipe.target_track_count = profile.default_track_count;
                        host.recipe.custom_profile = None;
                        host.track_routing.clear();
                    }
                    "gm_standard_16ch" => {
                        let profile = HardwareProfile::gm_standard();
                        host.recipe.drum_layout = DrumLayout::ConsolidatedGm;
                        host.recipe.target_track_count = profile.default_track_count;
                        host.recipe.custom_profile = None;
                        host.track_routing.clear();
                    }
                    _ => {}
                }
                host.recipe.clone()
            };
            self.write_recipe_to_params(&updated_recipe);
            return Ok(());
        }

        let current_tracks: Vec<(u8, u8, bool)> = self
            .latest_arrangement()
            .map(|arr| {
                arr.tracks
                    .iter()
                    .map(|t| (t.track_index, t.midi_channel, t.muted))
                    .collect()
            })
            .unwrap_or_default();

        self.update_recipe_and_recompile(|recipe, routing| {
            recipe.hardware_profile = profile_id.to_string();
            match profile_id {
                "roland_mc707_8ch" => {
                    let profile = HardwareProfile::roland_mc707();
                    recipe.drum_layout = DrumLayout::ConsolidatedMc707;
                    recipe.target_track_count = profile.default_track_count;
                    recipe.custom_profile = None;
                    routing.clear();
                }
                "gm_standard_16ch" => {
                    let profile = HardwareProfile::gm_standard();
                    recipe.drum_layout = DrumLayout::ConsolidatedGm;
                    recipe.target_track_count = profile.default_track_count;
                    recipe.custom_profile = None;
                    routing.clear();
                }
                _ => {
                    if routing.is_empty() {
                        *routing = current_tracks
                            .iter()
                            .map(|&(track_index, midi_channel, muted)| TrackRouteConfig {
                                track_index,
                                midi_channel: midi_channel.clamp(1, 16),
                                muted,
                                solo: false,
                                custom_label: None,
                            })
                            .collect();
                    }
                }
            }
        })
        .map(|_| ())
    }

    /// Update per-track MIDI channel / Mute / Solo routing from the Track Rack and recompile.
    ///
    /// Automatically switches the active ensemble profile to `"custom"` while keeping all other
    /// existing track channel assignments intact.
    ///
    /// # Errors
    /// Returns an error if compilation fails.
    pub fn edit_track_route(
        &self,
        track_index: u8,
        default_channel: u8,
        mutate_row: impl FnOnce(&mut TrackRouteConfig),
    ) -> Result<(), String> {
        let current_tracks: Vec<(u8, u8, bool)> = self
            .latest_arrangement()
            .map(|arr| {
                arr.tracks
                    .iter()
                    .map(|t| (t.track_index, t.midi_channel, t.muted))
                    .collect()
            })
            .unwrap_or_default();

        self.update_recipe_and_recompile(|recipe, routing| {
            recipe.hardware_profile = "custom".to_string();
            if routing.is_empty() {
                *routing = current_tracks
                    .iter()
                    .map(|&(idx, ch, muted)| TrackRouteConfig {
                        track_index: idx,
                        midi_channel: ch.clamp(1, 16),
                        muted,
                        solo: false,
                        custom_label: None,
                    })
                    .collect();
            }
            if let Some(pos) = routing.iter().position(|r| r.track_index == track_index) {
                mutate_row(&mut routing[pos]);
            } else {
                let mut entry = TrackRouteConfig {
                    track_index,
                    midi_channel: default_channel.clamp(1, 16),
                    muted: false,
                    solo: false,
                    custom_label: None,
                };
                mutate_row(&mut entry);
                routing.push(entry);
                routing.sort_by_key(|r| r.track_index);
            }
        })
        .map(|_| ())
    }

    /// Persist the active [`SongBlueprint`] + live recipe as pretty-printed `.pasko.json` score JSON.
    ///
    /// # Errors
    /// Returns an error if no blueprint is loaded, serialization fails, or writing fails.
    pub fn save_blueprint_json(&self, path: &Path) -> Result<(), String> {
        let (mut bp, routing) = {
            let host = self
                .shared
                .host_state
                .lock()
                .map_err(|_| "state lock poisoned".to_string())?;
            let bp = host
                .blueprint
                .clone()
                .ok_or_else(|| "Load or feed audio before archiving a score.".to_string())?;
            (bp, host.track_routing.clone())
        };
        bp.generation_recipe = self.apply_params_to_recipe(&bp.generation_recipe);
        if !routing.is_empty() {
            bp.generation_recipe.track_overrides = overrides_from_routing(&routing);
        }
        let json = bp.to_json_string_pretty().map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| e.to_string())
    }

    /// Load a `.pasko.json` score from disk, validate against schema, and compile.
    ///
    /// # Errors
    /// Returns an error if file reading, validation, or compilation fails.
    pub fn load_blueprint_json(&self, path: &Path) -> Result<(), String> {
        let raw = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let bp = SongBlueprint::from_json_str(&raw).map_err(|e| e.to_string())?;
        let routing: Vec<TrackRouteConfig> = bp
            .generation_recipe
            .track_overrides
            .iter()
            .map(|ov| TrackRouteConfig {
                track_index: ov.track_index,
                midi_channel: ov.midi_channel,
                muted: ov.muted,
                solo: ov.solo,
                custom_label: ov.custom_label.clone(),
            })
            .collect();
        self.load_blueprint_and_compile(bp, routing, true).map(|_| ())
    }

    /// Set or clear a whole-song [`ArticulationMark`] for a specific Orchestra Roster track row.
    ///
    /// # Errors
    /// Returns an error if no blueprint is loaded or compilation fails.
    pub fn set_whole_song_track_articulation(
        &self,
        stem_ids: Vec<String>,
        track_index: u8,
        mark: Option<ArticulationMark>,
    ) -> Result<(), String> {
        let target = DirectionTarget::Track {
            stem_ids,
            track_index,
        };
        self.apply_quick_clip_edit(
            target,
            &DirectionScope::WholeSong,
            QuickClipEdit::SetArticulation(mark),
        )
    }

    /// Apply a quick context-menu or pill edit to a specific `(target, scope)` rule and recompile.
    ///
    /// # Errors
    /// Returns an error if no blueprint is loaded or compilation fails.
    pub fn apply_quick_clip_edit(
        &self,
        mut target: DirectionTarget,
        scope: &DirectionScope,
        edit: QuickClipEdit,
    ) -> Result<(), String> {
        target.normalize();
        self.update_recipe_and_recompile(|recipe, _| {
            if matches!(edit, QuickClipEdit::ClearScope) {
                recipe
                    .directions
                    .retain(|d| !(normalized_target(&d.target) == target && &d.scope == scope));
                return;
            }

            let existing_idx = recipe
                .directions
                .iter()
                .position(|d| normalized_target(&d.target) == target && &d.scope == scope);

            let idx = if let Some(i) = existing_idx {
                i
            } else {
                let id = next_direction_id(&recipe.directions);
                recipe.directions.push(empty_score_direction(
                    id,
                    target.clone(),
                    scope.clone(),
                ));
                recipe.directions.len() - 1
            };

            let entry = &mut recipe.directions[idx];
            entry.enabled = true;
            apply_edit_slot(entry, edit);

            if !entry.has_any_directive() {
                recipe.directions.remove(idx);
            }
        })
        .map(|_| ())
    }

    /// Insert or replace a complete [`ScoreDirection`] rule by `id` and recompile.
    ///
    /// # Errors
    /// Returns an error if no blueprint is loaded or compilation fails.
    pub fn upsert_score_direction(&self, mut dir: ScoreDirection) -> Result<(), String> {
        dir.normalize();
        self.update_recipe_and_recompile(|recipe, _| {
            if !dir.has_any_directive() {
                recipe.directions.retain(|d| d.id != dir.id);
                return;
            }
            if dir.id.trim().is_empty() {
                dir.id = next_direction_id(&recipe.directions);
            }
            if let Some(slot) = recipe.directions.iter_mut().find(|d| d.id == dir.id) {
                *slot = dir;
            } else {
                recipe.directions.push(dir);
            }
        })
        .map(|_| ())
    }

    /// Delete a [`ScoreDirection`] rule by `id` and recompile.
    ///
    /// # Errors
    /// Returns an error if no blueprint is loaded or compilation fails.
    pub fn delete_score_direction(&self, id: &str) -> Result<(), String> {
        self.update_recipe_and_recompile(|recipe, _| {
            recipe.directions.retain(|d| d.id != id);
        })
        .map(|_| ())
    }

    /// Toggle `enabled` on a [`ScoreDirection`] rule by `id` and recompile.
    ///
    /// # Errors
    /// Returns an error if no blueprint is loaded or compilation fails.
    pub fn toggle_score_direction_enabled(&self, id: &str) -> Result<(), String> {
        self.update_recipe_and_recompile(|recipe, _| {
            if let Some(slot) = recipe.directions.iter_mut().find(|d| d.id == id) {
                slot.enabled = !slot.enabled;
            }
        })
        .map(|_| ())
    }
}

/// Discrete quick-edit action triggered from Roster rows or right-click clip context menus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuickClipEdit {
    SetArticulation(Option<ArticulationMark>),
    ToggleSimplice,
    SetDynamicLevel(Option<DynamicLevel>),
    SetDynamicContour(Option<DynamicContour>),
    SetPedal(Option<PedalMode>),
    SetTimingFeel(Option<TimingFeel>),
    SetMetricFeel(Option<MetricFeel>),
    SetOctave(Option<OctaveShift>),
    SetVoicing(Option<VoicingStyle>),
    SetPresence(Option<PresenceRole>),
    ClearScope,
}

/// Generate a collision-free deterministic rule ID for a new [`ScoreDirection`].
#[must_use]
pub fn next_direction_id(existing: &[ScoreDirection]) -> String {
    let mut n = existing.len() + 1;
    loop {
        let cand = format!("dir_{n}");
        if existing.iter().all(|d| d.id != cand) {
            return cand;
        }
        n += 1;
    }
}

/// Construct a blank enabled [`ScoreDirection`].
#[must_use]
pub fn empty_score_direction(
    id: String,
    target: DirectionTarget,
    scope: DirectionScope,
) -> ScoreDirection {
    ScoreDirection {
        id,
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

fn normalized_target(target: &DirectionTarget) -> DirectionTarget {
    let mut copy = target.clone();
    copy.normalize();
    copy
}

fn apply_edit_slot(entry: &mut ScoreDirection, edit: QuickClipEdit) {
    match edit {
        QuickClipEdit::SetArticulation(v) => entry.articulation = v,
        QuickClipEdit::ToggleSimplice => {
            entry.simplice = if entry.simplice == Some(SimpliceMode::TieRepeats) {
                None
            } else {
                Some(SimpliceMode::TieRepeats)
            };
        }
        QuickClipEdit::SetDynamicLevel(v) => entry.dynamic_level = v,
        QuickClipEdit::SetDynamicContour(v) => entry.dynamic_contour = v,
        QuickClipEdit::SetPedal(v) => entry.sustain_pedal = v,
        QuickClipEdit::SetTimingFeel(v) => entry.timing_feel = v,
        QuickClipEdit::SetMetricFeel(v) => entry.metric_feel = v,
        QuickClipEdit::SetOctave(v) => entry.octave_shift = v,
        QuickClipEdit::SetVoicing(v) => entry.voicing = v,
        QuickClipEdit::SetPresence(v) => entry.presence = v,
        QuickClipEdit::ClearScope => {}
    }
}

/// Thread-safe UI view snapshot cloned off the audio thread at GUI frame rate.
#[derive(Clone, Debug)]
pub struct UiBlueprintSnapshot {
    pub filename: String,
    pub detected_key: PitchClass,
    pub detected_scale: ScaleKind,
    pub median_bpm: f64,
    pub tempo_stability: f64,
    pub recipe: GenerationRecipe,
    pub recipe_hash: String,
    pub track_routing: Vec<TrackRouteConfig>,
    pub arrangement: Option<Arc<CompiledArrangement>>,
}

#[must_use]
pub(crate) fn overrides_from_routing(routing: &[TrackRouteConfig]) -> Vec<TrackOverride> {
    routing
        .iter()
        .map(|r| TrackOverride {
            track_index: r.track_index,
            midi_channel: r.midi_channel,
            muted: r.muted,
            solo: r.solo,
            custom_label: r.custom_label.clone(),
        })
        .collect()
}

fn compiled_recipe_from_params(
    params: &GrooveParams,
    base_recipe: &GenerationRecipe,
    routing: &[TrackRouteConfig],
) -> GenerationRecipe {
    let mut recipe = params.apply_params_to_recipe(base_recipe);
    recipe.track_overrides = overrides_from_routing(routing);
    recipe
}
