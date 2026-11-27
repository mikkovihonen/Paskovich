//! `Paskovich` pure-Rust `truce` audio/MIDI plugin core (`PluginLogic`,
//! `BackgroundTask` arrangement compiler, `GBIR` state persistence, and lock-free
//! host MIDI + live `CoreMIDI` output).

pub mod directions_ui;
pub mod editor;
mod emblem;
pub mod params;

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use groove_ir::{PersistedPluginState, decode_gbir, encode_gbir};
use groove_midi::{ActiveNoteTracker, CoreMidiSender, MidiClockGenerator};
use groove_synth::{
    CompiledArrangement, MidiEventKind, PPQN, compile_arrangement, prune_directions_for_blueprint,
};
use truce::prelude::*;

pub use crate::params::{
    DisciplineParam, DrumLayoutParam, GrooveParams, GrooveParamsParamId, OutputModeParam,
    ParamRecipeKey, SharedPluginBridge, TempoModeParam,
};

/// Background task compiling an updated [`CompiledArrangement`] from [`SongBlueprint`]
/// and live DAW parameters off the audio thread (`SERIALIZED = true`).
pub struct CompileArrangementTask {
    pub key: ParamRecipeKey,
}

impl BackgroundTask for CompileArrangementTask {
    type Params = GrooveParams;
    const SERIALIZED: bool = true;

    fn run(self, params: &Self::Params) {
        let updated_state: Option<(PersistedPluginState, Arc<CompiledArrangement>)> = {
            let Ok(mut host_guard) = params.shared.host_state.lock() else {
                return;
            };
            let host = &mut *host_guard;
            let Some(ref mut blueprint) = host.blueprint else {
                params.shared.drain_retired();
                return;
            };

            let mut updated_recipe = params.apply_params_to_recipe(&blueprint.generation_recipe);
            let layout_changed = updated_recipe.target_track_count
                != blueprint.generation_recipe.target_track_count
                || updated_recipe.drum_layout != blueprint.generation_recipe.drum_layout;
            updated_recipe.track_overrides = params::overrides_from_routing(&host.track_routing);

            blueprint.generation_recipe = updated_recipe;
            if layout_changed {
                prune_directions_for_blueprint(blueprint);
            }
            host.recipe = blueprint.generation_recipe.clone();

            let Ok(compiled) = compile_arrangement(blueprint, &host.track_routing) else {
                params.shared.drain_retired();
                return;
            };
            Some((host.clone(), Arc::new(compiled)))
        };

        if let Some((persisted_snapshot, compiled_arc)) = updated_state {
            params.shared.publish_gbir_snapshot(&persisted_snapshot);
            params.shared.publish_arrangement(self.key, compiled_arc);
        } else {
            params.shared.drain_retired();
        }
    }
}

/// Per-instance real-time DSP / playback state owned exclusively by the audio thread.
///
/// Every field is either POD (`Copy`) or retired cleanly back to `SharedPluginBridge::retire_queue`
/// so `process()` never allocates, frees, locks, or invokes syscalls.
#[derive(Default)]
pub struct GrooveDspState {
    active_arrangement: Option<Arc<CompiledArrangement>>,
    pending_host_state: Option<PersistedPluginState>,
    inline_gbir: Vec<u8>,
    snapshot_generation: u64,
    last_scheduled_key: Option<ParamRecipeKey>,
    active_notes: ActiveNoteTracker,
    active_pedal_channels: u16,
    active_porta_channels: u16,
    active_expr_channels: u16,
    active_pitch_bend_channels: u16,
    clock_gen: MidiClockGenerator,
    coremidi_sender: Option<CoreMidiSender>,
    was_playing: bool,
    last_block_end_tick_fp: f64,
    next_emit_tick: u64,
    source_tick_fp: f64,
    expected_host_tick_fp: f64,
}

impl GrooveDspState {
    fn retire_active_arrangement(&mut self, shared: &SharedPluginBridge) {
        if let Some(old) = self.active_arrangement.take() {
            let _ = shared.retire_queue.push(old);
        }
    }

    fn flush_all_active_notes(
        &mut self,
        emit_host: bool,
        emit_coremidi: bool,
        output_events: &mut EventList,
        sample_rate_hz: f64,
        coremidi_started: &Cell<bool>,
    ) {
        let has_controllers = self.active_pedal_channels != 0
            || self.active_porta_channels != 0
            || self.active_expr_channels != 0
            || self.active_pitch_bend_channels != 0;
        if self.active_notes.is_empty() && !has_controllers {
            return;
        }
        let sender = self.coremidi_sender.as_ref();
        self.active_notes.drain_all(|channel, note| {
            if emit_host {
                output_events.push(Event::new(
                    0,
                    EventBody::NoteOff {
                        group: 0,
                        channel,
                        note,
                        velocity: 0,
                    },
                ));
            }
        });
        if has_controllers {
            for ch in 0..16u8 {
                let bit = 1u16 << ch;
                if (self.active_pedal_channels & bit) != 0 && emit_host {
                    output_events.push(Event::new(
                        0,
                        EventBody::ControlChange {
                            group: 0,
                            channel: ch,
                            cc: 64,
                            value: 0,
                        },
                    ));
                }
                if (self.active_porta_channels & bit) != 0 && emit_host {
                    output_events.push(Event::new(
                        0,
                        EventBody::ControlChange {
                            group: 0,
                            channel: ch,
                            cc: 65,
                            value: 0,
                        },
                    ));
                }
                if (self.active_expr_channels & bit) != 0 && emit_host {
                    output_events.push(Event::new(
                        0,
                        EventBody::ControlChange {
                            group: 0,
                            channel: ch,
                            cc: 11,
                            value: 127,
                        },
                    ));
                }
                if (self.active_pitch_bend_channels & bit) != 0 && emit_host {
                    output_events.push(Event::new(
                        0,
                        EventBody::PitchBend {
                            group: 0,
                            channel: ch,
                            value: 8192,
                        },
                    ));
                }
            }
            self.active_pedal_channels = 0;
            self.active_porta_channels = 0;
            self.active_expr_channels = 0;
            self.active_pitch_bend_channels = 0;
        }
        if emit_coremidi && let Some(s) = sender {
            if !coremidi_started.get() {
                s.begin_block(sample_rate_hz);
                coremidi_started.set(true);
            }
            s.panic_all_notes_off();
        }
    }
}

/// Top-level `truce` plugin descriptor struct.
pub struct PaskovichPlugin;

impl PluginLogic for PaskovichPlugin {
    type Params = GrooveParams;
    type DspState = GrooveDspState;

    fn bus_layouts() -> Vec<BusLayout> {
        vec![BusLayout::new()]
    }

    fn init(params: &Self::Params, cx: &InitContext) -> Self::DspState {
        if let Ok(mut pub_guard) = params.shared.snapshot_publisher.lock() {
            *pub_guard = cx.snapshot_publisher();
        }
        let headless = cfg!(test);
        let coremidi_sender = Some(params.ensure_coremidi_sender(headless));
        let mut state = GrooveDspState {
            coremidi_sender,
            inline_gbir: Vec::with_capacity(64 * 1024),
            ..Default::default()
        };

        if let Ok(host) = params.shared.host_state.lock()
            && (host.blueprint.is_some() || !host.track_routing.is_empty())
            && let Ok(bytes) = encode_gbir(&host)
        {
            state.inline_gbir = bytes;
            state.snapshot_generation = 1;
        }
        state
    }

    fn reset(state: &mut Self::DspState, params: &Self::Params, _config: &AudioConfig) {
        state.active_notes = ActiveNoteTracker::new();
        state.active_pedal_channels = 0;
        state.active_porta_channels = 0;
        state.active_expr_channels = 0;
        state.active_pitch_bend_channels = 0;
        state.clock_gen.reset();
        state.was_playing = false;
        state.last_block_end_tick_fp = 0.0;
        state.next_emit_tick = 0;
        state.source_tick_fp = 0.0;
        state.expected_host_tick_fp = 0.0;
        if let Some(ref sender) = state.coremidi_sender {
            sender.panic_all_notes_off();
        }
        params.shared.drain_retired();
    }

    #[allow(clippy::too_many_lines)]
    fn process(
        state: &mut Self::DspState,
        params: &Self::Params,
        buffer: &mut AudioBuffer,
        _events: &EventList,
        context: &mut ProcessContext,
    ) -> ProcessStatus {
        let coremidi_started = Cell::new(false);
        let sample_rate = context.sample_rate.max(1.0);
        let block_len = buffer.num_samples();

        let output_mode = params.output_mode.value();
        let emit_host = !matches!(output_mode, OutputModeParam::CoreMidiOnly);
        let emit_coremidi = !matches!(output_mode, OutputModeParam::HostOnly);

        // 1. Lock-free arrangement swap from background compiler (old Arc moves to retire_queue).
        while let Some((arr_key, new_arr)) = params.shared.ready_queue.pop() {
            state.flush_all_active_notes(
                emit_host,
                emit_coremidi,
                context.output_events,
                sample_rate,
                &coremidi_started,
            );
            state.retire_active_arrangement(&params.shared);
            state.active_arrangement = Some(new_arr);
            state.last_scheduled_key = Some(arr_key);
            // Force range re-anchor on next playing block if active arrangement changed mid-stream.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                state.next_emit_tick = state.last_block_end_tick_fp.max(0.0).ceil() as u64;
            }
        }

        // 2. Detect live parameter / blueprint edits and coalesce background recompilation.
        let current_key = params.snapshot_key();
        if params.shared.has_blueprint.load(Ordering::Acquire)
            && state.last_scheduled_key != Some(current_key)
        {
            state.last_scheduled_key = Some(current_key);
            if let Some(spawner) = context.tasks::<CompileArrangementTask>() {
                spawner.spawn_coalescing(CompileArrangementTask { key: current_key });
            }
        }

        let playing = context.transport.playing;

        // Handle stop or missing arrangement cleanly with zero stuck notes.
        let Some(ref arr) = state.active_arrangement else {
            state.flush_all_active_notes(
                emit_host,
                emit_coremidi,
                context.output_events,
                sample_rate,
                &coremidi_started,
            );
            if state.was_playing && emit_coremidi && let Some(ref s) = state.coremidi_sender {
                if !coremidi_started.get() {
                    s.begin_block(sample_rate);
                }
                s.transport_realtime(0, 0xFC);
            }
            state.was_playing = false;
            return ProcessStatus::Normal;
        };

        if !playing {
            let _ = arr;
            state.flush_all_active_notes(
                emit_host,
                emit_coremidi,
                context.output_events,
                sample_rate,
                &coremidi_started,
            );
            if emit_coremidi && let Some(ref s) = state.coremidi_sender {
                state.clock_gen.advance_block(
                    false,
                    state.last_block_end_tick_fp,
                    state.last_block_end_tick_fp,
                    block_len,
                    |off, status| {
                        if !coremidi_started.get() {
                            s.begin_block(sample_rate);
                            coremidi_started.set(true);
                        }
                        s.transport_realtime(off, status);
                    },
                    |_| {},
                );
            } else {
                state.clock_gen.advance_block(
                    false,
                    state.last_block_end_tick_fp,
                    state.last_block_end_tick_fp,
                    block_len,
                    |_, _| {},
                    |_| {},
                );
            }
            state.was_playing = false;
            return ProcessStatus::Normal;
        }

        if block_len == 0 {
            return ProcessStatus::Normal;
        }

        // 3. Compute continuous tick span [block_start_tick_fp, block_end_tick_fp) for this block.
        let ppqn_f = f64::from(PPQN);
        let host_bpm = context.transport.tempo.clamp(20.0, 400.0);
        let host_start_tick_fp = context.transport.position_beats.max(0.0) * ppqn_f;
        #[allow(clippy::cast_precision_loss)]
        let block_seconds = block_len as f64 / sample_rate;
        let host_end_tick_fp = host_start_tick_fp + block_seconds * (host_bpm / 60.0) * ppqn_f;

        let tempo_mode = params.tempo_mode.value();
        let (block_start_tick_fp, block_end_tick_fp) = match tempo_mode {
            TempoModeParam::HostSync => (host_start_tick_fp, host_end_tick_fp),
            TempoModeParam::SourceTempoMap => {
                let host_jumped = !state.was_playing
                    || (host_start_tick_fp - state.expected_host_tick_fp).abs() > 8.0;
                if host_jumped {
                    let host_pos_sec = (context.transport.position_beats.max(0.0) * 60.0) / host_bpm;
                    state.source_tick_fp = arr.source_tick_at_sec(host_pos_sec);
                }
                let start_fp = state.source_tick_fp;
                let sec_start = arr.source_sec_at_tick(start_fp);
                let end_fp = arr.source_tick_at_sec(sec_start + block_seconds);
                state.source_tick_fp = end_fp;
                state.expected_host_tick_fp = host_end_tick_fp;
                (start_fp, end_fp)
            }
        };

        // 4. Detect transport seek / loop jump & flush active notes at block top.
        let jumped = !state.was_playing
            || block_start_tick_fp + 2.0 < state.last_block_end_tick_fp
            || (block_start_tick_fp - state.last_block_end_tick_fp) > 240.0;

        if jumped {
            state.flush_all_active_notes(
                emit_host,
                emit_coremidi,
                context.output_events,
                sample_rate,
                &coremidi_started,
            );
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                state.next_emit_tick = (block_start_tick_fp - 1e-6).max(0.0).ceil() as u64;
            }
        }

        // 5. Drive 24 PPQN CoreMIDI clock ticks across this block's beat span.
        if emit_coremidi && let Some(ref s) = state.coremidi_sender {
            state.clock_gen.advance_block(
                true,
                block_start_tick_fp,
                block_end_tick_fp,
                block_len,
                |off, status| {
                    if !coremidi_started.get() {
                        s.begin_block(sample_rate);
                        coremidi_started.set(true);
                    }
                    s.transport_realtime(off, status);
                },
                |off| {
                    if !coremidi_started.get() {
                        s.begin_block(sample_rate);
                        coremidi_started.set(true);
                    }
                    s.clock_tick(off);
                },
            );
        } else {
            state.clock_gen.advance_block(
                true,
                block_start_tick_fp,
                block_end_tick_fp,
                block_len,
                |_, _| {},
                |_| {},
            );
        }

        // 6. Query binary-search slice [range_start, range_end) from CompiledArrangement (O(log N), 0 alloc).
        let range_start = state.next_emit_tick;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let range_end = (block_end_tick_fp.max(0.0).ceil() as u64).max(range_start);

        if range_end > range_start
            && let Some(ref active) = state.active_arrangement
        {
            let events_slice = active.events_in_tick_range(range_start, range_end);
            let span = (block_end_tick_fp - block_start_tick_fp).max(1e-6);
            let max_off = u32::try_from(block_len.saturating_sub(1)).unwrap_or(0);
            #[allow(clippy::cast_precision_loss)]
            let block_f = block_len as f64;

            for ev in events_slice {
                #[allow(clippy::cast_precision_loss)]
                let tick_f = ev.tick as f64;
                let frac = ((tick_f - block_start_tick_fp) / span).clamp(0.0, 1.0);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let sample_offset =
                    (frac * block_f).floor().clamp(0.0, f64::from(max_off)) as u32;

                match ev.kind {
                    MidiEventKind::NoteOn { note, velocity } => {
                        let vel = velocity.clamp(1, 127);
                        state.active_notes.note_on(ev.channel, note);
                        if emit_host {
                            context.output_events.push(Event::new(
                                sample_offset,
                                EventBody::NoteOn {
                                    group: 0,
                                    channel: ev.channel,
                                    note,
                                    velocity: vel,
                                },
                            ));
                        }
                        if emit_coremidi && let Some(ref s) = state.coremidi_sender {
                            if !coremidi_started.get() {
                                s.begin_block(sample_rate);
                                coremidi_started.set(true);
                            }
                            s.note_on(sample_offset, ev.channel, note, vel);
                        }
                    }
                    MidiEventKind::NoteOff { note, velocity } => {
                        state.active_notes.note_off(ev.channel, note);
                        if emit_host {
                            context.output_events.push(Event::new(
                                sample_offset,
                                EventBody::NoteOff {
                                    group: 0,
                                    channel: ev.channel,
                                    note,
                                    velocity,
                                },
                            ));
                        }
                        if emit_coremidi && let Some(ref s) = state.coremidi_sender {
                            if !coremidi_started.get() {
                                s.begin_block(sample_rate);
                                coremidi_started.set(true);
                            }
                            s.note_off(sample_offset, ev.channel, note, velocity);
                        }
                    }
                    MidiEventKind::ControlChange { cc, value } => {
                        let bit = 1u16 << (ev.channel & 0x0F);
                        if cc == 64 {
                            if value > 0 {
                                state.active_pedal_channels |= bit;
                            } else {
                                state.active_pedal_channels &= !bit;
                            }
                        } else if cc == 65 {
                            if value > 0 {
                                state.active_porta_channels |= bit;
                            } else {
                                state.active_porta_channels &= !bit;
                            }
                        } else if cc == 11 {
                            if value < 127 {
                                state.active_expr_channels |= bit;
                            } else {
                                state.active_expr_channels &= !bit;
                            }
                        }
                        if emit_host {
                            context.output_events.push(Event::new(
                                sample_offset,
                                EventBody::ControlChange {
                                    group: 0,
                                    channel: ev.channel,
                                    cc,
                                    value,
                                },
                            ));
                        }
                        if emit_coremidi && let Some(ref s) = state.coremidi_sender {
                            if !coremidi_started.get() {
                                s.begin_block(sample_rate);
                                coremidi_started.set(true);
                            }
                            s.control_change(sample_offset, ev.channel, cc, value);
                        }
                    }
                    MidiEventKind::PitchBend { value } => {
                        let bit = 1u16 << (ev.channel & 0x0F);
                        if value == 8192 {
                            state.active_pitch_bend_channels &= !bit;
                        } else {
                            state.active_pitch_bend_channels |= bit;
                        }
                        if emit_host {
                            context.output_events.push(Event::new(
                                sample_offset,
                                EventBody::PitchBend {
                                    group: 0,
                                    channel: ev.channel,
                                    value,
                                },
                            ));
                        }
                        if emit_coremidi && let Some(ref s) = state.coremidi_sender {
                            if !coremidi_started.get() {
                                s.begin_block(sample_rate);
                                coremidi_started.set(true);
                            }
                            s.pitch_bend(sample_offset, ev.channel, value);
                        }
                    }
                }
            }
        }

        state.next_emit_tick = range_end;
        state.last_block_end_tick_fp = block_end_tick_fp;
        state.was_playing = true;
        ProcessStatus::Normal
    }

    fn snapshot_into(state: &Self::DspState, buf: &mut Vec<u8>) -> bool {
        if !state.inline_gbir.is_empty() {
            buf.extend_from_slice(&state.inline_gbir);
        }
        true
    }

    fn snapshot_version(state: &Self::DspState) -> Option<u64> {
        Some(state.snapshot_generation)
    }

    fn snapshot_prealloc_hint() -> usize {
        64 * 1024
    }

    fn load_state(state: &mut Self::DspState, data: &[u8]) -> Result<(), StateLoadError> {
        if data.is_empty() {
            state.pending_host_state = Some(PersistedPluginState::default());
            state.inline_gbir.clear();
            state.snapshot_generation = state.snapshot_generation.wrapping_add(1);
            return Ok(());
        }

        let persisted: PersistedPluginState =
            decode_gbir(data).map_err(|e| StateLoadError::Other(e.to_string()))?;
        if let Some(ref bp) = persisted.blueprint {
            bp.validate()
                .map_err(|e| StateLoadError::Other(e.to_string()))?;
        }
        state.pending_host_state = Some(persisted);
        state.inline_gbir.clear();
        state.inline_gbir.extend_from_slice(data);
        state.snapshot_generation = state.snapshot_generation.wrapping_add(1);
        Ok(())
    }

    fn state_changed(state: &mut Self::DspState, params: &Self::Params) {
        let Some(persisted) = state.pending_host_state.take() else {
            return;
        };

        let mut compiled_arc: Option<Arc<CompiledArrangement>> = None;
        if let Some(ref bp) = persisted.blueprint {
            let mut effective_bp = bp.clone();
            effective_bp.generation_recipe = params.apply_params_to_recipe(&bp.generation_recipe);
            effective_bp.generation_recipe.track_overrides =
                params::overrides_from_routing(&persisted.track_routing);

            if let Ok(arr) = compile_arrangement(&effective_bp, &persisted.track_routing) {
                compiled_arc = Some(Arc::new(arr));
            }
            params.shared.has_blueprint.store(true, Ordering::Release);
        } else {
            params.shared.has_blueprint.store(false, Ordering::Release);
        }

        {
            let Ok(mut host) = params.shared.host_state.lock() else {
                return;
            };
            *host = persisted.clone();
        }
        params.shared.blueprint_epoch.fetch_add(1, Ordering::Release);
        if persisted.blueprint.is_some() || !persisted.track_routing.is_empty() {
            params.shared.publish_gbir_snapshot(&persisted);
        } else if let Ok(guard) = params.shared.snapshot_publisher.lock()
            && let Some(publisher) = guard.as_ref()
        {
            publisher.publish(Vec::new());
        }

        if let Some(arr) = compiled_arc {
            if let Ok(mut latest) = params.shared.latest_arrangement.lock() {
                *latest = Some(Arc::clone(&arr));
            }
            state.retire_active_arrangement(&params.shared);
            state.active_arrangement = Some(arr);
            state.last_scheduled_key = Some(params.snapshot_key());
        } else {
            state.retire_active_arrangement(&params.shared);
        }
        params.shared.drain_retired();
    }

    fn editor(params: Arc<Self::Params>) -> Box<dyn Editor> {
        crate::editor::GrooveEditor::build(params)
    }
}

truce::plugin! {
    logic: PaskovichPlugin,
    params: GrooveParams,
    tasks: [CompileArrangementTask],
}

truce::enable_rt_paranoid!();
