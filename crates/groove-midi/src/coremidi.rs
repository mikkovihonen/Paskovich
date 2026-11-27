//! Lock-free, real-time-safe live `CoreMIDI` output engine (`midir`), 24 PPQN
//! MIDI Clock generator, and stuck-note protection.
//!
//! The audio thread interacts exclusively via [`CoreMidiSender`], which pushes
//! fixed-size `Copy` messages into a pre-allocated lock-free SPSC/MPSC
//! `ArrayQueue` with zero heap allocations, deallocations, locks, or syscalls.
//! A dedicated plugin-owned OS thread drains commands, maintains an active-note
//! bitmask `[u128; 16]`, paces sample offsets via `mach_wait_until`, and
//! guarantees `NoteOff` + `CC 123` (All Notes Off) flushing on stop/seek/drop.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crossbeam_queue::ArrayQueue;
use midir::ext::VirtualOutput;
use midir::{MidiOutput, MidiOutputConnection};

/// Standard MIDI resolution (960 ticks/quarter) divided by 24 PPQN = 40 ticks/pulse.
pub const TICKS_PER_MIDI_CLOCK: u64 = 40;
/// Preallocated capacity of the lock-free audio -> `CoreMIDI` ring buffer.
pub const COREMIDI_QUEUE_CAPACITY: usize = 8192;
/// Virtual `CoreMIDI` port name advertised to macOS / Audio MIDI Setup / hardware.
pub const DEFAULT_VIRTUAL_PORT_NAME: &str = "Paskovich Out";

#[cfg(target_os = "macos")]
#[repr(C)]
struct MachTimebaseInfo {
    numer: u32,
    denom: u32,
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn mach_timebase_info(info: *mut MachTimebaseInfo) -> i32;
    fn mach_absolute_time() -> u64;
    fn mach_wait_until(deadline: u64) -> i32;
}

/// Active note bitmask tracking all 16 MIDI channels x 128 pitches (256 bytes, `Copy`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ActiveNoteTracker {
    channels: [u128; 16],
}

impl ActiveNoteTracker {
    #[must_use]
    pub const fn new() -> Self {
        Self { channels: [0; 16] }
    }

    #[inline]
    pub fn note_on(&mut self, channel: u8, note: u8) {
        let ch = (channel & 0x0F) as usize;
        let pitch = note & 0x7F;
        self.channels[ch] |= 1u128 << pitch;
    }

    #[inline]
    pub fn note_off(&mut self, channel: u8, note: u8) {
        let ch = (channel & 0x0F) as usize;
        let pitch = note & 0x7F;
        self.channels[ch] &= !(1u128 << pitch);
    }

    #[must_use]
    pub fn is_active(&self, channel: u8, note: u8) -> bool {
        let ch = (channel & 0x0F) as usize;
        let pitch = note & 0x7F;
        (self.channels[ch] & (1u128 << pitch)) != 0
    }

    #[must_use]
    pub fn active_count(&self) -> usize {
        self.channels.iter().map(|m| m.count_ones() as usize).sum()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        let mut idx = 0;
        while idx < 16 {
            if self.channels[idx] != 0 {
                return false;
            }
            idx += 1;
        }
        true
    }

    /// Invoke `emit` for every active note in deterministic `(channel, note)` order,
    /// clearing the bitmask completely. Allocation-free.
    #[inline]
    pub fn drain_all(&mut self, mut emit: impl FnMut(u8, u8)) {
        for ch in 0..16u8 {
            let mut mask = self.channels[ch as usize];
            while mask != 0 {
                #[allow(clippy::cast_possible_truncation)]
                let pitch = mask.trailing_zeros() as u8;
                emit(ch, pitch);
                mask &= mask - 1;
            }
            self.channels[ch as usize] = 0;
        }
    }
}

/// Pure, allocation-free 24 PPQN MIDI clock pulse scheduler for `process()`.
///
/// Tracks the previous continuous tick position so consecutive blocks emit
/// `[0xFA/0xFB]` transport start/continue, `[0xF8]` every 40 ticks (24 PPQN),
/// and `[0xFC]` stop without drift or duplicate pulses.
#[derive(Debug, Clone, Copy, Default)]
pub struct MidiClockGenerator {
    was_playing: bool,
    last_end_tick_fp: f64,
    next_clock_tick: u64,
}

impl MidiClockGenerator {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            was_playing: false,
            last_end_tick_fp: 0.0,
            next_clock_tick: 0,
        }
    }

    pub fn reset(&mut self) {
        self.was_playing = false;
        self.last_end_tick_fp = 0.0;
        self.next_clock_tick = 0;
    }

    /// Generate transport control (`Start`/`Continue`/`Stop`) and 24 PPQN `ClockTick`
    /// timestamps (`sample_offset` within `0..block_len`) for this block.
    ///
    /// Calls `emit_transport(sample_offset, status_byte)` (`0xFA`, `0xFB`, `0xFC`)
    /// and `emit_clock(sample_offset)` for each `0xF8` pulse.
    pub fn advance_block(
        &mut self,
        playing: bool,
        start_tick_fp: f64,
        end_tick_fp: f64,
        block_len: usize,
        mut emit_transport: impl FnMut(u32, u8),
        mut emit_clock: impl FnMut(u32),
    ) {
        if !playing {
            if self.was_playing {
                emit_transport(0, 0xFC); // MIDI Stop
                self.was_playing = false;
            }
            self.last_end_tick_fp = start_tick_fp;
            return;
        }

        let jumped = !self.was_playing
            || start_tick_fp + 1.0 < self.last_end_tick_fp
            || (start_tick_fp - self.last_end_tick_fp).abs() > 240.0;

        if jumped {
            let status = if start_tick_fp < 40.0 { 0xFA } else { 0xFB }; // Start or Continue
            emit_transport(0, status);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let start_floor = start_tick_fp.max(0.0).floor() as u64;
            #[allow(clippy::cast_precision_loss)]
            let start_floor_f = start_floor as f64;
            let rem = start_floor % TICKS_PER_MIDI_CLOCK;
            self.next_clock_tick = if rem == 0 && (start_tick_fp - start_floor_f).abs() < 1e-6 {
                start_floor
            } else {
                start_floor + (TICKS_PER_MIDI_CLOCK - rem)
            };
        }

        let span = end_tick_fp - start_tick_fp;
        if span > 0.0 && block_len > 0 {
            let max_offset = u32::try_from(block_len.saturating_sub(1)).unwrap_or(0);
            #[allow(clippy::cast_precision_loss)]
            let block_f = block_len as f64;

            // Bound loop strictly to guard against malformed huge jumps inside one block.
            let mut pulses = 0u32;
            loop {
                #[allow(clippy::cast_precision_loss)]
                let tick_f = self.next_clock_tick as f64;
                if tick_f >= end_tick_fp || pulses >= 256 {
                    break;
                }
                if tick_f >= start_tick_fp - 1e-6 {
                    let frac = ((tick_f - start_tick_fp) / span).clamp(0.0, 1.0);
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let sample_offset =
                        (frac * block_f).floor().clamp(0.0, f64::from(max_offset)) as u32;
                    emit_clock(sample_offset);
                }
                self.next_clock_tick = self.next_clock_tick.saturating_add(TICKS_PER_MIDI_CLOCK);
                pulses += 1;
            }
            if pulses == 256 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let end_ceil = end_tick_fp.max(0.0).ceil() as u64;
                let rem = end_ceil % TICKS_PER_MIDI_CLOCK;
                self.next_clock_tick = if rem == 0 {
                    end_ceil
                } else {
                    end_ceil + (TICKS_PER_MIDI_CLOCK - rem)
                };
            }
        }

        self.was_playing = true;
        self.last_end_tick_fp = end_tick_fp;
    }
}

/// Fixed-size POD MIDI command pushed lock-free from the audio thread to the `CoreMIDI` thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreMidiCommand {
    /// Marks the sample rate (`Hz * 1000` to represent 44100/48000/96000 cleanly) of subsequent offsets.
    BeginBlock { sample_rate_millihz: u32 },
    /// Sample-offset Note On (`0x9n`).
    NoteOn {
        sample_offset: u32,
        channel: u8,
        note: u8,
        velocity: u8,
    },
    /// Sample-offset Note Off (`0x8n`).
    NoteOff {
        sample_offset: u32,
        channel: u8,
        note: u8,
        velocity: u8,
    },
    /// Sample-offset Control Change (`0xBn`).
    ControlChange {
        sample_offset: u32,
        channel: u8,
        cc: u8,
        value: u8,
    },
    /// Sample-offset 14-bit Pitch Bend (`0xEn`, `8192` center).
    PitchBend {
        sample_offset: u32,
        channel: u8,
        value: u16,
    },
    /// System Real-Time MIDI Clock (`0xF8`) at 24 PPQN.
    ClockTick { sample_offset: u32 },
    /// System Real-Time Transport Start (`0xFA`), Continue (`0xFB`), or Stop (`0xFC`).
    TransportRealtime { sample_offset: u32, status: u8 },
    /// Immediate All-Notes-Off flush over all active notes plus CC 123.
    PanicAllNotesOff,
}

/// Target `CoreMIDI` destination selection.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CoreMidiPortTarget {
    /// Advertise virtual source `"Paskovich Out"` so any macOS DAW/synth can subscribe.
    #[default]
    VirtualDefault,
    /// Match a hardware/system destination port whose name contains `substring` (case-insensitive).
    HardwareNameContains(String),
}

/// Lightweight metadata describing an available `CoreMIDI` destination port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreMidiPortInfo {
    pub index: usize,
    pub id: String,
    pub name: String,
}

#[derive(Debug)]
struct SharedState {
    queue: ArrayQueue<CoreMidiCommand>,
    port_target: Mutex<CoreMidiPortTarget>,
    port_epoch: AtomicU64,
    shutdown: AtomicBool,
    panic_epoch: AtomicU64,
    dropped_commands: AtomicUsize,
    sent_messages: AtomicU64,
    sent_clock_ticks: AtomicU64,
    panic_flushes: AtomicU64,
    active_notes_count: AtomicUsize,
    connected_port_name: Mutex<String>,
}

/// Cloneable, wait-free handle for pushing MIDI events from the RT audio thread.
#[derive(Clone, Debug)]
pub struct CoreMidiSender {
    shared: Arc<SharedState>,
}

impl CoreMidiSender {
    /// Push a command into the bounded lock-free queue without allocating, locking, or syscalling.
    #[inline]
    pub fn push(&self, cmd: CoreMidiCommand) {
        if self.shared.queue.push(cmd).is_err() {
            self.shared.dropped_commands.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn begin_block(&self, sample_rate_hz: f64) {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let millihz = (sample_rate_hz.clamp(1_000.0, 768_000.0) * 1000.0).round() as u32;
        self.push(CoreMidiCommand::BeginBlock {
            sample_rate_millihz: millihz,
        });
    }

    #[inline]
    pub fn note_on(&self, sample_offset: u32, channel: u8, note: u8, velocity: u8) {
        self.push(CoreMidiCommand::NoteOn {
            sample_offset,
            channel: channel & 0x0F,
            note: note & 0x7F,
            velocity: velocity.clamp(1, 127),
        });
    }

    #[inline]
    pub fn note_off(&self, sample_offset: u32, channel: u8, note: u8, velocity: u8) {
        self.push(CoreMidiCommand::NoteOff {
            sample_offset,
            channel: channel & 0x0F,
            note: note & 0x7F,
            velocity: velocity & 0x7F,
        });
    }

    #[inline]
    pub fn control_change(&self, sample_offset: u32, channel: u8, cc: u8, value: u8) {
        self.push(CoreMidiCommand::ControlChange {
            sample_offset,
            channel: channel & 0x0F,
            cc: cc & 0x7F,
            value: value & 0x7F,
        });
    }

    #[inline]
    pub fn pitch_bend(&self, sample_offset: u32, channel: u8, value: u16) {
        self.push(CoreMidiCommand::PitchBend {
            sample_offset,
            channel: channel & 0x0F,
            value: value.min(16_383),
        });
    }

    #[inline]
    pub fn clock_tick(&self, sample_offset: u32) {
        self.push(CoreMidiCommand::ClockTick { sample_offset });
    }

    #[inline]
    pub fn transport_realtime(&self, sample_offset: u32, status: u8) {
        self.push(CoreMidiCommand::TransportRealtime {
            sample_offset,
            status,
        });
    }

    #[inline]
    pub fn panic_all_notes_off(&self) {
        self.shared.panic_epoch.fetch_add(1, Ordering::Release);
        self.push(CoreMidiCommand::PanicAllNotesOff);
    }

    #[must_use]
    pub fn stats(&self) -> CoreMidiStats {
        CoreMidiStats {
            dropped_commands: self.shared.dropped_commands.load(Ordering::Relaxed),
            sent_messages: self.shared.sent_messages.load(Ordering::Relaxed),
            sent_clock_ticks: self.shared.sent_clock_ticks.load(Ordering::Relaxed),
            panic_flushes: self.shared.panic_flushes.load(Ordering::Relaxed),
            active_notes_count: self.shared.active_notes_count.load(Ordering::Relaxed),
        }
    }
}

/// Snapshot telemetry exposed safely to UI and integration tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CoreMidiStats {
    pub dropped_commands: usize,
    pub sent_messages: u64,
    pub sent_clock_ticks: u64,
    pub panic_flushes: u64,
    pub active_notes_count: usize,
}

/// Owned handle to the dedicated `CoreMIDI` dispatcher OS thread.
///
/// On drop, flushes any held active notes and joins cleanly off the audio thread.
pub struct CoreMidiEngine {
    shared: Arc<SharedState>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for CoreMidiEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoreMidiEngine")
            .field("stats", &self.sender().stats())
            .field("port", &self.connected_port_name())
            .finish()
    }
}

impl CoreMidiEngine {
    /// Start the dedicated OS dispatcher thread with virtual source `"Paskovich Out"`.
    #[must_use]
    pub fn start(virtual_port_name: &str) -> Self {
        Self::start_with_backend(virtual_port_name.to_string(), true)
    }

    /// Start the dispatcher in headless/loopback mode without opening `CoreMIDI` ports
    /// (intended for deterministic unit tests running in restricted environments).
    #[must_use]
    pub fn start_headless_for_test() -> Self {
        Self::start_with_backend(DEFAULT_VIRTUAL_PORT_NAME.to_string(), false)
    }

    fn start_with_backend(virtual_name: String, enable_coremidi: bool) -> Self {
        let shared = Arc::new(SharedState {
            queue: ArrayQueue::new(COREMIDI_QUEUE_CAPACITY),
            port_target: Mutex::new(CoreMidiPortTarget::VirtualDefault),
            port_epoch: AtomicU64::new(1),
            shutdown: AtomicBool::new(false),
            panic_epoch: AtomicU64::new(0),
            dropped_commands: AtomicUsize::new(0),
            sent_messages: AtomicU64::new(0),
            sent_clock_ticks: AtomicU64::new(0),
            panic_flushes: AtomicU64::new(0),
            active_notes_count: AtomicUsize::new(0),
            connected_port_name: Mutex::new(if enable_coremidi {
                virtual_name.clone()
            } else {
                "headless-null".to_string()
            }),
        });

        let thread_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("groove-coremidi".to_string())
            .spawn(move || dispatcher_loop(&thread_shared, &virtual_name, enable_coremidi))
            .ok();

        Self { shared, worker }
    }

    /// Enumerate currently connected `CoreMIDI` destination ports (never call on audio thread).
    #[must_use]
    pub fn list_output_ports() -> Vec<CoreMidiPortInfo> {
        let Ok(midi_out) = MidiOutput::new("Paskovich-Enum") else {
            return Vec::new();
        };
        midi_out
            .ports()
            .into_iter()
            .enumerate()
            .map(|(index, port)| {
                let id = port.id();
                let name = midi_out
                    .port_name(&port)
                    .unwrap_or_else(|_| format!("Port {index}"));
                CoreMidiPortInfo { index, id, name }
            })
            .collect()
    }

    /// Request switching the live `CoreMIDI` destination off the audio thread.
    pub fn select_output_target(&self, target: CoreMidiPortTarget) {
        if let Ok(mut guard) = self.shared.port_target.lock() {
            *guard = target;
            self.shared.port_epoch.fetch_add(1, Ordering::Release);
        }
    }

    #[must_use]
    pub fn connected_port_name(&self) -> String {
        self.shared
            .connected_port_name
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    #[must_use]
    pub fn sender(&self) -> CoreMidiSender {
        CoreMidiSender {
            shared: Arc::clone(&self.shared),
        }
    }

    /// Ask the dispatcher thread to immediately silence any lingering notes (for host/UI controls).
    pub fn panic(&self) {
        self.sender().panic_all_notes_off();
    }
}

impl Drop for CoreMidiEngine {
    fn drop(&mut self) {
        let _ = self.shared.queue.push(CoreMidiCommand::PanicAllNotesOff);
        self.shared.shutdown.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

struct Timebase {
    numer: u64,
    denom: u64,
}

impl Timebase {
    #[cfg(target_os = "macos")]
    fn current() -> Self {
        let mut info = MachTimebaseInfo { numer: 1, denom: 1 };
        unsafe {
            let _ = mach_timebase_info(&raw mut info);
        }
        Self {
            numer: u64::from(info.numer.max(1)),
            denom: u64::from(info.denom.max(1)),
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn current() -> Self {
        Self { numer: 1, denom: 1 }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    fn now_ticks() -> u64 {
        unsafe { mach_absolute_time() }
    }

    #[cfg(not(target_os = "macos"))]
    #[inline]
    fn now_ticks() -> u64 {
        0
    }

    #[inline]
    fn ns_to_mach_ticks(&self, ns: u64) -> u64 {
        let scaled = (u128::from(ns) * u128::from(self.denom)) / u128::from(self.numer);
        u64::try_from(scaled).unwrap_or(u64::MAX)
    }

    #[inline]
    fn sleep_until_mach_ticks(deadline_ticks: u64) {
        #[cfg(target_os = "macos")]
        unsafe {
            let now = Self::now_ticks();
            if deadline_ticks > now {
                let _ = mach_wait_until(deadline_ticks);
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = deadline_ticks;
        }
    }
}

fn open_connection(
    target: &CoreMidiPortTarget,
    virtual_name: &str,
) -> (Option<MidiOutputConnection>, String) {
    let mut last_err = "coremidi-unavailable";
    for attempt in 0..4 {
        if attempt > 0 {
            thread::sleep(Duration::from_millis(30));
        }
        let Ok(midi_out) = MidiOutput::new("Paskovich") else {
            last_err = "coremidi-unavailable";
            continue;
        };

        if let CoreMidiPortTarget::HardwareNameContains(needle) = target {
            let lower = needle.to_ascii_lowercase();
            let ports = midi_out.ports();
            let matched = ports
                .iter()
                .find(|p| {
                    midi_out
                        .port_name(p)
                        .is_ok_and(|name| name.eq_ignore_ascii_case(needle))
                })
                .or_else(|| {
                    ports.iter().find(|p| {
                        midi_out
                            .port_name(p)
                            .is_ok_and(|name| name.to_ascii_lowercase().contains(&lower))
                    })
                })
                .cloned();
            if let Some(matched) = matched {
                let resolved_name = midi_out
                    .port_name(&matched)
                    .unwrap_or_else(|_| needle.clone());
                if let Ok(conn) = midi_out.connect(&matched, "Paskovich-Out") {
                    return (Some(conn), resolved_name);
                }
                return open_connection(&CoreMidiPortTarget::VirtualDefault, virtual_name);
            }
        }

        match midi_out.create_virtual(virtual_name) {
            Ok(conn) => return (Some(conn), virtual_name.to_string()),
            Err(_) => {
                last_err = "coremidi-virtual-error";
            }
        }
    }
    (None, last_err.to_string())
}

fn emit_wire(conn: Option<&mut MidiOutputConnection>, shared: &SharedState, bytes: &[u8]) {
    if let Some(c) = conn {
        let _ = c.send(bytes);
    }
    shared.sent_messages.fetch_add(1, Ordering::Relaxed);
}

fn flush_panic(st: &mut DispatchState, shared: &SharedState) {
    let mut had_channels = [false; 16];
    let tracker = &mut st.tracker;
    let conn = &mut st.conn;
    tracker.drain_all(|ch, pitch| {
        had_channels[ch as usize] = true;
        emit_wire(conn.as_mut(), shared, &[0x80 | (ch & 0x0F), pitch & 0x7F, 0]);
    });
    for (ch, had_active) in had_channels.into_iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        let ch_u8 = (ch as u8) & 0x0F;
        let bit = 1u16 << ch_u8;
        let status = 0xB0 | ch_u8;
        if (st.pedal_channels & bit) != 0 {
            emit_wire(conn.as_mut(), shared, &[status, 64, 0]);
        }
        if (st.porta_channels & bit) != 0 {
            emit_wire(conn.as_mut(), shared, &[status, 65, 0]);
        }
        if (st.expr_channels & bit) != 0 {
            emit_wire(conn.as_mut(), shared, &[status, 11, 127]);
        }
        if (st.pitch_bent_channels & bit) != 0 {
            emit_wire(conn.as_mut(), shared, &[0xE0 | ch_u8, 0x00, 0x40]);
        }
        if had_active {
            emit_wire(conn.as_mut(), shared, &[status, 123, 0]);
        }
    }
    st.pedal_channels = 0;
    st.porta_channels = 0;
    st.expr_channels = 0;
    st.pitch_bent_channels = 0;
    shared.active_notes_count.store(0, Ordering::Relaxed);
    shared.panic_flushes.fetch_add(1, Ordering::Relaxed);
}

struct DispatchState {
    conn: Option<MidiOutputConnection>,
    tracker: ActiveNoteTracker,
    pedal_channels: u16,
    porta_channels: u16,
    expr_channels: u16,
    pitch_bent_channels: u16,
    seen_panic_epoch: u64,
    sample_rate_millihz: u32,
    block_base_ticks: u64,
    timebase: Timebase,
}

fn update_controller_masks(st: &mut DispatchState, channel: u8, cc: u8, value: u8) {
    let bit = 1u16 << (channel & 0x0F);
    let val7 = value & 0x7F;
    let set = val7 > 0;
    if cc == 64 {
        if set {
            st.pedal_channels |= bit;
        } else {
            st.pedal_channels &= !bit;
        }
    } else if cc == 65 {
        if set {
            st.porta_channels |= bit;
        } else {
            st.porta_channels &= !bit;
        }
    } else if cc == 11 {
        if val7 < 127 {
            st.expr_channels |= bit;
        } else {
            st.expr_channels &= !bit;
        }
    }
}

#[inline]
fn dispatch_pitch_bend(shared: &SharedState, st: &mut DispatchState, channel: u8, value: u16) {
    let ch = channel & 0x0F;
    let raw = value.min(16_383);
    let bit = 1u16 << ch;
    if raw == 8192 {
        st.pitch_bent_channels &= !bit;
    } else {
        st.pitch_bent_channels |= bit;
    }
    #[allow(clippy::cast_possible_truncation)]
    emit_wire(
        st.conn.as_mut(),
        shared,
        &[0xE0 | ch, (raw & 0x7F) as u8, ((raw >> 7) & 0x7F) as u8],
    );
}

fn dispatch_one_command(shared: &SharedState, st: &mut DispatchState, cmd: CoreMidiCommand) {
    match cmd {
        CoreMidiCommand::BeginBlock {
            sample_rate_millihz,
        } => {
            st.sample_rate_millihz = sample_rate_millihz.max(1_000_000);
            st.block_base_ticks = Timebase::now_ticks();
        }
        CoreMidiCommand::PanicAllNotesOff => {
            st.seen_panic_epoch = shared.panic_epoch.load(Ordering::Acquire);
            flush_panic(st, shared);
        }
        CoreMidiCommand::NoteOn {
            sample_offset,
            channel,
            note,
            velocity,
        } => {
            if !wait_for_offset(shared, st, sample_offset) {
                return;
            }
            st.tracker.note_on(channel, note);
            shared
                .active_notes_count
                .store(st.tracker.active_count(), Ordering::Relaxed);
            emit_wire(
                st.conn.as_mut(),
                shared,
                &[0x90 | (channel & 0x0F), note & 0x7F, velocity.clamp(1, 127)],
            );
        }
        CoreMidiCommand::NoteOff {
            sample_offset,
            channel,
            note,
            velocity,
        } => {
            if !wait_for_offset(shared, st, sample_offset) {
                return;
            }
            st.tracker.note_off(channel, note);
            shared
                .active_notes_count
                .store(st.tracker.active_count(), Ordering::Relaxed);
            emit_wire(
                st.conn.as_mut(),
                shared,
                &[0x80 | (channel & 0x0F), note & 0x7F, velocity & 0x7F],
            );
        }
        CoreMidiCommand::ControlChange {
            sample_offset,
            channel,
            cc,
            value,
        } => {
            if !wait_for_offset(shared, st, sample_offset) {
                return;
            }
            let ch = channel & 0x0F;
            let cc_num = cc & 0x7F;
            let val = value & 0x7F;
            update_controller_masks(st, ch, cc_num, val);
            emit_wire(st.conn.as_mut(), shared, &[0xB0 | ch, cc_num, val]);
        }
        CoreMidiCommand::PitchBend {
            sample_offset,
            channel,
            value,
        } => {
            if !wait_for_offset(shared, st, sample_offset) {
                return;
            }
            dispatch_pitch_bend(shared, st, channel, value);
        }
        CoreMidiCommand::ClockTick { sample_offset } => {
            if !wait_for_offset(shared, st, sample_offset) {
                return;
            }
            emit_wire(st.conn.as_mut(), shared, &[0xF8]);
            shared.sent_clock_ticks.fetch_add(1, Ordering::Relaxed);
        }
        CoreMidiCommand::TransportRealtime {
            sample_offset,
            status,
        } => {
            if !wait_for_offset(shared, st, sample_offset) {
                return;
            }
            emit_wire(st.conn.as_mut(), shared, &[status]);
        }
    }
}

fn dispatcher_loop(shared: &SharedState, virtual_name: &str, enable_coremidi: bool) {
    let mut st = DispatchState {
        conn: None,
        tracker: ActiveNoteTracker::new(),
        pedal_channels: 0,
        porta_channels: 0,
        expr_channels: 0,
        pitch_bent_channels: 0,
        seen_panic_epoch: shared.panic_epoch.load(Ordering::Acquire),
        sample_rate_millihz: 48_000_000,
        block_base_ticks: Timebase::now_ticks(),
        timebase: Timebase::current(),
    };
    let mut seen_epoch = 0u64;

    loop {
        if enable_coremidi {
            let epoch = shared.port_epoch.load(Ordering::Acquire);
            if epoch != seen_epoch {
                let target = shared
                    .port_target
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                if let Some(old_conn) = st.conn.take() {
                    st.conn = Some(old_conn);
                    flush_panic(&mut st, shared);
                    st.conn = None;
                }
                let (new_conn, resolved_name) = open_connection(&target, virtual_name);
                st.conn = new_conn;
                if let Ok(mut name_guard) = shared.connected_port_name.lock() {
                    *name_guard = resolved_name;
                }
                seen_epoch = epoch;
            }
        }

        let mut drained_any = false;
        while let Some(cmd) = shared.queue.pop() {
            drained_any = true;
            dispatch_one_command(shared, &mut st, cmd);
        }

        if shared.shutdown.load(Ordering::Acquire) {
            flush_panic(&mut st, shared);
            break;
        }

        if !drained_any {
            thread::sleep(Duration::from_millis(1));
        }
    }
}

#[inline]
fn wait_for_offset(shared: &SharedState, st: &mut DispatchState, sample_offset: u32) -> bool {
    const STEP_NS: u64 = 15_000_000;
    if sample_offset == 0 {
        return true;
    }
    let offset_ns = (u128::from(sample_offset) * 1_000_000_000_000u128)
        / u128::from(st.sample_rate_millihz.max(1));
    let total_ns = u64::try_from(offset_ns).unwrap_or(500_000_000).min(500_000_000);

    let mut waited_ns = 0u64;
    while waited_ns < total_ns {
        if shared.shutdown.load(Ordering::Acquire)
            || shared.panic_epoch.load(Ordering::Acquire) != st.seen_panic_epoch
        {
            return false;
        }
        let next_ns = total_ns.min(waited_ns.saturating_add(STEP_NS));
        let deadline = st.block_base_ticks.saturating_add(st.timebase.ns_to_mach_ticks(next_ns));
        Timebase::sleep_until_mach_ticks(deadline);
        waited_ns = next_ns;
    }
    !(shared.shutdown.load(Ordering::Acquire)
        || shared.panic_epoch.load(Ordering::Acquire) != st.seen_panic_epoch)
}
