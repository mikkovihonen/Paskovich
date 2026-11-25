use std::thread;
use std::time::Duration;

use groove_midi::{
    ActiveNoteTracker, CoreMidiEngine, CoreMidiPortTarget, MidiClockGenerator,
    TICKS_PER_MIDI_CLOCK,
};

#[test]
fn active_note_tracker_tracks_all_channels_and_drains_deterministically() {
    let mut tracker = ActiveNoteTracker::new();
    assert!(tracker.is_empty());

    tracker.note_on(0, 60);
    tracker.note_on(0, 64);
    tracker.note_on(9, 36);
    tracker.note_on(15, 127);
    assert_eq!(tracker.active_count(), 4);
    assert!(tracker.is_active(9, 36));

    tracker.note_off(0, 64);
    assert_eq!(tracker.active_count(), 3);
    assert!(!tracker.is_active(0, 64));

    let mut drained = Vec::new();
    tracker.drain_all(|ch, pitch| drained.push((ch, pitch)));
    assert_eq!(drained, vec![(0, 60), (9, 36), (15, 127)]);
    assert!(tracker.is_empty());
}

#[test]
fn midi_clock_24ppqn_emits_exact_24_pulses_per_quarter_note() {
    assert_eq!(TICKS_PER_MIDI_CLOCK, 40);
    let mut clock = MidiClockGenerator::new();
    let mut statuses = Vec::new();
    let mut clocks = Vec::new();

    // Simulate 4 beats (4 * 960 = 3840 ticks) across 64 blocks of 60 ticks each.
    let mut tick = 0.0f64;
    for block_idx in 0..64u64 {
        let next = tick + 60.0;
        let mut block_clocks = Vec::new();
        clock.advance_block(
            true,
            tick,
            next,
            512,
            |off, st| statuses.push((block_idx, off, st)),
            |off| block_clocks.push((block_idx, off)),
        );
        clocks.extend(block_clocks);
        tick = next;
    }

    assert_eq!(statuses, vec![(0, 0, 0xFA)]);
    // 4 quarter notes * 24 PPQN = 96 clock pulses cleanly inside [0, 3840).
    assert_eq!(clocks.len(), 96);

    // Stopping emits 0xFC; jumping forward & restarting past beat 1 emits 0xFB (Continue).
    let mut post_statuses = Vec::new();
    clock.advance_block(
        false,
        tick,
        tick,
        512,
        |off, st| post_statuses.push((off, st)),
        |_| {},
    );
    assert_eq!(post_statuses, vec![(0, 0xFC)]);

    post_statuses.clear();
    clock.advance_block(
        true,
        1920.0,
        1980.0,
        512,
        |off, st| post_statuses.push((off, st)),
        |_| {},
    );
    assert_eq!(post_statuses, vec![(0, 0xFB)]);
}

#[test]
fn headless_coremidi_engine_dispatches_and_flushes_stuck_notes_on_panic_and_drop() {
    let engine = CoreMidiEngine::start_headless_for_test();
    let sender = engine.sender();

    sender.begin_block(48_000.0);
    sender.note_on(0, 0, 60, 100);
    sender.note_on(0, 9, 36, 120);
    sender.clock_tick(0);

    thread::sleep(Duration::from_millis(25));
    let stats_active = sender.stats();
    assert_eq!(stats_active.active_notes_count, 2);
    assert_eq!(stats_active.sent_clock_ticks, 1);
    assert!(stats_active.sent_messages >= 3);

    sender.panic_all_notes_off();
    thread::sleep(Duration::from_millis(25));
    let stats_panicked = sender.stats();
    assert_eq!(stats_panicked.active_notes_count, 0);
    assert!(stats_panicked.panic_flushes >= 1);

    drop(engine);
}

#[test]
fn virtual_coremidi_engine_initializes_and_accepts_target_switch() {
    // Runs against real macOS CoreMIDI API (`MidiOutput::create_virtual`).
    let engine = CoreMidiEngine::start("GrooveBlueprint Test Out");
    let sender = engine.sender();
    sender.begin_block(44_100.0);
    sender.control_change(0, 0, 74, 96);
    sender.note_on(0, 1, 48, 110);
    sender.note_off(16, 1, 48, 0);

    thread::sleep(Duration::from_millis(25));
    let stats = sender.stats();
    assert_eq!(stats.dropped_commands, 0);

    // Switching back to VirtualDefault should flush cleanly and re-open virtual port.
    engine.select_output_target(CoreMidiPortTarget::VirtualDefault);
    thread::sleep(Duration::from_millis(25));
    let ports = CoreMidiEngine::list_output_ports();
    let _ = ports;
}
