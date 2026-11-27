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
    let engine = CoreMidiEngine::start("Paskovich Test Out");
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

#[cfg(target_os = "macos")]
#[test]
fn coremidi_engine_loopback_delivers_wire_midi_clock_and_panic_bytes() {
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use midir::MidiInput;
    use midir::ext::VirtualInput;

    let port_name = format!("PaskovichLoopbackTest-{}", std::process::id());
    let received: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
    let midi_in = MidiInput::new("paskovich-coremidi-loopback-rx").expect("create MidiInput");
    let _rx_conn = midi_in
        .create_virtual(
            &port_name,
            move |_ts, bytes, state| {
                if let Ok(mut guard) = state.lock() {
                    guard.push(bytes.to_vec());
                }
            },
            Arc::clone(&received),
        )
        .expect("create virtual CoreMIDI receiver");

    let engine = CoreMidiEngine::start("Paskovich Loopback Test Out");
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        engine.select_output_target(CoreMidiPortTarget::HardwareNameContains(port_name.clone()));
        if engine.connected_port_name().contains(&port_name) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for CoreMidiEngine to connect to virtual receiver `{port_name}` (current: {:?})",
            engine.connected_port_name()
        );
        thread::sleep(Duration::from_millis(25));
    }

    thread::sleep(Duration::from_millis(25));
    received.lock().expect("lock rx").clear();

    let sender = engine.sender();
    sender.begin_block(48_000.0);
    sender.control_change(0, 0, 74, 96);
    sender.note_on(0, 1, 48, 110);
    sender.clock_tick(0);
    sender.note_off(16, 1, 48, 0);
    sender.note_on(24, 2, 60, 100);

    let expected_wire: [&[u8]; 5] = [
        &[0xB0, 74, 96],
        &[0x91, 48, 110],
        &[0xF8],
        &[0x81, 48, 0],
        &[0x92, 60, 100],
    ];
    let msg_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let msgs = received.lock().expect("lock rx");
        if expected_wire
            .iter()
            .all(|want| msgs.iter().any(|got| got.as_slice() == *want))
        {
            break;
        }
        assert!(
            Instant::now() < msg_deadline,
            "timed out waiting for wire MIDI loopback messages; got={:?}",
            *msgs
        );
        drop(msgs);
        thread::sleep(Duration::from_millis(10));
    }

    received.lock().expect("lock rx").clear();
    sender.panic_all_notes_off();

    let panic_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let msgs = received.lock().expect("lock rx");
        let saw_cc123 = msgs
            .iter()
            .any(|m| m.len() == 3 && (m[0] & 0xF0) == 0xB0 && m[1] == 123 && m[2] == 0);
        let saw_note_off = msgs.iter().any(|m| m.as_slice() == [0x82, 60, 0]);
        if saw_cc123 || saw_note_off {
            assert!(
                saw_cc123 || saw_note_off,
                "expected panic NoteOff or CC 123, got={:?}",
                *msgs
            );
            break;
        }
        assert!(
            Instant::now() < panic_deadline,
            "timed out waiting for panic flush wire MIDI bytes; got={:?}",
            *msgs
        );
        drop(msgs);
        thread::sleep(Duration::from_millis(10));
    }

    assert_eq!(sender.stats().dropped_commands, 0);
}

#[cfg(target_os = "macos")]
#[test]
fn coremidi_loopback_delivers_large_offset_and_resets_pitch_bend_and_cc11_on_panic() {
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use midir::MidiInput;
    use midir::ext::VirtualInput;

    let port_name = format!("PaskovichPhase4Loopback-{}", std::process::id());
    let received: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
    let midi_in = MidiInput::new("paskovich-coremidi-phase4-rx").expect("create MidiInput");
    let _rx_conn = midi_in
        .create_virtual(
            &port_name,
            move |_ts, bytes, state| {
                if let Ok(mut guard) = state.lock() {
                    guard.push(bytes.to_vec());
                }
            },
            Arc::clone(&received),
        )
        .expect("create virtual CoreMIDI receiver");

    let engine = CoreMidiEngine::start("Paskovich Phase4 Test Out");
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        engine.select_output_target(CoreMidiPortTarget::HardwareNameContains(port_name.clone()));
        if engine.connected_port_name().contains(&port_name) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for Phase4 virtual receiver `{port_name}`"
        );
        thread::sleep(Duration::from_millis(25));
    }

    thread::sleep(Duration::from_millis(25));
    received.lock().expect("lock rx").clear();

    // 3072 samples @ 44.1 kHz ~= 69.7 ms (> previous 40 ms wait_for_offset cap)
    let sender = engine.sender();
    sender.begin_block(44_100.0);
    sender.control_change(0, 1, 11, 72);
    sender.pitch_bend(3072, 1, 0x18CD);

    let pb_lo_byte = (0x18CD_u16 & 0x7F) as u8;
    let pb_hi_byte = ((0x18CD_u16 >> 7) & 0x7F) as u8;
    let msg_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let msgs = received.lock().expect("lock rx");
        let saw_cc11 = msgs.iter().any(|m| m.as_slice() == [0xB1, 11, 72]);
        let saw_pb = msgs.iter().any(|m| m.as_slice() == [0xE1, pb_lo_byte, pb_hi_byte]);
        if saw_cc11 && saw_pb {
            break;
        }
        assert!(
            Instant::now() < msg_deadline,
            "timed out waiting for >40ms offset CC11 + PitchBend; got={:?}",
            *msgs
        );
        drop(msgs);
        thread::sleep(Duration::from_millis(10));
    }

    received.lock().expect("lock rx").clear();
    sender.panic_all_notes_off();

    let panic_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let msgs = received.lock().expect("lock rx");
        let saw_expr_reset = msgs.iter().any(|m| m.as_slice() == [0xB1, 11, 127]);
        let saw_pb_reset = msgs.iter().any(|m| m.as_slice() == [0xE1, 0x00, 0x40]);
        if saw_expr_reset && saw_pb_reset {
            break;
        }
        assert!(
            Instant::now() < panic_deadline,
            "timed out waiting for panic CC11=127 & PitchBend=8192 resets; got={:?}",
            *msgs
        );
        drop(msgs);
        thread::sleep(Duration::from_millis(10));
    }
}
