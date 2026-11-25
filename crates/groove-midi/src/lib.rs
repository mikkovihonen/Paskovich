//! Standard MIDI File (SMF Type 1, 960 PPQN) exporter and validation helpers
//! for `GrooveBlueprint`.

pub mod coremidi;
pub mod smf;

pub use coremidi::{
    ActiveNoteTracker, COREMIDI_QUEUE_CAPACITY, CoreMidiCommand, CoreMidiEngine, CoreMidiPortInfo,
    CoreMidiPortTarget, CoreMidiSender, CoreMidiStats, DEFAULT_VIRTUAL_PORT_NAME,
    MidiClockGenerator, TICKS_PER_MIDI_CLOCK,
};
pub use smf::{
    ExportScope, MidiExportError, SmfInspection, export_smf_bytes, smf_sha256,
    validate_smf_bytes, write_smf_file,
};
