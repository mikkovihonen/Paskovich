use thiserror::Error;

/// Errors produced during deterministic arrangement synthesis or track reduction.
#[derive(Debug, Error)]
pub enum SynthError {
    #[error("IR validation failed: {0}")]
    Ir(#[from] groove_ir::IrError),

    #[error("blueprint contains no stems to synthesize")]
    NoStems,

    #[error("blueprint contains no tempo_map entries")]
    NoTempoMap,
}
