use std::io::Read;

use sha2::{Digest, Sha256};

use crate::model::PersistedPluginState;
use crate::validation::IrError;

/// Magic bytes prefixing every `GBIR` persisted state blob.
pub const GBIR_MAGIC: &[u8; 4] = b"GBIR";

/// Current `GBIR` binary format version.
pub const GBIR_VERSION: u16 = 1;

/// Maximum allowed decompressed `MessagePack` payload size (64 MiB) to guard against malformed inputs.
const MAX_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

/// Default zstd compression level for `GBIR` blobs.
const ZSTD_LEVEL: i32 = 3;

/// Compute lowercase hexadecimal SHA-256 digest of a byte slice.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Encode [`PersistedPluginState`] into the binary `GBIR` envelope:
/// `[b"GBIR", version_u16_le, zstd(msgpack_named(state))]`.
///
/// # Errors
/// Returns [`IrError`] if validation, `MessagePack` serialization, or zstd compression fails.
pub fn encode_gbir(state: &PersistedPluginState) -> Result<Vec<u8>, IrError> {
    state.validate()?;
    let msgpack = rmp_serde::to_vec_named(state)?;
    let compressed = zstd::stream::encode_all(msgpack.as_slice(), ZSTD_LEVEL)?;

    let mut out = Vec::with_capacity(6 + compressed.len());
    out.extend_from_slice(GBIR_MAGIC);
    out.extend_from_slice(&GBIR_VERSION.to_le_bytes());
    out.extend_from_slice(&compressed);
    Ok(out)
}

/// Decode and validate [`PersistedPluginState`] from a binary `GBIR` envelope.
///
/// # Errors
/// Returns [`IrError`] if the header magic or version is invalid, decompression exceeds bounds or fails,
/// `MessagePack` decoding fails, or the resulting state fails validation.
pub fn decode_gbir(bytes: &[u8]) -> Result<PersistedPluginState, IrError> {
    if bytes.len() < 6 {
        return Err(IrError::InvalidHeader(format!(
            "GBIR blob too short: {} bytes (expected at least 6)",
            bytes.len()
        )));
    }
    if &bytes[0..4] != GBIR_MAGIC {
        return Err(IrError::InvalidHeader(format!(
            "invalid GBIR magic: {:?}",
            &bytes[0..4]
        )));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != GBIR_VERSION {
        return Err(IrError::UnsupportedVersion(version));
    }

    let decoder = zstd::stream::read::Decoder::new(&bytes[6..])?;
    let mut bounded = decoder.take((MAX_DECOMPRESSED_BYTES as u64) + 1);
    let mut decompressed = Vec::new();
    bounded.read_to_end(&mut decompressed)?;
    if decompressed.len() > MAX_DECOMPRESSED_BYTES {
        return Err(IrError::PayloadTooLarge(MAX_DECOMPRESSED_BYTES));
    }

    let state: PersistedPluginState = rmp_serde::from_slice(&decompressed)?;
    state.validate()?;
    Ok(state)
}
