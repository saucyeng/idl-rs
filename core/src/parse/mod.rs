//! `.idl0` binary log parser.
//!
//! Decodes schema-3 `IDL0` logs. Records share the
//! `[type:u8][payload_len:u16 LE][payload]` framing; unknown record types are
//! skipped via `payload_len` for forward compatibility.
//!
//! The public entry point [`parse`] validates the magic bytes and schema byte
//! and dispatches to [`v3::parse_v3`], returning a
//! [`ParseResult`](crate::session::ParseResult) holding the parsed session plus
//! an optional truncation warning. The retired v1 (`ESPL`) and v2 (`IDL0`
//! schema 2) formats are no longer supported.

pub mod idl1;
pub mod idl1_timing;
pub mod reader;
pub mod records;
pub mod registry_preview;
pub mod v3;

#[cfg(any(test, feature = "test-fixtures"))]
pub mod test_buffers;

use crate::session::{ParseError, ParseResult};

/// This module's own version (C1 §4.3), SemVer 2.0.0 — bumped whenever the
/// `.idl0` parser's output or its timing-derivation logic changes. Stamped
/// into every `data.parquet` this crate writes for an `.idl0` source
/// ([`crate::store::parquet::write_session_parquet`]'s `importer_version`
/// argument); a mismatch against the currently-running build's value is one
/// of the two triggers for C1 §4.3's regeneration rule (the other being
/// [`crate::session::seam_correction::SEAM_CORRECTION_VERSION`]).
/// `0.3.0` (2026-09-20, rulings R240/R241): `<source>_t_recorded_us` holds the
/// **raw** pre-correction device stamp rather than a second copy of the
/// corrected one (C1 §3.2), and each IMU's grid ends at its own last recorded
/// sample rather than being padded out to the longest IMU's length (C1 §3.3).
/// Both change the columns written for an `.idl0` source, so every file an
/// earlier build wrote is stale.
///
/// `0.2.0` (2026-09-19): IMU `t_us` is each slot's recorded (burst-seam-
/// corrected) time rather than a uniform `t0 + slot × effective_period_us`
/// grid (C1 §3.1, §3.5 invariant 4). Every `.idl0` `data.parquet` written by
/// an earlier build carries IMU times that drift from the hardware stamps, so
/// `library stale` reports those sessions and `library rebuild` re-derives
/// them.
pub const IDL0_IMPORTER_VERSION: &str = "0.3.0";

/// The `.idl1` parser's own version (C1 §4.3), stamped into every
/// `data.parquet` written for an `.idl1` source and bumped whenever its
/// output or timing changes. `0.1.0` (2026-10-15): first version, chip-clock
/// IMU timing (`.idl1` DRAFT spec §3).
pub const IDL1_IMPORTER_VERSION: &str = "0.1.0";

/// Validates the magic bytes (and schema byte) and dispatches to the parser.
///
/// - `IDL1` → [`idl1::parse_idl1`] (IDL1 hardware's own format)
/// - `IDL0` + schema 3 → [`v3::parse_v3`]
///
/// Returns [`ParseError::InvalidMagicBytes`] for any other magic (including the
/// retired `ESPL` v1 format), [`ParseError::UnsupportedSchemaVersion`] for an
/// `IDL0` file whose schema byte is not 3 (including the retired schema-2 v2
/// format), and [`ParseError::TruncatedRecord`] when the buffer is too short to
/// read the magic / schema byte.
pub fn parse(bytes: &[u8]) -> Result<ParseResult, ParseError> {
    if bytes.len() < 4 {
        return Err(ParseError::TruncatedRecord(
            "File too short to read magic bytes (need 4)".to_string(),
        ));
    }
    let magic = String::from_utf8_lossy(&bytes[0..4]).into_owned();
    if magic == "IDL1" {
        return idl1::parse_idl1(bytes);
    }
    if magic != "IDL0" {
        return Err(ParseError::InvalidMagicBytes(format!(
            "Not a valid IDL0 log — expected IDL0, got: {magic}"
        )));
    }
    if bytes.len() < 5 {
        return Err(ParseError::TruncatedRecord(
            "File too short to read schema byte (need 5)".to_string(),
        ));
    }
    match bytes[4] {
        3 => v3::parse_v3(bytes),
        schema => Err(ParseError::UnsupportedSchemaVersion(format!(
            "Update the app to open this file (schema v{schema}, only v3 supported)"
        ))),
    }
}

/// Byte offset of the v3 header's `session start UTC ms` field: magic (4) +
/// schema version (1) + session UUID (16) + device id (6)
/// ([`v3::parse_v3`]'s own read order).
const V3_SESSION_START_MS_OFFSET: usize = 4 + 1 + 16 + 6;

/// Byte offset of the `.idl1` header's `session_start_utc_ms` (`.idl1` DRAFT
/// spec §4.1): magic 4 + format_version 2 + header_len 4 + session_uuid 16 +
/// device_id 6 + firmware_version 24.
pub const IDL1_SESSION_START_MS_OFFSET: usize = 56;

/// Reads the v3 header's `session start UTC ms` (UTC milliseconds since the
/// Unix epoch, `0` = the firmware never had a clock) out of the *first bytes*
/// of an `.idl0` file, without decoding a single record — the header peek C3
/// §3.3's `scan_folder` shows in its preview. `None` when `head` is not an
/// `IDL0` schema-3 file or is shorter than the fixed header prefix; a caller
/// with a real file need only pass the first
/// [`V3_SESSION_START_MS_OFFSET`] + 8 bytes.
///
/// Deliberately *not* the back-filled `effective_start_ms` [`v3::parse_v3`]
/// computes (C1 §3.1 `gps_backfill`): recovering that requires decoding GPS
/// records, which a folder scan must not do.
pub fn peek_session_start_ms(head: &[u8]) -> Option<i64> {
    if head.len() >= IDL1_SESSION_START_MS_OFFSET + 8 && &head[0..4] == b"IDL1" {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&head[IDL1_SESSION_START_MS_OFFSET..IDL1_SESSION_START_MS_OFFSET + 8]);
        return Some(i64::from_le_bytes(buf));
    }
    if head.len() < V3_SESSION_START_MS_OFFSET + 8 {
        return None;
    }
    if &head[0..4] != b"IDL0" || head[4] != 3 {
        return None;
    }
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&head[V3_SESSION_START_MS_OFFSET..V3_SESSION_START_MS_OFFSET + 8]);
    Some(i64::from_le_bytes(buf))
}

/// Byte offset of the session UUID in an `.idl0` schema-3 header: magic 4 +
/// schema version 1.
const V3_SESSION_UUID_OFFSET: usize = 4 + 1;

/// Byte offset of the session UUID in an `.idl1` header: magic 4 +
/// format_version 2 + header_len 4 (`.idl1` DRAFT spec §4.1).
const IDL1_SESSION_UUID_OFFSET: usize = 4 + 2 + 4;

/// Bytes a caller needs to pass to [`peek_session_id`]: enough for either
/// header's UUID.
pub const SESSION_ID_PEEK_BYTES: usize = IDL1_SESSION_UUID_OFFSET + 16;

/// Reads the session id a parse would give (the header's 16-byte session
/// UUID as 32 lowercase hex digits, exactly as [`parse`] sets
/// `Session::session_id`) out of the *first bytes* of an `.idl0` schema-3 or
/// `.idl1` log, without decoding anything else. `None` when `head` is
/// neither, or shorter than the UUID's end ([`SESSION_ID_PEEK_BYTES`]
/// covers both). Lets the library find a session's blob when its
/// `data.parquet`, which names the blob, is missing.
pub fn peek_session_id(head: &[u8]) -> Option<String> {
    let at = if head.len() >= 4 && &head[0..4] == b"IDL1" {
        IDL1_SESSION_UUID_OFFSET
    } else if head.len() >= 5 && &head[0..4] == b"IDL0" && head[4] == 3 {
        V3_SESSION_UUID_OFFSET
    } else {
        return None;
    };
    let uuid = head.get(at..at + 16)?;
    Some(records::to_hex(uuid))
}

#[cfg(test)]
mod dispatch_tests {
    use super::{parse, peek_session_id, SESSION_ID_PEEK_BYTES};
    use crate::parse::test_buffers::*;
    use crate::session::ParseError;

    #[test]
    fn auto_detects_v3_and_applies_scaling() {
        let accel: f32 = 32.0 / 32768.0;
        let buf = cat(&[
            Header { schema_version: 3, imu_mask: 0x01, ..Default::default() }
                .build(&[v3_registry_entry(0, 4, 800, accel, 0.0, "IMU0_AccelX", "g")]),
            frame(0x01, &imu_payload(0, 1250, &[16384])),
            session_end(),
        ]);
        let r = parse(&buf).unwrap();
        let ch = r.session.channels.iter().find(|c| c.channel_id == "IMU0_AccelX").unwrap();
        assert!((ch.materialize()[0] - 16.0).abs() < 1e-6);
    }

    #[test]
    fn peek_session_id_idl0_v3_head_matches_the_parsed_session_id() {
        // Arrange
        let buf = cat(&[Header { schema_version: 3, ..Default::default() }.build(&[]), session_end()]);

        // Act
        let peeked = peek_session_id(&buf[..SESSION_ID_PEEK_BYTES]);

        // Assert
        assert_eq!(peeked, Some(parse(&buf).unwrap().session.session_id));
    }

    #[test]
    fn peek_session_id_idl1_head_reads_the_uuid_after_the_length_field() {
        // Arrange — magic, format_version 2 B, header_len 4 B, then the UUID.
        let mut head = b"IDL1".to_vec();
        head.extend_from_slice(&[1, 0, 0, 1, 0, 0]);
        head.extend((0x10u8..0x20).collect::<Vec<u8>>());

        // Act
        let peeked = peek_session_id(&head);

        // Assert
        assert_eq!(peeked.as_deref(), Some("101112131415161718191a1b1c1d1e1f"));
    }

    #[test]
    fn peek_session_id_not_a_log_or_too_short_is_none() {
        // Arrange
        let gpx = b"<?xml version=\"1.0\"?><gpx>".to_vec();
        let short = b"IDL1\x01\x00".to_vec();

        // Act / Assert
        assert_eq!(peek_session_id(&gpx), None);
        assert_eq!(peek_session_id(&short), None);
    }

    #[test]
    fn espl_magic_now_returns_invalid_magic_bytes() {
        // v1 (`ESPL`) is retired — its magic is rejected, not parsed.
        let mut buf = vec![0u8; 128];
        buf[0..4].copy_from_slice(b"ESPL");
        assert!(matches!(parse(&buf), Err(ParseError::InvalidMagicBytes(_))));
    }

    #[test]
    fn idl0_schema_2_now_returns_unsupported_schema_version() {
        // v2 (`IDL0` schema 2) is retired — schema byte 2 is rejected.
        let buf = cat(&[Header { schema_version: 2, ..Default::default() }.build(&[]), session_end()]);
        assert!(matches!(parse(&buf), Err(ParseError::UnsupportedSchemaVersion(_))));
    }

    #[test]
    fn unknown_magic_returns_invalid_magic_bytes() {
        let buf = vec![0xDE, 0xAD, 0xBE, 0xEF];
        assert!(matches!(parse(&buf), Err(ParseError::InvalidMagicBytes(_))));
    }

    #[test]
    fn schema_4_returns_unsupported_schema_version() {
        let buf = cat(&[Header { schema_version: 4, ..Default::default() }.build(&[]), session_end()]);
        assert!(matches!(parse(&buf), Err(ParseError::UnsupportedSchemaVersion(_))));
    }

    #[test]
    fn too_short_for_magic_returns_truncated() {
        let buf = vec![0x49, 0x44];
        assert!(matches!(parse(&buf), Err(ParseError::TruncatedRecord(_))));
    }

    #[test]
    fn peek_session_start_ms_a_v3_header_returns_the_headers_own_value() {
        // Arrange
        let buf = cat(&[
            Header { schema_version: 3, session_start_ms: 1_700_000_000_000, ..Default::default() }.build(&[]),
            session_end(),
        ]);

        // Act
        let start = super::peek_session_start_ms(&buf);

        // Assert
        assert_eq!(start, Some(1_700_000_000_000));
    }

    #[test]
    fn peek_session_start_ms_a_header_with_no_clock_returns_zero_not_none() {
        // Arrange — `0` means "the firmware had no clock", which is a peek
        // result, not a failure to peek.
        let buf =
            cat(&[Header { schema_version: 3, session_start_ms: 0, ..Default::default() }.build(&[]), session_end()]);

        // Act
        let start = super::peek_session_start_ms(&buf);

        // Assert
        assert_eq!(start, Some(0));
    }

    #[test]
    fn peek_session_start_ms_an_idl1_header_returns_its_session_start() {
        // Arrange
        let mut b = crate::parse::idl1::tests::Builder::new();
        b.session_start_ms = 1_760_123_456_789;
        let buf = b.build();

        // Act
        let start = super::peek_session_start_ms(&buf);

        // Assert
        assert_eq!(start, Some(1_760_123_456_789));
    }

    #[test]
    fn peek_session_start_ms_a_non_idl0_or_short_buffer_is_none() {
        // Arrange
        let not_idl0 = vec![0xDE; 64];
        let too_short = vec![0x49, 0x44, 0x4C, 0x30, 3, 0, 0];

        // Act / Assert
        assert_eq!(super::peek_session_start_ms(&not_idl0), None);
        assert_eq!(super::peek_session_start_ms(&too_short), None);
    }
}
