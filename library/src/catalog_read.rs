//! Catalog read API (contract C3 §3.2) — the seven read queries the
//! `idl1-bridge` catalog commands wrap. `catalog` is write/rebuild only.
//! `get_session`/`get_track` read canonical files directly, never the catalog
//! (C4 §5: "nothing reads the catalog for truth"); `list_laps` reads the
//! catalog's cached `laps`/`lap_summary` tables, as C3 §3.2 states explicitly
//! for that one command.
//!
//! **Not-found encoding:** this module raises [`CatalogErrorKind::NotFound`]
//! explicitly wherever an id/path has no backing row/file; a genuine
//! `rusqlite::Error` (e.g. a corrupt `catalog.sqlite`) keeps
//! `CatalogErrorKind::Sql` via `catalog.rs`'s own `From<rusqlite::Error>`, and
//! any other failure (filesystem, parse) folds to `Io`. `idl1-bridge`'s
//! `From<CatalogError> for IpcError` maps `NotFound -> not_found`, `Sql ->
//! internal`, `Io -> io` — matching C3 §3.2's per-command error sets exactly.

use std::path::Path;

use rusqlite::Connection;

use crate::catalog::{open_catalog, rebuild_catalog, CatalogError, CatalogErrorKind, RebuildReport};
use idl_rs::store::parquet::{parse_source_format, read_channel_index, read_channel_sample_counts, read_session_metadata};
use idl_rs::store::session_json::{
    read_session_json, LapJson, NeutralZoneVisitJson, OverlayLapKeyJson, SectorJson, TrackVisitJson,
};
use idl_rs::session::synthesis::plan_base_channels;
use idl_rs::track_artifact::read::read_track;

/// One row of the catalog `sessions` table (C4 §5), mirrored field for
/// field per C3 §3.2's `SessionSummary`.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionSummary {
    pub session_id: String,
    /// Hex-encoded, lowercase, 64 chars (C4 §5 `sessions.blob_sha256`).
    pub blob_sha256: String,
    /// One of `"idl0"`/`"fit"`/`"gpx"`/`"csv"` — file-level, which importer
    /// produced this session (C1 §2 `Session.source_format`).
    pub source_format: String,
    /// `None` for FIT/GPX/CSV sources — no device (C1 §2).
    pub device_id: Option<String>,
    /// `None` for FIT/GPX/CSV sources (C1 §2).
    pub config_checksum: Option<String>,
    /// SemVer 2.0.0 (C1 §4.3).
    pub importer_version: String,
    /// e.g. `"v1"` (C1 §4.3).
    pub seam_correction_version: String,
    /// SemVer 2.0.0, `idl-rs` core `CARGO_PKG_VERSION` (C1 §4.3).
    pub engine_version: String,
    /// Recording start, Unix epoch milliseconds; `0` = unknown (C1 §3.1).
    pub timestamp_utc_ms: i64,
    /// Catalog row insert time (import time), Unix epoch milliseconds.
    pub created_at_ms: i64,
    /// `""` = not set.
    pub rider: String,
    pub bike: String,
    pub venue_name: String,
    pub event_name: String,
    pub event_session: String,
    pub short_comment: String,
    pub tag: String,
    /// `None` until laps are indexed for this session; counts the same rows
    /// [`list_laps`] returns.
    pub lap_count: Option<u32>,
    /// Milliseconds. `None` when the catalog row has no duration (see
    /// `catalog.rs`'s `RebuildReport` — sessions with fewer than two `t`
    /// samples).
    pub duration_ms: Option<i64>,
}

/// C1 `Session` metadata plus `session.json` content (C3 §3.2). Read from
/// canonical files, never from the catalog — a `SessionSummary` row is a
/// possibly-stale cache of a subset of these same values.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionDetail {
    pub session_id: String,
    pub device_id: Option<String>,
    pub timestamp_utc_ms: i64,
    pub config_checksum: Option<String>,
    /// One of `"idl0"`/`"fit"`/`"gpx"`/`"csv"`, lowercase (C1 `SourceFormat`).
    pub source_format: String,
    pub blob_sha256: String,
    pub channels: Vec<ChannelSummary>,

    pub rider: String,
    pub bike: String,
    pub bike_comment: String,
    pub venue_name: String,
    pub event_name: String,
    pub event_session: String,
    pub short_comment: String,
    pub long_comment: String,
    pub tag: String,
    /// Verbatim `BikeProfile.config` at recording time (C1 §6).
    pub bike_profile_snapshot: Option<serde_json::Value>,

    /// `session.json`'s own `laps[]` — the file-native lap shape, distinct
    /// from [`LapSummary`] (the catalog's cached shape, [`list_laps`]-only).
    pub laps: Vec<LapDetail>,
    pub track_visits: Vec<TrackVisitSummary>,
    /// `None` = "use fastest lap" (C1 §6).
    pub reference_lap_number: Option<u32>,
    /// Sorted ascending (C1 §6).
    pub ignored_lap_numbers: Vec<u32>,
    pub main_lap_number: Option<u32>,
    pub overlay_lap_key: Option<OverlayLapKeyJson>,
    pub starred_lap_number: Option<u32>,
    /// Opaque, do not parse (C1 §6).
    pub track_visits_library_hash: Option<String>,
    /// The bike this session was ridden on (C1 §6); `""` = not attached.
    pub bike_id: String,
    /// What the session took from its bike's log: the entries and the
    /// setup sheet at its start (C1 §6).
    pub bike_log: Option<crate::bikelog::SessionBikeLog>,
    /// Live linked videos, in `session.json` order, each with whether its
    /// file is on this device (C3 §3.12).
    pub videos: Vec<idl_rs::video::SessionVideo>,
}

/// Mirrors C1 §6 `session.json`'s `laps[]` object field for field — the
/// file-native lap shape, distinct from [`LapSummary`]'s catalog shape.
#[derive(Debug, Clone, PartialEq)]
pub struct LapDetail {
    /// 1-based (C1 §6 `laps[].lap_number`).
    pub lap_number: u32,
    /// C1 §6 `laps[].kind`: normal, out or in. Out and in laps are listed but
    /// skipped by "fastest" and by averages, like an ignored lap.
    pub kind: idl_rs::laps::LapKind,
    /// Unix epoch milliseconds.
    pub start_timestamp_ms: i64,
    pub end_timestamp_ms: i64,
    /// Milliseconds — `end_timestamp_ms - start_timestamp_ms`.
    pub raw_elapsed_ms: i64,
    /// Milliseconds — `raw_elapsed_ms` minus neutral-zone time.
    pub lap_time_ms: i64,
    /// Seconds, recording-time (t=0-anchored).
    pub start_time_secs: f64,
    pub end_time_secs: f64,
    /// C1 §6 `laps[].sectors` — re-exports `session_json`'s [`SectorJson`] as
    /// `session.json` holds them.
    pub sectors: Vec<SectorJson>,
    /// C1 §6 `laps[].neutral_zone_visits` — re-exports the
    /// [`NeutralZoneVisitJson`].
    pub neutral_zone_visits: Vec<NeutralZoneVisitJson>,
}

/// One visit to a track-library entry, with its own cached laps (C1 §6).
#[derive(Debug, Clone, PartialEq)]
pub struct TrackVisitSummary {
    /// UUID (C1 §6 `track_visits[].visit_id`).
    pub visit_id: String,
    /// UUID.
    pub track_id: String,
    pub start_timestamp_ms: i64,
    /// Always `>= start_timestamp_ms`.
    pub end_timestamp_ms: i64,
    /// Same shape as [`SessionDetail::laps`]; `[]` when `session.json`
    /// omits the key.
    pub laps: Vec<LapDetail>,
}

/// One channel's summary within [`SessionDetail`] (C3 §3.2).
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelSummary {
    pub channel_id: String,
    /// Hz, metadata only — never used to synthesize time (C1 §3.5).
    pub nominal_rate_hz: f64,
    /// C1 §4.1's per-channel unit.
    pub unit: String,
    /// Channel-level: which sensor this channel came from (C1 §4.2), e.g.
    /// `"imu0"`, `"gps"`, `"fit"`, `"gpx"`. Distinct from the file-level
    /// `source_format` on [`SessionSummary`]/[`SessionDetail`].
    pub source_kind: String,
    /// `"event"` iff `nominal_rate_hz == 0.0`, `"fixed-rate"` otherwise
    /// (C1 §4.2, C3 §3.2's own rule).
    pub channel_kind: String,
    pub sample_count: u64,
}

/// One row of the catalog `laps` table plus its `lap_summary` rows (C3
/// §3.2, [`list_laps`]-only shape).
#[derive(Debug, Clone, PartialEq)]
pub struct LapSummary {
    /// 1-based (C4 §5 `laps.lap_number`, C1 §6 `laps[].lap_number`).
    pub lap_number: i32,
    /// Milliseconds (C4 §5 `laps.lap_time_ms`).
    pub lap_time_ms: i64,
    /// `None` if this lap isn't attributed to a track (C4 §5 `laps.track_id`).
    pub track_id: Option<String>,
    /// `lap_summary` rows for this `(session, lap)`, `channel_id` ascending.
    pub channel_stats: Vec<LapChannelStat>,
}

/// One `lap_summary` row (C4 §5).
#[derive(Debug, Clone, PartialEq)]
pub struct LapChannelStat {
    /// Materialised channel name (C4 §5 `lap_summary.channel_id`).
    pub channel_id: String,
    /// 64-hex — which `derived/<hash>.parquet` this was computed from.
    pub derived_hash: String,
    pub min_value: f64,
    pub max_value: f64,
    pub mean_value: f64,
}

/// One row of the catalog `workbooks` table (C4 §5), mirrored field for
/// field per C3 §3.2's `WorkbookSummary`.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkbookSummary {
    /// Stable id from front matter (C2).
    pub workbook_id: String,
    /// The bare, filesystem-sanitised display name used as
    /// `workbooks/<file_name>.idl1wb` (C4 §2).
    pub file_name: String,
    /// Display name from front matter (C2).
    pub name: String,
    /// File mtime, Unix epoch milliseconds.
    pub updated_at_ms: i64,
    pub size_bytes: u64,
}

/// One row of the catalog `tracks` table (C4 §5), excluding `full_json` —
/// mirrored field for field per C3 §3.2's `TrackSummary`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackSummary {
    pub track_id: String,
    pub name: String,
    pub venue_name: String,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

/// The full `.idl0t` artifact content (C3 §3.2), decimal-degree domain types
/// throughout, taken from the same parsed
/// [`Track`](idl_rs::track_artifact::model::Track) as the scalars.
#[derive(Debug, Clone)]
pub struct TrackDetail {
    pub track_id: String,
    pub name: String,
    pub venue_name: String,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub lap_timing: Option<idl_rs::laps::model::LapTiming>,
    pub neutral_zones: Vec<idl_rs::laps::model::NeutralZone>,
    pub sector_gates: Vec<idl_rs::laps::model::SectorGate>,
    pub reference_polyline: Vec<idl_rs::gps::GpsFix>,
}

/// A not-found-shaped [`CatalogError`].
fn not_found(message: impl Into<String>) -> CatalogError {
    CatalogError { kind: CatalogErrorKind::NotFound, message: message.into() }
}

/// Folds any I/O/parse/schema failure into `CatalogErrorKind::Io` — this
/// module's default bucket for "not the not-found case" (see the module doc
/// comment). Takes anything `Display` so it covers `ParquetStoreError`,
/// `SessionJsonError`, `ConfigError` and `std::io::Error` alike without a
/// `From` impl per source type.
fn io_like(message: impl std::fmt::Display) -> CatalogError {
    CatalogError { kind: CatalogErrorKind::Io, message: message.to_string() }
}

/// C3 §3.2 `list_sessions()` — every `sessions` row, most recent first.
pub fn list_sessions(data_root: &Path) -> Result<Vec<SessionSummary>, CatalogError> {
    let conn = open_catalog(&data_root.join("catalog.sqlite"))?;
    let mut stmt = conn.prepare(
        "SELECT session_id, blob_sha256, source_format, device_id, config_checksum, importer_version, \
         seam_correction_version, engine_version, timestamp_utc_ms, created_at_ms, rider, bike, venue_name, \
         event_name, event_session, short_comment, tag, lap_count, duration_ms \
         FROM sessions ORDER BY timestamp_utc_ms DESC",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok(SessionSummary {
            session_id: r.get(0)?,
            blob_sha256: r.get(1)?,
            source_format: r.get(2)?,
            device_id: r.get(3)?,
            config_checksum: r.get(4)?,
            importer_version: r.get(5)?,
            seam_correction_version: r.get(6)?,
            engine_version: r.get(7)?,
            timestamp_utc_ms: r.get(8)?,
            created_at_ms: r.get(9)?,
            rider: r.get(10)?,
            bike: r.get(11)?,
            venue_name: r.get(12)?,
            event_name: r.get(13)?,
            event_session: r.get(14)?,
            short_comment: r.get(15)?,
            tag: r.get(16)?,
            lap_count: r.get::<_, Option<i64>>(17)?.map(|n| n as u32),
            duration_ms: r.get(18)?,
        })
    })?;
    rows.collect::<Result<Vec<_>, _>>().map_err(CatalogError::from)
}

/// One catalogued session whose `data.parquet` was written by a different
/// importer version than this build runs (C3 §3.3 `list_stale_sessions`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaleSession {
    pub session_id: String,
    /// == `sessions.source_format` — the importer id this session was
    /// imported with (C1 `Session.source_format`).
    pub importer_id: String,
    /// The `importer_version` string stamped on this session's `data.parquet`
    /// when it was (re)imported (C1 §4.3), SemVer as the importer stamps it.
    pub stored_version: String,
    /// The running build's `importer_version` for `importer_id`
    /// ([`idl_rs::import::current_importer_version`]), SemVer as the importer
    /// stamps it.
    pub current_version: String,
}

/// C3 §3.3 `list_stale_sessions()` — every catalogued session whose stored
/// `importer_version` differs from the running build's constant for its
/// importer, ordered by `session_id` for a deterministic result. A cheap
/// catalog-only query: one `SELECT` over `sessions`, no file reads. A row
/// whose `source_format` has no current version (an importer this build
/// does not know) is skipped, not reported stale — there is nothing to
/// compare it against.
pub fn list_stale_sessions(conn: &Connection) -> Result<Vec<StaleSession>, CatalogError> {
    let mut stmt = conn.prepare("SELECT session_id, source_format, importer_version FROM sessions")?;
    let rows: Vec<(String, String, String)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(CatalogError::from)?;

    let mut out: Vec<StaleSession> = rows
        .into_iter()
        .filter_map(|(session_id, importer_id, stored_version)| {
            let current_version = idl_rs::import::current_importer_version(&importer_id)?;
            if stored_version == current_version {
                None
            } else {
                Some(StaleSession {
                    session_id,
                    importer_id,
                    stored_version,
                    current_version: current_version.to_string(),
                })
            }
        })
        .collect();
    out.sort_by(|a, b| a.session_id.cmp(&b.session_id));
    Ok(out)
}

/// C3 §3.2 `get_session(session_id)` — C1 `Session` metadata plus
/// `session.json` content, read from canonical files only, never the
/// catalog (C4 §5).
///
/// Reads the file **footer** only: decoding every channel to report its
/// `sample_count` would allocate gigabytes on the largest sessions.
/// [`read_channel_index`] gives the identity and
/// [`read_channel_sample_counts`] the exact counts, both from metadata.
pub fn get_session(data_root: &Path, session_id: &str) -> Result<SessionDetail, CatalogError> {
    let session_dir = data_root.join("sessions").join(session_id);
    if !session_dir.is_dir() {
        return Err(not_found(format!("session {session_id} not found")));
    }

    let dp_path = session_dir.join("data.parquet");
    let sj_path = session_dir.join("session.json");
    let metadata = read_session_metadata(&dp_path).map_err(io_like)?;
    let doc = read_session_json(&sj_path).map_err(io_like)?;
    let index = read_channel_index(&session_dir).map_err(io_like)?;
    let counts = read_channel_sample_counts(&session_dir).map_err(io_like)?;
    let source_format = parse_source_format(&metadata.source_format).map_err(io_like)?;

    // Both readers walk the file's schema fields in order and skip the same
    // axis columns, so the two lists are the same channels in the same
    // order. Zipping rather than looking each name up keeps that invariant
    // visible — and checked, since a future divergence would otherwise
    // report every `sample_count` as a silent zero.
    if counts.len() != index.len() {
        return Err(io_like(format!(
            "{} channel columns but {} sample counts for session {session_id} — the two footer readers disagree",
            index.len(),
            counts.len()
        )));
    }
    let mut channels = Vec::with_capacity(index.len());
    for (c, (name, count)) in index.iter().zip(counts.iter()) {
        if name != &c.channel_id {
            return Err(io_like(format!(
                "channel column {} paired with sample count for {name} on session {session_id}",
                c.channel_id
            )));
        }
        channels.push(ChannelSummary {
            channel_id: c.channel_id.clone(),
            nominal_rate_hz: c.nominal_rate_hz,
            unit: c.unit.clone(),
            source_kind: c.source_kind.clone(),
            channel_kind: if c.nominal_rate_hz == 0.0 { "event".to_string() } else { "fixed-rate".to_string() },
            sample_count: *count as u64,
        });
    }
    channels.extend(base_channel_summaries(&channels));

    let videos = crate::video::session_videos(data_root, &doc);
    Ok(SessionDetail {
        session_id: session_id.to_string(),
        device_id: metadata.device_id,
        timestamp_utc_ms: idl_rs::store::session_json::effective_start_ms(&doc, metadata.timestamp_utc_ms),
        config_checksum: metadata.config_checksum,
        // Parsed and re-rendered, not passed through: a token that is not
        // one of C1 §4.3's four is a corrupt file and must fail here, as it
        // did when this function decoded the whole session to find out.
        source_format: source_format.as_str().to_string(),
        blob_sha256: metadata.blob_sha256,
        channels,
        rider: doc.rider,
        bike: doc.bike,
        bike_comment: doc.bike_comment,
        venue_name: doc.venue_name,
        event_name: doc.event_name,
        event_session: doc.event_session,
        short_comment: doc.short_comment,
        long_comment: doc.long_comment,
        tag: doc.tag,
        bike_profile_snapshot: doc.bike_profile_snapshot,
        laps: doc.laps.iter().map(lap_json_to_detail).collect(),
        track_visits: doc.track_visits.iter().map(track_visit_json_to_summary).collect(),
        reference_lap_number: doc.reference_lap_number,
        ignored_lap_numbers: doc.ignored_lap_numbers,
        main_lap_number: doc.main_lap_number,
        overlay_lap_key: doc.overlay_lap_key,
        starred_lap_number: doc.starred_lap_number,
        track_visits_library_hash: doc.track_visits_library_hash,
        videos,
        bike_id: doc.bike_id,
        bike_log: doc.bike_log,
    })
}

/// The engine's base channels (`Time`, and `Distance` with GPS speed) as
/// [`ChannelSummary`] rows, from the recorded channels' metadata alone, so
/// a session's channel list names everything a workbook can reference
/// (C3 §3.2). The rule is [`plan_base_channels`], the same one
/// [`idl_rs::session::synthesis::synthesize_base_channels`] builds them by.
/// A name the file already records is not listed twice.
fn base_channel_summaries(recorded: &[ChannelSummary]) -> Vec<ChannelSummary> {
    let dims: Vec<(&str, f64, usize)> =
        recorded.iter().map(|c| (c.channel_id.as_str(), c.nominal_rate_hz, c.sample_count as usize)).collect();
    let Some(plan) = plan_base_channels(&dims) else {
        return Vec::new();
    };
    let mut names = vec![("Time", "s")];
    if plan.distance {
        names.push(("Distance", "m"));
    }
    names
        .into_iter()
        .filter(|(id, _)| !recorded.iter().any(|c| c.channel_id == *id))
        .map(|(id, unit)| ChannelSummary {
            channel_id: id.to_string(),
            nominal_rate_hz: plan.nominal_rate_hz,
            unit: unit.to_string(),
            source_kind: "synthesized".to_string(),
            channel_kind: if plan.nominal_rate_hz == 0.0 { "event".to_string() } else { "fixed-rate".to_string() },
            sample_count: plan.len as u64,
        })
        .collect()
}

/// `session.json`'s `LapJson` -> this module's [`LapDetail`], a plain field
/// copy.
fn lap_json_to_detail(lap: &LapJson) -> LapDetail {
    LapDetail {
        lap_number: lap.lap_number,
        kind: lap.kind,
        start_timestamp_ms: lap.start_timestamp_ms,
        end_timestamp_ms: lap.end_timestamp_ms,
        raw_elapsed_ms: lap.raw_elapsed_ms,
        lap_time_ms: lap.lap_time_ms,
        start_time_secs: lap.start_time_secs,
        end_time_secs: lap.end_time_secs,
        sectors: lap.sectors.clone(),
        neutral_zone_visits: lap.neutral_zone_visits.clone(),
    }
}

fn track_visit_json_to_summary(visit: &TrackVisitJson) -> TrackVisitSummary {
    TrackVisitSummary {
        visit_id: visit.visit_id.clone(),
        track_id: visit.track_id.clone(),
        start_timestamp_ms: visit.start_timestamp_ms,
        end_timestamp_ms: visit.end_timestamp_ms,
        laps: visit.laps.iter().map(lap_json_to_detail).collect(),
    }
}

/// C3 §3.2 `list_laps(session_id)` — catalog-backed: `laps` joined with
/// `lap_summary`, `channel_id` ascending within each lap.
/// `session_id` with no `sessions` row is not-found; a session with zero
/// laps is `Ok(vec![])`.
pub fn list_laps(data_root: &Path, session_id: &str) -> Result<Vec<LapSummary>, CatalogError> {
    let conn = open_catalog(&data_root.join("catalog.sqlite"))?;
    let exists: bool = conn
        .query_row("SELECT 1 FROM sessions WHERE session_id = ?1", rusqlite::params![session_id], |_| Ok(()))
        .is_ok();
    if !exists {
        return Err(not_found(format!("session {session_id} not found")));
    }

    let mut lap_stmt =
        conn.prepare("SELECT lap_number, lap_time_ms, track_id FROM laps WHERE session_id = ?1 ORDER BY lap_number ASC")?;
    let laps = lap_stmt
        .query_map(rusqlite::params![session_id], |r| {
            Ok((r.get::<_, i32>(0)?, r.get::<_, i64>(1)?, r.get::<_, Option<String>>(2)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(lap_stmt);

    let mut stat_stmt = conn.prepare(
        "SELECT channel_id, derived_hash, min_value, max_value, mean_value FROM lap_summary \
         WHERE session_id = ?1 AND lap_number = ?2 ORDER BY channel_id ASC",
    )?;
    let mut out = Vec::with_capacity(laps.len());
    for (lap_number, lap_time_ms, track_id) in laps {
        let channel_stats = stat_stmt
            .query_map(rusqlite::params![session_id, lap_number], |r| {
                Ok(LapChannelStat {
                    channel_id: r.get(0)?,
                    derived_hash: r.get(1)?,
                    min_value: r.get(2)?,
                    max_value: r.get(3)?,
                    mean_value: r.get(4)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        out.push(LapSummary { lap_number, lap_time_ms, track_id, channel_stats });
    }
    Ok(out)
}

/// One lap of a track, with what tells it apart from the track's other laps.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct TrackLap {
    pub session_id: String,
    /// The ride's start, Unix epoch milliseconds; 0 = unknown.
    pub timestamp_utc_ms: i64,
    pub rider: String,
    pub bike: String,
    /// 1-based within its ride.
    pub lap_number: i32,
    /// Milliseconds.
    pub lap_time_ms: i64,
    pub kind: idl_rs::laps::LapKind,
    pub ignored: bool,
}

/// Every lap ridden on one track, the newest ride first and each ride's laps in order. A track nobody has
/// ridden has none; one that isn't in the library is not-found.
pub fn list_track_laps(data_root: &Path, track_id: &str) -> Result<Vec<TrackLap>, CatalogError> {
    let conn = open_catalog(&data_root.join("catalog.sqlite"))?;
    if conn.query_row("SELECT 1 FROM tracks WHERE track_id = ?1", [track_id], |_| Ok(())).is_err() {
        return Err(not_found(format!("track {track_id} not found")));
    }
    let mut stmt = conn.prepare(
        "SELECT s.session_id, s.timestamp_utc_ms, s.rider, s.bike, l.lap_number, l.lap_time_ms \
         FROM laps l JOIN sessions s ON s.session_id = l.session_id WHERE l.track_id = ?1 \
         ORDER BY s.timestamp_utc_ms DESC, s.session_id, l.lap_number",
    )?;
    let mut laps = stmt
        .query_map([track_id], |r| {
            Ok(TrackLap {
                session_id: r.get(0)?,
                timestamp_utc_ms: r.get(1)?,
                rider: r.get(2)?,
                bike: r.get(3)?,
                lap_number: r.get(4)?,
                lap_time_ms: r.get(5)?,
                kind: Default::default(),
                ignored: false,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;

    // The catalog has neither a lap's kind nor whether it is ignored.
    for ride in laps.chunk_by_mut(|a, b| a.session_id == b.session_id) {
        let doc = read_session_json(&data_root.join("sessions").join(&ride[0].session_id).join("session.json")).map_err(io_like)?;
        for lap in ride {
            lap.kind = doc.laps.iter().find(|l| i64::from(l.lap_number) == i64::from(lap.lap_number)).map(|l| l.kind).unwrap_or_default();
            lap.ignored = doc.ignored_lap_numbers.iter().any(|n| i64::from(*n) == i64::from(lap.lap_number));
        }
    }
    Ok(laps)
}

/// C3 §3.2 `rebuild_catalog()` — returns `catalog::RebuildReport`
/// unchanged; the C3 four-field mapping and timing happen at the command
/// boundary (`idl1-bridge`), not here.
pub fn rebuild_catalog_report(data_root: &Path) -> Result<RebuildReport, CatalogError> {
    rebuild_catalog(data_root)
}

/// C3 §3.2 `list_workbooks()` — every `workbooks` row.
pub fn list_workbooks(data_root: &Path) -> Result<Vec<WorkbookSummary>, CatalogError> {
    let conn = open_catalog(&data_root.join("catalog.sqlite"))?;
    let mut stmt = conn.prepare("SELECT workbook_id, file_name, name, updated_at_ms, size_bytes FROM workbooks ORDER BY name ASC")?;
    let rows = stmt.query_map([], |r| {
        Ok(WorkbookSummary {
            workbook_id: r.get(0)?,
            file_name: r.get(1)?,
            name: r.get(2)?,
            updated_at_ms: r.get(3)?,
            size_bytes: r.get::<_, i64>(4)? as u64,
        })
    })?;
    rows.collect::<Result<Vec<_>, _>>().map_err(CatalogError::from)
}

/// C3 §3.2 `list_tracks()` — every `tracks` row, excluding `full_json`.
pub fn list_tracks(data_root: &Path) -> Result<Vec<TrackSummary>, CatalogError> {
    let conn = open_catalog(&data_root.join("catalog.sqlite"))?;
    let mut stmt =
        conn.prepare("SELECT track_id, name, venue_name, created_at_ms, updated_at_ms FROM tracks ORDER BY name ASC")?;
    let rows = stmt.query_map([], |r| {
        Ok(TrackSummary { track_id: r.get(0)?, name: r.get(1)?, venue_name: r.get(2)?, created_at_ms: r.get(3)?, updated_at_ms: r.get(4)? })
    })?;
    rows.collect::<Result<Vec<_>, _>>().map_err(CatalogError::from)
}

/// C3 §3.2 `get_track(track_id)` — the full `<data>/tracks/<track_id>.idl1t` (or legacy `.idl0t`)
/// artifact, read from disk (never on a hot path, C3 §4). Every field comes
/// from the one parsed domain [`Track`](idl_rs::track_artifact::model::Track)
/// — `track_artifact::read` already converts the file's degrees-x1e7 wire
/// scale to decimal degrees, so nothing here re-lifts or re-scales.
pub fn get_track(data_root: &Path, track_id: &str) -> Result<TrackDetail, CatalogError> {
    if track_id.contains('/') || track_id.contains('\\') || track_id.contains("..") {
        return Err(not_found(format!("track {track_id} not found")));
    }
    let Some(path) = idl_rs::track_artifact::path::existing_track_file(data_root, track_id) else {
        return Err(not_found(format!("track {track_id} not found")));
    };

    let track = read_track(&path).map_err(io_like)?;

    Ok(TrackDetail {
        track_id: track.id,
        name: track.name,
        venue_name: track.venue,
        created_at_ms: track.created_at_ms,
        updated_at_ms: track.updated_at_ms,
        lap_timing: track.timing,
        neutral_zones: track.neutral_zones,
        sector_gates: track.sector_gates,
        reference_polyline: track.reference_polyline,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    use idl_rs::session::{Channel, RawColumn, Session, SourceFormat, TimestampSource};
    use crate::blob::write_blob;
    use crate::derived::{write_derived_parquet, DerivedOutput};
    use idl_rs::store::parquet::write_session_parquet;
    use idl_rs::store::session_json::{empty_session_json, write_session_json};

    fn temp_root() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("idl-rs-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Writes a session's blob, `session.json` and `data.parquet` (one
    /// fixed-rate channel), then rebuilds the catalog — the same tree shape
    /// `catalog.rs`'s own tests build (`write_full_session`; that helper is
    /// `#[cfg(test)]`-private there).
    fn write_full_session(root: &Path, session_id: &str, timestamp_utc_ms: i64, doc: &idl_rs::store::session_json::SessionJson) {
        let blob_sha256 = write_blob(root, format!("raw bytes for {session_id}").as_bytes()).unwrap();
        write_session_json(root, session_id, doc, None).unwrap();
        let session = Session {
            session_id: session_id.to_string(),
            device_id: Some("d1".to_string()),
            timestamp_utc_ms,
            timestamp_source: TimestampSource::Header,
            config_checksum: Some("cafef00d".to_string()),
            source_format: SourceFormat::Idl0,
            blob_sha256,
            channels: vec![Channel {
                channel_id: "IMU0_AccelX".to_string(),
                t_us: vec![0, 500_000, 1_000_000],
                t_recorded_us: None,
                nominal_rate_hz: 2.0,
                column: RawColumn::F64(vec![1.0, 2.0, 3.0]),
                source_kind: "imu0".to_string(),
                unit: "g".to_string(),
                gaps: Vec::new(),
            }],
        };
        // The running version, not a literal: the staleness tests below turn
        // on whether a row matches what this build would stamp, so a literal
        // here makes them lie the moment the importer version is bumped.
        write_session_parquet(root, &session, idl_rs::parse::IDL0_IMPORTER_VERSION).unwrap();
    }

    #[test]
    fn list_sessions_empty_catalog_returns_an_empty_vec() {
        // Arrange
        let root = temp_root();
        rebuild_catalog(&root).unwrap();

        // Act
        let out = list_sessions(&root).unwrap();

        // Assert
        assert!(out.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_sessions_corrupt_catalog_file_is_a_sql_error_not_a_not_found_error() {
        // Arrange — a genuine SQLite failure must stay `Sql` (folds to
        // `internal` at the IPC boundary), never `NotFound` (which would point
        // the caller at re-importing rather than `rebuild_catalog`).
        let root = temp_root();
        std::fs::write(root.join("catalog.sqlite"), b"not a sqlite file").unwrap();

        // Act
        let err = list_sessions(&root).unwrap_err();

        // Assert
        assert_eq!(err.kind, CatalogErrorKind::Sql);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_sessions_one_rebuilt_session_every_c3_field_matches_what_was_seeded() {
        // Arrange
        let root = temp_root();
        let mut doc = empty_session_json("s1");
        doc.rider = "Isaac".to_string();
        doc.venue_name = "Whistler".to_string();
        write_full_session(&root, "s1", 1_700_000_000_000, &doc);
        rebuild_catalog(&root).unwrap();

        // Act
        let out = list_sessions(&root).unwrap();

        // Assert
        assert_eq!(out.len(), 1);
        let s = &out[0];
        assert_eq!(s.session_id, "s1");
        assert_eq!(s.source_format, "idl0");
        assert_eq!(s.device_id.as_deref(), Some("d1"));
        assert_eq!(s.config_checksum.as_deref(), Some("cafef00d"));
        assert_eq!(s.timestamp_utc_ms, 1_700_000_000_000);
        assert_eq!(s.rider, "Isaac");
        assert_eq!(s.venue_name, "Whistler");
        assert_eq!(s.lap_count, Some(0));
        assert_eq!(s.duration_ms, Some(1_000));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_stale_sessions_a_row_stamped_with_an_older_importer_version_is_listed_as_strings() {
        // Arrange — `write_full_session` stamps the running
        // `IDL0_IMPORTER_VERSION`; overwrite
        // it with an older string directly in the catalog, simulating a
        // session imported by a previous build.
        let root = temp_root();
        write_full_session(&root, "s1", 1_700_000_000_000, &empty_session_json("s1"));
        rebuild_catalog(&root).unwrap();
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        conn.execute("UPDATE sessions SET importer_version = '0.0.1' WHERE session_id = 's1'", []).unwrap();

        // Act
        let out = list_stale_sessions(&conn).unwrap();

        // Assert
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].session_id, "s1");
        assert_eq!(out[0].importer_id, "idl0");
        assert_eq!(out[0].stored_version, "0.0.1");
        assert_eq!(out[0].current_version, idl_rs::parse::IDL0_IMPORTER_VERSION);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_stale_sessions_a_row_stamped_with_the_running_version_is_not_listed() {
        // Arrange — `write_full_session` stamps the running
        // `IDL0_IMPORTER_VERSION` as-is, nothing overwritten.
        let root = temp_root();
        write_full_session(&root, "s1", 1_700_000_000_000, &empty_session_json("s1"));
        rebuild_catalog(&root).unwrap();
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();

        // Act
        let out = list_stale_sessions(&conn).unwrap();

        // Assert
        assert!(out.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_stale_sessions_a_row_whose_source_format_has_no_known_importer_is_skipped() {
        // Arrange — an unrecognised `source_format` value has nothing to
        // compare against (`current_importer_version` returns `None`), so it
        // must be skipped rather than reported stale.
        let root = temp_root();
        write_full_session(&root, "s1", 1_700_000_000_000, &empty_session_json("s1"));
        rebuild_catalog(&root).unwrap();
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        // `sessions.source_format` carries a `CHECK (... IN ('idl0','idl1','fit','gpx','csv'))`
        // (this build's own known set) — disabling constraint enforcement for
        // this one write is how this test reaches a state that otherwise only
        // a future build's importer id, synced in from elsewhere, could put
        // this build's catalog into.
        conn.execute("PRAGMA ignore_check_constraints = 1", []).unwrap();
        conn.execute(
            "UPDATE sessions SET source_format = 'unknown-importer', importer_version = '0.0.1' WHERE session_id = 's1'",
            [],
        )
        .unwrap();

        // Act
        let out = list_stale_sessions(&conn).unwrap();

        // Assert
        assert!(out.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn get_session_unknown_id_is_not_found() {
        // Arrange
        let root = temp_root();

        // Act
        let err = get_session(&root, "nope").unwrap_err();

        // Assert
        assert_eq!(err.kind, CatalogErrorKind::NotFound);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn get_session_a_session_whose_parquet_start_is_zero_after_set_session_start_reports_the_user_value() {
        // Arrange
        let root = temp_root();
        let doc = empty_session_json("s1");
        write_full_session(&root, "s1", 0, &doc);

        // Act
        idl_rs::store::session_json::set_session_start(&root, "s1", 1_700_000_000_000).unwrap();
        let detail = get_session(&root, "s1").unwrap();

        // Assert
        assert_eq!(detail.timestamp_utc_ms, 1_700_000_000_000);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn get_session_a_session_with_no_user_value_and_zero_parquet_start_reads_as_zero() {
        // Arrange — parquet start unknown (`0`) and `session.json` carries
        // no user-supplied start: unknown stays unknown.
        let root = temp_root();
        let doc = empty_session_json("s1");
        write_full_session(&root, "s1", 0, &doc);

        // Act
        let detail = get_session(&root, "s1").unwrap();

        // Assert
        assert_eq!(detail.timestamp_utc_ms, 0);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn get_session_seeded_session_channels_carry_unit_source_kind_and_channel_kind() {
        // Arrange
        let root = temp_root();
        let doc = empty_session_json("s1");
        write_full_session(&root, "s1", 0, &doc);

        // Act
        let detail = get_session(&root, "s1").unwrap();

        // Assert — the recorded channel, then the engine's synthesized Time.
        assert_eq!(detail.channels.len(), 2);
        let ch = &detail.channels[0];
        assert_eq!(ch.unit, "g");
        assert_eq!(ch.source_kind, "imu0");
        assert_eq!(ch.channel_kind, "fixed-rate");
        assert_eq!(ch.sample_count, 3);
        assert_eq!(detail.source_format, "idl0");

        let _ = std::fs::remove_dir_all(&root);
    }

    fn summary(id: &str, rate: f64, count: u64) -> ChannelSummary {
        ChannelSummary {
            channel_id: id.to_string(),
            nominal_rate_hz: rate,
            unit: String::new(),
            source_kind: "imu0".to_string(),
            channel_kind: "fixed-rate".to_string(),
            sample_count: count,
        }
    }

    #[test]
    fn get_session_seeded_session_lists_time_after_the_recorded_channels() {
        // Arrange
        let root = temp_root();
        let doc = empty_session_json("s1");
        write_full_session(&root, "s1", 0, &doc);

        // Act
        let detail = get_session(&root, "s1").unwrap();

        // Assert — Time follows the 2 Hz channel, 3 samples, seconds.
        let time = detail.channels.last().unwrap();
        assert_eq!(time.channel_id, "Time");
        assert_eq!(time.source_kind, "synthesized");
        assert_eq!(time.unit, "s");
        assert_eq!(time.nominal_rate_hz, 2.0);
        assert_eq!(time.channel_kind, "fixed-rate");
        assert_eq!(time.sample_count, 3);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn base_channel_summaries_gps_speed_present_adds_distance_on_the_time_grid() {
        // Arrange
        let recorded = vec![summary("IMU0_LgAccelX", 400.0, 4000), summary("GPS_SpeedKmh", 10.0, 100)];

        // Act
        let base = base_channel_summaries(&recorded);

        // Assert
        let ids: Vec<&str> = base.iter().map(|c| c.channel_id.as_str()).collect();
        assert_eq!(ids, vec!["Time", "Distance"]);
        assert_eq!(base[1].unit, "m");
        assert_eq!(base[1].nominal_rate_hz, 400.0);
        assert_eq!(base[1].sample_count, 4000);
    }

    #[test]
    fn base_channel_summaries_a_recorded_time_channel_is_not_listed_twice() {
        // Arrange
        let recorded = vec![summary("Time", 10.0, 50), summary("X", 10.0, 50)];

        // Act
        let base = base_channel_summaries(&recorded);

        // Assert
        assert!(base.is_empty());
    }

    #[test]
    fn base_channel_summaries_no_channels_lists_nothing() {
        // Act
        let base = base_channel_summaries(&[]);

        // Assert
        assert!(base.is_empty());
    }

    #[test]
    fn get_session_lap_with_sectors_and_a_neutral_zone_visit_carries_typed_fields_through() {
        // Arrange
        let root = temp_root();
        let mut doc = empty_session_json("s1");
        doc.laps = vec![LapJson {
            lap_number: 1,
            kind: Default::default(),
            start_timestamp_ms: 0,
            end_timestamp_ms: 1_000,
            raw_elapsed_ms: 1_000,
            lap_time_ms: 900,
            start_time_secs: 0.0,
            end_time_secs: 1.0,
            sectors: vec![
                SectorJson { name: "S1".to_string(), start_ms: 0, end_ms: 500, start_time_secs: 0.0, end_time_secs: 0.5 },
                SectorJson { name: "S2".to_string(), start_ms: 500, end_ms: 1_000, start_time_secs: 0.5, end_time_secs: 1.0 },
            ],
            neutral_zone_visits: vec![NeutralZoneVisitJson { name: "NZ1".to_string(), enter_ms: 200, exit_ms: 300 }],
        }];
        write_full_session(&root, "s1", 0, &doc);

        // Act
        let detail = get_session(&root, "s1").unwrap();

        // Assert
        assert_eq!(detail.laps.len(), 1);
        let lap = &detail.laps[0];
        assert_eq!(lap.sectors.len(), 2);
        assert_eq!(lap.sectors[0].name, "S1");
        assert_eq!(lap.sectors[0].start_ms, 0);
        assert_eq!(lap.sectors[0].end_ms, 500);
        assert_eq!(lap.sectors[0].start_time_secs, 0.0);
        assert_eq!(lap.sectors[0].end_time_secs, 0.5);
        assert_eq!(lap.sectors[1].name, "S2");
        assert_eq!(lap.neutral_zone_visits.len(), 1);
        assert_eq!(lap.neutral_zone_visits[0].name, "NZ1");
        assert_eq!(lap.neutral_zone_visits[0].enter_ms, 200);
        assert_eq!(lap.neutral_zone_visits[0].exit_ms, 300);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_laps_session_with_two_laps_and_lap_summary_rows_stats_grouped_per_lap() {
        // Arrange
        let root = temp_root();
        let session_id = "sess-1";
        let mut doc = empty_session_json(session_id);
        doc.laps = vec![
            LapJson {
                lap_number: 1,
                kind: Default::default(),
                start_timestamp_ms: 0,
                end_timestamp_ms: 500,
                raw_elapsed_ms: 500,
                lap_time_ms: 500,
                start_time_secs: 0.0,
                end_time_secs: 0.5,
                sectors: Vec::new(),
                neutral_zone_visits: Vec::new(),
            },
            LapJson {
                lap_number: 2,
                kind: Default::default(),
                start_timestamp_ms: 500,
                end_timestamp_ms: 1_000,
                raw_elapsed_ms: 500,
                lap_time_ms: 500,
                start_time_secs: 0.5,
                end_time_secs: 1.0,
                sectors: Vec::new(),
                neutral_zone_visits: Vec::new(),
            },
        ];
        write_full_session(&root, session_id, 0, &doc);
        let outputs = vec![DerivedOutput {
            channel_id: "Roll (deg)".to_string(),
            t_us: vec![0, 500_000, 1_000_000],
            values: vec![1.0, 2.0, 3.0],
            nominal_rate_hz: 2.0,
            unit: "deg".to_string(),
        }];
        write_derived_parquet(&root, session_id, "test_kind", &[], &serde_json::json!({}), &outputs, 0).unwrap();
        rebuild_catalog(&root).unwrap();

        // Act
        let laps = list_laps(&root, session_id).unwrap();

        // Assert
        assert_eq!(laps.len(), 2);
        assert_eq!(laps[0].lap_number, 1);
        assert_eq!(laps[0].channel_stats.len(), 1);
        assert_eq!(laps[0].channel_stats[0].channel_id, "Roll (deg)");
        assert_eq!(laps[1].lap_number, 2);
        assert_eq!(laps[1].channel_stats.len(), 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_track_laps_two_rides_on_a_track_newest_first_with_kind_and_ignored() {
        // Arrange
        let root = temp_root();
        let lap = |lap_number, lap_time_ms, kind| LapJson {
            lap_number,
            kind,
            start_timestamp_ms: 0,
            end_timestamp_ms: lap_time_ms,
            raw_elapsed_ms: lap_time_ms,
            lap_time_ms,
            start_time_secs: 0.0,
            end_time_secs: 1.0,
            sectors: Vec::new(),
            neutral_zone_visits: Vec::new(),
        };
        for (id, start_ms) in [("older", 1_000), ("newer", 2_000)] {
            let mut doc = empty_session_json(id);
            doc.laps = vec![lap(1, 90_000, idl_rs::laps::LapKind::Out), lap(2, 60_000, Default::default())];
            doc.ignored_lap_numbers = if id == "newer" { vec![2] } else { Vec::new() };
            write_full_session(&root, id, start_ms, &doc);
        }
        rebuild_catalog(&root).unwrap();
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        conn.execute(
            "INSERT INTO tracks (track_id, name, venue_name, created_at_ms, updated_at_ms, full_json) VALUES ('t1', 'A Line', '', 0, 0, '{}')",
            [],
        )
        .unwrap();
        conn.execute("UPDATE laps SET track_id = 't1'", []).unwrap();
        drop(conn);

        // Act
        let laps = list_track_laps(&root, "t1").unwrap();
        let unknown = list_track_laps(&root, "nope").unwrap_err();

        // Assert
        let seen: Vec<_> = laps.iter().map(|l| (l.session_id.as_str(), l.lap_number, l.lap_time_ms, l.kind.is_normal(), l.ignored)).collect();
        assert_eq!(
            seen,
            [("newer", 1, 90_000, false, false), ("newer", 2, 60_000, true, true), ("older", 1, 90_000, false, false), ("older", 2, 60_000, true, false)]
        );
        assert_eq!(unknown.kind, CatalogErrorKind::NotFound);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_laps_unknown_session_is_not_found() {
        // Arrange
        let root = temp_root();
        rebuild_catalog(&root).unwrap();

        // Act
        let err = list_laps(&root, "nope").unwrap_err();

        // Assert
        assert_eq!(err.kind, CatalogErrorKind::NotFound);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_workbooks_one_row_field_for_field() {
        // Arrange — `catalog.rs` step 6 leaves `workbooks` empty until
        // `.idl1wb` front-matter parsing lands, so this test seeds the row
        // directly through the same catalog connection `list_workbooks` reads.
        let root = temp_root();
        rebuild_catalog(&root).unwrap();
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        conn.execute(
            "INSERT INTO workbooks (workbook_id, file_name, name, updated_at_ms, size_bytes) VALUES (?1,?2,?3,?4,?5)",
            rusqlite::params!["wb-1", "session-review", "Session Review", 1234, 5678],
        )
        .unwrap();
        drop(conn);

        // Act
        let out = list_workbooks(&root).unwrap();

        // Assert
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].workbook_id, "wb-1");
        assert_eq!(out[0].file_name, "session-review");
        assert_eq!(out[0].name, "Session Review");
        assert_eq!(out[0].updated_at_ms, 1234);
        assert_eq!(out[0].size_bytes, 5678);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_tracks_one_row_field_for_field() {
        // Arrange
        let root = temp_root();
        let tracks_dir = root.join("tracks");
        std::fs::create_dir_all(&tracks_dir).unwrap();
        let json = r#"{"track_artifact_version":1,"track":{"track_id":"t-1","name":"A-Line",
            "venue_name":"Whistler","created_at_ms":1111,"updated_at_ms":2222}}"#;
        std::fs::write(tracks_dir.join("t-1.idl0t"), json).unwrap();
        rebuild_catalog(&root).unwrap();

        // Act
        let out = list_tracks(&root).unwrap();

        // Assert
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].track_id, "t-1");
        assert_eq!(out[0].name, "A-Line");
        assert_eq!(out[0].venue_name, "Whistler");
        assert_eq!(out[0].created_at_ms, 1111);
        assert_eq!(out[0].updated_at_ms, 2222);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn get_track_unknown_id_is_not_found() {
        // Arrange
        let root = temp_root();

        // Act
        let err = get_track(&root, "nope").unwrap_err();

        // Assert
        assert_eq!(err.kind, CatalogErrorKind::NotFound);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn get_track_seeded_artifact_with_circuit_timing_lap_timing_is_circuit_with_decimal_degree_endpoints() {
        // Arrange — the wire holds degrees x1e7; 501163000 / 1e7 == 50.1163.
        let root = temp_root();
        let tracks_dir = root.join("tracks");
        std::fs::create_dir_all(&tracks_dir).unwrap();
        let json = r#"{"track_artifact_version":1,"track":{"track_id":"t-1","name":"A-Line","venue_name":"Whistler",
            "lap_timing":{"kind":"circuit","name":"S/F","start_finish":{"lat1_deg":501163000,"lon1_deg":-1229574000,"lat2_deg":10,"lon2_deg":20,"name":""}},
            "sector_gates":[{"name":"S1","gate":{"lat1_deg":10,"lon1_deg":20,"lat2_deg":30,"lon2_deg":40,"name":""}}],
            "neutral_zones":[],"reference_polyline":[{"timestamp_ms":0,"latitude_deg":10,"longitude_deg":20}],
            "created_at_ms":1111,"updated_at_ms":2222}}"#;
        std::fs::write(tracks_dir.join("t-1.idl0t"), json).unwrap();

        // Act
        let detail = get_track(&root, "t-1").unwrap();

        // Assert
        assert_eq!(detail.track_id, "t-1");
        assert_eq!(detail.name, "A-Line");
        assert_eq!(detail.venue_name, "Whistler");
        assert_eq!(detail.created_at_ms, 1111);
        assert_eq!(detail.updated_at_ms, 2222);
        match detail.lap_timing {
            Some(idl_rs::laps::model::LapTiming::Circuit { start_finish, .. }) => {
                assert_eq!(start_finish.lat1, 50.1163);
                assert_eq!(start_finish.lon1, -122.9574);
            }
            other => panic!("expected Circuit, got {other:?}"),
        }
        assert_eq!(detail.sector_gates.len(), 1);
        assert!(detail.neutral_zones.is_empty());
        assert_eq!(detail.reference_polyline.len(), 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn get_track_point_to_point_timing_both_gates_decode() {
        // Arrange
        let root = temp_root();
        let tracks_dir = root.join("tracks");
        std::fs::create_dir_all(&tracks_dir).unwrap();
        let json = r#"{"track_artifact_version":1,"track":{"track_id":"t-2","name":"Point","venue_name":"",
            "lap_timing":{"kind":"point_to_point",
                "start":{"lat1_deg":10,"lon1_deg":20,"lat2_deg":30,"lon2_deg":40,"name":""},
                "finish":{"lat1_deg":50,"lon1_deg":60,"lat2_deg":70,"lon2_deg":80,"name":""}},
            "created_at_ms":1,"updated_at_ms":2}}"#;
        std::fs::write(tracks_dir.join("t-2.idl0t"), json).unwrap();

        // Act
        let detail = get_track(&root, "t-2").unwrap();

        // Assert
        match detail.lap_timing {
            Some(idl_rs::laps::model::LapTiming::PointToPoint { start, finish }) => {
                assert_eq!(start.lat1, 0.000001);
                assert_eq!(finish.lat1, 0.000005);
            }
            other => panic!("expected PointToPoint, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn get_track_no_lap_timing_is_none() {
        // Arrange
        let root = temp_root();
        let tracks_dir = root.join("tracks");
        std::fs::create_dir_all(&tracks_dir).unwrap();
        let json = r#"{"track_artifact_version":1,"track":{"track_id":"t-3","name":"Bare","venue_name":"",
            "created_at_ms":1,"updated_at_ms":2}}"#;
        std::fs::write(tracks_dir.join("t-3.idl0t"), json).unwrap();

        // Act
        let detail = get_track(&root, "t-3").unwrap();

        // Assert
        assert!(detail.lap_timing.is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn get_track_sector_gates_and_neutral_zones_names_and_gates_survive() {
        // Arrange
        let root = temp_root();
        let tracks_dir = root.join("tracks");
        std::fs::create_dir_all(&tracks_dir).unwrap();
        let json = r#"{"track_artifact_version":1,"track":{"track_id":"t-4","name":"Sectored","venue_name":"",
            "sector_gates":[{"name":"S1","gate":{"lat1_deg":10,"lon1_deg":20,"lat2_deg":30,"lon2_deg":40,"name":""}}],
            "neutral_zones":[{"name":"Pit","enter":{"lat1_deg":1,"lon1_deg":2,"lat2_deg":3,"lon2_deg":4,"name":""},
                "exit":{"lat1_deg":5,"lon1_deg":6,"lat2_deg":7,"lon2_deg":8,"name":""}}],
            "created_at_ms":1,"updated_at_ms":2}}"#;
        std::fs::write(tracks_dir.join("t-4.idl0t"), json).unwrap();

        // Act
        let detail = get_track(&root, "t-4").unwrap();

        // Assert
        assert_eq!(detail.sector_gates.len(), 1);
        assert_eq!(detail.sector_gates[0].name, "S1");
        assert_eq!(detail.sector_gates[0].gate.lat1, 0.000001);
        assert_eq!(detail.neutral_zones.len(), 1);
        assert_eq!(detail.neutral_zones[0].name, "Pit");
        assert_eq!(detail.neutral_zones[0].enter.lat1, 0.0000001);
        assert_eq!(detail.neutral_zones[0].exit.lat1, 0.0000005);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn get_track_reference_polyline_timestamp_lat_lon_decode() {
        // Arrange
        let root = temp_root();
        let tracks_dir = root.join("tracks");
        std::fs::create_dir_all(&tracks_dir).unwrap();
        let json = r#"{"track_artifact_version":1,"track":{"track_id":"t-5","name":"Poly","venue_name":"",
            "reference_polyline":[{"timestamp_ms":9000,"latitude_deg":501163000,"longitude_deg":-1229574000}],
            "created_at_ms":1,"updated_at_ms":2}}"#;
        std::fs::write(tracks_dir.join("t-5.idl0t"), json).unwrap();

        // Act
        let detail = get_track(&root, "t-5").unwrap();

        // Assert
        assert_eq!(detail.reference_polyline.len(), 1);
        assert_eq!(detail.reference_polyline[0].timestamp_ms, 9000);
        assert_eq!(detail.reference_polyline[0].lat, 50.1163);
        assert_eq!(detail.reference_polyline[0].lon, -122.9574);

        let _ = std::fs::remove_dir_all(&root);
    }
}
