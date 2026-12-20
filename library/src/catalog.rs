//! SQLite catalog (contract C4 §5) — a rebuildable index over `<data>`,
//! never itself the source of truth (design principle: "the catalog is an
//! index"). Six tables: `sessions`, `blobs`, `workbooks`, `tracks`, `laps`,
//! `lap_summary`.

use std::fmt;
use std::path::Path;

use arrow::array::{Array, Float64Array, Int64Array};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;
use rusqlite::Connection;
use uuid::Uuid;

use idl_rs::store::atomic::{sha256_hex, write_atomic_with_retry};
use crate::blob::{blob_path, verify_blob};
use crate::catalog_read::WorkbookSummary;
use idl_rs::store::session_json::{read_session_json, LapJson, TrackVisitJson};
use idl_rs::track_artifact::read::read_track;
use idl_rs::workbook::v3::front_matter::parse_front_matter;

/// Schema version this build of `idl-rs` writes/expects for `catalog.sqlite`
/// (C4 §5). A mismatch on open means the catalog is deleted and rebuilt, not
/// migrated in place — the catalog holds no data that doesn't also live,
/// canonically, in a file under `<data>`.
///
/// 2: `sessions.source_format`'s CHECK admits `'idl1'` (2026-11-02). A v1
/// catalog dropped every IDL1 row its incremental indexing (sync installs)
/// tried to add, so a v1 file must not be kept.
pub const CATALOG_SCHEMA_VERSION: i64 = 2;

/// Serializes [`open_catalog`]'s rebuild of an out-of-date catalog: the app
/// opens the catalog from several commands at once on launch, and each would
/// otherwise run the same full rebuild (every blob rehashed, since an old
/// catalog's rows are not carried) side by side.
static STALE_CATALOG_REBUILD: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The process's listener for changes to the live catalog, set once by
/// [`set_change_listener`].
static CHANGE_LISTENER: std::sync::OnceLock<Box<dyn Fn() + Send + Sync>> = std::sync::OnceLock::new();

/// Registers `listener`, called after every committed transaction that
/// changed rows of a live `<data>/catalog.sqlite` opened through
/// [`open_catalog`] in this process, and after a rebuild swaps a new
/// catalog in. It runs on the committing thread, inside SQLite's commit
/// hook: it must not touch the catalog and should only signal (a flag, a
/// channel send) for work done elsewhere. A burst of commits calls it once
/// per commit, so a consumer that does more than signal debounces. Writes
/// made by another process are not seen. Returns `false`, leaving the first
/// listener in place, when one is already set.
pub fn set_change_listener(listener: impl Fn() + Send + Sync + 'static) -> bool {
    CHANGE_LISTENER.set(Box::new(listener)).is_ok()
}

/// Calls the [`set_change_listener`] listener, if any.
fn notify_changed() {
    if let Some(listener) = CHANGE_LISTENER.get() {
        listener();
    }
}

/// Installs the hooks that call `notify` ([`notify_changed`] for a live
/// catalog) when a transaction on `conn` commits after changing at least
/// one row. A transaction that changes nothing (a read, an `UPDATE`
/// matching no row) or rolls back calls nothing, so a reader that reloads
/// on the signal cannot set off another one. Rows are seen through SQLite's
/// update hook, which misses `WITHOUT ROWID` tables and an unconditional
/// `DELETE FROM t` (the truncate optimisation): the catalog has neither,
/// and a delete of every row is written `DELETE FROM t WHERE 1`.
fn watch_changes(conn: &Connection, notify: impl Fn() + Send + 'static) -> Result<(), CatalogError> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    let changed = Arc::new(AtomicBool::new(false));
    let on_update = Arc::clone(&changed);
    conn.update_hook(Some(move |_: rusqlite::hooks::Action, _: &str, _: &str, _: i64| on_update.store(true, Ordering::Relaxed)))?;
    let on_commit = Arc::clone(&changed);
    conn.commit_hook(Some(move || {
        if on_commit.swap(false, Ordering::Relaxed) {
            notify();
        }
        false
    }))?;
    conn.rollback_hook(Some(move || changed.store(false, Ordering::Relaxed)))?;
    Ok(())
}

/// Discriminant for [`CatalogError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogErrorKind {
    /// A filesystem operation failed.
    Io,
    /// A SQLite operation failed (a genuine driver/schema/corruption error —
    /// distinct from [`CatalogErrorKind::NotFound`], which is "the query
    /// ran fine and found nothing").
    Sql,
    /// The requested entity (session, lap, track, …) does not exist. Added
    /// by ruling R46: `idl_rs::store::catalog_read` (L5) used to reuse `Sql`
    /// for this, which meant a corrupt `catalog.sqlite` surfaced as
    /// "not found" (inviting a re-import) rather than "internal" (pointing
    /// at `rebuild_catalog`, the actual fix).
    NotFound,
}

/// Error from the catalog. Never `Err(String)` (CLAUDE.md §5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogError {
    pub kind: CatalogErrorKind,
    pub message: String,
}

impl fmt::Display for CatalogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}
impl std::error::Error for CatalogError {}

impl From<rusqlite::Error> for CatalogError {
    fn from(e: rusqlite::Error) -> Self {
        CatalogError { kind: CatalogErrorKind::Sql, message: e.to_string() }
    }
}

const DDL: &str = r#"
CREATE TABLE blobs (
  sha256        TEXT PRIMARY KEY,
  size_bytes    INTEGER NOT NULL,
  mtime_ms      INTEGER NOT NULL
);

CREATE TABLE tracks (
  track_id      TEXT PRIMARY KEY,
  name          TEXT NOT NULL,
  venue_name    TEXT NOT NULL DEFAULT '',
  created_at_ms INTEGER NOT NULL,
  updated_at_ms INTEGER NOT NULL,
  full_json     TEXT NOT NULL
);
CREATE INDEX idx_tracks_venue ON tracks(venue_name);

CREATE TABLE sessions (
  session_id        TEXT PRIMARY KEY,
  blob_sha256       TEXT NOT NULL REFERENCES blobs(sha256) ON DELETE RESTRICT,
  source_format     TEXT NOT NULL CHECK (source_format IN ('idl0','idl1','fit','gpx','csv')),
  device_id         TEXT,
  config_checksum   TEXT,
  importer_version  TEXT NOT NULL,
  seam_correction_version TEXT NOT NULL,
  engine_version    TEXT NOT NULL,
  timestamp_utc_ms  INTEGER NOT NULL,
  created_at_ms     INTEGER NOT NULL,
  rider             TEXT NOT NULL DEFAULT '',
  bike              TEXT NOT NULL DEFAULT '',
  venue_name        TEXT NOT NULL DEFAULT '',
  event_name        TEXT NOT NULL DEFAULT '',
  event_session     TEXT NOT NULL DEFAULT '',
  short_comment     TEXT NOT NULL DEFAULT '',
  tag               TEXT NOT NULL DEFAULT '',
  lap_count         INTEGER,
  duration_ms       INTEGER
);
CREATE INDEX idx_sessions_timestamp ON sessions(timestamp_utc_ms);
CREATE INDEX idx_sessions_venue     ON sessions(venue_name);
CREATE INDEX idx_sessions_tag       ON sessions(tag);
CREATE INDEX idx_sessions_blob      ON sessions(blob_sha256);

CREATE TABLE workbooks (
  workbook_id   TEXT PRIMARY KEY,
  file_name     TEXT NOT NULL UNIQUE,
  name          TEXT NOT NULL,
  updated_at_ms INTEGER NOT NULL,
  size_bytes    INTEGER NOT NULL
);
CREATE INDEX idx_workbooks_name ON workbooks(name);

CREATE TABLE laps (
  session_id   TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
  lap_number   INTEGER NOT NULL,
  lap_time_ms  INTEGER NOT NULL,
  track_id     TEXT REFERENCES tracks(track_id) ON DELETE SET NULL,
  PRIMARY KEY (session_id, lap_number)
);
CREATE INDEX idx_laps_track ON laps(track_id);
CREATE INDEX idx_laps_time  ON laps(lap_time_ms);

CREATE TABLE lap_summary (
  session_id    TEXT NOT NULL,
  lap_number    INTEGER NOT NULL,
  channel_id    TEXT NOT NULL,
  derived_hash  TEXT NOT NULL,
  min_value     REAL NOT NULL,
  max_value     REAL NOT NULL,
  mean_value    REAL NOT NULL,
  PRIMARY KEY (session_id, lap_number, channel_id),
  FOREIGN KEY (session_id, lap_number) REFERENCES laps(session_id, lap_number) ON DELETE CASCADE
);
CREATE INDEX idx_lap_summary_channel ON lap_summary(channel_id);
"#;

/// Opens (or creates) the catalog at `path`, applying C4 §5's PRAGMAs on
/// every connection (they are per-connection, not persisted by SQLite).
/// The live `<data>/catalog.sqlite` is rebuilt from `<data>` when it is
/// missing or of another schema version (C4 §5: an index, deletable and
/// rebuildable), so sessions already on disk are listed; any other path
/// that is new (a rebuild's staging file) gets an empty schema.
pub fn open_catalog(path: &Path) -> Result<Connection, CatalogError> {
    let live = path.file_name().is_some_and(|n| n == "catalog.sqlite");
    if live && !path.exists() {
        rebuild_live_catalog(path, |p| Ok(!p.exists()))?;
    }
    let conn = Connection::open(path)?;
    // busy_timeout first: the journal_mode switch and the bootstrap below
    // take locks, and a second connection opening the same fresh file must
    // wait for them rather than fail with "database is locked".
    conn.pragma_update(None, "busy_timeout", 5000)?;
    // Switching a fresh file to WAL can return SQLITE_BUSY at once, without
    // consulting the busy handler, while another connection is doing the
    // same: retry it for up to ~2 s.
    let mut attempts = 0;
    loop {
        match conn.pragma_update(None, "journal_mode", "WAL") {
            Err(rusqlite::Error::SqliteFailure(e, _))
                if e.code == rusqlite::ErrorCode::DatabaseBusy && attempts < 100 =>
            {
                attempts += 1;
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            other => break other?,
        }
    }
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    conn.pragma_update(None, "foreign_keys", "ON")?;
    // A brand-new file (first launch on a fresh data root, ruling R200) has
    // no tables and `user_version` 0: bootstrap the schema here rather than
    // leaving every query to fail with "no such table" until someone runs a
    // rebuild. Only a *completely empty* database is touched; a populated
    // one, whatever its version, is left to the rebuild/migration paths.
    let user_version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if user_version == 0 {
        create_schema(&conn)?;
    } else if user_version != CATALOG_SCHEMA_VERSION && live {
        // C4 §5: a catalog of another schema version is not migrated in
        // place; it is rebuilt from `<data>`. Only the live
        // `<data>/catalog.sqlite` — a rebuild's own staging file is always
        // fresh (version 0, above).
        drop(conn);
        rebuild_live_catalog(path, |p| {
            Ok(Connection::open(p)?.query_row("PRAGMA user_version", [], |r| r.get::<_, i64>(0))?
                != CATALOG_SCHEMA_VERSION)
        })?;
        return open_catalog(path);
    }
    if live {
        watch_changes(&conn, notify_changed)?;
    }
    Ok(conn)
}

/// Rebuilds the live catalog at `path` from its parent `<data>` directory,
/// one caller at a time, if `still_needed` still says so once this caller
/// holds the lock (another may have rebuilt it while this one waited).
fn rebuild_live_catalog(
    path: &Path,
    still_needed: impl Fn(&Path) -> Result<bool, CatalogError>,
) -> Result<(), CatalogError> {
    let data_root = path.parent().ok_or_else(|| CatalogError { kind: CatalogErrorKind::Io, message: format!("{} has no parent directory", path.display()) })?;
    let _guard = STALE_CATALOG_REBUILD.lock().unwrap_or_else(|e| e.into_inner());
    if still_needed(path)? {
        rebuild_catalog(data_root)?;
    }
    Ok(())
}

/// Creates the schema and sets `user_version` on an empty database, inside
/// one write transaction. Idempotent and race-safe: the app's first launch
/// opens the catalog from several commands at once, and each used to see
/// the empty file and run the DDL, so all but the first failed with "table
/// blobs already exists" (Isaac's phone, 2026-10-14). `BEGIN IMMEDIATE`
/// makes the others wait on the lock and then find the schema in place. A
/// database that already has tables is left alone.
fn create_schema(conn: &Connection) -> Result<(), CatalogError> {
    conn.execute_batch("BEGIN IMMEDIATE")?;
    let result = (|| -> Result<(), CatalogError> {
        let user_version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        let tables: i64 =
            conn.query_row("SELECT count(*) FROM sqlite_master WHERE type = 'table'", [], |r| r.get(0))?;
        if user_version != 0 || tables != 0 {
            return Ok(());
        }
        conn.execute_batch(DDL)?;
        conn.pragma_update(None, "user_version", CATALOG_SCHEMA_VERSION)?;
        Ok(())
    })();
    match result {
        Ok(()) => conn.execute_batch("COMMIT")?,
        Err(e) => {
            let _ = conn.execute_batch("ROLLBACK");
            return Err(e);
        }
    }
    Ok(())
}

/// Outcome of [`rebuild_catalog`] — counts plus non-fatal per-entity
/// problems (a parse failure skips that entity, not the whole scan, CLAUDE.md §5).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RebuildReport {
    pub blobs_indexed: usize,
    /// Blobs whose `(sha256, size_bytes, mtime_ms)` matched a row in the
    /// previous `catalog.sqlite` and were copied across **without**
    /// re-hashing (C4 §5 step 1 as amended by ruling R219). Always `0` on a
    /// rebuild with no usable previous catalog.
    pub blobs_carried: usize,
    /// Blobs actually read and hashed this run — new paths, and paths whose
    /// size or mtime no longer matches the carried row. `blobs_carried +
    /// blobs_hashed == blobs_indexed`.
    pub blobs_hashed: usize,
    pub tracks_indexed: usize,
    pub sessions_indexed: usize,
    pub laps_indexed: usize,
    /// Rows inserted into `lap_summary` (C4 §5 step 5) — one per
    /// `(lap, channel)` pair with at least one finite sample in the lap's
    /// time window.
    pub lap_summary_indexed: usize,
    pub workbooks_indexed: usize,
    pub skipped: Vec<String>, // human-readable "<path>: <reason>" entries
}

/// Which step of C4 §5's scan a [`RebuildProgress`] observation belongs to.
/// The five spellings are the C3 §3.2 `rebuild_progress` contract — they are
/// what the status chip renders (ruling R219 item 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RebuildPhase {
    /// Step 1: walking `blobs/sha256/*/*`.
    Blobs,
    /// Step 2: walking `tracks/*.idl1t` (and legacy `.idl0t`).
    Tracks,
    /// Steps 3–5: walking `sessions/*/`.
    Sessions,
    /// The terminal lap count, once every session has been scanned — laps
    /// are inserted inside step 3's per-session body, so they have no walk
    /// of their own to count through.
    Laps,
    /// Step 6: walking `workbooks/*.idl1wb`.
    Workbooks,
}

impl RebuildPhase {
    /// The C3 §3.2 wire spelling, byte for byte.
    pub fn as_str(&self) -> &'static str {
        match self {
            RebuildPhase::Blobs => "blobs",
            RebuildPhase::Tracks => "tracks",
            RebuildPhase::Sessions => "sessions",
            RebuildPhase::Laps => "laps",
            RebuildPhase::Workbooks => "workbooks",
        }
    }
}

/// One observation from [`rebuild_catalog_with_progress`], reported as each
/// entity in a phase is finished. `done` counts entities **finished** in
/// this phase, so `done + 1` is the one being worked on; `total` is how many
/// that phase has to get through (a directory-entry count, taken before the
/// phase starts).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebuildProgress {
    pub phase: RebuildPhase,
    pub done: usize,
    pub total: usize,
}

/// Rebuilds `<data_root>/catalog.sqlite` from a full tree scan (C4 §5).
/// Never mutates the live catalog in place — builds
/// `tmp/catalog-rebuild-<uuid>.sqlite`, then atomically swaps it over
/// `catalog.sqlite` via [`idl_rs::store::atomic::write_atomic_with_retry`]
/// (the WAL sidecars are checkpointed into the main file before the swap, so
/// no `-wal`/`-shm` files need to move separately; any stale sidecars left
/// beside the *previous* `catalog.sqlite` are removed after a successful
/// swap). The swap overwrites unconditionally — a rebuild supersedes
/// whatever catalog was already there (C4 §5).
///
/// **Precondition:** no connection to the live `catalog.sqlite` may be open
/// while this runs. C4 §5's rebuild is an offline swap, not a live
/// replace-under-a-reader — the caller is responsible for not holding a
/// [`open_catalog`] connection across a call to this function.
pub fn rebuild_catalog(data_root: &Path) -> Result<RebuildReport, CatalogError> {
    rebuild_catalog_with_progress(data_root, &|_| {})
}

/// [`rebuild_catalog`] with a progress hook (ruling R219 item 2): `progress`
/// is called from this thread as each entity in each C4 §5 phase is
/// finished, so a caller running the rebuild on a background thread can
/// report it without polling. `rebuild_catalog` is this function with a
/// no-op hook; every word of its own documentation applies here unchanged.
///
/// **Step 1 is incremental** (C4 §5 step 1 as amended 2026-09-11, ruling
/// R219): a previous `catalog.sqlite`, when one exists and carries this
/// build's schema version, is opened read-only and every blob path whose
/// `(sha256, size_bytes, mtime_ms)` still matches its row is carried across
/// without re-reading the blob's bytes. Only new paths, and paths whose size
/// or mtime moved, are hashed. The full hash of every blob is
/// [`crate::verify::verify_data_dir`]'s job (C4 §7 #1), not the
/// rebuild's — on a 159-session library the hash pass alone took minutes.
pub fn rebuild_catalog_with_progress(
    data_root: &Path,
    progress: &dyn Fn(RebuildProgress),
) -> Result<RebuildReport, CatalogError> {
    let tmp_dir = data_root.join("tmp");
    std::fs::create_dir_all(&tmp_dir).map_err(io_err)?;
    let staging_path = tmp_dir.join(format!("catalog-rebuild-{}.sqlite", Uuid::new_v4()));

    let conn = open_catalog(&staging_path)?;
    create_schema(&conn)?;
    let mut report = RebuildReport::default();

    // 1. blobs — incremental against the catalog already on disk.
    let carried_rows = carryable_blob_rows(data_root);
    let blob_entries = blob_entry_paths(data_root)?;
    let blobs_total = blob_entries.len();
    for (done, entry) in blob_entries.into_iter().enumerate() {
        index_blob_entry(&conn, data_root, &entry, &carried_rows, &mut report)?;
        progress(RebuildProgress { phase: RebuildPhase::Blobs, done: done + 1, total: blobs_total });
    }

    // 2. tracks
    let tracks_dir = idl_rs::track_artifact::path::tracks_dir(data_root);
    if tracks_dir.is_dir() {
        let track_paths = idl_rs::track_artifact::path::list_track_files(&tracks_dir).map_err(io_err)?;
        let tracks_total = track_paths.len();
        for (done, path) in track_paths.into_iter().enumerate() {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
            match read_track(&path) {
                Ok(track) if track.id == stem => {
                    let full_json = std::fs::read_to_string(&path).map_err(io_err)?;
                    conn.execute(
                        "INSERT INTO tracks (track_id, name, venue_name, created_at_ms, updated_at_ms, full_json) VALUES (?1,?2,?3,?4,?5,?6)",
                        rusqlite::params![track.id, track.name, track.venue, track.created_at_ms, track.updated_at_ms, full_json],
                    )?;
                    report.tracks_indexed += 1;
                }
                Ok(_) => report.skipped.push(format!("{}: filename does not match its own track_id", path.display())),
                Err(e) => report.skipped.push(format!("{}: {e}", path.display())),
            }
            progress(RebuildProgress { phase: RebuildPhase::Tracks, done: done + 1, total: tracks_total });
        }
    }

    // 3. sessions (+ 4. laps, inline per session; 5. lap_summary, inline per session)
    let sessions_dir = data_root.join("sessions");
    if sessions_dir.is_dir() {
        let session_dirs: Vec<std::path::PathBuf> =
            std::fs::read_dir(&sessions_dir).map_err(io_err)?.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        let sessions_total = session_dirs.len();
        for (done, dir) in session_dirs.into_iter().enumerate() {
            let session_id = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            match index_session_body(&conn, &dir, &session_id, &mut report.laps_indexed, &mut report.lap_summary_indexed, &mut report.skipped)?
            {
                SessionBodyOutcome::Indexed => report.sessions_indexed += 1,
                SessionBodyOutcome::TransientNoData | SessionBodyOutcome::Skipped => {}
            }
            progress(RebuildProgress { phase: RebuildPhase::Sessions, done: done + 1, total: sessions_total });
        }
    }

    // 4. laps have no walk of their own — they are inserted inside step 3's
    // per-session body. One terminal observation so the phase appears in the
    // progress stream at all, with the count it actually produced.
    progress(RebuildProgress { phase: RebuildPhase::Laps, done: report.laps_indexed, total: report.laps_indexed });

    // 6. workbooks — L3 shipped `.idl1wb` front-matter parsing (ruling R87):
    // walk `workbooks/*.idl1wb`, parse each file's front matter for
    // `workbook_id`/`name`, and upsert its row. A file that fails to parse
    // is skipped and reported, not inserted (same non-fatal-per-entity rule
    // as steps 2/3 above).
    let workbooks_dir = data_root.join("workbooks");
    if workbooks_dir.is_dir() {
        let workbook_paths: Vec<std::path::PathBuf> = std::fs::read_dir(&workbooks_dir)
            .map_err(io_err)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("idl1wb"))
            .collect();
        let workbooks_total = workbook_paths.len();
        for (done, path) in workbook_paths.into_iter().enumerate() {
            match index_workbook_file(&conn, &path) {
                Ok(()) => report.workbooks_indexed += 1,
                Err(e) => report.skipped.push(format!("{}: {e}", path.display())),
            }
            progress(RebuildProgress { phase: RebuildPhase::Workbooks, done: done + 1, total: workbooks_total });
        }
    }

    // 7. schema version already set in create_schema.

    conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
    drop(conn);

    let bytes = std::fs::read(&staging_path).map_err(io_err)?;
    let final_path = data_root.join("catalog.sqlite");
    // The rebuild supersedes whatever is already at `final_path` (C4 §5: the
    // staging file is "atomically renamed over catalog.sqlite") — this is an
    // overwrite by design, not a caller-vs-peer-edit race, so `based_on`
    // tracks whatever is currently there and `rederive` always re-offers this
    // rebuild's own bytes rather than merging with a concurrent writer's.
    let based_on = std::fs::read(&final_path).ok().map(|b| sha256_hex(&b));
    write_atomic_with_retry(data_root, &final_path, &bytes, based_on.as_deref(), |_current| bytes.clone())
        .map_err(|e| CatalogError { kind: CatalogErrorKind::Io, message: e.to_string() })?;
    let _ = std::fs::remove_file(&staging_path);
    // Sidecars belong to the *previous* database — the new file just swapped
    // in owns none of its own WAL/SHM state yet (checkpointed above). Not a
    // C4 §5 contract line, just prudence: leaving a stale -wal/-shm next to a
    // brand-new catalog.sqlite could otherwise be replayed against it.
    let _ = std::fs::remove_file(data_root.join("catalog.sqlite-wal"));
    let _ = std::fs::remove_file(data_root.join("catalog.sqlite-shm"));
    notify_changed();

    Ok(report)
}

/// `blobs/sha256/<2>/<62>` file paths, in directory-walk order — collected
/// up front so C4 §5 step 1 knows its own `total` before it starts (ruling
/// R219 item 2's progress needs one) and so the walk is one pass, not two.
/// Shard directories are the only thing under `blobs/sha256/`; a non-directory
/// there is ignored, exactly as the inline walk this replaces did.
fn blob_entry_paths(data_root: &Path) -> Result<Vec<std::path::PathBuf>, CatalogError> {
    let blobs_dir = data_root.join("blobs").join("sha256");
    if !blobs_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut paths = Vec::new();
    for shard in std::fs::read_dir(&blobs_dir).map_err(io_err)?.flatten() {
        if !shard.path().is_dir() {
            continue;
        }
        for entry in std::fs::read_dir(shard.path()).map_err(io_err)?.flatten() {
            paths.push(entry.path());
        }
    }
    Ok(paths)
}

/// The previous `catalog.sqlite`'s `blobs` rows as `sha256 -> (size_bytes,
/// mtime_ms)` — the carry-over set for C4 §5 step 1 (ruling R219 item 1).
///
/// Opened **read-only**: this runs before the staging database is swapped
/// in, while the live catalog is still the one the app is reading, and the
/// rebuild has no business writing to it. Every failure — no catalog yet, a
/// catalog this build's schema version does not match, an unreadable or
/// corrupt file, a `blobs` table that will not query — degrades to an empty
/// map, which simply means "hash everything", i.e. exactly the behaviour
/// this function optimises away. A rebuild must never fail *because* the
/// thing it is rebuilding is broken; that is the case it exists for.
fn carryable_blob_rows(data_root: &Path) -> std::collections::HashMap<String, (i64, i64)> {
    let path = data_root.join("catalog.sqlite");
    if !path.is_file() {
        return std::collections::HashMap::new();
    }
    let flags = rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let Ok(conn) = Connection::open_with_flags(&path, flags) else {
        return std::collections::HashMap::new();
    };
    let user_version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap_or(0);
    if user_version != CATALOG_SCHEMA_VERSION {
        return std::collections::HashMap::new();
    }
    let Ok(mut stmt) = conn.prepare("SELECT sha256, size_bytes, mtime_ms FROM blobs") else {
        return std::collections::HashMap::new();
    };
    let rows = stmt.query_map([], |r| {
        Ok((r.get::<_, String>(0)?, (r.get::<_, i64>(1)?, r.get::<_, i64>(2)?)))
    });
    match rows {
        Ok(rows) => rows.flatten().collect(),
        Err(_) => std::collections::HashMap::new(),
    }
}

/// C4 §5 step 1 for one `blobs/sha256/<2>/<62>` path, as amended by ruling
/// R219: the path must encode its own 64-hex digest, and then either
///
/// * its `(size_bytes, mtime_ms)` still match `carried`'s row for that
///   digest, in which case the row is inserted without reading a byte of the
///   blob (`blobs_carried`), or
/// * it is new or has moved, in which case [`verify_blob`] re-hashes the
///   whole file exactly as step 1 always did (`blobs_hashed`).
///
/// A path that does not encode a digest, or whose bytes fail the hash check,
/// is reported into `skipped` and not inserted — unchanged. Size and mtime
/// are a *change detector*, not an integrity check: C4 §7 #1's
/// `verify_data_dir` still re-hashes every blob, and is where a silently
/// corrupted-in-place blob is caught.
fn index_blob_entry(
    conn: &Connection,
    data_root: &Path,
    path: &Path,
    carried: &std::collections::HashMap<String, (i64, i64)>,
    report: &mut RebuildReport,
) -> Result<(), CatalogError> {
    let suffix = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let prefix =
        path.parent().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let sha256 = format!("{prefix}{suffix}");
    if sha256.len() != 64 || !sha256.chars().all(|c| c.is_ascii_hexdigit()) {
        report.skipped.push(format!("{}: path does not encode a 64-hex sha256", path.display()));
        return Ok(());
    }

    let meta = std::fs::metadata(path).map_err(io_err)?;
    let size_bytes = meta.len() as i64;
    let mtime_ms = file_mtime_ms(&meta);

    if carried.get(&sha256) == Some(&(size_bytes, mtime_ms)) {
        conn.execute(
            "INSERT INTO blobs (sha256, size_bytes, mtime_ms) VALUES (?1, ?2, ?3)",
            rusqlite::params![sha256, size_bytes, mtime_ms],
        )?;
        report.blobs_indexed += 1;
        report.blobs_carried += 1;
        return Ok(());
    }

    match verify_blob(data_root, &sha256) {
        Ok(()) => {
            conn.execute(
                "INSERT INTO blobs (sha256, size_bytes, mtime_ms) VALUES (?1, ?2, ?3)",
                rusqlite::params![sha256, size_bytes, mtime_ms],
            )?;
            report.blobs_indexed += 1;
            report.blobs_hashed += 1;
        }
        Err(e) => report.skipped.push(format!("{}: {e}", path.display())),
    }
    Ok(())
}

/// What [`index_session_body`] did with one session directory — the caller
/// (either [`rebuild_catalog`]'s loop or [`index_session`]) decides what
/// each outcome means for its own report shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionBodyOutcome {
    /// A `sessions` row (and its `laps`/`lap_summary` rows, if any) was
    /// inserted.
    Indexed,
    /// `session.json` or `data.parquet` doesn't exist yet under this
    /// directory — a transient import-in-progress state (C4 §2), not
    /// corruption; nothing was inserted and nothing was reported.
    TransientNoData,
    /// A parse failure or a rejected `sessions` insert (e.g. its blob is
    /// missing from `blobs`) — reported into `skipped`; nothing was
    /// inserted.
    Skipped,
}

/// C4 §5 steps 3–5 for exactly one session directory: reads `session.json`
/// and `data.parquet`'s file metadata, inserts the `sessions` row, then each
/// `laps` row and its `lap_summary` rows. Lifted out of [`rebuild_catalog`]'s
/// per-session loop body (task L2b T4) so [`index_session`] (incremental,
/// one session) and `rebuild_catalog` (full tree walk) share one
/// implementation — the loop's own observable behaviour is unchanged, since
/// this is the same code that used to run inline. `laps_indexed` and
/// `lap_summary_indexed` are incremented in place rather than returned,
/// matching how the two call sites already carry running totals
/// ([`RebuildReport`]'s fields, or [`SessionIndexReport`]'s).
fn index_session_body(
    conn: &Connection,
    dir: &Path,
    session_id: &str,
    laps_indexed: &mut usize,
    lap_summary_indexed: &mut usize,
    skipped: &mut Vec<String>,
) -> Result<SessionBodyOutcome, CatalogError> {
    let sj_path = dir.join("session.json");
    if !sj_path.is_file() {
        return Ok(SessionBodyOutcome::TransientNoData);
    }
    let doc = match read_session_json(&sj_path) {
        Ok(doc) => doc,
        Err(e) => {
            skipped.push(format!("{}: {e}", sj_path.display()));
            return Ok(SessionBodyOutcome::Skipped);
        }
    };
    let dp_path = dir.join("data.parquet");
    if !dp_path.is_file() {
        return Ok(SessionBodyOutcome::TransientNoData);
    }
    // `data.parquet`'s own file-level metadata (C1 §4.3) is the canonical
    // source for the `sessions` row's provenance columns — read here
    // without materializing any column (same technique as
    // [`index_lap_summary`]'s `timestamp_utc_ms` read below).
    let fields = match read_data_parquet_session_fields(&dp_path) {
        Ok(f) => f,
        Err(e) => {
            skipped.push(format!("{}: {e}", dp_path.display()));
            return Ok(SessionBodyOutcome::Skipped);
        }
    };
    // Session length = the actual recorded span of `data.parquet`'s `t`
    // column (µs), not any epoch-scale lap timestamp — mirrors
    // `Channel::duration_ms` (`session/mod.rs`) exactly.
    let duration_ms = match read_data_parquet_duration_ms(&dp_path) {
        Ok(d) => d,
        Err(e) => {
            skipped.push(format!("{}: {e}", dp_path.display()));
            return Ok(SessionBodyOutcome::Skipped);
        }
    };
    let lap_count = doc.laps.len() as i64;
    // TODO(idl0): C1 §6 has no imported_at_ms field; created_at_ms cannot
    // mean "import time" across rebuilds until C1 grows one
    // (runs/2026-09-03/decisions.md R14 item 3). Interim value:
    // `session.json`'s own filesystem mtime.
    let sj_meta = std::fs::metadata(&sj_path).map_err(io_err)?;
    let created_at_ms = file_mtime_ms(&sj_meta);
    // A user-supplied start (`doc.timestamp_source == "user"`) overrides
    // the parquet origin for display/sorting (R194); every other source
    // catalogues the parquet value unchanged.
    let effective_timestamp_utc_ms =
        idl_rs::store::session_json::effective_start_ms(&doc, fields.timestamp_utc_ms);
    let inserted = conn.execute(
        "INSERT OR IGNORE INTO sessions (session_id, blob_sha256, source_format, device_id, config_checksum, importer_version, seam_correction_version, engine_version, timestamp_utc_ms, created_at_ms, rider, bike, venue_name, event_name, event_session, short_comment, tag, lap_count, duration_ms) \
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19)",
        rusqlite::params![
            session_id,
            fields.blob_sha256,
            fields.source_format,
            fields.device_id,
            fields.config_checksum,
            fields.importer_version,
            fields.seam_correction_version,
            fields.engine_version,
            effective_timestamp_utc_ms,
            created_at_ms,
            doc.rider,
            doc.bike,
            doc.venue_name,
            doc.event_name,
            doc.event_session,
            doc.short_comment,
            doc.tag,
            lap_count,
            duration_ms
        ],
    );
    // Insert-order dependency (C4 §5 scan order): `sessions.blob_sha256`
    // `REFERENCES blobs(sha256)` under `PRAGMA foreign_keys = ON` — a
    // session whose blob is missing from `blobs` is rejected by the
    // constraint itself and lands here as a reported finding, not a
    // dangling reference (C4 §5's own stated mechanism). `rebuild_catalog`
    // guarantees this by running its own blobs scan (step 1) first;
    // `index_session` guarantees it by inserting this session's own blob
    // row itself before calling this function (ruling R84).
    match inserted {
        Ok(_) => {
            for lap in &doc.laps {
                // `track_id` from the session's track visits (C4 §5 step
                // 4): the first visit containing the lap, or deliberately
                // NULL if none does (a session with visits recorded for
                // only part of it, or none — not corruption).
                let track_id = match lap_track_id(lap, &doc.track_visits) {
                    Some(tid) => {
                        // `laps.track_id REFERENCES tracks(track_id)` would
                        // reject the insert under `PRAGMA foreign_keys = ON`
                        // if `tid` isn't already in `tracks` (inserted in
                        // step 2) — check first so the lap row itself still
                        // lands.
                        let exists = conn
                            .query_row("SELECT 1 FROM tracks WHERE track_id = ?1", rusqlite::params![tid], |_| Ok(()))
                            .is_ok();
                        if exists {
                            Some(tid)
                        } else {
                            skipped.push(format!("{session_id} lap {}: track_id {tid} not in tracks/", lap.lap_number));
                            None
                        }
                    }
                    None => None,
                };
                conn.execute(
                    "INSERT INTO laps (session_id, lap_number, lap_time_ms, track_id) VALUES (?1,?2,?3,?4)",
                    rusqlite::params![session_id, lap.lap_number, lap.lap_time_ms, track_id],
                )?;
                *laps_indexed += 1;
            }
            // Deliberately the raw parquet `fields.timestamp_utc_ms`, NOT
            // `effective_timestamp_utc_ms`: the cached laps' epoch stamps
            // were computed against the parquet origin, so swapping in a
            // user-supplied start here would shift every lap window.
            index_lap_summary(conn, dir, session_id, fields.timestamp_utc_ms, &doc.laps, lap_summary_indexed, skipped)?;
            Ok(SessionBodyOutcome::Indexed)
        }
        Err(e) => {
            skipped.push(format!("{}: {e}", sj_path.display()));
            Ok(SessionBodyOutcome::Skipped)
        }
    }
}

/// Outcome of [`index_session`] — counts plus non-fatal per-entity problems,
/// the same shape [`RebuildReport`] uses for its own steps 3–5 fields.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionIndexReport {
    pub laps_indexed: usize,
    /// Rows inserted into `lap_summary` (C4 §5 step 5).
    pub lap_summary_indexed: usize,
    pub skipped: Vec<String>,
}

/// Indexes (or re-indexes) exactly one session into an already-open
/// `catalog.sqlite` (C4 §5 steps 3–5): the `sessions` row and its `laps` /
/// `lap_summary` rows. Idempotent — any existing rows for `session_id` are
/// removed first (deleting the `sessions` row cascades to `laps`, and
/// `laps`' own cascade takes `lap_summary` with it, per this file's `DDL`),
/// so calling this twice in a row leaves the same state rather than
/// duplicating or erroring on a primary-key conflict. `tracks` rows are NOT
/// touched — step 2 is the track library's own concern, and a lap whose
/// visit names a `track_id` not yet in `tracks` simply gets a NULL
/// `laps.track_id` (`ON DELETE SET NULL` already covers a track deleted
/// later).
///
/// Also inserts this session's own `blobs` row if it isn't already there
/// (ruling R84): unlike [`rebuild_catalog`], which always runs its step 1
/// blobs scan before reaching any session, an incremental caller (import)
/// may be indexing a session whose blob was written to the CAS just now and
/// has never been scanned into `blobs` — without this, `sessions.blob_sha256
/// REFERENCES blobs(sha256)` would reject the insert under `PRAGMA
/// foreign_keys = ON` on every first-time import into an existing catalog.
///
/// The delete, the blob upsert, and the steps-3–5 insert all run in one
/// transaction, so a failure partway through cannot leave this session
/// half-indexed.
///
/// Errors with [`CatalogErrorKind::NotFound`] if `session_id` has no
/// `sessions/<session_id>/session.json` or no `data.parquet` yet — unlike
/// `rebuild_catalog`'s tree walk (which treats a mid-import directory as
/// transient and silently skips it while scanning everything else),
/// `index_session` names one specific, already-known session_id, so "there
/// is nothing to index yet" is reported to that specific caller rather than
/// swallowed.
pub fn index_session(conn: &Connection, data_root: &Path, session_id: &str) -> Result<SessionIndexReport, CatalogError> {
    let dir = data_root.join("sessions").join(session_id);
    if !dir.join("session.json").is_file() {
        return Err(CatalogError {
            kind: CatalogErrorKind::NotFound,
            message: format!("{session_id}: no session.json under {}", dir.display()),
        });
    }
    if !dir.join("data.parquet").is_file() {
        return Err(CatalogError {
            kind: CatalogErrorKind::NotFound,
            message: format!("{session_id}: no data.parquet under {}", dir.display()),
        });
    }
    let fields = read_data_parquet_session_fields(&dir.join("data.parquet"))?;

    conn.execute_batch("BEGIN IMMEDIATE;")?;
    let result = index_session_inner(conn, data_root, &dir, session_id, &fields.blob_sha256);
    if result.is_ok() {
        conn.execute_batch("COMMIT;")?;
    } else {
        // Best-effort — if the transaction is already gone (e.g. the error
        // came from a prior statement failure that SQLite itself aborted),
        // there is nothing left to roll back.
        let _ = conn.execute_batch("ROLLBACK;");
    }
    result
}

/// The transactional body of [`index_session`], factored out so the
/// `BEGIN`/`COMMIT`/`ROLLBACK` wrapper above has one `Result` to branch on
/// regardless of which step inside fails.
fn index_session_inner(
    conn: &Connection,
    data_root: &Path,
    dir: &Path,
    session_id: &str,
    blob_sha256: &str,
) -> Result<SessionIndexReport, CatalogError> {
    // Idempotence: remove this session's existing rows before re-inserting.
    // `laps`/`lap_summary` cascade from this single delete (see the DDL).
    conn.execute("DELETE FROM sessions WHERE session_id = ?1", rusqlite::params![session_id])?;

    ensure_blob_row(conn, data_root, blob_sha256)?;

    let mut report = SessionIndexReport::default();
    match index_session_body(conn, dir, session_id, &mut report.laps_indexed, &mut report.lap_summary_indexed, &mut report.skipped)? {
        SessionBodyOutcome::Indexed => {}
        // Both already checked by `index_session` before opening the
        // transaction — reaching either here would mean the files were
        // removed concurrently, which this pipeline's own write-once
        // contracts (C4 §2/§3) don't allow for a session mid-index.
        SessionBodyOutcome::TransientNoData | SessionBodyOutcome::Skipped => {
            return Err(CatalogError {
                kind: CatalogErrorKind::Sql,
                message: format!("{session_id}: session.json/data.parquet became unreadable during indexing"),
            });
        }
    }
    Ok(report)
}

/// Inserts `sha256`'s row into `blobs` if it isn't already there — the one
/// piece of C4 §5 step 1 [`index_session`] needs (ruling R84). Verifies the
/// blob's own bytes first (same check step 1's scan makes), rather than
/// trusting the caller's claim that this hash is the file's real digest.
///
/// A blob already present in `blobs` is left alone without re-verifying:
/// [`verify_blob`] re-hashes the whole file, and re-indexing a session whose
/// blob was verified when it was first inserted would otherwise re-hash
/// hundreds of megabytes per session for a row that is already there
/// (ruling R207's library-wide index job re-indexes every session). The
/// verification still happens exactly once per blob, on the insert that
/// creates its row.
fn ensure_blob_row(conn: &Connection, data_root: &Path, sha256: &str) -> Result<(), CatalogError> {
    let already_indexed =
        conn.query_row("SELECT 1 FROM blobs WHERE sha256 = ?1", rusqlite::params![sha256], |_| Ok(())).is_ok();
    if already_indexed {
        return Ok(());
    }
    verify_blob(data_root, sha256).map_err(|e| CatalogError { kind: CatalogErrorKind::Sql, message: e.to_string() })?;
    let path = blob_path(data_root, sha256);
    let meta = std::fs::metadata(&path).map_err(io_err)?;
    let mtime_ms = file_mtime_ms(&meta);
    conn.execute(
        "INSERT OR IGNORE INTO blobs (sha256, size_bytes, mtime_ms) VALUES (?1, ?2, ?3)",
        rusqlite::params![sha256, meta.len() as i64, mtime_ms],
    )?;
    Ok(())
}

/// C4 §5 step 5: for every `derived/<hash>.parquet` under `session_dir`, for
/// every channel column in the file and every already-inserted lap, compute
/// `(min, max, mean)` over that lap's time window and insert one
/// `lap_summary` row per `(lap, channel)` — skipped (not inserted, not
/// reported) when the window contains no finite sample, since that is not
/// itself corruption. `timestamp_utc_ms` (the session's own `data.parquet`
/// file metadata, already read by the caller) converts `session.json`'s
/// epoch-ms lap boundaries into the derived file's session-relative-µs `t`
/// axis (C1 §3.5); a session with laps but no `derived/` directory yet (no
/// estimator has run) contributes nothing here, silently — not corruption.
fn index_lap_summary(
    conn: &Connection,
    session_dir: &Path,
    session_id: &str,
    timestamp_utc_ms: i64,
    laps: &[LapJson],
    lap_summary_indexed: &mut usize,
    skipped: &mut Vec<String>,
) -> Result<(), CatalogError> {
    if laps.is_empty() {
        return Ok(());
    }
    let derived_dir = session_dir.join("derived");
    if !derived_dir.is_dir() {
        return Ok(());
    }

    for entry in std::fs::read_dir(&derived_dir).map_err(io_err)?.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("parquet") {
            continue;
        }
        let derived_hash = path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
        let (t_us, channels) = match read_derived_channels(&path) {
            Ok(v) => v,
            Err(e) => {
                skipped.push(format!("{}: {e}", path.display()));
                continue;
            }
        };

        for lap in laps {
            let start_us = (lap.start_timestamp_ms - timestamp_utc_ms) * 1000;
            let end_us = (lap.end_timestamp_ms - timestamp_utc_ms) * 1000;
            for (channel_id, values) in &channels {
                let mut min = f64::INFINITY;
                let mut max = f64::NEG_INFINITY;
                let mut sum = 0.0;
                let mut count = 0u64;
                for (&t, &v) in t_us.iter().zip(values.iter()) {
                    if t < start_us || t > end_us || !v.is_finite() {
                        continue;
                    }
                    min = min.min(v);
                    max = max.max(v);
                    sum += v;
                    count += 1;
                }
                if count == 0 {
                    continue;
                }
                let mean = sum / count as f64;
                conn.execute(
                    "INSERT OR REPLACE INTO lap_summary (session_id, lap_number, channel_id, derived_hash, min_value, max_value, mean_value) VALUES (?1,?2,?3,?4,?5,?6,?7)",
                    rusqlite::params![session_id, lap.lap_number, channel_id, derived_hash, min, max, mean],
                )?;
                *lap_summary_indexed += 1;
            }
        }
    }
    Ok(())
}

/// The `sessions` DDL columns that live in `data.parquet`'s own file-level
/// key-value metadata (C1 §4.3), read once per session. `pub(crate)` (not
/// private): `verify`'s checks #3 (missing blob) and #4 (session_id
/// identity) reuse this same read rather than a second, parallel parse of
/// the same file-level metadata (decisions.md R15 item 4).
pub(crate) struct DataParquetSessionFields {
    /// `data.parquet`'s own `session_id` metadata key — compared against
    /// the containing directory's name by `verify` check #4.
    pub(crate) session_id: String,
    pub(crate) blob_sha256: String,
    /// One of `"idl0"`/`"fit"`/`"gpx"`/`"csv"` (the `sessions.source_format`
    /// `CHECK` constraint's exact allowed set, C4 §5).
    source_format: String,
    device_id: Option<String>,
    config_checksum: Option<String>,
    importer_version: String,
    seam_correction_version: String,
    engine_version: String,
    /// Recording start, UTC milliseconds since the Unix epoch.
    timestamp_utc_ms: i64,
}

// TODO(idl0): delegate to idl_rs::store::parquet::read_session_metadata (R18 item 3)
/// Reads `data.parquet`'s file-level key-value metadata (C1 §4.3) — no
/// row-group/column materialization — into the fields the `sessions` DDL
/// requires. `Sql`-kind [`CatalogError`] when the file doesn't parse as
/// Parquet or a required key is missing/malformed (this session's row is
/// then reported as a skip, not inserted with fabricated values).
pub(crate) fn read_data_parquet_session_fields(path: &Path) -> Result<DataParquetSessionFields, CatalogError> {
    let bad = |msg: String| CatalogError { kind: CatalogErrorKind::Sql, message: msg };
    let file = std::fs::File::open(path).map_err(io_err)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| bad(e.to_string()))?;
    let kv = builder
        .metadata()
        .file_metadata()
        .key_value_metadata()
        .ok_or_else(|| bad(format!("{}: no file-level key-value metadata", path.display())))?;
    let get = |k: &str| -> Result<String, CatalogError> {
        kv.iter()
            .find(|e| e.key == k)
            .and_then(|e| e.value.clone())
            .ok_or_else(|| bad(format!("{}: missing required file metadata key {k}", path.display())))
    };
    let opt = |k: &str| -> Option<String> { kv.iter().find(|e| e.key == k).and_then(|e| e.value.clone()) };
    let timestamp_utc_ms: i64 =
        get("timestamp_utc_ms")?.parse().map_err(|_| bad(format!("{}: timestamp_utc_ms did not parse as i64", path.display())))?;
    Ok(DataParquetSessionFields {
        session_id: get("session_id")?,
        blob_sha256: get("blob_sha256")?,
        source_format: get("source_format")?,
        device_id: opt("device_id"),
        config_checksum: opt("config_checksum"),
        importer_version: get("importer_version")?,
        seam_correction_version: get("seam_correction_version")?,
        engine_version: get("engine_version")?,
        timestamp_utc_ms,
    })
}

/// Session length: `round((max(t) - min(t)) / 1000)` ms over `data.parquet`'s
/// own `t` column (session-relative µs, C1 §4.1) — mirrors
/// [`idl_rs::session::Channel::duration_ms`] exactly, so this is a real
/// elapsed-time value, never an epoch-scale timestamp. Reads only the `t`
/// column via [`ProjectionMask`] (no other column is materialized), and
/// only the first and last row it reads (batches stream in `t`-ascending
/// order, C1 §3.5). `None` when the file has fewer than 2 rows.
fn read_data_parquet_duration_ms(path: &Path) -> Result<Option<i64>, CatalogError> {
    let file = std::fs::File::open(path).map_err(io_err)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| CatalogError { kind: CatalogErrorKind::Sql, message: e.to_string() })?;
    let mask = ProjectionMask::columns(builder.parquet_schema(), ["t"]);
    let reader = builder
        .with_projection(mask)
        .build()
        .map_err(|e| CatalogError { kind: CatalogErrorKind::Io, message: e.to_string() })?;

    let mut first: Option<i64> = None;
    let mut last: Option<i64> = None;
    let mut n_rows: usize = 0;
    for batch in reader {
        let batch = batch.map_err(|e| CatalogError { kind: CatalogErrorKind::Io, message: e.to_string() })?;
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| CatalogError { kind: CatalogErrorKind::Sql, message: format!("{}: t column is not Int64", path.display()) })?;
        n_rows += col.len();
        if col.len() > 0 {
            if first.is_none() {
                first = Some(col.value(0));
            }
            last = Some(col.value(col.len() - 1));
        }
    }
    if n_rows < 2 {
        return Ok(None);
    }
    let (first, last) = (first.unwrap(), last.unwrap());
    Ok(Some(((last - first) as f64 / 1000.0).round() as i64))
}

/// `lap`'s `track_id` by containment (C4 §5 step 4): the first entry in
/// `visits` (file order) whose `[start_timestamp_ms, end_timestamp_ms]`
/// window fully contains the lap's own window. `None` when no visit
/// contains the lap — deliberate, not an error: a session can have track
/// visits recorded for only part of it, or none at all.
fn lap_track_id(lap: &LapJson, visits: &[TrackVisitJson]) -> Option<String> {
    visits
        .iter()
        .find(|v| v.start_timestamp_ms <= lap.start_timestamp_ms && lap.end_timestamp_ms <= v.end_timestamp_ms)
        .map(|v| v.track_id.clone())
}

/// Reads a `derived/<hash>.parquet` file (contract C1 §5's shape: `t` as
/// `Int64`, every other column `Float64`, no `scale`/`offset`) into its
/// session-relative-µs time axis and `(channel_id, values)` pairs, in
/// column order. Materializes the whole file via `collect` +
/// `concat_batches` rather than folding row-group-by-row-group — a known
/// simplification of C4 §5 step 5's "streaming reduce" framing, accepted at
/// the per-session file sizes `derived/` files reach in practice.
fn read_derived_channels(path: &Path) -> Result<(Vec<i64>, Vec<(String, Vec<f64>)>), CatalogError> {
    let file = std::fs::File::open(path).map_err(io_err)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| CatalogError { kind: CatalogErrorKind::Io, message: e.to_string() })?;
    let schema = builder.schema().clone();
    let reader = builder.build().map_err(|e| CatalogError { kind: CatalogErrorKind::Io, message: e.to_string() })?;
    let batches: Vec<RecordBatch> =
        reader.collect::<Result<Vec<_>, _>>().map_err(|e| CatalogError { kind: CatalogErrorKind::Io, message: e.to_string() })?;
    let batch = arrow::compute::concat_batches(&schema, &batches)
        .map_err(|e| CatalogError { kind: CatalogErrorKind::Io, message: e.to_string() })?;

    let t_col = batch
        .column_by_name("t")
        .and_then(|c| c.as_any().downcast_ref::<Int64Array>().map(|a| a.values().to_vec()))
        .ok_or_else(|| CatalogError { kind: CatalogErrorKind::Sql, message: format!("{}: missing/non-Int64 t column", path.display()) })?;

    let mut channels = Vec::new();
    for field in schema.fields() {
        let name = field.name();
        if name == "t" {
            continue;
        }
        let col = batch
            .column_by_name(name)
            .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
            .ok_or_else(|| CatalogError { kind: CatalogErrorKind::Sql, message: format!("{}: column {name} is not Float64", path.display()) })?;
        channels.push((name.clone(), col.values().to_vec()));
    }
    Ok((t_col, channels))
}

/// Deletes `session_id`'s row from `sessions`, and (via the schema's
/// cascading foreign keys) every row in `laps`/`lap_summary` for it in the
/// same statement: `laps.session_id` is `REFERENCES sessions(session_id)
/// ON DELETE CASCADE`, and `lap_summary`'s foreign key onto `laps` is
/// likewise `ON DELETE CASCADE` (see this file's `DDL`) — `open_catalog`
/// enables `PRAGMA foreign_keys = ON` per connection, so both cascades fire
/// for a connection built through it. Deliberately a single targeted
/// `DELETE`, not a `rebuild_catalog` call (needlessly expensive per delete,
/// R68) — the tauri command layer (`idl1-bridge`'s `delete_session`) calls
/// this after removing `<data>/sessions/<session_id>/` from disk.
///
/// Returns `true` if a `sessions` row existed and was removed, `false` if
/// `session_id` had no row (a no-op, not an error — the caller already
/// knows whether the session directory existed).
pub fn delete_session(conn: &Connection, session_id: &str) -> Result<bool, CatalogError> {
    let rows_deleted = conn.execute("DELETE FROM sessions WHERE session_id = ?1", rusqlite::params![session_id])?;
    Ok(rows_deleted > 0)
}

/// Updates `session_id`'s `sessions.timestamp_utc_ms` in place — the
/// catalog-agrees-with-the-file half of `set_session_start` (C3 §3.3,
/// ruling R194), so sorting/listing see a user-supplied start without a
/// full re-index. Returns `true` if a `sessions` row existed and was
/// updated, `false` if `session_id` had no row.
pub fn update_session_timestamp(conn: &Connection, session_id: &str, timestamp_utc_ms: i64) -> Result<bool, CatalogError> {
    let rows_updated = conn.execute(
        "UPDATE sessions SET timestamp_utc_ms = ?2 WHERE session_id = ?1",
        rusqlite::params![session_id, timestamp_utc_ms],
    )?;
    Ok(rows_updated > 0)
}

/// Upserts one `tracks` row for `track` (C4 §5, ruling R86 §4 — `save_track`
/// calls this only when `catalog.sqlite` already exists). `full_json` is the
/// exact `.idl0t` file text just written by
/// [`write_track`](idl_rs::track_artifact::write::write_track), matching
/// `rebuild_catalog`'s own `full_json` column verbatim.
///
/// Deliberately `INSERT ... ON CONFLICT(track_id) DO UPDATE`, never a
/// delete-then-insert: `laps.track_id` is `REFERENCES tracks(track_id) ON
/// DELETE SET NULL` (this file's `DDL`), so deleting an existing `tracks`
/// row — even to immediately reinsert it — would null out every lap that
/// already names this track. `ON CONFLICT DO UPDATE` never deletes the row,
/// so that cascade never fires on an edit.
pub fn upsert_track(conn: &Connection, track: &idl_rs::track_artifact::Track, full_json: &str) -> Result<(), CatalogError> {
    conn.execute(
        "INSERT INTO tracks (track_id, name, venue_name, created_at_ms, updated_at_ms, full_json) VALUES (?1,?2,?3,?4,?5,?6) \
         ON CONFLICT(track_id) DO UPDATE SET name = excluded.name, venue_name = excluded.venue_name, \
         created_at_ms = excluded.created_at_ms, updated_at_ms = excluded.updated_at_ms, full_json = excluded.full_json",
        rusqlite::params![track.id, track.name, track.venue, track.created_at_ms, track.updated_at_ms, full_json],
    )?;
    Ok(())
}

/// Deletes `track_id`'s row from `tracks` (ruling R86, `delete_track` C3
/// §3.2). `laps.track_id` is `REFERENCES tracks(track_id) ON DELETE SET
/// NULL` (this file's `DDL`), and `open_catalog` enables `PRAGMA
/// foreign_keys = ON` per connection, so this single `DELETE` also nulls
/// out `track_id` on every lap row that named this track — the tauri
/// command layer (`idl1-bridge`'s `delete_track`) calls this after removing
/// `<data>/tracks/<track_id>.idl0t` from disk. Deliberately a single
/// targeted `DELETE`, not a `rebuild_catalog` call, matching
/// [`delete_session`]'s own R68 reasoning.
///
/// Returns `true` if a `tracks` row existed and was removed, `false` if
/// `track_id` had no row (a no-op, not an error).
pub fn delete_track(conn: &Connection, track_id: &str) -> Result<bool, CatalogError> {
    let rows_deleted = conn.execute("DELETE FROM tracks WHERE track_id = ?1", rusqlite::params![track_id])?;
    Ok(rows_deleted > 0)
}

/// Inserts or updates one `workbooks` row (C4 §5, ruling R87) keyed on
/// `workbook_id` — a rename of the file keeps the id, so a later upsert with
/// the same `workbook_id` but a different `file_name`/`name` updates the
/// existing row rather than creating a second one. Called by
/// [`rebuild_catalog`]'s step 6 and by `idl1-bridge`'s `create_workbook`/
/// `save_workbook` commands right after their own atomic write, so
/// `list_workbooks` (C3 §3.2) reflects a new/edited workbook without waiting
/// for the next rebuild.
pub fn upsert_workbook(conn: &Connection, row: &WorkbookSummary) -> Result<(), CatalogError> {
    conn.execute(
        "INSERT INTO workbooks (workbook_id, file_name, name, updated_at_ms, size_bytes) VALUES (?1,?2,?3,?4,?5) \
         ON CONFLICT(workbook_id) DO UPDATE SET file_name = excluded.file_name, name = excluded.name, \
         updated_at_ms = excluded.updated_at_ms, size_bytes = excluded.size_bytes",
        rusqlite::params![row.workbook_id, row.file_name, row.name, row.updated_at_ms, row.size_bytes as i64],
    )?;
    Ok(())
}

/// Parses `path`'s front matter for `workbook_id`/`name`, reads its own file
/// metadata for `updated_at_ms` (mtime) and `size_bytes`, and upserts the
/// row. `file_name` is the file's own stem, not anything from the front
/// matter (C4 §2: `file_name` names the file; `id`/`name` come from inside
/// it). Returns why on a read, parse or write failure — the caller
/// ([`rebuild_catalog`]'s step 6) reports and skips, it does not abort the
/// scan (CLAUDE.md §5).
fn index_workbook_file(conn: &Connection, path: &Path) -> Result<(), IndexWorkbookError> {
    let markdown = std::fs::read_to_string(path).map_err(IndexWorkbookError::Io)?;
    let (front_matter, _) = parse_front_matter(&markdown).map_err(IndexWorkbookError::FrontMatter)?;
    let file_name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
    let meta = std::fs::metadata(path).map_err(IndexWorkbookError::Io)?;
    let row = WorkbookSummary {
        workbook_id: front_matter.id,
        file_name,
        name: front_matter.name,
        updated_at_ms: file_mtime_ms(&meta),
        size_bytes: meta.len(),
    };
    upsert_workbook(conn, &row).map_err(IndexWorkbookError::Catalog)
}

/// What [`refresh_workbooks`] changed in the `workbooks` table.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WorkbookRefresh {
    /// Files indexed because they were new or had changed (mtime or size).
    pub indexed: usize,
    /// Rows removed because their file is gone.
    pub removed: usize,
    /// Files that failed to read or parse, as `"<path>: <why>"`; their rows
    /// are left as they were.
    pub skipped: Vec<String>,
}

/// Brings the `workbooks` table up to date with `workbooks/*.idl1wb` without
/// a whole rebuild, so a workbook written, edited or deleted outside the app
/// shows in `list_workbooks` (C3 §3.2) at once (TASKS, found 2026-11-14).
///
/// One `read_dir` and one stat per file: a file is parsed only when no row
/// has its `file_name`, or that row's `updated_at_ms` (mtime, ms) or
/// `size_bytes` differ from the file's. A row whose file no longer exists is
/// deleted (the catalog is an index; the file is the truth). A file that
/// fails to parse is reported in [`WorkbookRefresh::skipped`] and changes
/// nothing, as in [`rebuild_catalog`]'s step 6. No `workbooks/` folder is
/// not an error: every row is then removed.
pub fn refresh_workbooks(data_root: &Path) -> Result<WorkbookRefresh, CatalogError> {
    let conn = open_catalog(&data_root.join("catalog.sqlite"))?;
    let rows: Vec<(String, String, i64, i64)> = {
        let mut stmt = conn.prepare("SELECT workbook_id, file_name, updated_at_ms, size_bytes FROM workbooks")?;
        let mapped = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?;
        mapped.collect::<Result<Vec<_>, _>>()?
    };
    let dir = data_root.join("workbooks");
    let mut files: Vec<(String, std::path::PathBuf)> = Vec::new();
    if dir.is_dir() {
        for entry in std::fs::read_dir(&dir).map_err(io_err)?.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("idl1wb") {
                continue;
            }
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                files.push((stem.to_string(), path));
            }
        }
    }
    let mut report = WorkbookRefresh::default();
    for (stem, path) in &files {
        let Ok(meta) = std::fs::metadata(path) else { continue };
        let current = rows.iter().any(|(_, f, mtime, size)| f == stem && *mtime == file_mtime_ms(&meta) && *size == meta.len() as i64);
        if current {
            continue;
        }
        match index_workbook_file(&conn, path) {
            Ok(()) => report.indexed += 1,
            Err(e) => report.skipped.push(format!("{}: {e}", path.display())),
        }
    }
    for (id, file_name, _, _) in &rows {
        if !files.iter().any(|(stem, _)| stem == file_name) {
            report.removed += conn.execute("DELETE FROM workbooks WHERE workbook_id = ?1 AND file_name = ?2", rusqlite::params![id, file_name])?;
        }
    }
    Ok(report)
}

/// Why [`index_workbook_file`] failed; `Display` is the text `rebuild_catalog`
/// puts in `report.skipped`.
enum IndexWorkbookError {
    /// The file could not be read or stat-ed.
    Io(std::io::Error),
    /// The front matter did not parse.
    FrontMatter(idl_rs::workbook::v3::error::WorkbookError),
    /// The catalog row could not be written.
    Catalog(CatalogError),
}

impl fmt::Display for IndexWorkbookError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IndexWorkbookError::Io(e) => write!(f, "{e}"),
            IndexWorkbookError::FrontMatter(e) => write!(f, "{e}"),
            IndexWorkbookError::Catalog(e) => write!(f, "{e}"),
        }
    }
}

fn io_err(e: std::io::Error) -> CatalogError {
    CatalogError { kind: CatalogErrorKind::Io, message: e.to_string() }
}

/// Filesystem mtime, UTC milliseconds since the Unix epoch. `0` if the
/// platform doesn't report one or it predates the epoch (not expected in
/// practice) — same fallback the `blobs.mtime_ms` insert has always used.
fn file_mtime_ms(meta: &std::fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    use crate::blob::write_blob;
    use crate::derived::{write_derived_parquet, DerivedOutput};
    use idl_rs::store::parquet::write_session_parquet;
    use idl_rs::store::session_json::{empty_session_json, write_session_json, LapJson, TrackVisitJson};
    use idl_rs::session::{Channel, RawColumn, Session, SourceFormat, TimestampSource};

    fn temp_root() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("idl-rs-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// An in-memory table under [`watch_changes`], counting its notifications.
    fn watched() -> (Connection, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("CREATE TABLE t (x INTEGER)").unwrap();
        let count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = std::sync::Arc::clone(&count);
        watch_changes(&conn, move || {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        })
        .unwrap();
        (conn, count)
    }

    #[test]
    fn watch_changes_a_committed_insert_notifies_once() {
        // Arrange
        let (conn, count) = watched();

        // Act
        conn.execute_batch("BEGIN; INSERT INTO t VALUES (1); INSERT INTO t VALUES (2); COMMIT;").unwrap();

        // Assert
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn watch_changes_reads_and_empty_writes_do_not_notify() {
        // Arrange
        let (conn, count) = watched();

        // Act
        let _: i64 = conn.query_row("SELECT COUNT(*) FROM t", [], |r| r.get(0)).unwrap();
        conn.execute("UPDATE t SET x = 2 WHERE x = 1", []).unwrap();

        // Assert
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    #[test]
    fn watch_changes_a_rolled_back_change_does_not_notify_later() {
        // Arrange
        let (conn, count) = watched();
        conn.execute_batch("BEGIN; INSERT INTO t VALUES (1); ROLLBACK;").unwrap();

        // Act
        conn.execute("UPDATE t SET x = 2 WHERE x = 1", []).unwrap();

        // Assert
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    #[test]
    fn watch_changes_a_delete_notifies() {
        // Arrange
        let (conn, count) = watched();
        conn.execute("INSERT INTO t VALUES (1)", []).unwrap();

        // Act
        conn.execute("DELETE FROM t WHERE x = 1", []).unwrap();

        // Assert
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    #[test]
    fn open_catalog_creates_file_and_applies_pragmas() {
        // Arrange
        let root = temp_root();
        let path = root.join("catalog.sqlite");

        // Act
        let conn = open_catalog(&path).unwrap();
        create_schema(&conn).unwrap();

        // Assert
        let journal_mode: String = conn.query_row("PRAGMA journal_mode", [], |r| r.get(0)).unwrap();
        assert_eq!(journal_mode.to_lowercase(), "wal");
        let user_version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
        assert_eq!(user_version, CATALOG_SCHEMA_VERSION);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// As [`write_full_session`], but takes an already-resolved
    /// `blob_sha256` instead of writing a fresh blob for it — lets a test
    /// reference a blob that was never written via [`write_blob`] (the
    /// missing-blob path).
    fn write_full_session_with_blob(
        root: &Path,
        session_id: &str,
        timestamp_utc_ms: i64,
        doc: &idl_rs::store::session_json::SessionJson,
        blob_sha256: String,
    ) {
        write_session_json(root, session_id, doc, None).unwrap();
        let session = Session {
            session_id: session_id.to_string(),
            device_id: None,
            timestamp_utc_ms,
            timestamp_source: TimestampSource::Header,
            config_checksum: None,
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
        write_session_parquet(root, &session, "0.1.0").unwrap();
    }

    /// Writes a session's `blob_sha256`-referenced blob, its `session.json`,
    /// and its `data.parquet` (whose `blob_sha256` file metadata matches the
    /// just-written blob, satisfying the `sessions` table's foreign key
    /// under `PRAGMA foreign_keys = ON`, C4 §5).
    fn write_full_session(root: &Path, session_id: &str, timestamp_utc_ms: i64, doc: &idl_rs::store::session_json::SessionJson) {
        let blob_sha256 = write_blob(root, format!("raw bytes for {session_id}").as_bytes()).unwrap();
        write_full_session_with_blob(root, session_id, timestamp_utc_ms, doc, blob_sha256);
    }

    #[test]
    fn open_catalog_a_catalog_of_an_older_schema_version_is_rebuilt_from_data() {
        // Arrange — a v1 catalog (the CHECK without 'idl1') that never
        // indexed a session now on disk: the desktop after a sync,
        // 2026-11-02.
        let root = temp_root();
        write_full_session(&root, "s1", 0, &empty_session_json("s1"));
        let path = root.join("catalog.sqlite");
        let old = Connection::open(&path).unwrap();
        old.execute_batch(&DDL.replace("'idl0','idl1',", "'idl0',")).unwrap();
        old.pragma_update(None, "user_version", 1).unwrap();
        drop(old);

        // Act
        let conn = open_catalog(&path).unwrap();

        // Assert
        let user_version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
        assert_eq!(user_version, CATALOG_SCHEMA_VERSION);
        let sessions: i64 = conn.query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0)).unwrap();
        assert_eq!(sessions, 1);
        let ddl: String = conn.query_row("SELECT sql FROM sqlite_master WHERE name = 'sessions'", [], |r| r.get(0)).unwrap();
        assert!(ddl.contains("'idl1'"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn open_catalog_a_missing_catalog_over_a_session_on_disk_is_rebuilt_with_that_session() {
        // Arrange — `session import` into a fresh folder writes the session
        // but no catalog; `session list` then listed 0 (idl-rs-cli 0.1.0).
        let root = temp_root();
        write_full_session(&root, "s1", 0, &empty_session_json("s1"));
        let path = root.join("catalog.sqlite");

        // Act
        let conn = open_catalog(&path).unwrap();

        // Assert
        let sessions: i64 = conn.query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0)).unwrap();
        assert_eq!(sessions, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_indexes_a_blob_and_a_session() {
        // Arrange
        let root = temp_root();
        let doc = empty_session_json("s1");
        write_full_session(&root, "s1", 0, &doc);

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!(report.blobs_indexed, 1);
        assert_eq!(report.sessions_indexed, 1);
        assert!(report.skipped.is_empty());

        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0)).unwrap();
        assert_eq!(count, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    // -- C4 §5 step 1, incremental (ruling R219 items 1-2) ---------------

    #[test]
    fn rebuild_catalog_first_run_no_previous_catalog_hashes_every_blob() {
        // Arrange
        let root = temp_root();
        let doc = empty_session_json("s1");
        write_full_session(&root, "s1", 0, &doc);

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!((report.blobs_indexed, report.blobs_carried, report.blobs_hashed), (1, 0, 1));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_second_run_with_nothing_changed_carries_every_blob_and_hashes_none() {
        // Arrange
        let root = temp_root();
        write_full_session(&root, "s1", 0, &empty_session_json("s1"));
        write_full_session(&root, "s2", 0, &empty_session_json("s2"));
        rebuild_catalog(&root).unwrap();

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!((report.blobs_indexed, report.blobs_carried, report.blobs_hashed), (2, 2, 0));
        assert!(report.skipped.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_second_run_with_one_new_blob_hashes_only_the_new_one() {
        // Arrange
        let root = temp_root();
        write_full_session(&root, "s1", 0, &empty_session_json("s1"));
        rebuild_catalog(&root).unwrap();
        write_full_session(&root, "s2", 0, &empty_session_json("s2"));

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!((report.blobs_indexed, report.blobs_carried, report.blobs_hashed), (2, 1, 1));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_a_blob_whose_mtime_no_longer_matches_its_row_is_re_hashed() {
        // Arrange -- two blobs indexed, then one row's mtime_ms moved so it
        // no longer matches the file on disk (what touching the blob does).
        let root = temp_root();
        write_full_session(&root, "s1", 0, &empty_session_json("s1"));
        write_full_session(&root, "s2", 0, &empty_session_json("s2"));
        rebuild_catalog(&root).unwrap();
        {
            let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
            let sha: String = conn.query_row("SELECT sha256 FROM blobs ORDER BY sha256 LIMIT 1", [], |r| r.get(0)).unwrap();
            conn.execute("UPDATE blobs SET mtime_ms = mtime_ms + 1 WHERE sha256 = ?1", rusqlite::params![sha]).unwrap();
        }

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!((report.blobs_indexed, report.blobs_carried, report.blobs_hashed), (2, 1, 1));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_with_progress_reports_every_phase_in_c4_scan_order() {
        // Arrange
        use idl_rs::workbook::v3::front_matter::{render_front_matter, FrontMatter};

        let root = temp_root();
        write_full_session(&root, "s1", 0, &empty_session_json("s1"));
        let workbooks_dir = root.join("workbooks");
        std::fs::create_dir_all(&workbooks_dir).unwrap();
        let front_matter = FrontMatter {
            id: "9f3c1e2d-4b6a-4f1c-9c3d-2a7e8f9b0c1d".to_string(),
            name: "Fork tuning".to_string(),
            constants: Default::default(),
            units: Default::default(),
            version: 3,
            unknown: Default::default(),
        };
        std::fs::write(workbooks_dir.join("fork.idl1wb"), render_front_matter(&front_matter)).unwrap();
        let seen = std::cell::RefCell::new(Vec::new());

        // Act
        rebuild_catalog_with_progress(&root, &|p| seen.borrow_mut().push((p.phase, p.done, p.total))).unwrap();

        // Assert
        let seen = seen.into_inner();
        let phases: Vec<&'static str> = seen.iter().map(|(phase, _, _)| phase.as_str()).collect();
        assert_eq!(phases, vec!["blobs", "sessions", "laps", "workbooks"]);
        assert_eq!(seen[0], (RebuildPhase::Blobs, 1, 1));
        assert_eq!(seen[1], (RebuildPhase::Sessions, 1, 1));
        // The last phase's last item reaches `done == total` here, inside
        // the scan — before the staging database has swapped in. It is
        // therefore NOT the run's terminal signal; `RebuildProgress` carries
        // no such signal at all, and the tauri layer's `finished` flag is
        // what marks the run over (ruling R219 item 2).
        assert_eq!(seen[3], (RebuildPhase::Workbooks, 1, 1));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_session_json_says_user_the_sessions_row_carries_the_user_value() {
        // Arrange — parquet start is `0` (unknown), but `session.json`
        // carries a user-supplied start.
        let root = temp_root();
        let mut doc = empty_session_json("s1");
        doc.timestamp_utc_ms = Some(1_700_000_000_000);
        doc.timestamp_source = Some(TimestampSource::User);
        write_full_session(&root, "s1", 0, &doc);

        // Act
        rebuild_catalog(&root).unwrap();

        // Assert
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        let timestamp_utc_ms: i64 =
            conn.query_row("SELECT timestamp_utc_ms FROM sessions WHERE session_id = 's1'", [], |r| r.get(0)).unwrap();
        assert_eq!(timestamp_utc_ms, 1_700_000_000_000);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_skips_a_malformed_session_json_without_aborting_the_scan() {
        // Arrange
        let root = temp_root();
        let good = empty_session_json("s-good");
        write_full_session(&root, "s-good", 0, &good);
        let bad_dir = root.join("sessions").join("s-bad");
        std::fs::create_dir_all(&bad_dir).unwrap();
        std::fs::write(bad_dir.join("session.json"), b"not json").unwrap();

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!(report.sessions_indexed, 1);
        assert_eq!(report.skipped.len(), 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_session_json_without_a_data_parquet_yet_is_not_indexed_or_reported() {
        // Arrange — session.json alone (no data.parquet): a transient
        // import-in-progress state (C4 §2), not corruption.
        let root = temp_root();
        let doc = empty_session_json("s-mid-import");
        write_session_json(&root, "s-mid-import", &doc, None).unwrap();

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!(report.sessions_indexed, 0);
        assert!(report.skipped.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_on_an_empty_tree_produces_an_empty_report_not_an_error() {
        // Arrange
        let root = temp_root();

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!(report, RebuildReport::default());

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A workbook file with front matter only, for the refresh tests.
    fn write_workbook_file(root: &Path, file_name: &str, id: &str, name: &str) {
        use idl_rs::workbook::v3::front_matter::{render_front_matter, FrontMatter};
        let fm = FrontMatter { id: id.to_string(), name: name.to_string(), constants: Default::default(), units: Default::default(), version: 3, unknown: Default::default() };
        std::fs::create_dir_all(root.join("workbooks")).unwrap();
        std::fs::write(root.join("workbooks").join(format!("{file_name}.idl1wb")), render_front_matter(&fm)).unwrap();
    }

    #[test]
    fn refresh_workbooks_a_file_written_outside_the_app_is_listed() {
        // Arrange — a catalog that exists, then a workbook written behind its back.
        let root = temp_root();
        rebuild_catalog(&root).unwrap();
        write_workbook_file(&root, "Braking", "9f3c1e2d-4b6a-4f1c-9c3d-2a7e8f9b0c1d", "Braking");

        // Act
        let report = refresh_workbooks(&root).unwrap();

        // Assert
        assert_eq!((report.indexed, report.removed), (1, 0));
        let rows = crate::catalog_read::list_workbooks(&root).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].file_name, "Braking");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refresh_workbooks_nothing_changed_parses_nothing() {
        // Arrange
        let root = temp_root();
        write_workbook_file(&root, "Braking", "9f3c1e2d-4b6a-4f1c-9c3d-2a7e8f9b0c1d", "Braking");
        rebuild_catalog(&root).unwrap();

        // Act
        let report = refresh_workbooks(&root).unwrap();

        // Assert
        assert_eq!(report, WorkbookRefresh::default());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refresh_workbooks_a_name_edited_outside_the_app_updates_the_same_row() {
        // Arrange — the file grows, so its size differs even within one mtime tick.
        let root = temp_root();
        write_workbook_file(&root, "Braking", "9f3c1e2d-4b6a-4f1c-9c3d-2a7e8f9b0c1d", "Braking");
        rebuild_catalog(&root).unwrap();
        write_workbook_file(&root, "Braking", "9f3c1e2d-4b6a-4f1c-9c3d-2a7e8f9b0c1d", "Braking, front and rear");

        // Act
        let report = refresh_workbooks(&root).unwrap();

        // Assert
        assert_eq!(report.indexed, 1);
        let rows = crate::catalog_read::list_workbooks(&root).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].name, "Braking, front and rear");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refresh_workbooks_a_deleted_file_loses_its_row() {
        // Arrange
        let root = temp_root();
        write_workbook_file(&root, "Braking", "9f3c1e2d-4b6a-4f1c-9c3d-2a7e8f9b0c1d", "Braking");
        write_workbook_file(&root, "Jumps", "1a2b3c4d-4b6a-4f1c-9c3d-2a7e8f9b0c1d", "Jumps");
        rebuild_catalog(&root).unwrap();
        std::fs::remove_file(root.join("workbooks").join("Jumps.idl1wb")).unwrap();

        // Act
        let report = refresh_workbooks(&root).unwrap();

        // Assert
        assert_eq!((report.indexed, report.removed), (0, 1));
        let rows = crate::catalog_read::list_workbooks(&root).unwrap();
        assert_eq!(rows.iter().map(|r| r.file_name.as_str()).collect::<Vec<_>>(), ["Braking"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refresh_workbooks_a_file_renamed_outside_the_app_keeps_one_row() {
        // Arrange
        let root = temp_root();
        write_workbook_file(&root, "Braking", "9f3c1e2d-4b6a-4f1c-9c3d-2a7e8f9b0c1d", "Braking");
        rebuild_catalog(&root).unwrap();
        let dir = root.join("workbooks");
        std::fs::rename(dir.join("Braking.idl1wb"), dir.join("Brakes.idl1wb")).unwrap();

        // Act
        let report = refresh_workbooks(&root).unwrap();

        // Assert — upserted by id, so the old row moved rather than a second appearing.
        assert_eq!((report.indexed, report.removed), (1, 0));
        let rows = crate::catalog_read::list_workbooks(&root).unwrap();
        assert_eq!(rows.iter().map(|r| r.file_name.as_str()).collect::<Vec<_>>(), ["Brakes"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refresh_workbooks_a_malformed_file_is_skipped_and_reported() {
        // Arrange
        let root = temp_root();
        rebuild_catalog(&root).unwrap();
        std::fs::create_dir_all(root.join("workbooks")).unwrap();
        std::fs::write(root.join("workbooks").join("Broken.idl1wb"), b"not front matter at all").unwrap();

        // Act
        let report = refresh_workbooks(&root).unwrap();

        // Assert
        assert_eq!(report.indexed, 0);
        assert_eq!(report.skipped.len(), 1);
        assert!(report.skipped[0].contains("Broken.idl1wb"));
        assert!(crate::catalog_read::list_workbooks(&root).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_indexes_two_valid_workbooks_and_skips_one_malformed() {
        // Arrange — C4 §5 step 6: two valid `.idl1wb` front-matter files and
        // one that fails to parse (no `---`-delimited block at all).
        use idl_rs::workbook::v3::front_matter::{render_front_matter, FrontMatter};

        let root = temp_root();
        let workbooks_dir = root.join("workbooks");
        std::fs::create_dir_all(&workbooks_dir).unwrap();
        let fm_a = FrontMatter {
            id: "9f3c1e2d-4b6a-4f1c-9c3d-2a7e8f9b0c1d".to_string(),
            name: "Fork tuning".to_string(),
            constants: Default::default(),
            units: Default::default(),
            version: 3,
            unknown: Default::default(),
        };
        let fm_b = FrontMatter {
            id: "1a2b3c4d-4b6a-4f1c-9c3d-2a7e8f9b0c1d".to_string(),
            name: "Session review".to_string(),
            constants: Default::default(),
            units: Default::default(),
            version: 3,
            unknown: Default::default(),
        };
        std::fs::write(workbooks_dir.join("Fork tuning.idl1wb"), render_front_matter(&fm_a)).unwrap();
        std::fs::write(workbooks_dir.join("Session review.idl1wb"), render_front_matter(&fm_b)).unwrap();
        std::fs::write(workbooks_dir.join("Broken.idl1wb"), b"not front matter at all").unwrap();

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!(report.workbooks_indexed, 2);
        assert_eq!(report.skipped.len(), 1);
        assert!(report.skipped[0].contains("Broken.idl1wb"));

        let rows = crate::catalog_read::list_workbooks(&root).unwrap();
        assert_eq!(rows.len(), 2);
        // C3 §3.2 `list_workbooks` orders by `name` ASC.
        assert_eq!(rows[0].name, "Fork tuning");
        assert_eq!(rows[0].workbook_id, "9f3c1e2d-4b6a-4f1c-9c3d-2a7e8f9b0c1d");
        assert_eq!(rows[0].file_name, "Fork tuning");
        assert_eq!(rows[1].name, "Session review");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn upsert_workbook_a_rename_keeps_the_id() {
        // Arrange
        let root = temp_root();
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        create_schema(&conn).unwrap();
        let row = crate::catalog_read::WorkbookSummary {
            workbook_id: "wb-1".to_string(),
            file_name: "Old name".to_string(),
            name: "Old name".to_string(),
            updated_at_ms: 1000,
            size_bytes: 10,
        };
        upsert_workbook(&conn, &row).unwrap();

        // Act — same `workbook_id`, new `file_name`/`name` (a rename).
        let renamed = crate::catalog_read::WorkbookSummary {
            workbook_id: "wb-1".to_string(),
            file_name: "New name".to_string(),
            name: "New name".to_string(),
            updated_at_ms: 2000,
            size_bytes: 20,
        };
        upsert_workbook(&conn, &renamed).unwrap();

        // Assert — one row, updated in place.
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM workbooks", [], |r| r.get(0)).unwrap();
        assert_eq!(count, 1);
        let (file_name, updated_at_ms): (String, i64) = conn
            .query_row("SELECT file_name, updated_at_ms FROM workbooks WHERE workbook_id = 'wb-1'", [], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .unwrap();
        assert_eq!(file_name, "New name");
        assert_eq!(updated_at_ms, 2000);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_tracks_row_carries_the_wire_created_and_updated_at_ms() {
        // Arrange
        let root = temp_root();
        let tracks_dir = root.join("tracks");
        std::fs::create_dir_all(&tracks_dir).unwrap();
        let json = r#"{"track_artifact_version":1,"track":{"track_id":"t-1","name":"A-Line",
            "venue_name":"Whistler","created_at_ms":1111,"updated_at_ms":2222}}"#;
        std::fs::write(tracks_dir.join("t-1.idl0t"), json).unwrap();

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!(report.tracks_indexed, 1);
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        let (created, updated): (i64, i64) = conn
            .query_row("SELECT created_at_ms, updated_at_ms FROM tracks WHERE track_id = 't-1'", [], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .unwrap();
        assert_eq!(created, 1111);
        assert_eq!(updated, 2222);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_indexes_lap_summary_min_max_mean_within_the_lap_window() {
        // Arrange — session-relative t axis 0..=1_000_000us; the recording
        // started at epoch 10_000ms, so lap 1 (epoch [10_000, 10_500]ms)
        // covers session-relative [0, 500_000]us — samples 1.0 and 2.0 only.
        let root = temp_root();
        let session_id = "sess-1";
        let mut doc = empty_session_json(session_id);
        doc.laps = vec![LapJson {
            lap_number: 1,
            kind: Default::default(),
            start_timestamp_ms: 10_000,
            end_timestamp_ms: 10_500,
            raw_elapsed_ms: 500,
            lap_time_ms: 500,
            start_time_secs: 0.0,
            end_time_secs: 0.5,
            sectors: Vec::new(),
            neutral_zone_visits: Vec::new(),
        }];
        write_full_session(&root, session_id, 10_000, &doc);

        let outputs = vec![DerivedOutput {
            channel_id: "Roll (deg)".to_string(),
            t_us: vec![0, 500_000, 1_000_000],
            values: vec![1.0, 2.0, 3.0],
            nominal_rate_hz: 2.0,
            unit: "deg".to_string(),
        }];
        write_derived_parquet(&root, session_id, "test_kind", &[], &serde_json::json!({}), &outputs, 0).unwrap();

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!(report.lap_summary_indexed, 1);
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        let (min, max, mean): (f64, f64, f64) = conn
            .query_row(
                "SELECT min_value, max_value, mean_value FROM lap_summary WHERE session_id = ?1 AND lap_number = 1 AND channel_id = 'Roll (deg)'",
                rusqlite::params![session_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap();
        assert_eq!(min, 1.0);
        assert_eq!(max, 2.0);
        assert_eq!(mean, 1.5);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn delete_session_removes_the_session_row_and_cascades_to_laps_and_lap_summary() {
        // Arrange — a session with one lap (-> `laps`) and one derived
        // channel within that lap's window (-> `lap_summary`), rebuilt so
        // all three tables actually hold a row for it before deletion.
        let root = temp_root();
        let session_id = "sess-1";
        let mut doc = empty_session_json(session_id);
        doc.laps = vec![LapJson {
            lap_number: 1,
            kind: Default::default(),
            start_timestamp_ms: 10_000,
            end_timestamp_ms: 10_500,
            raw_elapsed_ms: 500,
            lap_time_ms: 500,
            start_time_secs: 0.0,
            end_time_secs: 0.5,
            sectors: Vec::new(),
            neutral_zone_visits: Vec::new(),
        }];
        write_full_session(&root, session_id, 10_000, &doc);
        let outputs = vec![DerivedOutput {
            channel_id: "Roll (deg)".to_string(),
            t_us: vec![0, 500_000, 1_000_000],
            values: vec![1.0, 2.0, 3.0],
            nominal_rate_hz: 2.0,
            unit: "deg".to_string(),
        }];
        write_derived_parquet(&root, session_id, "test_kind", &[], &serde_json::json!({}), &outputs, 0).unwrap();
        rebuild_catalog(&root).unwrap();

        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        let sessions_before: i64 = conn.query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0)).unwrap();
        let laps_before: i64 = conn.query_row("SELECT COUNT(*) FROM laps", [], |r| r.get(0)).unwrap();
        let lap_summary_before: i64 = conn.query_row("SELECT COUNT(*) FROM lap_summary", [], |r| r.get(0)).unwrap();
        assert_eq!((sessions_before, laps_before, lap_summary_before), (1, 1, 1));

        // Act
        let deleted = delete_session(&conn, session_id).unwrap();

        // Assert
        assert!(deleted);
        let sessions_after: i64 = conn.query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0)).unwrap();
        let laps_after: i64 = conn.query_row("SELECT COUNT(*) FROM laps", [], |r| r.get(0)).unwrap();
        let lap_summary_after: i64 = conn.query_row("SELECT COUNT(*) FROM lap_summary", [], |r| r.get(0)).unwrap();
        assert_eq!((sessions_after, laps_after, lap_summary_after), (0, 0, 0));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn delete_session_unknown_session_id_returns_false_and_deletes_nothing() {
        // Arrange
        let root = temp_root();
        let doc = empty_session_json("s1");
        write_full_session(&root, "s1", 0, &doc);
        rebuild_catalog(&root).unwrap();
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();

        // Act
        let deleted = delete_session(&conn, "nope").unwrap();

        // Assert
        assert!(!deleted);
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0)).unwrap();
        assert_eq!(count, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn update_session_timestamp_an_existing_row_takes_the_user_supplied_start() {
        // Arrange — a catalogued session whose importer left the start at 0
        // (C1 §3.1: unknown), the case `set_session_start` exists for.
        let root = temp_root();
        let doc = empty_session_json("s1");
        write_full_session(&root, "s1", 0, &doc);
        rebuild_catalog(&root).unwrap();
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();

        // Act
        let updated = update_session_timestamp(&conn, "s1", 1_700_000_000_000).unwrap();

        // Assert
        assert!(updated);
        let stored: i64 = conn
            .query_row("SELECT timestamp_utc_ms FROM sessions WHERE session_id = 's1'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(stored, 1_700_000_000_000);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn update_session_timestamp_an_unknown_session_id_returns_false_and_changes_nothing() {
        // Arrange
        let root = temp_root();
        let doc = empty_session_json("s1");
        write_full_session(&root, "s1", 10_000, &doc);
        rebuild_catalog(&root).unwrap();
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();

        // Act
        let updated = update_session_timestamp(&conn, "nope", 1_700_000_000_000).unwrap();

        // Assert
        assert!(!updated);
        let stored: i64 = conn
            .query_row("SELECT timestamp_utc_ms FROM sessions WHERE session_id = 's1'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(stored, 10_000);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Minimal domain `Track` for [`upsert_track`] tests — `catalog`
    /// has no reason to exercise gate/timing fields, only the five scalar
    /// columns `upsert_track` writes.
    fn minimal_track(id: &str, name: &str) -> idl_rs::track_artifact::Track {
        idl_rs::track_artifact::Track {
            id: id.to_string(),
            name: name.to_string(),
            venue: "Whistler".to_string(),
            timing: None,
            sector_gates: Vec::new(),
            neutral_zones: Vec::new(),
            reference_polyline: Vec::new(),
            created_at_ms: 111,
            updated_at_ms: 222,
        }
    }

    #[test]
    fn upsert_track_on_an_empty_catalog_inserts_the_row() {
        // Arrange
        let root = temp_root();
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        create_schema(&conn).unwrap();
        let track = minimal_track("t-1", "A-Line");

        // Act
        upsert_track(&conn, &track, "{}").unwrap();

        // Assert
        let (name, venue, created, updated, full_json): (String, String, i64, i64, String) = conn
            .query_row(
                "SELECT name, venue_name, created_at_ms, updated_at_ms, full_json FROM tracks WHERE track_id = ?1",
                rusqlite::params!["t-1"],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .unwrap();
        assert_eq!(name, "A-Line");
        assert_eq!(venue, "Whistler");
        assert_eq!(created, 111);
        assert_eq!(updated, 222);
        assert_eq!(full_json, "{}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn upsert_track_called_twice_updates_the_row_rather_than_duplicating_it() {
        // Arrange
        let root = temp_root();
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        create_schema(&conn).unwrap();
        upsert_track(&conn, &minimal_track("t-1", "A-Line"), "{}").unwrap();

        // Act
        let mut edited = minimal_track("t-1", "B-Line");
        edited.updated_at_ms = 333;
        upsert_track(&conn, &edited, "{\"edited\":true}").unwrap();

        // Assert
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM tracks", [], |r| r.get(0)).unwrap();
        assert_eq!(count, 1);
        let (name, updated): (String, i64) =
            conn.query_row("SELECT name, updated_at_ms FROM tracks WHERE track_id = ?1", rusqlite::params!["t-1"], |r| {
                Ok((r.get(0)?, r.get(1)?))
            }).unwrap();
        assert_eq!(name, "B-Line");
        assert_eq!(updated, 333);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn upsert_track_updating_a_track_with_an_existing_lap_reference_does_not_null_it_out() {
        // Arrange — `laps.track_id` is `ON DELETE SET NULL`; a naive
        // delete-then-insert upsert would fire that cascade on every edit of
        // an already-visited track. This is the regression test for using
        // `ON CONFLICT ... DO UPDATE` instead.
        let root = temp_root();
        let session_id = "s1";
        write_full_session(&root, session_id, 0, &empty_session_json(session_id));
        rebuild_catalog(&root).unwrap();
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        upsert_track(&conn, &minimal_track("t-1", "A-Line"), "{}").unwrap();
        conn.execute(
            "INSERT INTO laps (session_id, lap_number, lap_time_ms, track_id) VALUES (?1, 1, 1000, ?2)",
            rusqlite::params![session_id, "t-1"],
        )
        .unwrap();

        // Act
        upsert_track(&conn, &minimal_track("t-1", "A-Line-Renamed"), "{}").unwrap();

        // Assert
        let track_id: Option<String> = conn
            .query_row("SELECT track_id FROM laps WHERE session_id = ?1 AND lap_number = 1", rusqlite::params![session_id], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(track_id.as_deref(), Some("t-1"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_session_with_laps_but_no_derived_dir_indexes_no_lap_summary() {
        // Arrange
        let root = temp_root();
        let session_id = "sess-2";
        let mut doc = empty_session_json(session_id);
        doc.laps = vec![LapJson {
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
        }];
        write_full_session(&root, session_id, 0, &doc);

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert — data.parquet exists (the session is indexed), but there is
        // no `derived/` dir: nothing to summarize, and this is not reported
        // as a problem.
        assert_eq!(report.sessions_indexed, 1);
        assert_eq!(report.lap_summary_indexed, 0);
        assert!(report.skipped.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_session_duration_ms_is_the_t_span_not_epoch_time() {
        // Arrange — `data.parquet`'s `t` axis spans 0..=12_345_000us;
        // `duration_ms` must reflect that span, not any epoch-scale lap
        // timestamp (the old, wrong formula).
        let root = temp_root();
        let session_id = "sess-dur";
        let doc = empty_session_json(session_id);
        let blob_sha256 = write_blob(&root, b"raw bytes for sess-dur").unwrap();
        write_session_json(&root, session_id, &doc, None).unwrap();
        let session = Session {
            session_id: session_id.to_string(),
            device_id: None,
            timestamp_utc_ms: 1_700_000_000_000,
            timestamp_source: TimestampSource::Header,
            config_checksum: None,
            source_format: SourceFormat::Idl0,
            blob_sha256,
            channels: vec![Channel {
                channel_id: "IMU0_AccelX".to_string(),
                t_us: vec![0, 12_345_000],
                t_recorded_us: None,
                nominal_rate_hz: 2.0,
                column: RawColumn::F64(vec![1.0, 2.0]),
                source_kind: "imu0".to_string(),
                unit: "g".to_string(),
                gaps: Vec::new(),
            }],
        };
        write_session_parquet(&root, &session, "0.1.0").unwrap();

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!(report.sessions_indexed, 1);
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        let duration_ms: i64 = conn
            .query_row("SELECT duration_ms FROM sessions WHERE session_id = ?1", rusqlite::params![session_id], |r| r.get(0))
            .unwrap();
        assert_eq!(duration_ms, 12_345);
        assert!(duration_ms < 1_000_000, "duration_ms must be a small elapsed time, not an epoch-scale value");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_lap_track_id_from_a_containing_track_visit() {
        // Arrange
        let root = temp_root();
        let tracks_dir = root.join("tracks");
        std::fs::create_dir_all(&tracks_dir).unwrap();
        let track_json = r#"{"track_artifact_version":1,"track":{"track_id":"t-1","name":"A-Line",
            "venue_name":"Whistler","created_at_ms":1,"updated_at_ms":2}}"#;
        std::fs::write(tracks_dir.join("t-1.idl0t"), track_json).unwrap();

        let session_id = "sess-visit";
        let mut doc = empty_session_json(session_id);
        doc.laps = vec![LapJson {
            lap_number: 1,
            kind: Default::default(),
            start_timestamp_ms: 1_000,
            end_timestamp_ms: 1_500,
            raw_elapsed_ms: 500,
            lap_time_ms: 500,
            start_time_secs: 0.0,
            end_time_secs: 0.5,
            sectors: Vec::new(),
            neutral_zone_visits: Vec::new(),
        }];
        doc.track_visits = vec![TrackVisitJson {
            visit_id: "v-1".to_string(),
            track_id: "t-1".to_string(),
            start_timestamp_ms: 500,
            end_timestamp_ms: 2_000,
            laps: Vec::new(),
        }];
        write_full_session(&root, session_id, 0, &doc);

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!(report.laps_indexed, 1);
        assert!(report.skipped.is_empty());
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        let track_id: Option<String> = conn
            .query_row(
                "SELECT track_id FROM laps WHERE session_id = ?1 AND lap_number = 1",
                rusqlite::params![session_id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(track_id, Some("t-1".to_string()));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_lap_outside_every_track_visit_has_null_track_id() {
        // Arrange — the recorded visit does not cover the lap's window.
        let root = temp_root();
        let session_id = "sess-no-visit";
        let mut doc = empty_session_json(session_id);
        doc.laps = vec![LapJson {
            lap_number: 1,
            kind: Default::default(),
            start_timestamp_ms: 10_000,
            end_timestamp_ms: 10_500,
            raw_elapsed_ms: 500,
            lap_time_ms: 500,
            start_time_secs: 0.0,
            end_time_secs: 0.5,
            sectors: Vec::new(),
            neutral_zone_visits: Vec::new(),
        }];
        doc.track_visits = vec![TrackVisitJson {
            visit_id: "v-1".to_string(),
            track_id: "t-1".to_string(),
            start_timestamp_ms: 0,
            end_timestamp_ms: 1_000,
            laps: Vec::new(),
        }];
        write_full_session(&root, session_id, 0, &doc);

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!(report.laps_indexed, 1);
        assert!(report.skipped.is_empty());
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        let track_id: Option<String> = conn
            .query_row(
                "SELECT track_id FROM laps WHERE session_id = ?1 AND lap_number = 1",
                rusqlite::params![session_id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(track_id, None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_lap_visit_references_a_track_id_not_in_tracks_dir() {
        // Arrange — no `tracks/t-missing.idl0t` is ever written, so the FK
        // would reject the lap insert if `track_id` were passed through
        // unconditionally.
        let root = temp_root();
        let session_id = "sess-dangling-visit";
        let mut doc = empty_session_json(session_id);
        doc.laps = vec![LapJson {
            lap_number: 1,
            kind: Default::default(),
            start_timestamp_ms: 1_000,
            end_timestamp_ms: 1_500,
            raw_elapsed_ms: 500,
            lap_time_ms: 500,
            start_time_secs: 0.0,
            end_time_secs: 0.5,
            sectors: Vec::new(),
            neutral_zone_visits: Vec::new(),
        }];
        doc.track_visits = vec![TrackVisitJson {
            visit_id: "v-1".to_string(),
            track_id: "t-missing".to_string(),
            start_timestamp_ms: 0,
            end_timestamp_ms: 2_000,
            laps: Vec::new(),
        }];
        write_full_session(&root, session_id, 0, &doc);

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert — lap row still inserted, track_id NULL, one skip entry.
        assert_eq!(report.laps_indexed, 1);
        assert_eq!(report.skipped.len(), 1);
        assert!(report.skipped[0].contains("t-missing"));
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        let track_id: Option<String> = conn
            .query_row(
                "SELECT track_id FROM laps WHERE session_id = ?1 AND lap_number = 1",
                rusqlite::params![session_id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(track_id, None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_session_created_at_ms_is_session_json_mtime_not_zero() {
        // Arrange
        let root = temp_root();
        let session_id = "sess-created";
        let doc = empty_session_json(session_id);
        write_full_session(&root, session_id, 0, &doc);
        let sj_path = root.join("sessions").join(session_id).join("session.json");
        let stat_mtime_ms = std::fs::metadata(&sj_path)
            .unwrap()
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as i64;

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!(report.sessions_indexed, 1);
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        let created_at_ms: i64 = conn
            .query_row("SELECT created_at_ms FROM sessions WHERE session_id = ?1", rusqlite::params![session_id], |r| r.get(0))
            .unwrap();
        assert!(created_at_ms > 0);
        assert!(created_at_ms >= stat_mtime_ms);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_session_referencing_a_missing_blob_is_skipped_scan_continues() {
        // Arrange — `s-missing`'s `data.parquet` claims a `blob_sha256` that
        // was never written via `write_blob`; `s-good` is a normal session
        // in the same tree.
        let root = temp_root();
        let good = empty_session_json("s-good");
        write_full_session(&root, "s-good", 0, &good);

        let missing_doc = empty_session_json("s-missing");
        let fake_sha256 = "f".repeat(64);
        write_full_session_with_blob(&root, "s-missing", 0, &missing_doc, fake_sha256);

        // Act
        let report = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!(report.sessions_indexed, 1);
        assert_eq!(report.skipped.len(), 1);
        assert!(report.skipped[0].contains("s-missing"));

        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0)).unwrap();
        assert_eq!(count, 1);
        let good_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM sessions WHERE session_id = 's-good'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(good_count, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rebuild_catalog_twice_on_the_same_root_overwrites_the_previous_catalog() {
        // Arrange — R16: `rebuild_catalog`'s final swap must overwrite an
        // already-existing catalog.sqlite (C4 §5's rebuild procedure), not
        // treat every rebuild after the first as a conflict.
        let root = temp_root();
        let doc = empty_session_json("s1");
        write_full_session(&root, "s1", 0, &doc);

        // Act
        let first = rebuild_catalog(&root).unwrap();
        let second = rebuild_catalog(&root).unwrap();

        // Assert
        assert_eq!(second.blobs_indexed, first.blobs_indexed);
        assert_eq!(second.sessions_indexed, first.sessions_indexed);
        assert_eq!(second.tracks_indexed, first.tracks_indexed);
        assert_eq!(second.laps_indexed, first.laps_indexed);
        assert_eq!(second.lap_summary_indexed, first.lap_summary_indexed);
        assert_eq!(second.workbooks_indexed, first.workbooks_indexed);

        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        let user_version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
        assert_eq!(user_version, CATALOG_SCHEMA_VERSION);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A minimal, valid lap over `[start_ms, end_ms]`, no sectors/neutral
    /// zones — the shape `index_session`'s own tests need without pulling
    /// in `laps::detect_laps`'s real detection pipeline.
    fn simple_lap(lap_number: u32, start_ms: i64, end_ms: i64) -> LapJson {
        LapJson {
            lap_number,
            kind: Default::default(),
            start_timestamp_ms: start_ms,
            end_timestamp_ms: end_ms,
            raw_elapsed_ms: end_ms - start_ms,
            lap_time_ms: end_ms - start_ms,
            start_time_secs: start_ms as f64 / 1000.0,
            end_time_secs: end_ms as f64 / 1000.0,
            sectors: Vec::new(),
            neutral_zone_visits: Vec::new(),
        }
    }

    /// An already-open, freshly-created (empty) catalog at `<root>/catalog.sqlite`
    /// — the fixture `index_session`'s own tests use when they want a catalog
    /// present but call `index_session` directly rather than through
    /// `rebuild_catalog` or `finish_import`.
    fn empty_catalog(root: &Path) -> Connection {
        let conn = open_catalog(&root.join("catalog.sqlite")).unwrap();
        create_schema(&conn).unwrap();
        conn
    }

    #[test]
    fn index_session_three_laps_indexes_three_lap_rows_and_sets_lap_count() {
        // Arrange
        let root = temp_root();
        let session_id = "sess-idx";
        let mut doc = empty_session_json(session_id);
        doc.laps = vec![simple_lap(1, 0, 500), simple_lap(2, 500, 1000), simple_lap(3, 1000, 1500)];
        write_full_session(&root, session_id, 0, &doc);
        let conn = empty_catalog(&root);

        // Act
        let report = index_session(&conn, &root, session_id).unwrap();

        // Assert
        assert_eq!(report.laps_indexed, 3);
        assert!(report.skipped.is_empty());
        let lap_count: Option<i64> =
            conn.query_row("SELECT lap_count FROM sessions WHERE session_id = ?1", rusqlite::params![session_id], |r| r.get(0)).unwrap();
        assert_eq!(lap_count, Some(3));
        let laps_rows: i64 =
            conn.query_row("SELECT COUNT(*) FROM laps WHERE session_id = ?1", rusqlite::params![session_id], |r| r.get(0)).unwrap();
        assert_eq!(laps_rows, 3);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn index_session_called_twice_is_idempotent_no_primary_key_error() {
        // Arrange
        let root = temp_root();
        let session_id = "sess-idem";
        let mut doc = empty_session_json(session_id);
        doc.laps = vec![simple_lap(1, 0, 500)];
        write_full_session(&root, session_id, 0, &doc);
        let conn = empty_catalog(&root);

        // Act
        index_session(&conn, &root, session_id).unwrap();
        let second = index_session(&conn, &root, session_id).unwrap();

        // Assert
        assert_eq!(second.laps_indexed, 1);
        let laps_rows: i64 =
            conn.query_row("SELECT COUNT(*) FROM laps WHERE session_id = ?1", rusqlite::params![session_id], |r| r.get(0)).unwrap();
        assert_eq!(laps_rows, 1);
        let sessions_rows: i64 = conn.query_row("SELECT COUNT(*) FROM sessions WHERE session_id = ?1", rusqlite::params![session_id], |r| r.get(0)).unwrap();
        assert_eq!(sessions_rows, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn index_session_after_laps_shrink_from_three_to_two_drops_the_stale_lap_and_its_summary() {
        // Arrange — three laps, one derived channel spanning all three, so
        // lap 3 gets a `lap_summary` row that must disappear along with the
        // `laps` row once `session.json` is rewritten down to two laps.
        let root = temp_root();
        let session_id = "sess-shrink";
        let mut doc = empty_session_json(session_id);
        doc.laps = vec![simple_lap(1, 0, 500), simple_lap(2, 500, 1000), simple_lap(3, 1000, 1500)];
        write_full_session(&root, session_id, 0, &doc);
        let outputs = vec![DerivedOutput {
            channel_id: "Roll (deg)".to_string(),
            t_us: vec![0, 500_000, 1_000_000, 1_500_000],
            values: vec![1.0, 2.0, 3.0, 4.0],
            nominal_rate_hz: 2.0,
            unit: "deg".to_string(),
        }];
        write_derived_parquet(&root, session_id, "test_kind", &[], &serde_json::json!({}), &outputs, 0).unwrap();
        let conn = empty_catalog(&root);
        index_session(&conn, &root, session_id).unwrap();
        let lap3_summary_before: i64 = conn
            .query_row("SELECT COUNT(*) FROM lap_summary WHERE session_id = ?1 AND lap_number = 3", rusqlite::params![session_id], |r| r.get(0))
            .unwrap();
        assert_eq!(lap3_summary_before, 1);

        // Act — rewrite session.json with only laps 1-2, re-index.
        let sj_path = root.join("sessions").join(session_id).join("session.json");
        let current_hash = sha256_hex(&std::fs::read(&sj_path).unwrap());
        doc.laps = vec![simple_lap(1, 0, 500), simple_lap(2, 500, 1000)];
        write_session_json(&root, session_id, &doc, Some(&current_hash)).unwrap();
        let report = index_session(&conn, &root, session_id).unwrap();

        // Assert
        assert_eq!(report.laps_indexed, 2);
        let laps_rows: i64 =
            conn.query_row("SELECT COUNT(*) FROM laps WHERE session_id = ?1", rusqlite::params![session_id], |r| r.get(0)).unwrap();
        assert_eq!(laps_rows, 2);
        let lap3_rows: i64 =
            conn.query_row("SELECT COUNT(*) FROM laps WHERE session_id = ?1 AND lap_number = 3", rusqlite::params![session_id], |r| r.get(0))
                .unwrap();
        assert_eq!(lap3_rows, 0);
        let lap3_summary_after: i64 = conn
            .query_row("SELECT COUNT(*) FROM lap_summary WHERE session_id = ?1 AND lap_number = 3", rusqlite::params![session_id], |r| r.get(0))
            .unwrap();
        assert_eq!(lap3_summary_after, 0);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn index_session_unknown_session_id_is_not_found() {
        // Arrange
        let root = temp_root();
        let conn = empty_catalog(&root);

        // Act
        let err = index_session(&conn, &root, "does-not-exist").unwrap_err();

        // Assert
        assert_eq!(err.kind, CatalogErrorKind::NotFound);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn index_session_inserts_its_own_missing_blob_row_before_the_session_row() {
        // Arrange — ruling R84: a catalog created before this session's blob
        // ever existed (as `rebuild_catalog` would leave it on an earlier,
        // empty tree) has no `blobs` row for it; `index_session` must
        // insert one itself rather than fail the `sessions.blob_sha256`
        // foreign key.
        let root = temp_root();
        let conn = empty_catalog(&root); // catalog exists before the session does
        let session_id = "sess-blob";
        let doc = empty_session_json(session_id);
        write_full_session(&root, session_id, 0, &doc);
        let blobs_before: i64 = conn.query_row("SELECT COUNT(*) FROM blobs", [], |r| r.get(0)).unwrap();
        assert_eq!(blobs_before, 0);

        // Act
        let report = index_session(&conn, &root, session_id).unwrap();

        // Assert
        assert!(report.skipped.is_empty());
        let sessions_rows: i64 = conn.query_row("SELECT COUNT(*) FROM sessions WHERE session_id = ?1", rusqlite::params![session_id], |r| r.get(0)).unwrap();
        assert_eq!(sessions_rows, 1);
        let blobs_after: i64 = conn.query_row("SELECT COUNT(*) FROM blobs", [], |r| r.get(0)).unwrap();
        assert_eq!(blobs_after, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn index_session_re_indexed_does_not_re_read_the_blob_it_already_recorded() {
        // Arrange — one indexed session, then its blob file is emptied.
        // Re-verifying would now fail the hash; the fast path must not look
        // (rulings R207/R208.1: the library-wide job re-indexes every
        // session, and re-hashing every source log each pass is the cost it
        // exists to avoid).
        let root = temp_root();
        let conn = empty_catalog(&root);
        let session_id = "sess-blob-fast-path";
        let doc = empty_session_json(session_id);
        write_full_session(&root, session_id, 0, &doc);
        index_session(&conn, &root, session_id).unwrap();
        let sha: String = conn
            .query_row("SELECT blob_sha256 FROM sessions WHERE session_id = ?1", rusqlite::params![session_id], |r| r.get(0))
            .unwrap();
        std::fs::write(blob_path(&root, &sha), b"not the bytes this hash names").unwrap();

        // Act
        let report = index_session(&conn, &root, session_id).unwrap();

        // Assert — the re-index succeeded without re-hashing, and the one
        // `blobs` row is still the one the first index verified.
        assert!(report.skipped.is_empty());
        let blobs: i64 = conn.query_row("SELECT COUNT(*) FROM blobs", [], |r| r.get(0)).unwrap();
        assert_eq!(blobs, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn open_catalog_on_a_fresh_empty_file_creates_the_schema() {
        // Arrange
        let root = temp_root();
        let path = root.join("catalog.sqlite");

        // Act
        let conn = open_catalog(&path).unwrap();

        // Assert
        let user_version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
        assert_eq!(user_version, CATALOG_SCHEMA_VERSION);
        let workbooks: i64 = conn.query_row("SELECT count(*) FROM workbooks", [], |r| r.get(0)).unwrap();
        assert_eq!(workbooks, 0);
    }

    #[test]
    fn open_catalog_fresh_file_opened_concurrently_every_open_succeeds() {
        // Arrange
        let root = temp_root();
        let path = root.join("catalog.sqlite");
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));

        // Act
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let path = path.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    open_catalog(&path).map(|_| ())
                })
            })
            .collect();
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();

        // Assert
        assert!(results.iter().all(|r| r.is_ok()), "{results:?}");
        let conn = open_catalog(&path).unwrap();
        let user_version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
        assert_eq!(user_version, CATALOG_SCHEMA_VERSION);

        let _ = std::fs::remove_dir_all(&root);
    }
}
