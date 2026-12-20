//! The `.idl0` import pipeline (blob write → parse → base-channel synthesis
//! → `data.parquet` → `session.json`), ruling R18: this belongs in core, not
//! the CLI, so both the CLI and (later) L5's Tauri `import_file` command
//! share one implementation. Also updates `catalog.sqlite` for this one
//! session, incrementally, when a catalog already exists (C4 §5's
//! `index_session`, task L2b T4) — it never creates a catalog itself; a
//! bare data root stays catalog-less until something rebuilds one.

use std::fmt;
use std::path::{Path, PathBuf};

use idl_rs::import::hook::PostImportHook;
use idl_rs::import::ImporterError;
use idl_rs::session::handle::SessionHandle;
use idl_rs::session::{ParseError, Session};
use idl_rs::store::atomic::sha256_hex;
use crate::blob::{self, BlobStoreError};
use crate::catalog::{index_session, open_catalog};
use crate::derived::remove_session_derived;
use crate::lap_index::{index_laps, LapIndexReport};
use idl_rs::store::parquet::{
    open_session_lazy, read_session_metadata, write_session_parquet, write_session_parquet_replacing, ParquetStoreError,
    SessionParquetMetadata,
};
use idl_rs::store::session_json::{empty_session_json, write_session_json, SessionJsonError};

/// What [`plan_import`] decided to do, and (via [`ImportReport::plan`]) what
/// [`import_idl0`] actually did — `Collision` never appears in a report; that
/// arm returns [`ImportError`] instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportPlan {
    /// No `data.parquet` exists yet for this session — write one.
    Write,
    /// `data.parquet` already reflects this exact blob under the
    /// currently-running build's `importer_version`/`seam_correction_version`
    /// — idempotent re-import, nothing to do (C4 §3).
    Skip,
    /// `data.parquet` reflects this blob but was written by an older
    /// `importer_version` or `seam_correction_version` — delete and rewrite
    /// (C1 §4.3's regeneration rule).
    Regenerate,
    /// `data.parquet` exists for this `session_id` but under a *different*
    /// blob — refuse to overwrite (real for `.idl0`: a truncated download
    /// and the full file share the device UUID, C4 §3).
    Collision { existing_blob_sha256: String },
}

/// Decides what an import should do to `data.parquet`, given what's already
/// on disk (`None` if this session has never been imported). Pure — no I/O.
///
/// - no existing metadata → [`ImportPlan::Write`].
/// - existing blob matches `new_blob_sha256` and both versions match the
///   running build's → [`ImportPlan::Skip`].
/// - existing blob matches but either version differs → [`ImportPlan::Regenerate`].
/// - existing blob differs from `new_blob_sha256` → [`ImportPlan::Collision`].
pub fn plan_import(
    existing: Option<&SessionParquetMetadata>,
    new_blob_sha256: &str,
    importer_version: &str,
    seam_correction_version: &str,
) -> ImportPlan {
    match existing {
        None => ImportPlan::Write,
        Some(meta) if meta.blob_sha256 == new_blob_sha256 => {
            if meta.importer_version == importer_version && meta.seam_correction_version == seam_correction_version {
                ImportPlan::Skip
            } else {
                ImportPlan::Regenerate
            }
        }
        Some(meta) => ImportPlan::Collision { existing_blob_sha256: meta.blob_sha256.clone() },
    }
}

/// Discriminant for [`ImportError`]. Named after C3 §2's `import_*` set
/// where an error class corresponds to one of its kinds, plus `Collision`
/// (new — this pipeline's own re-import refusal, not yet in C3 §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportErrorKind {
    /// A filesystem or Arrow/Parquet I/O operation failed, or an on-disk
    /// file this pipeline itself wrote no longer parses as its own schema
    /// (data corruption, not user input) — C3 §2's cross-cutting `io` kind.
    Io,
    /// Mirrors `ParseError::InvalidMagicBytes` (C3 §2 `parse_invalid_magic_bytes`).
    ParseInvalidMagicBytes,
    /// Mirrors `ParseError::UnsupportedSchemaVersion` (C3 §2 `parse_unsupported_schema_version`).
    ParseUnsupportedSchemaVersion,
    /// Mirrors `ParseError::TruncatedRecord` (C3 §2 `parse_truncated_record`) —
    /// only when the buffer is too short to read even the magic/schema bytes;
    /// a log that parses but ends mid-record instead surfaces via
    /// [`ImportReport::truncation_warning`], not this error.
    ParseTruncatedRecord,
    /// [`plan_import`] returned [`ImportPlan::Collision`] — refusing to
    /// overwrite a `data.parquet` written from a different blob.
    Collision,
    /// Mirrors `ImporterError::FitMalformed` (C3 §2 `import_fit_malformed`).
    ImportFitMalformed,
    /// Mirrors `ImporterError::GpxMalformedXml` (C3 §2 `import_gpx_malformed_xml`).
    ImportGpxMalformedXml,
    /// Mirrors `ImporterError::GpxNoTrackpoints` (C3 §2 `import_gpx_no_trackpoints`).
    ImportGpxNoTrackpoints,
    /// Mirrors `ImporterError::GpxMissingLatLon` (C3 §2 `import_gpx_missing_lat_lon`).
    ImportGpxMissingLatLon,
    /// Mirrors `ImporterError::GpxUnparseableLatLon` (C3 §2 `import_gpx_unparseable_lat_lon`).
    ImportGpxUnparseableLatLon,
    /// Mirrors `ImporterError::CsvMalformed` (C3 §2 `import_csv_malformed`).
    ImportCsvMalformed,
    /// Mirrors `ImporterError::NotUtf8` (C3 §2 `import_not_utf8`).
    ImportNotUtf8,
    /// [`idl_rs::import::importer_for_extension`] returned `None` — no
    /// importer covers this file extension. Core-internal: no C3 §2 row of
    /// its own (L5's Tauri layer maps this to C3's cross-cutting
    /// `invalid_argument` at that layer, not this one).
    UnknownExtension,
}

/// Error from [`import_idl0`]. Never `Err(String)` (CLAUDE.md §5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportError {
    pub kind: ImportErrorKind,
    pub message: String,
}

impl ImportError {
    fn new(kind: ImportErrorKind, message: impl Into<String>) -> Self {
        Self { kind, message: message.into() }
    }
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for ImportError {}

impl From<BlobStoreError> for ImportError {
    fn from(e: BlobStoreError) -> Self {
        ImportError::new(ImportErrorKind::Io, e.to_string())
    }
}

impl From<ParseError> for ImportError {
    fn from(e: ParseError) -> Self {
        let kind = match &e {
            ParseError::InvalidMagicBytes(_) => ImportErrorKind::ParseInvalidMagicBytes,
            ParseError::UnsupportedSchemaVersion(_) => ImportErrorKind::ParseUnsupportedSchemaVersion,
            ParseError::TruncatedRecord(_) => ImportErrorKind::ParseTruncatedRecord,
            ParseError::Io(_) => ImportErrorKind::Io,
        };
        ImportError::new(kind, e.to_string())
    }
}

impl From<ParquetStoreError> for ImportError {
    fn from(e: ParquetStoreError) -> Self {
        ImportError::new(ImportErrorKind::Io, e.to_string())
    }
}

impl From<SessionJsonError> for ImportError {
    fn from(e: SessionJsonError) -> Self {
        ImportError::new(ImportErrorKind::Io, e.to_string())
    }
}

impl From<ImporterError> for ImportError {
    fn from(e: ImporterError) -> Self {
        let kind = match &e {
            ImporterError::FitMalformed(_) => ImportErrorKind::ImportFitMalformed,
            ImporterError::GpxMalformedXml(_) => ImportErrorKind::ImportGpxMalformedXml,
            ImporterError::GpxNoTrackpoints => ImportErrorKind::ImportGpxNoTrackpoints,
            ImporterError::GpxMissingLatLon(_) => ImportErrorKind::ImportGpxMissingLatLon,
            ImporterError::GpxUnparseableLatLon(_) => ImportErrorKind::ImportGpxUnparseableLatLon,
            ImporterError::CsvMalformed(_) => ImportErrorKind::ImportCsvMalformed,
            ImporterError::NotUtf8(_) => ImportErrorKind::ImportNotUtf8,
        };
        ImportError::new(kind, e.to_string())
    }
}

/// What [`import_idl0`] actually did to `data.parquet` on a successful call
/// — unlike [`ImportPlan`], this has no `Collision` arm: a collision returns
/// [`ImportError`] instead of an [`ImportReport`], so the impossible state
/// (a report claiming `Collision`) is unrepresentable rather than merely
/// documented-unreachable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportOutcome {
    /// No `data.parquet` existed yet — one was written.
    Written,
    /// `data.parquet` already matched this blob and build — nothing written.
    Skipped,
    /// `data.parquet` matched this blob but an older build — deleted and rewritten.
    Regenerated,
}

/// Outcome of one successful [`import_idl0`] call. Not `Clone`/`PartialEq` —
/// [`LapIndexReport`] carries neither, and nothing needs to compare or
/// duplicate a whole report (tests compare individual fields instead).
#[derive(Debug)]
pub struct ImportReport {
    pub session_id: String,
    pub blob_sha256: String,
    pub data_parquet: PathBuf,
    /// What actually happened.
    pub outcome: ImportOutcome,
    /// `true` if this call created `session.json` (it never overwrites an
    /// existing one).
    pub session_json_created: bool,
    /// `Some` when the `.idl0` buffer ended mid-record (C1 §8's "recover
    /// what's readable" rule) — the underlying [`ParseError::TruncatedRecord`]'s
    /// message, not treated as a hard failure.
    pub truncation_warning: Option<String>,
    /// Non-fatal advisory messages raised while importing — from
    /// `idl_rs::session::ParseResult::import_warnings` on the `.idl0` path,
    /// or the importer's own `idl_rs::import::ImporterWarning`s on the
    /// [`import_file`] path. Never silently dropped (G0.6).
    pub import_warnings: Vec<String>,
    /// Outcome of the import-time lap-index step (IDL0_SPEC §17.4), run on
    /// every plan this function reaches (`Write`/`Regenerate`/`Skip` — not
    /// `Collision`, which never produces a report at all). `None` only when
    /// the step itself returned `Err`; see [`Self::lap_index_warning`].
    pub lap_index: Option<LapIndexReport>,
    /// Set to [`crate::lap_index::LapIndexError`]'s `Display` when the
    /// lap-index step failed; the import itself still succeeds (this field
    /// and [`Self::lap_index`] are never both `Some`). Recoverable by
    /// `idl-rs track detect`.
    pub lap_index_warning: Option<String>,
    /// Set to [`crate::catalog::CatalogError`]'s `Display` when
    /// `catalog.sqlite` exists but [`crate::catalog::index_session`]
    /// failed for this session (C4 §5, task L2b T4) — the import itself
    /// still succeeds; the catalog just falls behind until the next
    /// successful import or a `rebuild_catalog`. Always `None` when no
    /// catalog exists yet, since this pipeline never creates one.
    pub catalog_index_warning: Option<String>,
    /// Set to [`crate::derived::DerivedStoreError`]'s `Display` when
    /// [`reimport_session`]'s `derived/` cleanup step failed — the rebuild
    /// itself still succeeds; the stale `derived/` files just become
    /// harmless orphans (design doc §5) until the next successful rebuild.
    /// Always `None` on [`import_idl0`]/[`import_file`] reports, which never
    /// run this step.
    pub derived_warning: Option<String>,
}

/// The importer version for a logger file's parsed format: `.idl1` files
/// carry [`idl_rs::parse::IDL1_IMPORTER_VERSION`], `.idl0` (and anything else
/// reaching the logger entry point) [`idl_rs::parse::IDL0_IMPORTER_VERSION`].
fn device_importer_version(format: idl_rs::session::SourceFormat) -> &'static str {
    match format {
        idl_rs::session::SourceFormat::Idl1 => idl_rs::parse::IDL1_IMPORTER_VERSION,
        _ => idl_rs::parse::IDL0_IMPORTER_VERSION,
    }
}

/// Imports one logger file, `.idl0` or `.idl1` (told apart by its magic
/// bytes, [`idl_rs::parse::parse`]), into `data_root` (contract C4 §2 layout):
/// writes the raw bytes to the CAS blob store, parses them, synthesizes the
/// base `Time`/`Distance` channels, decides via [`plan_import`] whether
/// `data.parquet` needs writing/skipping/regenerating, and creates an empty
/// `session.json` if none exists yet (never overwriting one that does).
///
/// Does not touch the catalog — the caller rebuilds/refreshes it afterward.
pub fn import_idl0(data_root: &Path, bytes: &[u8]) -> Result<ImportReport, ImportError> {
    // Parse first — an unparseable `.idl0` file must leave nothing in the
    // CAS (the hash is computed from `bytes` directly, independent of
    // parsing, so ordering here costs nothing on the success path but
    // avoids a permanent orphan blob on every failed import).
    let mut result = idl_rs::parse::parse(bytes)?;
    let blob_sha256 = blob::write_blob(data_root, bytes)?;
    result.session.blob_sha256 = blob_sha256.clone();
    idl_rs::session::synthesis::synthesize_base_channels(&mut result.session);

    let truncation_warning = result.truncation_warning.map(|w| w.to_string());
    let import_warnings = result.import_warnings.iter().map(|w| w.message.clone()).collect();

    let importer_version = device_importer_version(result.session.source_format);
    let mut report = finish_import(data_root, result.session, blob_sha256, importer_version, import_warnings)?;
    report.truncation_warning = truncation_warning;
    Ok(report)
}

/// Maps `path` into memory read-only and hands the mapped bytes to `f`
/// (ruling R203.3).
///
/// An import used to begin with `std::fs::read`, i.e. a heap `Vec<u8>` the
/// size of the whole `.idl0` file, resident alongside the parsed `Session`
/// for the rest of the import. A mapping is the OS's page cache instead:
/// the bytes are still addressable, but they are file-backed pages the
/// kernel can drop under pressure rather than committed heap the allocator
/// must find. On a 395 MB log that is the difference between two
/// session-sized heap allocations and one.
///
/// A zero-length file cannot be mapped on every platform, so it is passed
/// through as an empty slice — the parsers reject it on their own terms
/// (`InvalidMagicBytes`), which is the error the caller should see.
///
/// # Safety of the mapping
///
/// `Mmap::map` is `unsafe` because another process truncating or writing
/// the file while it is mapped is undefined behaviour. The files this is
/// called on are user-selected logs being read once, and the import
/// pipeline's own writes go to the CAS and `data.parquet`, never back to
/// the source path. A truncation racing an import is a bad-input case we
/// accept here exactly as `std::fs::read` accepted a short read.
fn with_mapped_file<T>(path: &Path, f: impl FnOnce(&[u8]) -> Result<T, ImportError>) -> Result<T, ImportError> {
    let file = std::fs::File::open(path)
        .map_err(|e| ImportError::new(ImportErrorKind::Io, format!("opening {}: {e}", path.display())))?;
    let len = file
        .metadata()
        .map_err(|e| ImportError::new(ImportErrorKind::Io, format!("stat {}: {e}", path.display())))?
        .len();
    if len == 0 {
        return f(&[]);
    }
    let map = unsafe { memmap2::Mmap::map(&file) }
        .map_err(|e| ImportError::new(ImportErrorKind::Io, format!("mapping {}: {e}", path.display())))?;
    f(&map)
}

/// [`import_idl0`] over a file path, reading the log through a memory map
/// rather than a heap copy (ruling R203.3). The entry point every caller
/// that starts from a path should use; the `&[u8]` form stays for callers
/// that already hold a buffer (tests, in-memory fixtures).
pub fn import_idl0_path(data_root: &Path, path: &Path) -> Result<ImportReport, ImportError> {
    with_mapped_file(path, |bytes| import_idl0(data_root, bytes))
}

/// [`import_file`] over a file path, reading the source through a memory
/// map rather than a heap copy (ruling R203.3). `extension` is a lowercase
/// extension without the dot, exactly as [`import_file`] takes it — it is
/// not re-derived from `path`, since the caller may have resolved an
/// explicit importer id instead.
pub fn import_file_path(data_root: &Path, extension: &str, path: &Path) -> Result<ImportReport, ImportError> {
    with_mapped_file(path, |bytes| import_file(data_root, extension, bytes))
}

/// Imports one non-`.idl0` source buffer (FIT/GPX/CSV, ledger R23 L2-R13)
/// into `data_root`, generalising [`import_idl0`]'s blob/parquet/
/// `session.json` pipeline to any format [`idl_rs::import::importer_for_extension`]
/// covers. Does not handle `"idl0"` — that stays [`import_idl0`]'s own entry
/// point, called separately by whoever routes `.idl0` files.
///
/// `extension` is a lowercase file extension without the dot (e.g. `"gpx"`).
/// Preserves the R18-addendum write-ordering invariant: `bytes` is hashed
/// and parsed before anything is written to the CAS, so a malformed buffer
/// leaves nothing behind. Runs [`idl_rs::session::synthesis::synthesize_base_channels`]
/// on the parsed session (this is what makes the `Time` synthesis fallback,
/// ledger R23 Q2, actually reach FIT/GPX/CSV sessions) and, on success,
/// [`idl_rs::import::hook::NoopPostImportHook::on_imported`] — the extension
/// point a real materialisation hook replaces at a future task; this
/// function itself takes no hook parameter.
pub fn import_file(data_root: &Path, extension: &str, bytes: &[u8]) -> Result<ImportReport, ImportError> {
    let Some(importer) = idl_rs::import::importer_for_extension(extension) else {
        return Err(ImportError::new(
            ImportErrorKind::UnknownExtension,
            format!("no importer covers file extension \"{extension}\""),
        ));
    };

    // Hashed before parsing — `Importer::import` takes the digest as an
    // argument (to derive `session_id`) and does not write to the CAS
    // itself. One extra hash beyond what `import_idl0` needs (that path
    // only hashes once, inside `write_blob`, after parsing) — an accepted,
    // documented cost of this trait's pure signature.
    let blob_sha256 = idl_rs::store::atomic::sha256_hex(bytes);

    // On `Err`, return immediately — nothing has been written to the CAS
    // yet (ordering preserved, R18 addendum).
    let mut outcome = importer.import(bytes, &blob_sha256)?;
    idl_rs::session::synthesis::synthesize_base_channels(&mut outcome.session);
    idl_rs::import::hook::NoopPostImportHook.on_imported(&outcome.session);

    // Now writes; its returned digest is guaranteed identical to the one
    // computed above (same bytes, same hash function) — use it as the
    // canonical blob_sha256 from here on.
    let blob_sha256 = blob::write_blob(data_root, bytes)?;
    outcome.session.blob_sha256 = blob_sha256.clone();

    let warnings = outcome.warnings.into_iter().map(|w| w.message).collect();

    finish_import(data_root, outcome.session, blob_sha256, importer.importer_version(), warnings)
}

/// Shared tail of [`finish_import`] and [`reimport_session`]: runs lap
/// indexing (IDL0_SPEC §17.4) then the incremental catalog update (C4 §5,
/// task L2b T4), both non-fatal exactly as [`finish_import`]'s doc comment
/// on its own former inline version of these two steps describes — a
/// failure in either recovers on the next import/rescan/rebuild rather than
/// failing the call that reached this point.
fn index_and_catalog(
    data_root: &Path,
    session_id: &str,
    handle: &SessionHandle,
) -> (Option<LapIndexReport>, Option<String>, Option<String>) {
    let (lap_index, lap_index_warning) = match index_laps(data_root, session_id, handle, false) {
        Ok(report) => (Some(report), None),
        Err(e) => (None, Some(e.to_string())),
    };

    // Only when `catalog.sqlite` already exists — this pipeline never
    // creates one (a bare `<data>` stays catalog-less until something runs
    // `rebuild_catalog`, per the catalog's own "deletable, rebuildable,
    // never synced" contract). A missing catalog is therefore not a warning
    // either; it's simply not this function's concern.
    let catalog_path = data_root.join("catalog.sqlite");
    let catalog_index_warning = if catalog_path.is_file() {
        match open_catalog(&catalog_path).and_then(|conn| index_session(&conn, data_root, session_id)) {
            Ok(_) => None,
            Err(e) => Some(e.to_string()),
        }
    } else {
        None
    };

    (lap_index, lap_index_warning, catalog_index_warning)
}

/// Shared tail of [`import_idl0`] and [`import_file`]: decides via
/// [`plan_import`] whether `data.parquet` needs writing/skipping/
/// regenerating, writes it accordingly, and creates an empty `session.json`
/// if none exists yet (never overwriting one that does). `warnings` becomes
/// [`ImportReport::import_warnings`] verbatim; [`ImportReport::truncation_warning`]
/// is left `None` here — only [`import_idl0`] ever sets it.
fn finish_import(
    data_root: &Path,
    session: Session,
    blob_sha256: String,
    importer_version: &str,
    warnings: Vec<String>,
) -> Result<ImportReport, ImportError> {
    let session_id = session.session_id.clone();
    let data_parquet_path = data_root.join("sessions").join(&session_id).join("data.parquet");
    let existing = if data_parquet_path.is_file() { Some(read_session_metadata(&data_parquet_path)?) } else { None };

    let plan = plan_import(
        existing.as_ref(),
        &blob_sha256,
        importer_version,
        idl_rs::session::seam_correction::SEAM_CORRECTION_VERSION,
    );

    let outcome = match plan {
        ImportPlan::Collision { existing_blob_sha256 } => {
            return Err(ImportError::new(
                ImportErrorKind::Collision,
                format!(
                    "session {session_id} already has data.parquet for blob {existing_blob_sha256}, \
                     this import is blob {blob_sha256} — refusing to overwrite. \
                     Remove sessions/{session_id}/ to re-import."
                ),
            ));
        }
        ImportPlan::Write => {
            write_session_parquet(data_root, &session, importer_version)?;
            ImportOutcome::Written
        }
        ImportPlan::Regenerate => {
            // C1 §4.3's regeneration rule: delete then rewrite. Explicit
            // because `parquet::write_session_parquet` writes via
            // `write_atomic(.., None)` by design — `data.parquet` is
            // write-once, so a stale file must be removed first (R16's
            // audit table). `derived/` is deliberately left untouched: its
            // hashes include input column hashes, so stale files simply
            // become orphans, not silently-wrong data.
            std::fs::remove_file(&data_parquet_path)
                .map_err(|e| ImportError::new(ImportErrorKind::Io, format!("removing stale {}: {e}", data_parquet_path.display())))?;
            write_session_parquet(data_root, &session, importer_version)?;
            ImportOutcome::Regenerated
        }
        ImportPlan::Skip => ImportOutcome::Skipped,
    };

    let sj_path = data_root.join("sessions").join(&session_id).join("session.json");
    let session_json_created = if !sj_path.is_file() {
        let mut doc = empty_session_json(&session_id);
        // Stamps the importer's provenance (R194) on a fresh `session.json`
        // only — an existing file is never overwritten (see this fn's doc
        // comment), so a user's start always survives re-import.
        doc.timestamp_source = Some(session.timestamp_source);
        write_session_json(data_root, &session_id, &doc, None)?;
        true
    } else {
        false
    };

    // The parsed session is dropped **before** lap indexing, not carried
    // into it (ruling R211.3). Handing it to `SessionHandle::from_session`
    // kept every channel of a hundreds-of-MB log resident for the whole
    // indexing pass, on top of the Arrow batch the write had just built —
    // one of the two whole-session copies that made a 395 MB import fail to
    // allocate. Lap indexing reads three GPS columns and a track library;
    // the lazy handle below decodes exactly those, out of the
    // `data.parquet` this function has just written (or verified, on
    // `Skip`), so the samples it indexes are the same samples that are on
    // disk.
    drop(session);

    // Lap indexing (IDL0_SPEC §17.4), non-fatal (mirrors idl0's
    // `_detectAndSaveVisits`): a failure here must not fail the import, and
    // recovers on the next import or an explicit `track detect`. Runs with
    // `force = false` on every plan reaching this point (`Collision` already
    // returned above) — on `Skip` this costs one hash + one read and lets a
    // session imported before this lane pick up laps on its next import.
    let session_dir = data_root.join("sessions").join(&session_id);
    let (lap_index, lap_index_warning, catalog_index_warning) = match open_session_lazy(&session_dir) {
        Ok(handle) => index_and_catalog(data_root, &session_id, &handle),
        // An unreadable `data.parquet` one statement after writing it is a
        // filesystem-level failure; it is reported the same non-fatal way
        // as any other lap-indexing failure rather than failing an import
        // whose bytes are already durable.
        Err(e) => (None, Some(format!("reading {} for lap indexing: {e}", session_dir.join("data.parquet").display())), None),
    };

    Ok(ImportReport {
        session_id,
        blob_sha256,
        data_parquet: data_parquet_path,
        outcome,
        session_json_created,
        truncation_warning: None,
        import_warnings: warnings,
        lap_index,
        lap_index_warning,
        catalog_index_warning,
        derived_warning: None,
    })
}

/// [`reimport_session`] for a session that has a `session.json` but no
/// `data.parquet`, which is what names its blob: finds the logger blob whose
/// header names the session ([`blob::find_log_blob_for_session`]) and imports
/// it again through [`import_idl0_path`], which keeps every field of the
/// existing `session.json`. An import that never finished, or a sync cut
/// short, leaves such sessions (TASKS, 2026-11-25). `Io` when the
/// session has no `session.json`, or no blob names it: an imported GPX, CSV
/// or FIT session cannot be found this way.
fn reimport_session_without_data(data_root: &Path, session_id: &str) -> Result<ImportReport, ImportError> {
    let dir = data_root.join("sessions").join(session_id);
    if !dir.join("session.json").is_file() {
        return Err(ImportError::new(ImportErrorKind::Io, format!("session {session_id} not found")));
    }
    let Some(digest) = blob::find_log_blob_for_session(data_root, session_id)? else {
        return Err(ImportError::new(
            ImportErrorKind::Io,
            format!("session {session_id} has no data.parquet, and no logger blob's header names it"),
        ));
    };
    let report = import_idl0_path(data_root, &blob::blob_path(data_root, &digest))?;
    if report.session_id != session_id {
        return Err(ImportError::new(
            ImportErrorKind::Collision,
            format!("the blob for session {session_id} imported as {}", report.session_id),
        ));
    }
    Ok(report)
}

/// Rebuilds `data.parquet` for an already-catalogued session from its
/// existing blob (C3 §3.3 `reimport_sessions`): re-runs the *current*
/// importer over the same bytes the session was originally imported from,
/// replaces `data.parquet` in one atomic rename, and drops `derived/` for
/// this session (its inputs just changed). Never reads or writes
/// `session.json` — every human-owned field (`venue_name`, comments, `tag`,
/// lap gates, a user-supplied start) survives untouched simply because this
/// function never touches the file that holds them.
///
/// Ordering matters: every step before the rename in step 6 below leaves
/// the old `data.parquet` byte-for-byte intact on failure — only the rename
/// itself can replace it, and even that fails closed (`RenameConflict`)
/// rather than corrupt the file, per C4 §4's atomic-write primitive.
///
/// 1. reads the existing `data.parquet`'s file metadata for its
///    `blob_sha256`/`source_format`;
/// 2. hashes the existing `data.parquet`'s bytes — the rename's
///    optimistic-concurrency `based_on_hash` (step 6);
/// 3. reads the blob those bytes point at from the CAS (a missing blob is
///    an error here; nothing has been touched yet);
/// 4. re-runs the current importer for `source_format` over the blob bytes,
///    without writing anything (a parse/import failure returns here, old
///    parquet intact);
/// 5. checks the rebuilt session's `session_id` still matches `session_id`
///    (refuses to overwrite a different session on a mismatch);
/// 6. atomically replaces `data.parquet` ([`write_session_parquet_replacing`]);
/// 7. drops `derived/` for this session — non-fatal, like `finish_import`'s
///    lap-index/catalog steps ([`ImportReport::derived_warning`]);
/// 8. re-runs lap indexing and the incremental catalog update, exactly as
///    `finish_import` does ([`index_and_catalog`]).
pub fn reimport_session(data_root: &Path, session_id: &str) -> Result<ImportReport, ImportError> {
    let data_parquet_path = data_root.join("sessions").join(session_id).join("data.parquet");
    if !data_parquet_path.is_file() {
        return reimport_session_without_data(data_root, session_id);
    }
    let existing_meta = read_session_metadata(&data_parquet_path)?;

    // Step 2 — the bytes on disk right now, hashed before any further I/O
    // that could itself race an external writer between this read and the
    // eventual rename (C4 §4).
    let existing_bytes = std::fs::read(&data_parquet_path)
        .map_err(|e| ImportError::new(ImportErrorKind::Io, format!("reading {}: {e}", data_parquet_path.display())))?;
    let based_on_hash = sha256_hex(&existing_bytes);

    let blob_bytes = blob::read_blob(data_root, &existing_meta.blob_sha256)?;

    let mut session = if existing_meta.source_format == "idl0" || existing_meta.source_format == "idl1" {
        let mut parsed = idl_rs::parse::parse(&blob_bytes)?;
        idl_rs::session::synthesis::synthesize_base_channels(&mut parsed.session);
        parsed.session
    } else {
        let Some(importer) = idl_rs::import::importer_for_id(&existing_meta.source_format) else {
            return Err(ImportError::new(
                ImportErrorKind::UnknownExtension,
                format!("no importer covers source_format \"{}\"", existing_meta.source_format),
            ));
        };
        let mut outcome = importer.import(&blob_bytes, &existing_meta.blob_sha256)?;
        idl_rs::session::synthesis::synthesize_base_channels(&mut outcome.session);
        outcome.session
    };
    session.blob_sha256 = existing_meta.blob_sha256.clone();

    // Step 5 — a rebuilt session claiming a different id than the one this
    // call was asked to rebuild would silently overwrite an unrelated
    // session's data.parquet were this check skipped.
    if session.session_id != session_id {
        return Err(ImportError::new(
            ImportErrorKind::Collision,
            format!(
                "rebuilding session {session_id} from its own blob produced session_id {} instead — refusing to overwrite a different session",
                session.session_id
            ),
        ));
    }

    let current_version = idl_rs::import::current_importer_version(&existing_meta.source_format).ok_or_else(|| {
        ImportError::new(
            ImportErrorKind::UnknownExtension,
            format!("no current importer version for source_format \"{}\"", existing_meta.source_format),
        )
    })?;

    let data_parquet_path =
        write_session_parquet_replacing(data_root, &session, current_version, Some(&based_on_hash))?;

    // Step 7 — non-fatal: the derived files' inputs just changed, but a
    // failure to remove them leaves stale-but-harmless orphans, never wrong
    // data (design doc §5).
    let derived_warning = remove_session_derived(data_root, session_id).err().map(|e| e.to_string());

    // Same R211.3 ordering as `finish_import`: the re-parsed session is
    // dropped before lap indexing, which re-reads the columns it needs out
    // of the `data.parquet` just written.
    drop(session);
    let session_dir = data_root.join("sessions").join(session_id);
    let (lap_index, lap_index_warning, catalog_index_warning) = match open_session_lazy(&session_dir) {
        Ok(handle) => index_and_catalog(data_root, session_id, &handle),
        Err(e) => (None, Some(format!("reading {} for lap indexing: {e}", session_dir.join("data.parquet").display())), None),
    };

    Ok(ImportReport {
        session_id: session_id.to_string(),
        blob_sha256: existing_meta.blob_sha256,
        data_parquet: data_parquet_path,
        outcome: ImportOutcome::Regenerated,
        session_json_created: false,
        truncation_warning: None,
        import_warnings: Vec::new(),
        lap_index,
        lap_index_warning,
        catalog_index_warning,
        derived_warning,
    })
}

/// Test fixture shared by the re-import tests here and in `index_job`: fills
/// every user-owned `session.json` field, and strips the fields lap indexing
/// owns so two documents compare on the user's fields alone.
#[cfg(test)]
pub(crate) mod user_fields_fixture {
    use idl_rs::store::session_json::{LapGateJson, OverlayLapKeyJson, RunningSheet, SectorGateJson, SessionBikeLog, SessionJson};
    use idl_rs::video::{SyncMethod, VideoLink};

    /// Sets every field a user edits (the ride form's `save_session_metadata`
    /// fields, lap flags, gates, the bike and its log, linked videos, a
    /// user-supplied start) to a non-default value. The lap flags name
    /// `lap_numbers`, which must be laps the session's index really has (a
    /// re-index clears a flag on a lap that no longer exists, by design).
    /// Also marks the cached laps stale (`lap_detector_version`), so the next
    /// import, rebuild or index run rewrites `session.json`.
    pub(crate) fn fill_every_user_field(doc: &mut SessionJson, lap_numbers: [u32; 3]) {
        let gate = LapGateJson { lat1_deg: 0.05, lon1_deg: -0.001, lat2_deg: 0.05, lon2_deg: 0.001, name: "Start".to_string() };
        doc.rider = "Rider A".to_string();
        doc.bike = "Enduro bike".to_string();
        doc.bike_comment = "160 psi rear".to_string();
        doc.venue_name = "Cadwell Park".to_string();
        doc.event_name = "Club race".to_string();
        doc.event_session = "Q1".to_string();
        doc.short_comment = "dusty".to_string();
        doc.long_comment = "front too soft on the mountain".to_string();
        doc.tag = "wet".to_string();
        doc.bike_profile_snapshot = Some(serde_json::json!({ "fork_travel_mm": 170 }));
        doc.lap_gates = vec![gate.clone()];
        doc.sector_gates = vec![SectorGateJson { name: "S1".to_string(), gate }];
        doc.reference_lap_number = Some(lap_numbers[0]);
        doc.ignored_lap_numbers = vec![lap_numbers[1]];
        doc.main_lap_number = Some(lap_numbers[2]);
        doc.starred_lap_number = Some(lap_numbers[0]);
        doc.overlay_lap_key = Some(OverlayLapKeyJson { session_id: "other-session".to_string(), lap_number: 4 });
        doc.timestamp_utc_ms = Some(1_700_000_000_000);
        doc.timestamp_source = Some(idl_rs::session::TimestampSource::User);
        doc.bike_id = "bike-1".to_string();
        doc.bike_log = Some(SessionBikeLog {
            entry_ids: vec!["entry-1".to_string()],
            after_ms: Some(1_600_000_000_000),
            until_ms: 1_700_000_400_000,
            setup_sheet: RunningSheet {
                baseline: Some("sheet-1".to_string()),
                values: [("rear_psi".to_string(), serde_json::json!(160))].into_iter().collect(),
                since: vec!["note-1".to_string()],
            },
        });
        doc.videos = vec![VideoLink {
            blob_sha256: "ab".repeat(32),
            size_bytes: 1_000_000,
            file_name: "GX010001.MP4".to_string(),
            video_codec: "h264".to_string(),
            width_px: 1920,
            height_px: 1080,
            fps: 59.94,
            duration_s: 400.0,
            offset_s: -2.5,
            sync_method: SyncMethod::Manual,
            unlinked: false,
            updated_at_ms: 1_700_000_500_000,
        }];
        doc.lap_detector_version = Some("stale".to_string());
    }

    /// `doc` without the fields lap indexing writes (`laps`, `track_visits`,
    /// their library hash and detector version): what is left is the user's.
    pub(crate) fn user_fields(doc: &SessionJson) -> SessionJson {
        SessionJson {
            laps: Vec::new(),
            track_visits: Vec::new(),
            track_visits_library_hash: None,
            lap_detector_version: None,
            ..doc.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use idl_rs::gps::GpsFix;
    use idl_rs::laps::model::{Gate, LapTiming};
    use idl_rs::parse::test_buffers::*;
    use crate::blob::blob_path;
    use crate::derived::{write_derived_parquet, DerivedOutput};
    use idl_rs::store::parquet::read_session_parquet;
    use idl_rs::store::session_json::read_session_json;
    use idl_rs::track_artifact::{write_track, Track};
    use uuid::Uuid;

    fn temp_root() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("idl-rs-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn meta(blob_sha256: &str, importer_version: &str, seam_correction_version: &str) -> SessionParquetMetadata {
        SessionParquetMetadata {
            session_id: "s1".to_string(),
            timestamp_utc_ms: 0,
            device_id: None,
            config_checksum: None,
            blob_sha256: blob_sha256.to_string(),
            source_format: "idl0".to_string(),
            importer_version: importer_version.to_string(),
            engine_version: "0.1.0".to_string(),
            seam_correction_version: seam_correction_version.to_string(),
        }
    }

    #[test]
    fn plan_import_no_existing_metadata_writes() {
        // Arrange / Act
        let plan = plan_import(None, "abc", "0.1.0", "v1");

        // Assert
        assert_eq!(plan, ImportPlan::Write);
    }

    #[test]
    fn plan_import_same_blob_and_versions_skips() {
        // Arrange
        let existing = meta("abc", "0.1.0", "v1");

        // Act
        let plan = plan_import(Some(&existing), "abc", "0.1.0", "v1");

        // Assert
        assert_eq!(plan, ImportPlan::Skip);
    }

    #[test]
    fn plan_import_same_blob_different_importer_version_regenerates() {
        // Arrange
        let existing = meta("abc", "0.0.1", "v1");

        // Act
        let plan = plan_import(Some(&existing), "abc", "0.1.0", "v1");

        // Assert
        assert_eq!(plan, ImportPlan::Regenerate);
    }

    #[test]
    fn plan_import_same_blob_different_seam_correction_version_regenerates() {
        // Arrange
        let existing = meta("abc", "0.1.0", "v0");

        // Act
        let plan = plan_import(Some(&existing), "abc", "0.1.0", "v1");

        // Assert
        assert_eq!(plan, ImportPlan::Regenerate);
    }

    #[test]
    fn plan_import_different_blob_collides() {
        // Arrange
        let existing = meta("abc", "0.1.0", "v1");

        // Act
        let plan = plan_import(Some(&existing), "def", "0.1.0", "v1");

        // Assert
        assert_eq!(plan, ImportPlan::Collision { existing_blob_sha256: "abc".to_string() });
    }

    #[test]
    fn import_idl0_bad_magic_bytes_fails_and_leaves_no_orphan_blob() {
        // Arrange — a buffer that fails `parse::parse` before any session
        // work happens; its would-be blob digest must never land in the CAS.
        let root = temp_root();
        let bytes = vec![0xDE, 0xAD, 0xBE, 0xEF];
        let would_be_digest = idl_rs::store::atomic::sha256_hex(&bytes);

        // Act
        let result = import_idl0(&root, &bytes);

        // Assert
        assert!(matches!(
            result,
            Err(ImportError { kind: ImportErrorKind::ParseInvalidMagicBytes, .. })
        ));
        assert!(!crate::blob::blob_exists(&root, &would_be_digest));
    }

    /// One minimal, valid `.idl0` v3 buffer: one IMU sample, session UUID
    /// all-`0xAB` (matches `Header::default()` — every buffer built with the
    /// same UUID bytes belongs to the same `session_id`, matching real
    /// devices where the UUID never extends, C4 §3).
    fn synthetic_idl0_bytes() -> Vec<u8> {
        let accel: f32 = 32.0 / 32768.0;
        cat(&[
            Header { schema_version: 3, imu_mask: 0x3F, ..Default::default() }
                .build(&v3_imu_axes_registry(0, 0, 800, accel, 500.0)),
            frame(0x01, &imu_payload(0, 0, &[16384, 0, 0, 0, 0, 0])),
            frame(0x01, &imu_payload(0, 1250, &[16384, 0, 0, 0, 0, 0])),
            session_end(),
        ])
    }

    #[test]
    fn import_idl0_fresh_root_writes_parquet_and_session_json() {
        // Arrange
        let root = temp_root();
        let bytes = synthetic_idl0_bytes();

        // Act
        let report = import_idl0(&root, &bytes).unwrap();

        // Assert
        assert_eq!(report.outcome, ImportOutcome::Written);
        assert!(report.session_json_created);
        assert!(report.data_parquet.is_file());
        let sj_path = root.join("sessions").join(&report.session_id).join("session.json");
        assert!(sj_path.is_file());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_idl0_same_bytes_twice_skips_and_leaves_session_json_untouched() {
        // Arrange
        let root = temp_root();
        let bytes = synthetic_idl0_bytes();
        let first = import_idl0(&root, &bytes).unwrap();
        let sj_path = root.join("sessions").join(&first.session_id).join("session.json");
        let sj_bytes_before = std::fs::read(&sj_path).unwrap();

        // Act
        let second = import_idl0(&root, &bytes).unwrap();

        // Assert
        assert_eq!(second.outcome, ImportOutcome::Skipped);
        assert!(!second.session_json_created);
        let sj_bytes_after = std::fs::read(&sj_path).unwrap();
        assert_eq!(sj_bytes_before, sj_bytes_after);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_idl0_an_idl1_file_imports_as_idl1_with_its_own_importer_version() {
        // Arrange — the logger entry point takes both formats by magic.
        let root = temp_root();
        let mut b = idl_rs::parse::idl1::test_builder::Builder::new();
        b.imu_axes(0, 480);
        b.imu_block(0, 0, 20_000, 920, &[[1; 6], [2; 6]], &[], &[(0, 0, 900)]);
        b.imu_block(0, 0, 40_000, 1840, &[[3; 6], [4; 6]], &[], &[(0, 0, 1820)]);
        b.end();
        let bytes = b.build();

        // Act
        let report = import_idl0(&root, &bytes).unwrap();

        // Assert
        let meta = read_session_metadata(&report.data_parquet).unwrap();
        assert_eq!(meta.source_format, "idl1");
        assert_eq!(meta.importer_version, idl_rs::parse::IDL1_IMPORTER_VERSION);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_idl0_an_idl1_file_is_listed_after_a_catalog_rebuild() {
        // Arrange — the catalog's `source_format` CHECK once left out 'idl1',
        // and the rebuild's INSERT OR IGNORE dropped every IDL1 session
        // without a word: each phone import failed with "missing from the
        // catalog immediately after import" (2026-11-02).
        let root = temp_root();
        let mut b = idl_rs::parse::idl1::test_builder::Builder::new();
        b.imu_axes(0, 480);
        b.imu_block(0, 0, 20_000, 920, &[[1; 6], [2; 6]], &[], &[(0, 0, 900)]);
        b.imu_block(0, 0, 40_000, 1840, &[[3; 6], [4; 6]], &[], &[(0, 0, 1820)]);
        b.end();
        let report = import_idl0(&root, &b.build()).unwrap();

        // Act
        crate::catalog_read::rebuild_catalog_report(&root).unwrap();
        let sessions = crate::catalog_read::list_sessions(&root).unwrap();

        // Assert
        let row = sessions.iter().find(|s| s.session_id == report.session_id).expect("the IDL1 session is catalogued");
        assert_eq!(row.source_format, "idl1");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_idl0_stale_importer_version_regenerates() {
        // Arrange — a `data.parquet` for this same blob already exists, but
        // written by an older importer_version than the running build's.
        let root = temp_root();
        let bytes = synthetic_idl0_bytes();
        let mut parsed = idl_rs::parse::parse(&bytes).unwrap();
        let blob_sha256 = blob::write_blob(&root, &bytes).unwrap();
        parsed.session.blob_sha256 = blob_sha256;
        idl_rs::session::synthesis::synthesize_base_channels(&mut parsed.session);
        write_session_parquet(&root, &parsed.session, "0.0.1").unwrap();

        // Act
        let report = import_idl0(&root, &bytes).unwrap();

        // Assert
        assert_eq!(report.outcome, ImportOutcome::Regenerated);
        let meta = read_session_metadata(&report.data_parquet).unwrap();
        assert_eq!(meta.importer_version, idl_rs::parse::IDL0_IMPORTER_VERSION);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Two buffers sharing the same session UUID (`Header::default()`'s
    /// `uuid`) but different record payloads — different blob hashes, same
    /// `session_id`. Real for `.idl0`: a truncated download and the full
    /// file share the device UUID (C4 §3 — the id never extends).
    #[test]
    fn import_idl0_different_blob_same_session_id_collides_and_leaves_first_parquet_untouched() {
        // Arrange
        let root = temp_root();
        let bytes_a = synthetic_idl0_bytes();
        let accel: f32 = 32.0 / 32768.0;
        let bytes_b = cat(&[
            Header { schema_version: 3, imu_mask: 0x3F, ..Default::default() }
                .build(&v3_imu_axes_registry(0, 0, 800, accel, 500.0)),
            frame(0x01, &imu_payload(0, 0, &[1, 0, 0, 0, 0, 0])), // different sample value -> different bytes
            session_end(),
        ]);
        assert_ne!(bytes_a, bytes_b, "fixtures must actually differ to exercise a real collision");

        let first = import_idl0(&root, &bytes_a).unwrap();
        let parquet_bytes_before = std::fs::read(&first.data_parquet).unwrap();

        // Act
        let err = import_idl0(&root, &bytes_b).unwrap_err();

        // Assert
        assert_eq!(err.kind, ImportErrorKind::Collision);
        let parquet_bytes_after = std::fs::read(&first.data_parquet).unwrap();
        assert_eq!(parquet_bytes_before, parquet_bytes_after);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_idl0_populates_import_warnings_from_parse_result() {
        // Arrange — direct unit test on the new plumbing (G0.6): a
        // `ParseResult` with a non-empty `import_warnings` must survive
        // into the returned `ImportReport`, not be silently dropped as it
        // was before this task.
        let root = temp_root();
        let bytes = synthetic_idl0_bytes();
        let mut parsed = idl_rs::parse::parse(&bytes).unwrap();
        parsed.import_warnings.push(idl_rs::session::ImportWarning {
            kind: idl_rs::session::ImportWarningKind::NonPositiveEffectivePeriod,
            message: "a burst-seam correction warning".to_string(),
        });
        let blob_sha256 = blob::write_blob(&root, &bytes).unwrap();
        parsed.session.blob_sha256 = blob_sha256.clone();
        idl_rs::session::synthesis::synthesize_base_channels(&mut parsed.session);
        let import_warnings: Vec<String> = parsed.import_warnings.iter().map(|w| w.message.clone()).collect();

        // Act
        let report = finish_import(&root, parsed.session, blob_sha256, idl_rs::parse::IDL0_IMPORTER_VERSION, import_warnings).unwrap();

        // Assert
        assert_eq!(report.import_warnings, vec!["a burst-seam correction warning".to_string()]);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A minimal, valid GPX buffer: three trackpoints, the last two sharing
    /// a `<time>` so the importer drops one with a warning (L2-R7's
    /// duplicate/non-monotonic rule) — proves `import_file` plumbs
    /// `ImporterWarning`s into `ImportReport.import_warnings`, not just the
    /// isolated importer call.
    fn minimal_gpx_with_warning() -> Vec<u8> {
        r#"<gpx><trk><trkseg>
            <trkpt lat="1.0" lon="2.0"><time>2026-01-01T00:00:00Z</time></trkpt>
            <trkpt lat="1.1" lon="2.1"><time>2026-01-01T00:00:01Z</time></trkpt>
            <trkpt lat="1.2" lon="2.2"><time>2026-01-01T00:00:01Z</time></trkpt>
        </trkseg></trk></gpx>"#
            .as_bytes()
            .to_vec()
    }

    /// FIT CRC-16 — same table-driven algorithm `import::fit`'s own test
    /// module uses; duplicated here rather than reached into (Task 5's
    /// `fit.rs` is under review, out of this task's scope to touch or
    /// import test-only items from).
    fn fit_crc16(data: &[u8]) -> u16 {
        const TABLE: [u16; 16] = [
            0x0000, 0xCC01, 0xD801, 0x1400, 0xF001, 0x3C00, 0x2800, 0xE401, 0xA001, 0x6C00, 0x7800, 0xB401, 0x5000,
            0x9C01, 0x8801, 0x4400,
        ];
        let mut crc: u16 = 0;
        for &byte in data {
            let tmp = TABLE[(crc & 0xF) as usize];
            crc = (crc >> 4) & 0x0FFF;
            crc = crc ^ tmp ^ TABLE[(byte & 0xF) as usize];
            let tmp = TABLE[(crc & 0xF) as usize];
            crc = (crc >> 4) & 0x0FFF;
            crc = crc ^ tmp ^ TABLE[((byte >> 4) & 0xF) as usize];
        }
        crc
    }

    /// A minimal, valid `.fit` buffer: one `record` (global msg 20)
    /// definition with two fields (`timestamp`, `heart_rate`), and three
    /// data messages where the last two share a timestamp — the importer
    /// drops one with a duplicate-timestamp warning, same shape as
    /// `import::fit`'s own golden fixture, rebuilt minimally here for the
    /// same out-of-lane-scope reason as `fit_crc16` above.
    fn minimal_fit_with_warning() -> Vec<u8> {
        let mut body = Vec::new();
        body.push(0x40); // definition, local_type 0
        body.push(0x00); // reserved
        body.push(0x00); // architecture: little-endian
        body.extend_from_slice(&20u16.to_le_bytes()); // global_mesg_num = record
        body.push(2); // field count
        for &(num, size, base) in &[(253u8, 4u8, 0x86u8), (3, 1, 0x02)] {
            // timestamp: uint32, heart_rate: uint8
            body.push(num);
            body.push(size);
            body.push(base);
        }
        let t0: u32 = 1_000_000_000;
        for &(timestamp, hr) in &[(t0, 140u8), (t0 + 1, 142), (t0 + 1, 145)] {
            body.push(0x00); // data message, local_type 0
            body.extend_from_slice(&timestamp.to_le_bytes());
            body.push(hr);
        }

        let mut out = Vec::with_capacity(14 + body.len() + 2);
        out.push(14); // header size
        out.push(0x20); // protocol version 2.0
        out.extend_from_slice(&2100u16.to_le_bytes()); // profile version
        out.extend_from_slice(&(body.len() as u32).to_le_bytes()); // data size
        out.extend_from_slice(b".FIT");
        let header_crc = fit_crc16(&out[0..12]);
        out.extend_from_slice(&header_crc.to_le_bytes());
        out.extend_from_slice(&body);
        let file_crc = fit_crc16(&out);
        out.extend_from_slice(&file_crc.to_le_bytes());
        out
    }

    /// A minimal CSV buffer whose last two rows share `t_seconds` — the
    /// importer drops one with a duplicate/non-monotonic warning.
    fn minimal_csv_with_warning() -> Vec<u8> {
        b"t_seconds,ch1\n0,1.0\n1,2.0\n1,3.0\n".to_vec()
    }

    #[test]
    fn import_file_gpx_writes_parquet_and_session_json_with_warnings_and_time_channel() {
        // Arrange
        let root = temp_root();
        let bytes = minimal_gpx_with_warning();

        // Act
        let report = import_file(&root, "gpx", &bytes).unwrap();

        // Assert
        assert_eq!(report.outcome, ImportOutcome::Written);
        assert!(report.data_parquet.is_file());
        let sj_path = root.join("sessions").join(&report.session_id).join("session.json");
        assert!(sj_path.is_file());
        assert!(!report.import_warnings.is_empty());

        // `write_session_parquet` never persists synthesized `Time`/
        // `Distance` (C1 §2) — re-run the same synthesis the real reader
        // (`crates/idl1-bridge/src/session_source.rs::load_session`) does on every
        // read-back, proving Q2's fallback survives the parquet round trip.
        let mut session = read_session_parquet(&report.data_parquet).unwrap();
        idl_rs::session::synthesis::synthesize_base_channels(&mut session);
        assert!(session.channels.iter().any(|c| c.channel_id == "Time"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_file_gpx_fresh_session_writes_timestamp_source_matching_importer() {
        // Arrange
        let root = temp_root();
        let bytes = minimal_gpx_with_warning();

        // Act
        let report = import_file(&root, "gpx", &bytes).unwrap();

        // Assert — the GPX importer always assigns `SourceFile` (Task item 3).
        let sj_path = root.join("sessions").join(&report.session_id).join("session.json");
        let doc = read_session_json(&sj_path).unwrap();
        assert_eq!(doc.timestamp_source, Some(idl_rs::session::TimestampSource::SourceFile));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_file_fit_writes_parquet_and_session_json_with_warnings_and_time_channel() {
        // Arrange
        let root = temp_root();
        let bytes = minimal_fit_with_warning();

        // Act
        let report = import_file(&root, "fit", &bytes).unwrap();

        // Assert
        assert_eq!(report.outcome, ImportOutcome::Written);
        assert!(report.data_parquet.is_file());
        let sj_path = root.join("sessions").join(&report.session_id).join("session.json");
        assert!(sj_path.is_file());
        assert!(!report.import_warnings.is_empty());

        // `write_session_parquet` never persists synthesized `Time`/
        // `Distance` (C1 §2) — re-run the same synthesis the real reader
        // (`crates/idl1-bridge/src/session_source.rs::load_session`) does on every
        // read-back, proving Q2's fallback survives the parquet round trip.
        let mut session = read_session_parquet(&report.data_parquet).unwrap();
        idl_rs::session::synthesis::synthesize_base_channels(&mut session);
        assert!(session.channels.iter().any(|c| c.channel_id == "Time"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_file_csv_writes_parquet_and_session_json_with_warnings_and_time_channel() {
        // Arrange
        let root = temp_root();
        let bytes = minimal_csv_with_warning();

        // Act
        let report = import_file(&root, "csv", &bytes).unwrap();

        // Assert
        assert_eq!(report.outcome, ImportOutcome::Written);
        assert!(report.data_parquet.is_file());
        let sj_path = root.join("sessions").join(&report.session_id).join("session.json");
        assert!(sj_path.is_file());
        assert!(!report.import_warnings.is_empty());

        // `write_session_parquet` never persists synthesized `Time`/
        // `Distance` (C1 §2) — re-run the same synthesis the real reader
        // (`crates/idl1-bridge/src/session_source.rs::load_session`) does on every
        // read-back, proving Q2's fallback survives the parquet round trip.
        let mut session = read_session_parquet(&report.data_parquet).unwrap();
        idl_rs::session::synthesis::synthesize_base_channels(&mut session);
        assert!(session.channels.iter().any(|c| c.channel_id == "Time"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_file_unknown_extension_returns_unknown_extension_kind() {
        // Arrange
        let root = temp_root();

        // Act
        let err = import_file(&root, "xyz", b"whatever").unwrap_err();

        // Assert
        assert_eq!(err.kind, ImportErrorKind::UnknownExtension);

        let _ = std::fs::remove_dir_all(&root);
    }

    // --- lap-index-at-import fixtures ---------------------------------------
    //
    // A there-and-back-and-there GPS track: 3 legs of 100 one-second
    // trackpoints, lat sweeping 0.000→0.099→0.000→0.099 at a fixed longitude
    // — the same geometry `lap_index`'s own tests use (not reachable
    // from here: that module's fixtures live inside its own `#[cfg(test)]`),
    // duplicated minimally rather than reached into, same precedent as
    // `fit_crc16` above.

    /// `2026-01-01T00:MM:SSZ` for `offset_secs` since midnight (never wraps
    /// an hour for this fixture's < 300 s span).
    fn iso_time(offset_secs: i64) -> String {
        format!("2026-01-01T{:02}:{:02}:{:02}Z", offset_secs / 3600, (offset_secs % 3600) / 60, offset_secs % 60)
    }

    /// A GPX file crossing lat 0.05 four times over 400 s — enough for
    /// `circuit_track_fixture`'s start/finish gate to detect 3 laps, each
    /// from one crossing to the next.
    fn gpx_three_lap_bytes() -> Vec<u8> {
        let mut trkpts = String::new();
        for leg in 0..4i64 {
            let up = leg % 2 == 0;
            for i in 0..100i64 {
                let lat = if up { i as f64 * 0.001 } else { 0.099 - i as f64 * 0.001 };
                trkpts.push_str(&format!(
                    "<trkpt lat=\"{lat}\" lon=\"0.0005\"><time>{}</time></trkpt>\n",
                    iso_time(leg * 100 + i)
                ));
            }
        }
        format!("<gpx><trk><trkseg>\n{trkpts}</trkseg></trk></gpx>").into_bytes()
    }

    /// A circuit track whose reference polyline covers the same lat range as
    /// [`gpx_three_lap_bytes`], with a start/finish gate at lat 0.05.
    fn circuit_track_fixture(id: &str) -> Track {
        let polyline: Vec<GpsFix> =
            (0..=100).map(|i| GpsFix { timestamp_ms: i * 1000, lat: i as f64 * 0.001, lon: 0.0005 }).collect();
        Track {
            id: id.to_string(),
            name: "Loop".to_string(),
            venue: String::new(),
            timing: Some(LapTiming::Circuit { start_finish: Gate { lat1: 0.05, lon1: -0.001, lat2: 0.05, lon2: 0.001 }, out_lap_gate: None, in_lap_gate: None }),
            sector_gates: Vec::new(),
            neutral_zones: Vec::new(),
            reference_polyline: polyline,
            created_at_ms: 0,
            updated_at_ms: 1,
        }
    }

    #[test]
    fn import_file_gpx_with_matching_track_indexes_laps_into_session_json() {
        // Arrange
        let root = temp_root();
        write_track(&root, &circuit_track_fixture("loop-1")).unwrap();
        let bytes = gpx_three_lap_bytes();

        // Act
        let report = import_file(&root, "gpx", &bytes).unwrap();

        // Assert
        let lap_index = report.lap_index.as_ref().expect("lap_index should be Some on a successful step");
        assert!(report.lap_index_warning.is_none());
        assert_eq!(lap_index.visits_indexed, 1);
        assert_eq!(lap_index.laps_indexed, 3);
        let doc = read_session_json(&root.join("sessions").join(&report.session_id).join("session.json")).unwrap();
        assert_eq!(doc.laps.len(), 3);
        assert_eq!(doc.track_visits.len(), 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_file_gpx_with_no_tracks_dir_is_honest_empty_lap_index() {
        // Arrange — no `tracks/` at all.
        let root = temp_root();
        let bytes = minimal_gpx_with_warning();

        // Act
        let report = import_file(&root, "gpx", &bytes).unwrap();

        // Assert
        let lap_index = report.lap_index.as_ref().unwrap();
        assert_eq!(lap_index.laps_indexed, 0);
        assert!(lap_index.warnings.is_empty());
        let doc = read_session_json(&root.join("sessions").join(&report.session_id).join("session.json")).unwrap();
        assert!(doc.laps.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_file_gpx_reimport_same_bytes_skips_lap_index_and_leaves_session_json_untouched() {
        // Arrange
        let root = temp_root();
        write_track(&root, &circuit_track_fixture("loop-1")).unwrap();
        let bytes = gpx_three_lap_bytes();
        let first = import_file(&root, "gpx", &bytes).unwrap();
        let sj_path = root.join("sessions").join(&first.session_id).join("session.json");
        let bytes_before = std::fs::read(&sj_path).unwrap();

        // Act — the `Skip` plan (same bytes, same build).
        let second = import_file(&root, "gpx", &bytes).unwrap();

        // Assert
        assert_eq!(second.outcome, ImportOutcome::Skipped);
        assert!(second.lap_index.as_ref().unwrap().skipped_up_to_date);
        assert_eq!(std::fs::read(&sj_path).unwrap(), bytes_before);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_file_gpx_with_malformed_track_artifact_still_indexes_readable_tracks_and_warns() {
        // Arrange — one valid `.idl0t`, one that isn't JSON.
        let root = temp_root();
        write_track(&root, &circuit_track_fixture("loop-1")).unwrap();
        std::fs::write(root.join("tracks").join("bad.idl0t"), b"not json").unwrap();
        let bytes = gpx_three_lap_bytes();

        // Act
        let report = import_file(&root, "gpx", &bytes).unwrap();

        // Assert
        let lap_index = report.lap_index.as_ref().unwrap();
        assert_eq!(lap_index.laps_indexed, 3);
        assert!(lap_index.warnings.iter().any(|w| w.contains("bad.idl0t")));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_file_gpx_regenerate_plan_still_reindexes_laps() {
        // Arrange — a stale `data.parquet` (older importer_version) already
        // exists for this exact blob, so the next import takes the
        // `Regenerate` plan.
        let root = temp_root();
        write_track(&root, &circuit_track_fixture("loop-1")).unwrap();
        let bytes = gpx_three_lap_bytes();
        let importer = idl_rs::import::importer_for_extension("gpx").unwrap();
        let blob_sha256 = idl_rs::store::atomic::sha256_hex(&bytes);
        let mut outcome = importer.import(&bytes, &blob_sha256).unwrap();
        idl_rs::session::synthesis::synthesize_base_channels(&mut outcome.session);
        let written_blob = blob::write_blob(&root, &bytes).unwrap();
        outcome.session.blob_sha256 = written_blob;
        write_session_parquet(&root, &outcome.session, "0.0.1").unwrap();

        // Act
        let report = import_file(&root, "gpx", &bytes).unwrap();

        // Assert
        assert_eq!(report.outcome, ImportOutcome::Regenerated);
        let lap_index = report.lap_index.as_ref().unwrap();
        assert!(!lap_index.skipped_up_to_date);
        assert_eq!(lap_index.laps_indexed, 3);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_file_malformed_gpx_leaves_no_orphan_blob() {
        // Arrange — non-UTF-8 bytes for a "gpx" extension, mirroring
        // `import_idl0`'s own "bad magic bytes leaves nothing in the CAS"
        // ordering test for the non-.idl0 path.
        let root = temp_root();
        let bytes: Vec<u8> = vec![0xFF, 0xFE, 0xFD];
        let would_be_digest = idl_rs::store::atomic::sha256_hex(&bytes);

        // Act
        let result = import_file(&root, "gpx", &bytes);

        // Assert
        assert!(matches!(result, Err(ImportError { kind: ImportErrorKind::ImportNotUtf8, .. })));
        assert!(!crate::blob::blob_exists(&root, &would_be_digest));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_file_into_a_root_with_an_existing_catalog_indexes_laps_without_a_rebuild() {
        // Arrange — a catalog already exists (built on the empty tree,
        // before this session's blob ever existed) so `finish_import`'s
        // `index_session` call must insert this session's own `blobs` row
        // itself (ruling R84) rather than rely on a prior `rebuild_catalog`
        // scan of the CAS.
        let root = temp_root();
        crate::catalog::rebuild_catalog(&root).unwrap();
        write_track(&root, &circuit_track_fixture("loop-1")).unwrap();
        let bytes = gpx_three_lap_bytes();

        // Act
        let report = import_file(&root, "gpx", &bytes).unwrap();

        // Assert — no error/warning recording a failed catalog update, and
        // the laps are queryable immediately, with no intervening
        // `rebuild_catalog` call.
        assert!(report.catalog_index_warning.is_none());
        let laps = crate::catalog_read::list_laps(&root, &report.session_id).unwrap();
        assert_eq!(laps.len(), 3);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_file_into_a_root_with_no_catalog_succeeds_and_creates_none() {
        // Arrange — no `catalog.sqlite` at all under `root`.
        let root = temp_root();
        let bytes = minimal_gpx_with_warning();

        // Act
        let report = import_file(&root, "gpx", &bytes).unwrap();

        // Assert — this pipeline never creates a catalog as a side effect.
        assert!(report.catalog_index_warning.is_none());
        assert!(!root.join("catalog.sqlite").is_file());

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Imports `synthetic_idl0_bytes()` into a fresh root and fills every
    /// human-owned `session.json` field a rebuild must survive, including a
    /// user-supplied start (C1 §6, ruling R194). Returns `(root, session_id)`.
    fn imported_session_with_human_fields() -> (PathBuf, String) {
        let root = temp_root();
        let report = import_idl0(&root, &synthetic_idl0_bytes()).unwrap();
        let session_id = report.session_id.clone();

        let json_path = root.join("sessions").join(&session_id).join("session.json");
        let based_on = idl_rs::store::atomic::sha256_hex(&std::fs::read(&json_path).unwrap());
        let mut doc = read_session_json(&json_path).unwrap();
        doc.venue_name = "Cadwell Park".to_string();
        doc.long_comment = "front too soft on the mountain".to_string();
        doc.tag = "wet".to_string();
        doc.timestamp_utc_ms = Some(1_700_000_000_000);
        doc.timestamp_source = Some(idl_rs::session::TimestampSource::User);
        write_session_json(&root, &session_id, &doc, Some(&based_on)).unwrap();

        (root, session_id)
    }

    #[test]
    fn reimport_session_a_session_with_human_fields_rebuilds_and_keeps_every_one_of_them() {
        // Arrange
        let (root, session_id) = imported_session_with_human_fields();

        // Act
        let report = reimport_session(&root, &session_id).unwrap();

        // Assert — the parquet was replaced, no new `session.json` written,
        // and every human-owned field (a user start included) is untouched.
        assert_eq!(report.outcome, ImportOutcome::Regenerated);
        assert!(!report.session_json_created);
        assert!(report.data_parquet.is_file());
        let doc = read_session_json(&root.join("sessions").join(&session_id).join("session.json")).unwrap();
        assert_eq!(doc.venue_name, "Cadwell Park");
        assert_eq!(doc.long_comment, "front too soft on the mountain");
        assert_eq!(doc.tag, "wet");
        assert_eq!(doc.timestamp_utc_ms, Some(1_700_000_000_000));
        assert_eq!(doc.timestamp_source, Some(idl_rs::session::TimestampSource::User));

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Imports `gpx_three_lap_bytes()` against a matching track, so the
    /// session has three real laps, then fills every user field
    /// ([`super::user_fields_fixture::fill_every_user_field`]) and marks the
    /// lap index stale. Returns `(root, session_id, the document as saved)`.
    fn imported_gpx_with_every_user_field() -> (PathBuf, String, idl_rs::store::session_json::SessionJson) {
        let root = temp_root();
        write_track(&root, &circuit_track_fixture("loop-1")).unwrap();
        let report = import_file(&root, "gpx", &gpx_three_lap_bytes()).unwrap();
        let session_id = report.session_id.clone();
        let json_path = root.join("sessions").join(&session_id).join("session.json");
        let based_on = idl_rs::store::atomic::sha256_hex(&std::fs::read(&json_path).unwrap());
        let mut doc = read_session_json(&json_path).unwrap();
        let laps: Vec<u32> = doc.laps.iter().map(|l| l.lap_number).collect();
        assert_eq!(laps.len(), 3);
        super::user_fields_fixture::fill_every_user_field(&mut doc, [laps[0], laps[1], laps[2]]);
        write_session_json(&root, &session_id, &doc, Some(&based_on)).unwrap();

        (root, session_id, doc)
    }

    #[test]
    fn reimport_session_every_user_field_survives_the_rebuild_and_the_lap_reindex() {
        // Arrange
        let (root, session_id, saved) = imported_gpx_with_every_user_field();

        // Act
        let report = reimport_session(&root, &session_id).unwrap();

        // Assert — the rebuild re-indexed laps (so it rewrote
        // `session.json`), and every user field came through it.
        assert_eq!(report.outcome, ImportOutcome::Regenerated);
        let lap_index = report.lap_index.as_ref().unwrap();
        assert!(!lap_index.skipped_up_to_date);
        assert!(lap_index.flags_cleared.is_empty());
        let doc = read_session_json(&root.join("sessions").join(&session_id).join("session.json")).unwrap();
        assert_eq!(doc.laps.len(), 3);
        assert_eq!(super::user_fields_fixture::user_fields(&doc), super::user_fields_fixture::user_fields(&saved));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_file_the_same_bytes_again_keeps_every_user_field_through_the_lap_reindex() {
        // Arrange
        let (root, session_id, saved) = imported_gpx_with_every_user_field();

        // Act — the `Skip` plan for `data.parquet`, but a stale lap index.
        let report = import_file(&root, "gpx", &gpx_three_lap_bytes()).unwrap();

        // Assert
        assert_eq!(report.outcome, ImportOutcome::Skipped);
        assert!(!report.session_json_created);
        assert!(!report.lap_index.as_ref().unwrap().skipped_up_to_date);
        let doc = read_session_json(&root.join("sessions").join(&session_id).join("session.json")).unwrap();
        assert_eq!(super::user_fields_fixture::user_fields(&doc), super::user_fields_fixture::user_fields(&saved));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_file_after_an_importer_version_change_keeps_every_user_field() {
        // Arrange — the session's `data.parquet` rewritten as an older
        // importer's, so the next import of the same bytes regenerates it.
        let (root, session_id, saved) = imported_gpx_with_every_user_field();
        let bytes = gpx_three_lap_bytes();
        let importer = idl_rs::import::importer_for_extension("gpx").unwrap();
        let blob_sha256 = idl_rs::store::atomic::sha256_hex(&bytes);
        let mut outcome = importer.import(&bytes, &blob_sha256).unwrap();
        idl_rs::session::synthesis::synthesize_base_channels(&mut outcome.session);
        outcome.session.blob_sha256 = blob_sha256;
        std::fs::remove_file(root.join("sessions").join(&session_id).join("data.parquet")).unwrap();
        write_session_parquet(&root, &outcome.session, "0.0.1").unwrap();

        // Act
        let report = import_file(&root, "gpx", &bytes).unwrap();

        // Assert
        assert_eq!(report.outcome, ImportOutcome::Regenerated);
        assert!(!report.session_json_created);
        assert!(!report.lap_index.as_ref().unwrap().skipped_up_to_date);
        let doc = read_session_json(&root.join("sessions").join(&session_id).join("session.json")).unwrap();
        assert_eq!(super::user_fields_fixture::user_fields(&doc), super::user_fields_fixture::user_fields(&saved));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn reimport_session_a_session_with_derived_files_drops_the_derived_directory() {
        // Arrange
        let (root, session_id) = imported_session_with_human_fields();
        let output = DerivedOutput {
            channel_id: "Roll (deg)".to_string(),
            t_us: vec![0, 1_250],
            values: vec![0.0, 1.0],
            nominal_rate_hz: 800.0,
            unit: "deg".to_string(),
        };
        write_derived_parquet(&root, &session_id, "attitude", &[], &serde_json::json!({}), &[output], 0).unwrap();
        let derived_dir = root.join("sessions").join(&session_id).join("derived");
        assert!(derived_dir.is_dir());

        // Act
        let report = reimport_session(&root, &session_id).unwrap();

        // Assert — the new `data.parquet` invalidates every derived file's
        // input hashes, so the whole directory goes.
        assert!(report.derived_warning.is_none());
        assert!(!derived_dir.exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn reimport_session_whose_blob_is_missing_fails_and_leaves_the_old_parquet_intact() {
        // Arrange — remove the CAS blob the rebuild would read, so step 3
        // fails while the old `data.parquet` is still the only copy.
        let (root, session_id) = imported_session_with_human_fields();
        let parquet_path = root.join("sessions").join(&session_id).join("data.parquet");
        let before = std::fs::read(&parquet_path).unwrap();
        let meta = read_session_metadata(&parquet_path).unwrap();
        std::fs::remove_file(blob_path(&root, &meta.blob_sha256)).unwrap();

        // Act
        let result = reimport_session(&root, &session_id);

        // Assert
        assert!(result.is_err());
        assert_eq!(std::fs::read(&parquet_path).unwrap(), before);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn reimport_session_no_data_parquet_finds_the_blob_by_its_header_and_keeps_the_user_fields() {
        // Arrange — an import that never finished: session.json and blob, no data.parquet.
        let (root, session_id) = imported_session_with_human_fields();
        let parquet_path = root.join("sessions").join(&session_id).join("data.parquet");
        std::fs::remove_file(&parquet_path).unwrap();

        // Act
        let report = reimport_session(&root, &session_id).unwrap();

        // Assert
        assert_eq!(report.session_id, session_id);
        assert!(parquet_path.is_file());
        assert!(!report.session_json_created);
        let doc = read_session_json(&root.join("sessions").join(&session_id).join("session.json")).unwrap();
        assert_eq!(doc.venue_name, "Cadwell Park");
        assert_eq!(doc.long_comment, "front too soft on the mountain");
        assert_eq!(doc.timestamp_source, Some(idl_rs::session::TimestampSource::User));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn reimport_session_no_data_parquet_and_no_blob_names_it_is_an_io_error_saying_so() {
        // Arrange — the blob is gone too.
        let (root, session_id) = imported_session_with_human_fields();
        let parquet_path = root.join("sessions").join(&session_id).join("data.parquet");
        let meta = read_session_metadata(&parquet_path).unwrap();
        std::fs::remove_file(&parquet_path).unwrap();
        std::fs::remove_file(blob_path(&root, &meta.blob_sha256)).unwrap();

        // Act
        let result = reimport_session(&root, &session_id);

        // Assert
        let Err(err) = result else { panic!("expected an error") };
        assert_eq!(err.kind, ImportErrorKind::Io);
        assert!(err.message.contains("no logger blob"), "{}", err.message);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn reimport_session_an_unknown_session_id_is_an_io_error() {
        // Arrange — nothing under `sessions/nope/`.
        let root = temp_root();

        // Act
        let result = reimport_session(&root, "nope");

        // Assert
        assert!(matches!(result, Err(ImportError { kind: ImportErrorKind::Io, .. })));

        let _ = std::fs::remove_dir_all(&root);
    }

    /// `seconds` of IMU0 at 480 Hz drained every 20 ms with a timestamp word
    /// every 32 samples, as the logger writes it, plus 5 Hz GPS.
    fn long_idl1(seconds: usize) -> Vec<u8> {
        let mut b = idl_rs::parse::idl1::test_builder::Builder::new();
        b.imu_axes(0, 480);
        let tick_us = 21.75_f64;
        let period_us = 1e6 / 480.0;
        let total = seconds * 480;
        let mut k = 0usize;
        let mut read_us = 20_000i64;
        while k < total {
            let mut samples = Vec::new();
            let mut ts = Vec::new();
            while k < total && (k as f64 * period_us) < read_us as f64 {
                if k % 32 == 0 {
                    ts.push((samples.len() as u16, 0, ((k as f64 * period_us) / tick_us).round() as u32));
                }
                samples.push([(k % 1000) as i16; 6]);
                k += 1;
            }
            b.imu_block(0, 0, read_us + 300, (read_us as f64 / tick_us).round() as u32, &samples, &[], &ts);
            if read_us % 200_000 == 0 {
                b.gps_fix(1_760_000_000_000 + read_us / 1000, read_us, 90);
            }
            read_us += 20_000;
        }
        b.end();
        b.build()
    }

    #[test]
    #[ignore = "memory probe: run by name with --ignored --nocapture"]
    fn import_memory_probe() {
        let bytes = long_idl1(600);
        let samples = 600 * 480;

        let (_, parse_peak) = idl_rs::counting_alloc::peak_of(|| idl_rs::parse::parse(&bytes).unwrap());
        let root = temp_root();
        let (_, import_peak) = idl_rs::counting_alloc::peak_of(|| import_idl0(&root, &bytes).unwrap());

        println!(
            "file {} B, {} samples ({:.1} B/sample); parse peak {} B ({:.1}x file, {:.0} B/sample); import peak {} B ({:.1}x file, {:.0} B/sample)",
            bytes.len(),
            samples,
            bytes.len() as f64 / samples as f64,
            parse_peak,
            parse_peak as f64 / bytes.len() as f64,
            parse_peak as f64 / samples as f64,
            import_peak,
            import_peak as f64 / bytes.len() as f64,
            import_peak as f64 / samples as f64,
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    #[ignore = "memory probe on a real log: IDL_PROBE_FILE=<path>, run by name with --ignored --nocapture"]
    fn import_memory_probe_file() {
        let path = std::env::var("IDL_PROBE_FILE").expect("IDL_PROBE_FILE names the log to import");
        let bytes = std::fs::read(&path).unwrap();
        let (parsed, parse_peak) = idl_rs::counting_alloc::peak_of(|| idl_rs::parse::parse(&bytes));
        match &parsed {
            Ok(r) => {
                println!("parse ok");
                for w in &r.import_warnings {
                    println!("warning: {:?} {}", w.kind, w.message);
                }
            }
            Err(e) => println!("parse error: {e:?}"),
        }
        drop(parsed);
        let root = temp_root();
        let (imported, import_peak) = idl_rs::counting_alloc::peak_of(|| import_idl0(&root, &bytes).map(|_| ()));
        println!("import: {imported:?}");
        println!(
            "file {} B; parse peak {} B ({:.1}x file); import peak {} B ({:.1}x file)",
            bytes.len(),
            parse_peak,
            parse_peak as f64 / bytes.len() as f64,
            import_peak,
            import_peak as f64 / bytes.len() as f64,
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
