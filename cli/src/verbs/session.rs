//! The `session` verbs (ruling R229): `list`, `show`, `laps`, `set-start`,
//! `set-meta`, `import`, `synth` (ruling R187) and `calibrate` (ruling
//! "M6.3 brief").
//!
//! Every function here is a wrapper: read the arguments the table declared,
//! make one `idl_rs` call, project the result into the two renderings
//! [`VerbOutput`] carries. The filtering and the metadata patch live in
//! `idl_library::session_ops`, not here (R230: no CLI-only logic).

use std::collections::BTreeMap;

use clap::ArgMatches;
use serde_json::{json, Value};

use idl_library::session_ops::{
    filter_sessions, set_session_bikes, set_session_meta, visited_track, BikeOutcome, SessionFilter, SessionMetaPatch,
};
use idl_library::catalog_read::{
    get_session, get_track, list_laps, list_sessions, ChannelSummary, LapDetail, SessionDetail, SessionSummary,
};
use idl_library::estimated::derived_channel_infos;
use idl_library::import::{import_file_path, import_idl0_path};
use idl_rs::store::session_json::{set_session_start, SessionJson};
use idl_rs::calibration::json::CalibrationJson;
use idl_rs::calibration::rigid;
use idl_rs::commands::calibration_ops::{calibration_input_from_session_with, truth_errors, CalibrationSelection};
use idl_rs::laps::LapKind;
use idl_rs::parse::parse;
use idl_rs::synth::{generate, Protocol, SynthConfig, Truth};

use crate::envelope::{CliError, ErrorKind};
use crate::verbs::{integer, opt_integer, opt_path, opt_text, path, text, Ctx, VerbOutput};

impl From<idl_library::physics::PhysicsError> for CliError {
    fn from(e: idl_library::physics::PhysicsError) -> Self {
        use idl_library::physics::PhysicsErrorKind as K;
        let kind = match e.kind {
            K::NotFound => ErrorKind::NotFound,
            K::NotCalibrated | K::Unusable => ErrorKind::InvalidInput,
            K::Solve | K::Cancelled => ErrorKind::Eval,
            K::Io => ErrorKind::Io,
        };
        CliError::new(kind, e.message)
    }
}

/// `key=value` pairs, comma-separated: numbers as numbers, anything else as text.
fn parse_params(t: &str) -> Result<idl_rs::calibration::params::Params, CliError> {
    t.split(',')
        .filter(|kv| !kv.trim().is_empty())
        .map(|kv| {
            let (k, v) = kv.split_once('=').ok_or_else(|| CliError::usage(format!("--params: `{kv}` is not key=value")))?;
            let v = v.trim();
            Ok((k.trim().to_string(), v.parse::<f64>().map_or_else(|_| json!(v), |x| json!(x))))
        })
        .collect()
}

/// `session estimate-physics` — the physics estimator over one session
/// (`idl_library::physics::estimate_physics`).
pub fn estimate_physics(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let root = ctx.data_dir()?;
    let id = text(m, "id")?;
    let mm = |name: &str| opt_integer(m, name).map(|v| v as f64 / 1000.0);
    let opts = idl_library::physics::PhysicsOptions {
        refit: crate::verbs::switch(m, "refit"),
        front_travel_m: mm("front-travel-mm"),
        rear_travel_m: mm("rear-travel-mm"),
        threads: opt_integer(m, "threads").map(|t| t.max(1) as usize),
        dry_run: ctx.dry_run,
        span_ms: match (opt_integer(m, "from-ms"), opt_integer(m, "to-ms")) {
            (Some(a), Some(b)) if b > a => Some((a, b)),
            (None, None) => None,
            _ => return Err(CliError::usage("--from-ms and --to-ms go together, with --to-ms after --from-ms".to_string())),
        },
        fit_whole_session: false,
        nav: crate::verbs::switch(m, "nav"),
        forces: crate::verbs::switch(m, "forces"),
        param_overrides: match opt_text(m, "params") {
            Some(t) => parse_params(&t)?,
            None => Default::default(),
        },
    };
    let r = idl_library::physics::estimate_physics(root, &id, &opts)?;
    let t = |s: &idl_library::physics::TravelSummary| {
        json!({ "p01_mm": s.p01, "median_mm": s.median, "p99_mm": s.p99, "airborne_median_mm": s.airborne_median })
    };
    let fit = r.new_fit.as_ref().map_or("the calibration's geometry".to_string(), |f| {
        format!("a new geometry fit ({} iterations{})", f.iterations, if f.converged { "" } else { ", not converged" })
    });
    let line = |name: &str, s: &idl_library::physics::TravelSummary| {
        format!("  {name} travel mm: 1% {:.0}  median {:.0}  99% {:.0};  airborne median {:.0}", s.p01, s.median, s.p99, s.airborne_median)
    };
    let text = [
        format!("{id}: {:.0} s of riding solved in {} windows ({} failed) with {fit}, {:.0} s", r.solved_s, r.windows.0, r.windows.1, r.seconds),
        line("front", &r.travel[0]),
        line("rear", &r.travel[1]),
        match &r.force_par {
            Some(p) => format!("  force parameters (factor on the nominal; the camera's mount, rad, and gyro bias, rad/s, as values): {}", p.iter().enumerate().map(|(i, (n, x))| format!("{n} {:.2}", idl_rs::estimate::physics::forces::par_display(i, *x))).collect::<Vec<_>>().join(", ")),
            None => String::new(),
        },
        r.force_summary.iter().map(|(n, s)| format!("  {n}: 1% {:.0}  median {:.0}  99% {:.0}", s.p01, s.median, s.p99)).collect::<Vec<_>>().join("\n"),
        match &r.output {
            Some(p) => format!("  wrote {}", p.display()),
            None => "  dry run: nothing written".to_string(),
        },
    ]
    .into_iter()
    .filter(|l| !l.is_empty())
    .collect::<Vec<_>>()
    .join("\n");
    Ok(VerbOutput::new(
        text,
        json!({
            "session_id": r.session_id,
            "bike_id": r.bike_id,
            "calibration_id": r.calibration_id,
            "new_fit": r.new_fit,
            "geometry": r.geometry,
            "windows": r.windows.0,
            "windows_failed": r.windows.1,
            "solved_s": r.solved_s,
            "front_travel": t(&r.travel[0]),
            "rear_travel": t(&r.travel[1]),
            "output": r.output,
            "force_parameters": r.force_par.as_ref().map(|p| p.iter().map(|(n, x)| json!({ "name": n, "log_multiplier": x })).collect::<Vec<_>>()),
            "seconds": r.seconds,
        }),
    ))
}

/// `session list` — every catalogued session the filters keep.
pub fn list(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let root = ctx.data_dir()?;
    let filter = SessionFilter {
        venue: opt_text(m, "venue"),
        tag: opt_text(m, "tag"),
        since_utc_ms: opt_integer(m, "since"),
        until_utc_ms: opt_integer(m, "until"),
    };

    let all = list_sessions(root)?;
    let mut rows = filter_sessions(&all, &filter);

    // `--track` is the one filter a catalog row cannot answer: track visits
    // live in `session.json`, so it costs one file read per surviving row
    // and is therefore applied last, over the already-narrowed set.
    if let Some(track_id) = opt_text(m, "track") {
        let mut kept = Vec::with_capacity(rows.len());
        for row in rows {
            let detail = get_session(root, &row.session_id)?;
            if visited_track(&detail, &track_id) {
                kept.push(row);
            }
        }
        rows = kept;
    }

    let text = rows
        .iter()
        .map(session_line)
        .chain(std::iter::once(format!("({} session(s))", rows.len())))
        .collect::<Vec<_>>()
        .join("\n");

    Ok(VerbOutput::new(
        text,
        json!({ "sessions": rows.iter().map(summary_json).collect::<Vec<_>>() }),
    ))
}

/// `session show` — one session's metadata, channels and laps.
pub fn show(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let root = ctx.data_dir()?;
    let id = text(m, "id")?;

    let mut detail = get_session(root, &id)?;
    // The physics solver's outputs and a linked video's motion are channels a
    // workbook can name, but live in derived files the catalog does not list
    // (the app's `get_session` adds them the same way).
    for c in derived_channel_infos(root, &detail.session_id) {
        if detail.channels.iter().all(|existing| existing.channel_id != c.name) {
            detail.channels.push(ChannelSummary {
                channel_id: c.name,
                nominal_rate_hz: c.nominal_rate_hz,
                unit: c.unit,
                source_kind: c.derived_kind,
                channel_kind: "fixed-rate".to_string(),
                sample_count: c.sample_count,
            });
        }
    }
    let laps = lap_rows(root, &detail)?;

    let mut lines = vec![
        format!("session_id     {}", detail.session_id),
        format!("start_utc_ms   {}", detail.timestamp_utc_ms),
        format!("source_format  {}", detail.source_format),
        format!("rider          {}", detail.rider),
        format!("bike           {}", detail.bike),
        format!("bike_id        {}", dash_if_empty(&detail.bike_id)),
        format!("venue          {}", detail.venue_name),
        format!("event          {} {}", detail.event_name, detail.event_session),
        format!("tag            {}", detail.tag),
        format!("channels       {}", detail.channels.len()),
        format!("laps           {}", detail.laps.len()),
        format!("track_visits   {}", detail.track_visits.len()),
    ];
    if !detail.long_comment.is_empty() {
        lines.push(format!("notes          {}", detail.long_comment));
    }
    lines.extend(laps.iter().map(LapRow::line));
    if let Some(log) = &detail.bike_log {
        lines.push("setup sheet at the start:".to_string());
        lines.extend(log.setup_sheet.values.iter().map(|(k, v)| format!("  {k} = {v}")));
    }

    Ok(VerbOutput::new(lines.join("\n"), detail_json(&detail, &laps)))
}

/// `session laps` — the indexed lap table.
pub fn laps(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let root = ctx.data_dir()?;
    let id = text(m, "id")?;

    let detail = get_session(root, &id)?;
    let laps = lap_rows(root, &detail)?;

    let text = laps
        .iter()
        .map(LapRow::line)
        .chain(std::iter::once(format!("({} lap(s))", laps.len())))
        .collect::<Vec<_>>()
        .join("\n");

    Ok(VerbOutput::new(
        text,
        json!({ "session_id": id, "laps": laps.iter().map(LapRow::json).collect::<Vec<_>>() }),
    ))
}

/// One lap as `session laps` and `session show` print it: the catalogued lap
/// with the track it was ridden on and when it happened, so a reader can tell
/// which laps are the same trail and can date a setup change to a lap.
struct LapRow {
    /// 1-based lap number.
    lap_number: i32,
    /// Lap time, ms, neutral zones already subtracted.
    lap_time_ms: i64,
    /// `None` when the lap is not inside any track visit.
    track_id: Option<String>,
    /// The track's name; `None` with no track, or when its file is missing.
    track_name: Option<String>,
    /// The lap in `session.json`; `None` when the catalog is ahead of it.
    detail: Option<LapDetail>,
    /// The rider ignored this lap (left out of the fastest lap and averages).
    ignored: bool,
}

impl LapRow {
    fn line(&self) -> String {
        let mut line = format!("lap {:>3}  {:>9} ms", self.lap_number, self.lap_time_ms);
        if let Some(track) = self.track_name.as_ref().or(self.track_id.as_ref()) {
            line.push_str(&format!("  {track}"));
        }
        match self.detail.as_ref().map(|d| d.kind) {
            Some(LapKind::Out) => line.push_str("  (out lap)"),
            Some(LapKind::In) => line.push_str("  (in lap)"),
            _ => {}
        }
        if self.ignored {
            line.push_str("  (ignored)");
        }
        line
    }

    fn json(&self) -> Value {
        let d = self.detail.as_ref();
        json!({
            "lap_number": self.lap_number,
            "lap_time_ms": self.lap_time_ms,
            "track_id": self.track_id,
            "track_name": self.track_name,
            "kind": d.map(|d| d.kind),
            "ignored": self.ignored,
            "start_timestamp_ms": d.map(|d| d.start_timestamp_ms),
            "end_timestamp_ms": d.map(|d| d.end_timestamp_ms),
            "start_time_secs": d.map(|d| d.start_time_secs),
            "end_time_secs": d.map(|d| d.end_time_secs),
        })
    }
}

/// `detail`'s laps, each with its track (the catalog's own lap-to-track
/// match) and its place in time.
fn lap_rows(root: &std::path::Path, detail: &SessionDetail) -> Result<Vec<LapRow>, CliError> {
    let mut names: BTreeMap<String, Option<String>> = BTreeMap::new();
    Ok(list_laps(root, &detail.session_id)?
        .into_iter()
        .map(|lap| LapRow {
            track_name: lap.track_id.as_ref().and_then(|id| {
                names.entry(id.clone()).or_insert_with(|| get_track(root, id).ok().map(|t| t.name)).clone()
            }),
            track_id: lap.track_id,
            detail: detail.laps.iter().find(|d| i64::from(d.lap_number) == i64::from(lap.lap_number)).cloned(),
            ignored: detail.ignored_lap_numbers.iter().any(|n| i64::from(*n) == i64::from(lap.lap_number)),
            lap_number: lap.lap_number,
            lap_time_ms: lap.lap_time_ms,
        })
        .collect())
}

/// `session set-start` — set the recording start time by hand.
pub fn set_start(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let root = ctx.data_dir()?;
    let id = text(m, "id")?;
    let utc_ms = integer(m, "utc-ms")?;

    if ctx.dry_run {
        // Nothing is written, but the argument is still validated here so a
        // dry run reports the same rejection the real run would.
        if utc_ms <= 0 {
            return Err(CliError::usage(format!("utc-ms must be > 0, got {utc_ms}")));
        }
        return Ok(VerbOutput::new(
            format!("would set {id}'s start to {utc_ms}"),
            json!({ "session_id": id, "timestamp_utc_ms": utc_ms, "written": false }),
        ));
    }

    let doc = set_session_start(root, &id, utc_ms)?;

    Ok(VerbOutput::new(
        format!("set {id}'s start to {utc_ms}"),
        json!({ "session_id": id, "written": true, "session": session_json(&doc) }),
    ))
}

/// `session set-meta` — set the descriptive metadata fields.
pub fn set_meta(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let root = ctx.data_dir()?;
    let id = text(m, "id")?;
    let patch = SessionMetaPatch {
        venue_name: opt_text(m, "venue"),
        rider: opt_text(m, "rider"),
        bike: opt_text(m, "bike"),
        event_name: opt_text(m, "event"),
        event_session: opt_text(m, "event-session"),
        long_comment: opt_text(m, "notes"),
        tag: opt_text(m, "tag"),
        ignore_laps: lap_numbers(m, "ignore-lap")?,
        unignore_laps: lap_numbers(m, "unignore-lap")?,
    };

    let bike_id = opt_text(m, "bike-id");
    let only_bike = bike_id.is_some()
        && [&patch.venue_name, &patch.rider, &patch.bike, &patch.event_name, &patch.event_session, &patch.long_comment, &patch.tag].iter().all(|f| f.is_none())
        && patch.ignore_laps.is_empty()
        && patch.unignore_laps.is_empty();
    let (mut doc, mut changed, mut written) = if only_bike {
        let p = root.join("sessions").join(&id).join("session.json");
        let raw = std::fs::read(&p).map_err(|e| CliError::new(ErrorKind::NotFound, format!("session {id}: reading {}: {e}", p.display())))?;
        let doc = idl_rs::store::session_json::parse_session_json(&raw).map_err(|e| CliError::new(ErrorKind::Io, format!("session {id}: {}", e.message)))?;
        (doc, Vec::new(), false)
    } else {
        let report = set_session_meta(root, &id, &patch, ctx.dry_run)?;
        (report.doc, report.changed.iter().map(|s| s.to_string()).collect::<Vec<String>>(), !report.unchanged)
    };

    // the bike link goes through the bike log, as the app's ride form does: the ride's window
    // decides which log entries it took
    if let Some(bike_id) = bike_id {
        // an unknown bike is an error, in a dry run too
        idl_library::bikelog::read_bike_file(root, &bike_id)?;
        if doc.bike_id != bike_id {
            changed.push("bike_id".to_string());
            if !ctx.dry_run {
                let summary = list_sessions(root)?
                    .into_iter()
                    .find(|s| s.session_id == id)
                    .ok_or_else(|| CliError::new(ErrorKind::NotFound, format!("session {id} is not in the catalog (run `catalog rebuild`)")))?;
                let start_ms = summary.timestamp_utc_ms;
                let end_ms = start_ms + summary.duration_ms.unwrap_or(0);
                doc = idl_library::bikelog::attach_session(root, &id, &bike_id, start_ms, end_ms)?;
                written = true;
            }
        }
    }

    let text = match (changed.is_empty(), ctx.dry_run) {
        (true, _) => format!("{id}: already set, nothing written"),
        (false, true) => format!("would set {id}'s {}", changed.join(", ")),
        (false, false) => format!("set {id}'s {}", changed.join(", ")),
    };

    Ok(VerbOutput::new(
        text,
        json!({
            "session_id": id,
            "changed": changed,
            "written": written,
            "session": session_json(&doc),
        }),
    ))
}

/// `session set-bikes` — the bike of many sessions, from a file.
pub fn set_bikes(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let root = ctx.data_dir()?;
    let file = opt_path(m, "from").ok_or_else(|| CliError::usage("missing --from: a JSON file of session ids and their bike ids"))?;
    let bytes = std::fs::read(&file).map_err(|e| CliError::io(format!("reading {}: {e}", file.display())))?;
    let bikes: BTreeMap<String, String> = serde_json::from_slice(&bytes)
        .map_err(|e| CliError::new(ErrorKind::InvalidInput, format!("{} is not {{\"<session id>\": \"<bike id>\", ...}}: {e}", file.display())))?;
    let rows = set_session_bikes(root, &bikes, crate::verbs::switch(m, "replace"), ctx.dry_run)?;

    let count = |f: fn(&BikeOutcome) -> bool| rows.iter().filter(|r| f(&r.outcome)).count();
    let set = count(|o| *o == BikeOutcome::Set);
    let kept = count(|o| matches!(o, BikeOutcome::KeptOther(_)));
    let mut lines: Vec<String> = rows
        .iter()
        .map(|r| match &r.outcome {
            BikeOutcome::Set if ctx.dry_run => format!("{}  would set to {}", r.session_id, r.bike_id),
            BikeOutcome::Set => format!("{}  set to {}", r.session_id, r.bike_id),
            BikeOutcome::AlreadySet => format!("{}  already {}", r.session_id, r.bike_id),
            BikeOutcome::KeptOther(now) => format!("{}  left as {now:?}, not {} (--replace overwrites it)", r.session_id, r.bike_id),
        })
        .collect();
    lines.push(format!("({} {set}, already set {}, left on another bike {kept})", if ctx.dry_run { "would set" } else { "set" }, rows.len() - set - kept));
    Ok(VerbOutput::new(lines.join("\n"), json!({ "sessions": rows, "set": set, "kept_other": kept, "written": set > 0 && !ctx.dry_run })))
}

/// Every value of the repeatable lap-number flag `name`; a usage error for a
/// value below 1 (lap numbers are 1-based).
pub fn lap_numbers(m: &ArgMatches, name: &str) -> Result<Vec<u32>, CliError> {
    m.get_many::<i64>(name)
        .into_iter()
        .flatten()
        .map(|&n| {
            u32::try_from(n)
                .ok()
                .filter(|&n| n >= 1)
                .ok_or_else(|| CliError::usage(format!("--{name} takes a lap number, 1 or more; got {n}")))
        })
        .collect()
}

/// `session import` — import one log file into the data directory.
pub fn import(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let root = ctx.data_dir()?;
    let file = path(m, "file")?;

    let extension = file
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .ok_or_else(|| {
            CliError::usage(format!("{} has no extension, so no importer covers it", file.display()))
        })?;

    if ctx.dry_run {
        if !file.is_file() {
            return Err(CliError::new(ErrorKind::Io, format!("{} is not a file", file.display())));
        }
        return Ok(VerbOutput::new(
            format!("would import {} as {extension}", file.display()),
            json!({ "file": file.display().to_string(), "extension": extension, "written": false }),
        ));
    }

    // `.idl0` is the device's own format and has no `Importer` trait entry —
    // `import_file` covers the converted formats only and answers "no
    // importer covers file extension" for it, while `--dry-run` above
    // (rightly) said it would import. Routing is this verb's job (see
    // `import_file`'s doc).
    let report = if extension == "idl0" || extension == "idl1" {
        import_idl0_path(root, &file)?
    } else {
        import_file_path(root, &extension, &file)?
    };

    let outcome = format!("{:?}", report.outcome).to_lowercase();
    Ok(VerbOutput::new(
        format!("{outcome}: {}", report.data_parquet.display()),
        json!({
            "file": file.display().to_string(),
            "outcome": outcome,
            "data_parquet": report.data_parquet.display().to_string(),
            "truncation_warning": report.truncation_warning,
            "written": true,
        }),
    ))
}

// ---------------------------------------------------------------------------
// Projections. The core types are not `Serialize` (they are engine types,
// not wire types), so the JSON shapes are written out here, field for field.
// ---------------------------------------------------------------------------

/// One `session list` text line.
fn session_line(row: &SessionSummary) -> String {
    format!(
        "{}  {}  {}  {}  laps={}",
        row.session_id,
        row.timestamp_utc_ms,
        dash_if_empty(&row.venue_name),
        dash_if_empty(&row.bike),
        row.lap_count.unwrap_or(0)
    )
}

/// `—` for an unset string, so a text table's columns stay readable.
fn dash_if_empty(s: &str) -> &str {
    if s.is_empty() {
        "—"
    } else {
        s
    }
}

/// C3's `SessionSummary` shape.
fn summary_json(row: &SessionSummary) -> Value {
    json!({
        "session_id": row.session_id,
        "blob_sha256": row.blob_sha256,
        "source_format": row.source_format,
        "device_id": row.device_id,
        "importer_version": row.importer_version,
        "engine_version": row.engine_version,
        "timestamp_utc_ms": row.timestamp_utc_ms,
        "created_at_ms": row.created_at_ms,
        "rider": row.rider,
        "bike": row.bike,
        "venue_name": row.venue_name,
        "event_name": row.event_name,
        "event_session": row.event_session,
        "short_comment": row.short_comment,
        "tag": row.tag,
        "lap_count": row.lap_count,
        "duration_ms": row.duration_ms,
    })
}

/// C3's `SessionDetail` shape, with channels and laps summarised.
fn detail_json(detail: &SessionDetail, laps: &[LapRow]) -> Value {
    json!({
        "session_id": detail.session_id,
        "device_id": detail.device_id,
        "timestamp_utc_ms": detail.timestamp_utc_ms,
        "source_format": detail.source_format,
        "blob_sha256": detail.blob_sha256,
        "rider": detail.rider,
        "bike": detail.bike,
        "bike_id": detail.bike_id,
        "bike_comment": detail.bike_comment,
        "bike_log": detail.bike_log,
        "venue_name": detail.venue_name,
        "event_name": detail.event_name,
        "event_session": detail.event_session,
        "short_comment": detail.short_comment,
        "long_comment": detail.long_comment,
        "tag": detail.tag,
        "channels": detail.channels.iter().map(|c| json!({
            "channel_id": c.channel_id,
            "nominal_rate_hz": c.nominal_rate_hz,
            "unit": c.unit,
            "source_kind": c.source_kind,
            "channel_kind": c.channel_kind,
            "sample_count": c.sample_count,
        })).collect::<Vec<_>>(),
        "lap_count": detail.laps.len(),
        "laps": laps.iter().map(LapRow::json).collect::<Vec<_>>(),
        "track_visits": detail.track_visits.iter().map(|v| json!({
            "visit_id": v.visit_id,
            "track_id": v.track_id,
            "start_timestamp_ms": v.start_timestamp_ms,
            "end_timestamp_ms": v.end_timestamp_ms,
            "lap_count": v.laps.len(),
        })).collect::<Vec<_>>(),
        "reference_lap_number": detail.reference_lap_number,
        "main_lap_number": detail.main_lap_number,
        "starred_lap_number": detail.starred_lap_number,
        "ignored_lap_numbers": detail.ignored_lap_numbers,
    })
}

/// The mutable half of `session.json` — what `set-start`/`set-meta` changed.
fn session_json(doc: &SessionJson) -> Value {
    json!({
        "session_id": doc.session_id,
        "timestamp_utc_ms": doc.timestamp_utc_ms,
        "rider": doc.rider,
        "bike": doc.bike,
        "venue_name": doc.venue_name,
        "event_name": doc.event_name,
        "event_session": doc.event_session,
        "short_comment": doc.short_comment,
        "long_comment": doc.long_comment,
        "tag": doc.tag,
        "ignored_lap_numbers": doc.ignored_lap_numbers,
    })
}

/// `session synth` — a generated `.idl0` log plus its ground truth
/// (contract C1 §9, ruling R187).
///
/// The engine does the generating; this reads the flags, writes the two files
/// and reports them. The truth file's path is `--out` with its extension
/// replaced by `truth.json`.
pub fn synth(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let out = opt_path(m, "out").ok_or_else(|| {
        CliError::usage("missing --out: the file to write the .idl0 log to".to_string())
    })?;
    let truth_path = out.with_extension("truth.json");

    let config = synth_config(m)?;
    let result = generate(&config).map_err(|e| CliError::new(ErrorKind::Usage, e.to_string()))?;

    let mut truth_text = serde_json::to_string_pretty(&result.truth)
        .map_err(|e| CliError::new(ErrorKind::Internal, e.to_string()))?;
    truth_text.push('\n');

    let summary = json!({
        "log": out.display().to_string(),
        "truth": truth_path.display().to_string(),
        "log_bytes": result.log.len(),
        "truth_bytes": truth_text.len(),
        "session_id": result.truth.session.session_id,
        "laps": result.truth.laps.len(),
        "imu_sample_count": result.truth.session.imu_sample_count,
        "gps_fix_count": result.truth.session.gps_fix_count,
        "duration_s": result.truth.session.duration_s,
        "written": !ctx.dry_run,
    });

    if ctx.dry_run {
        return Ok(VerbOutput::new(
            format!(
                "would write {} ({} bytes) and {} ({} bytes)",
                out.display(),
                result.log.len(),
                truth_path.display(),
                truth_text.len()
            ),
            summary,
        ));
    }

    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| CliError::io(format!("creating {}: {e}", parent.display())))?;
        }
    }
    std::fs::write(&out, &result.log)
        .map_err(|e| CliError::io(format!("writing {}: {e}", out.display())))?;
    // `as_bytes`, not a text write: the string holds `\n` only, and going
    // through `write` keeps it that way on Windows too, so a fixture
    // generated here and one generated on Linux are the same bytes.
    std::fs::write(&truth_path, truth_text.as_bytes())
        .map_err(|e| CliError::io(format!("writing {}: {e}", truth_path.display())))?;

    Ok(VerbOutput::new(
        format!(
            "wrote {} ({} bytes, {} lap(s)) and {}",
            out.display(),
            result.log.len(),
            result.truth.laps.len(),
            truth_path.display()
        ),
        summary,
    ))
}

/// Reads the `session synth` flags into a [`SynthConfig`].
///
/// Every flag carries a table-declared default, so clap always supplies a
/// value; the fallbacks restate [`SynthConfig::default`] rather than relying
/// on that. `--noise` is [`crate::verbs::opt_text`] because the command table
/// has no floating-point [`crate::table::ValueKind`] — adding one
/// would change a shape every noun shares, which is not this lane's to change.
fn synth_config(m: &ArgMatches) -> Result<SynthConfig, CliError> {
    let defaults = SynthConfig::default();

    let noise_scale = match opt_text(m, "noise") {
        Some(text) => text
            .parse::<f64>()
            .map_err(|_| CliError::usage(format!("--noise must be a number, got {text}")))?,
        None => defaults.noise_scale,
    };

    let protocol = match opt_text(m, "protocol").as_deref() {
        None | Some("loop") => Protocol::Loop,
        Some("calibration") => Protocol::Calibration,
        Some(other) => {
            return Err(CliError::usage(format!(
                "--protocol must be `loop` or `calibration`, got {other}"
            )))
        }
    };

    Ok(SynthConfig {
        protocol,
        laps: narrow(opt_integer(m, "laps").unwrap_or(defaults.laps as i64), "--laps")?,
        lap_length_m: opt_integer(m, "lap-length-m").unwrap_or(defaults.lap_length_m as i64) as f64,
        imu_rate_hz: narrow(
            opt_integer(m, "rate-hz").unwrap_or(defaults.imu_rate_hz as i64),
            "--rate-hz",
        )?,
        gps_rate_hz: narrow(
            opt_integer(m, "gps-hz").unwrap_or(defaults.gps_rate_hz as i64),
            "--gps-hz",
        )?,
        seed: narrow(opt_integer(m, "seed").unwrap_or(defaults.seed as i64), "--seed")?,
        noise_scale,
        imu_count: narrow(
            opt_integer(m, "imu-count").unwrap_or(defaults.imu_count as i64),
            "--imu-count",
        )?,
    })
}

/// Narrows a clap-parsed `i64` into the config field's own integer type, so
/// an out-of-range value is a usage error rather than a silent wrap.
fn narrow<T: TryFrom<i64>>(value: i64, flag: &str) -> Result<T, CliError> {
    T::try_from(value).map_err(|_| CliError::usage(format!("{flag} is out of range: {value}")))
}

/// `session calibrate` — the rigid-body IMU calibration fitted to one
/// held-in-the-air session (`docs/superpowers/specs/2026-09-10-idl1-rigid-
/// body-calibration.md`, ruling "M6.3 brief").
///
/// A wrapper, like every function here: read the file, make two `idl_rs` calls
/// and project the record, the excitation diagnostics and — with `--truth` —
/// the error against the generated ground truth. Nothing is written; a
/// calibration is a reading, not an edit.
pub fn calibrate(_ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let file = path(m, "file")?;
    let bytes = std::fs::read(&file)
        .map_err(|e| CliError::io(format!("reading {}: {e}", file.display())))?;
    let parsed = parse(&bytes).map_err(|e| CliError::new(ErrorKind::Usage, e.to_string()))?;

    let ints = |name: &str| m.get_many::<i64>(name).map(|v| v.map(|&i| i as u8).collect::<Vec<u8>>()).unwrap_or_default();
    let imus = ints("imu");
    let window_s = match (opt_integer(m, "from-ms"), opt_integer(m, "to-ms")) {
        (None, None) => None,
        (from, to) => Some((from.unwrap_or(0) as f64 / 1000.0, to.map_or(f64::INFINITY, |t| t as f64 / 1000.0))),
    };
    let selection = CalibrationSelection { imus: if imus.is_empty() { None } else { Some(imus) }, rigid_with_chassis: ints("rigid"), window_s, min_median_rate_rad_s: opt_integer(m, "min-rate-mrad-s").map(|v| v as f64 / 1000.0) };
    let input = calibration_input_from_session_with(&parsed.session, &selection)
        .map_err(|e| CliError::new(ErrorKind::Usage, e.to_string()))?;
    let sample_rate_hz = input.sample_rate_hz;
    let sample_count = input.sensors[0].gyro_rad_s.len();
    let record =
        rigid::calibrate(&input).map_err(|e| CliError::new(ErrorKind::Usage, e.to_string()))?;
    let report = CalibrationJson::from(&record);

    let mut summary = serde_json::to_value(&report)
        .map_err(|e| CliError::new(ErrorKind::Internal, e.to_string()))?;
    summary["sample_rate_hz"] = json!(sample_rate_hz);
    summary["sample_count"] = json!(sample_count);

    let mut lines = vec![
        format!(
            "{} — {} sensor(s), {:.1} s at {:.1} Hz, source {}",
            file.display(),
            report.sensors.len(),
            sample_count as f64 / sample_rate_hz,
            sample_rate_hz,
            report.source
        ),
        format!(
            "  excitation: rest {:.1} s, tumble {:.1} s, condition {}, median rate {} rad/s, lever richness {} s^-4, steer {} rad",
            report.quality.rest_duration_s,
            report.quality.datum_duration_s,
            decimals(report.quality.rotation_condition, 2),
            decimals(report.quality.median_rate_rad_s, 3),
            decimals(report.quality.lever_richness_s4, 1),
            decimals(report.quality.steer_peak_to_peak_rad, 3),
        ),
    ];
    for sensor in &report.sensors {
        lines.push(format!(
            "  IMU{} ({}): mount {} [{}], lever {} m, gyro bias {} rad/s",
            sensor.imu_index,
            sensor.body,
            quadruple(&sensor.mount),
            sensor.mount_origin,
            triple(sensor.lever_m.as_ref()),
            triple(sensor.gyro_bias_rad_s.as_ref()),
        ));
    }
    for difference in &report.accel_bias_differences {
        lines.push(format!(
            "  accel bias IMU{} less IMU{}: {} m/s^2",
            difference.from_imu,
            difference.to_imu,
            triple(Some(&difference.value_m_s2)),
        ));
    }
    lines.push(format!("  steer axis: {}", triple(report.steer_axis.as_ref())));
    lines.push(format!(
        "  rear-body residual: {} rad/s, LM steps accepted: {}",
        decimals(report.quality.rear_body_residual_rad_s, 4),
        report.quality.lm_iterations
    ));
    if report.quality.shortfalls.is_empty() {
        lines.push("  every excitation gate passed".to_string());
    } else {
        for shortfall in &report.quality.shortfalls {
            lines.push(format!("  shortfall ({}): {}", shortfall.metric, shortfall.message));
        }
    }

    if let Some(truth_path) = opt_path(m, "truth") {
        let text = std::fs::read_to_string(&truth_path)
            .map_err(|e| CliError::io(format!("reading {}: {e}", truth_path.display())))?;
        let truth: Truth = serde_json::from_str(&text).map_err(|e| {
            CliError::usage(format!("{} is not a synth truth file: {e}", truth_path.display()))
        })?;
        let errors = truth_errors(&record, &truth);
        lines.push(format!(
            "  vs truth: worst mount {:.4} deg, worst lever {} mm, steer axis {} deg, worst gyro bias {} rad/s",
            errors.worst_mount_deg,
            decimals(errors.worst_lever_mm, 2),
            decimals(errors.steer_axis_deg, 4),
            decimals(errors.worst_gyro_bias_rad_s, 6),
        ));
        summary["truth_error"] = json!({
            "truth": truth_path.display().to_string(),
            "worst_mount_deg": errors.worst_mount_deg,
            "worst_lever_mm": errors.worst_lever_mm,
            "steer_axis_deg": errors.steer_axis_deg,
            "worst_gyro_bias_rad_s": errors.worst_gyro_bias_rad_s,
        });
    }

    Ok(VerbOutput::new(lines.join("\n"), summary))
}

/// A measured value at `places` decimals, or an em dash when it is absent —
/// the text rendering of R190's "blank means not applicable".
fn decimals(value: Option<f64>, places: usize) -> String {
    match value {
        Some(v) => format!("{v:.places$}"),
        None => "—".to_string(),
    }
}

/// A 3-vector at four decimals, or an em dash when absent.
fn triple(value: Option<&[f64; 3]>) -> String {
    match value {
        Some(v) => format!("[{:.4}, {:.4}, {:.4}]", v[0], v[1], v[2]),
        None => "—".to_string(),
    }
}

/// A quaternion `(w, x, y, z)` at four decimals.
fn quadruple(value: &[f64; 4]) -> String {
    format!("({:.4}, {:.4}, {:.4}, {:.4})", value[0], value[1], value[2], value[3])
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// A fresh directory under the system temp root, unique per test.
    fn temp_dir() -> PathBuf {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("idl-rs-session-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Parses `argv` through the table-generated clap tree and returns the
    /// `session synth` subcommand's own matches — the same `ArgMatches`
    /// `dispatch` hands the verb.
    fn synth_matches(argv: &[&str]) -> ArgMatches {
        let tree = crate::verbs::augment(clap::Command::new("idl-rs"));
        let mut full = vec!["idl-rs", "session", "synth"];
        full.extend_from_slice(argv);
        let parsed = tree.try_get_matches_from(full).expect("argv parses");
        let (_, m) = parsed.subcommand().unwrap();
        let (_, m) = m.subcommand().unwrap();
        m.clone()
    }

    /// A `session import` subcommand's own matches.
    fn import_matches(argv: &[&str]) -> ArgMatches {
        let tree = crate::verbs::augment(clap::Command::new("idl-rs"));
        let mut full = vec!["idl-rs", "session", "import"];
        full.extend_from_slice(argv);
        let parsed = tree.try_get_matches_from(full).expect("argv parses");
        let (_, m) = parsed.subcommand().unwrap();
        let (_, m) = m.subcommand().unwrap();
        m.clone()
    }

    #[test]
    fn session_import_of_an_idl0_log_agrees_with_its_own_dry_run() {
        // Arrange — P2-1: `--dry-run` answered "would import … as idl0" while
        // the real path answered "no importer covers file extension idl0",
        // because `.idl0` has no `Importer` trait entry and this verb did not
        // route it to `import_idl0_path`.
        let out = temp_dir().join("ride.idl0");
        let root = temp_dir().join("library");
        let dry = Ctx { json: false, dry_run: true, data_dir: Some(root.clone()) };
        synth(
            &Ctx { json: false, dry_run: false, data_dir: None },
            &synth_matches(&["--out", out.to_str().unwrap(), "--laps", "1", "--lap-length-m", "200", "--rate-hz", "100"]),
        )
        .unwrap();
        let m = import_matches(&[out.to_str().unwrap()]);
        let real = Ctx { json: false, dry_run: false, data_dir: Some(root) };

        // Act
        let preview = import(&dry, &m).unwrap();
        let done = match import(&real, &m) {
            Ok(r) => r,
            Err(e) => panic!("{}", e.message),
        };

        // Assert — the dry run promised an idl0 import and the real path
        // delivered one, writing the session's `data.parquet`.
        assert!(preview.text.contains("as idl0"), "{}", preview.text);
        assert_eq!(done.data["written"], serde_json::json!(true));
        let parquet = done.data["data_parquet"].as_str().unwrap();
        assert!(std::path::Path::new(parquet).is_file(), "{parquet} was not written");
    }

    /// A `session set-meta` subcommand's own matches.
    fn set_meta_matches(argv: &[&str]) -> ArgMatches {
        let tree = crate::verbs::augment(clap::Command::new("idl-rs"));
        let mut full = vec!["idl-rs", "session", "set-meta"];
        full.extend_from_slice(argv);
        let parsed = tree.try_get_matches_from(full).expect("argv parses");
        let (_, m) = parsed.subcommand().unwrap();
        let (_, m) = m.subcommand().unwrap();
        m.clone()
    }

    #[test]
    fn set_meta_bike_id_on_an_imported_ride_sets_the_bike_link_and_name_dry_run_writes_nothing() {
        // Arrange: one imported ride and one bike
        let out = temp_dir().join("ride.idl0");
        let root = temp_dir().join("library");
        synth(
            &Ctx { json: false, dry_run: false, data_dir: None },
            &synth_matches(&["--out", out.to_str().unwrap(), "--laps", "1", "--lap-length-m", "200", "--rate-hz", "100"]),
        )
        .unwrap();
        let real = Ctx { json: false, dry_run: false, data_dir: Some(root.clone()) };
        let imported = import(&real, &import_matches(&[out.to_str().unwrap()])).unwrap();
        let parquet = PathBuf::from(imported.data["data_parquet"].as_str().unwrap());
        let id = parquet.parent().unwrap().file_name().unwrap().to_string_lossy().into_owned();
        let bike = idl_library::bikelog::create_bike(&root, "gt", "GT Force", None, 0).unwrap();
        let m = set_meta_matches(&[&id, "--bike-id", &bike.bike_id]);
        let dry = Ctx { json: false, dry_run: true, data_dir: Some(root.clone()) };

        // Act
        let preview = set_meta(&dry, &m).unwrap();
        let before = std::fs::read_to_string(root.join("sessions").join(&id).join("session.json")).unwrap();
        let done = set_meta(&real, &m).unwrap();

        // Assert
        assert!(preview.text.contains("would set") && preview.text.contains("bike_id"), "{}", preview.text);
        assert!(!before.contains("\"bike_id\""), "the dry run wrote: {before}");
        assert_eq!(done.data["written"], serde_json::json!(true));
        let doc = idl_rs::store::session_json::parse_session_json(&std::fs::read(root.join("sessions").join(&id).join("session.json")).unwrap()).unwrap();
        assert_eq!(doc.bike_id, bike.bike_id);
        assert_eq!(doc.bike, "GT Force");
        assert!(doc.bike_log.is_some());
        assert!(set_meta(&real, &set_meta_matches(&[&id, "--bike-id", "no-such-bike"])).is_err());
    }

    /// `<verb> <id>`'s own matches, for the `session` verbs that take only an id.
    fn id_matches(verb: &str, id: &str) -> ArgMatches {
        let tree = crate::verbs::augment(clap::Command::new("idl-rs"));
        let parsed = tree.try_get_matches_from(["idl-rs", "session", verb, id]).expect("argv parses");
        let (_, m) = parsed.subcommand().unwrap();
        let (_, m) = m.subcommand().unwrap();
        m.clone()
    }

    #[test]
    fn session_show_and_laps_of_a_ride_with_a_bike_and_a_track_carry_its_setup_and_each_laps_track_and_times() {
        // Arrange: an imported ride on a bike, with two laps, the first inside
        // a visit to a known track, the second ignored and on no track.
        let out = temp_dir().join("ride.idl0");
        let root = temp_dir().join("library");
        synth(
            &Ctx { json: false, dry_run: false, data_dir: None },
            &synth_matches(&["--out", out.to_str().unwrap(), "--laps", "1", "--lap-length-m", "200", "--rate-hz", "100"]),
        )
        .unwrap();
        let ctx = Ctx { json: false, dry_run: false, data_dir: Some(root.clone()) };
        let imported = import(&ctx, &import_matches(&[out.to_str().unwrap()])).unwrap();
        let dir = PathBuf::from(imported.data["data_parquet"].as_str().unwrap()).parent().unwrap().to_path_buf();
        let id = dir.file_name().unwrap().to_string_lossy().into_owned();
        let bike = idl_library::bikelog::create_bike(&root, "gt", "GT Force", None, 0).unwrap();
        set_meta(&ctx, &set_meta_matches(&[&id, "--bike-id", &bike.bike_id])).unwrap();
        std::fs::create_dir_all(root.join("tracks")).unwrap();
        std::fs::write(
            root.join("tracks").join("t-1.idl1t"),
            r#"{"track_artifact_version":1,"track":{"track_id":"t-1","name":"A-Line","created_at_ms":0,"updated_at_ms":0}}"#,
        )
        .unwrap();
        let mut doc: Value = serde_json::from_slice(&std::fs::read(dir.join("session.json")).unwrap()).unwrap();
        let lap = |n: u32, start: i64| {
            json!({ "lap_number": n, "start_timestamp_ms": start, "end_timestamp_ms": start + 500, "raw_elapsed_ms": 500,
                    "lap_time_ms": 500, "start_time_secs": start as f64 / 1000.0, "end_time_secs": (start + 500) as f64 / 1000.0 })
        };
        doc["laps"] = json!([lap(1, 1_000), lap(2, 2_000)]);
        doc["ignored_lap_numbers"] = json!([2]);
        doc["track_visits"] = json!([{ "visit_id": "v", "track_id": "t-1", "start_timestamp_ms": 900, "end_timestamp_ms": 1_600 }]);
        std::fs::write(dir.join("session.json"), serde_json::to_vec(&doc).unwrap()).unwrap();
        idl_library::catalog_read::rebuild_catalog_report(&root).unwrap();

        // Act
        let shown = show(&ctx, &id_matches("show", &id)).unwrap();
        let listed = laps(&ctx, &id_matches("laps", &id)).unwrap();

        // Assert
        assert_eq!(shown.data["bike_id"], json!(bike.bike_id));
        assert!(shown.data["bike_log"]["setup_sheet"]["values"].is_object(), "{}", shown.data["bike_log"]);
        assert_eq!(shown.data["laps"], listed.data["laps"]);
        let rows = listed.data["laps"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["track_name"], json!("A-Line"));
        assert_eq!(rows[0]["start_timestamp_ms"], json!(1_000));
        assert_eq!(rows[0]["ignored"], json!(false));
        assert_eq!(rows[1]["track_id"], Value::Null);
        assert_eq!(rows[1]["ignored"], json!(true));
        assert!(listed.text.contains("A-Line"), "{}", listed.text);
    }

    /// A `session calibrate` subcommand's own matches.
    fn calibrate_matches(argv: &[&str]) -> ArgMatches {
        let tree = crate::verbs::augment(clap::Command::new("idl-rs"));
        let mut full = vec!["idl-rs", "session", "calibrate"];
        full.extend_from_slice(argv);
        let parsed = tree.try_get_matches_from(full).expect("argv parses");
        let (_, m) = parsed.subcommand().unwrap();
        let (_, m) = m.subcommand().unwrap();
        m.clone()
    }

    /// Generates a calibration-protocol session at the rate and noise level
    /// the spec's error budget assumes, and returns `(log, truth)` paths.
    fn generated_calibration_session() -> (PathBuf, PathBuf) {
        let out = temp_dir().join("cal.idl0");
        let m = synth_matches(&[
            "--out",
            out.to_str().unwrap(),
            "--protocol",
            "calibration",
            "--rate-hz",
            "833",
            // The generator's sigma is per-sample while the spec's is an
            // angle-random-walk coefficient; sqrt(ODR) puts them on the same
            // footing, so this exercises the thresholds as written.
            "--noise",
            "28.861739379323623",
        ]);
        let ctx = Ctx { json: false, dry_run: false, data_dir: None };

        synth(&ctx, &m).unwrap();

        let truth = out.with_extension("truth.json");
        (out, truth)
    }

    #[test]
    fn synth_protocol_calibration_writes_a_hinge_into_the_truth() {
        // Arrange + Act
        let (log, truth) = generated_calibration_session();

        // Assert
        assert!(log.is_file());
        let text = std::fs::read_to_string(&truth).unwrap();
        assert!(text.contains("\"hinge\""), "the calibration truth carries a hinge");
        assert!(text.contains("\"steer_axis_r\""));
    }

    #[test]
    fn calibrate_reports_the_record_and_every_excitation_gate() {
        // Arrange
        let (log, _) = generated_calibration_session();
        let m = calibrate_matches(&[log.to_str().unwrap()]);
        let ctx = Ctx { json: false, dry_run: false, data_dir: None };

        // Act
        let result = match calibrate(&ctx, &m) {
            Ok(r) => r,
            Err(e) => panic!("{}", e.message),
        };

        // Assert
        assert_eq!(result.data["source"], serde_json::json!("rigid_body"));
        assert_eq!(result.data["model_version"], serde_json::json!(1));
        assert_eq!(result.data["sensors"].as_array().unwrap().len(), 3);
        assert!(result.data["steer_axis"].is_array());
        assert!(result.text.contains("every excitation gate passed"), "{}", result.text);
        assert!(result.text.contains("IMU1 (front)"), "{}", result.text);
    }

    #[test]
    fn calibrate_with_truth_scores_the_fit_against_the_generated_extrinsics() {
        // Arrange
        let (log, truth) = generated_calibration_session();
        let m = calibrate_matches(&[log.to_str().unwrap(), "--truth", truth.to_str().unwrap()]);
        let ctx = Ctx { json: false, dry_run: false, data_dir: None };

        // Act
        let result = match calibrate(&ctx, &m) {
            Ok(r) => r,
            Err(e) => panic!("{}", e.message),
        };

        // Assert — the spec §5 acceptance table, through the real CLI path.
        let error = &result.data["truth_error"];
        assert!(error["worst_mount_deg"].as_f64().unwrap() < 0.5, "{error}");
        assert!(error["worst_lever_mm"].as_f64().unwrap() < 10.0, "{error}");
        assert!(error["steer_axis_deg"].as_f64().unwrap() < 1.0, "{error}");
        assert!(error["worst_gyro_bias_rad_s"].as_f64().unwrap() < 0.002, "{error}");
        assert!(result.text.contains("vs truth"), "{}", result.text);
    }

    #[test]
    fn calibrate_refuses_a_truth_file_that_is_not_one() {
        // Arrange
        let (log, _) = generated_calibration_session();
        let bogus = temp_dir().join("not-truth.json");
        std::fs::write(&bogus, b"{\"hello\": 1}").unwrap();
        let m = calibrate_matches(&[log.to_str().unwrap(), "--truth", bogus.to_str().unwrap()]);
        let ctx = Ctx { json: false, dry_run: false, data_dir: None };

        // Act
        let err = match calibrate(&ctx, &m) {
            Ok(_) => panic!("a bogus truth file must be refused"),
            Err(e) => e,
        };

        // Assert
        assert!(err.message.contains("is not a synth truth file"), "{}", err.message);
    }

    #[test]
    fn calibrate_refuses_a_ride_log_and_names_the_gates_it_failed() {
        // Arrange — a loop session is not a calibration manoeuvre.
        let out = temp_dir().join("ride.idl0");
        let ctx = Ctx { json: false, dry_run: false, data_dir: None };
        synth(
            &ctx,
            &synth_matches(&[
                "--out",
                out.to_str().unwrap(),
                "--laps",
                "1",
                "--lap-length-m",
                "200",
                "--rate-hz",
                "100",
            ]),
        )
        .unwrap();
        let m = calibrate_matches(&[out.to_str().unwrap()]);

        // Act
        let err = match calibrate(&ctx, &m) {
            Ok(_) => panic!("a ride log is not a calibration manoeuvre"),
            Err(e) => e,
        };

        // Assert — never a bare failure: the message says which gates and by
        // how much (calibration spec §3).
        let message = err.message;
        assert!(message.contains("not rich enough"), "{message}");
        assert!(message.contains("too slow"), "{message}");
    }

    #[test]
    fn synth_writes_the_log_and_the_truth_beside_it() {
        // Arrange
        let out = temp_dir().join("gen.idl0");
        let m = synth_matches(&[
            "--out",
            out.to_str().unwrap(),
            "--laps",
            "1",
            "--lap-length-m",
            "120",
            "--rate-hz",
            "25",
        ]);
        let ctx = Ctx { json: false, dry_run: false, data_dir: None };

        // Act
        let result = synth(&ctx, &m).unwrap();

        // Assert
        let truth = out.with_extension("truth.json");
        assert!(out.is_file(), "log not written");
        assert!(truth.is_file(), "truth not written");
        assert_eq!(result.data["written"], serde_json::json!(true));
        assert_eq!(result.data["laps"], serde_json::json!(1));
        assert_eq!(&std::fs::read(&out).unwrap()[0..4], b"IDL0");
    }

    #[test]
    fn synth_dry_run_reports_both_paths_and_writes_nothing() {
        // Arrange
        let out = temp_dir().join("gen.idl0");
        let m = synth_matches(&[
            "--out",
            out.to_str().unwrap(),
            "--laps",
            "1",
            "--lap-length-m",
            "120",
            "--rate-hz",
            "25",
        ]);
        let ctx = Ctx { json: false, dry_run: true, data_dir: None };

        // Act
        let result = synth(&ctx, &m).unwrap();

        // Assert
        assert!(!out.exists(), "log was written under --dry-run");
        assert!(!out.with_extension("truth.json").exists(), "truth was written under --dry-run");
        assert_eq!(result.data["written"], serde_json::json!(false));
        assert!(result.data["log_bytes"].as_u64().unwrap() > 0);
    }

    #[test]
    fn synth_config_takes_the_tables_declared_defaults() {
        // Arrange
        let m = synth_matches(&["--out", "unused.idl0"]);

        // Act
        let config = synth_config(&m).unwrap();

        // Assert
        assert_eq!(config, SynthConfig::default());
    }

    #[test]
    fn a_non_numeric_noise_is_a_usage_error() {
        // Arrange
        let m = synth_matches(&["--out", "unused.idl0", "--noise", "loud"]);

        // Act
        let err = synth_config(&m).unwrap_err();

        // Assert
        assert!(matches!(err.kind, ErrorKind::Usage), "{err:?}");
    }

    #[test]
    fn an_out_of_range_flag_is_a_usage_error_rather_than_a_wrapped_value() {
        // Arrange
        let m = synth_matches(&["--out", "unused.idl0", "--imu-count", "300"]);

        // Act
        let err = synth_config(&m).unwrap_err();

        // Assert
        assert!(matches!(err.kind, ErrorKind::Usage), "{err:?}");
        assert!(err.message.contains("--imu-count"), "{}", err.message);
    }

    #[test]
    fn a_configuration_the_engine_rejects_surfaces_as_a_usage_error() {
        // Arrange
        let out = temp_dir().join("gen.idl0");
        let m = synth_matches(&["--out", out.to_str().unwrap(), "--laps", "0"]);
        let ctx = Ctx { json: false, dry_run: false, data_dir: None };

        // Act
        let err = match synth(&ctx, &m) {
            Err(e) => e,
            Ok(_) => panic!("expected a usage error"),
        };

        // Assert
        assert!(matches!(err.kind, ErrorKind::Usage), "{err:?}");
        assert!(!out.exists());
    }

    #[test]
    fn synth_without_an_out_is_a_usage_error() {
        // Arrange
        let m = synth_matches(&[]);
        let ctx = Ctx { json: false, dry_run: false, data_dir: None };

        // Act
        let err = match synth(&ctx, &m) {
            Err(e) => e,
            Ok(_) => panic!("expected a usage error"),
        };

        // Assert
        assert!(matches!(err.kind, ErrorKind::Usage), "{err:?}");
    }

    #[test]
    fn an_unset_string_prints_as_a_dash() {
        // Arrange
        let empty = "";

        // Act
        let rendered = dash_if_empty(empty);

        // Assert
        assert_eq!(rendered, "—");
    }

    #[test]
    fn a_set_string_prints_itself() {
        // Arrange
        let venue = "Cadwell";

        // Act
        let rendered = dash_if_empty(venue);

        // Assert
        assert_eq!(rendered, "Cadwell");
    }

    #[test]
    fn the_session_json_projection_carries_every_field_set_meta_can_change() {
        // Arrange
        let doc = idl_rs::store::session_json::empty_session_json("s1");

        // Act
        let value = session_json(&doc);

        // Assert — one key per `SessionMetaPatch` field, plus identity and start.
        for key in
            ["session_id", "timestamp_utc_ms", "rider", "bike", "venue_name", "event_name",
             "event_session", "long_comment", "tag", "ignored_lap_numbers"]
        {
            assert!(value.get(key).is_some(), "{key} missing");
        }
    }
}
