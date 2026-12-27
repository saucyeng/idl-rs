//! A stored session's lap context for one window (C1 §6.1), from
//! `session.json` — the part of `idl1-bridge`'s `load_window_context_from`
//! that is not about the wire (session-sets spec §6.2), so the app's
//! per-window path, the session-set runner and the CLI build the same
//! [`MathLapContext`] for the same window.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use idl_rs::gps::GpsFix;
use idl_rs::math::eval::{LapSpan, MathLapContext, TrackLines};
use idl_rs::math::{MathEvalError, MathEvalErrorKind};
use idl_rs::session::handle::SessionHandle;
use idl_rs::store::parquet::{open_session_lazy, read_time_axis_bounds, ParquetStoreError};
use idl_rs::store::session_json::{parse_session_json, LapJson, SessionJson};

use crate::lap_index::load_track_library;

/// The tracks of the library at this data root, read when a line is asked for.
#[derive(Debug)]
struct LibraryTracks(PathBuf);

impl TrackLines for LibraryTracks {
    fn reference_line(&self, name: &str) -> Result<Vec<GpsFix>, MathEvalError> {
        let (tracks, _) = load_track_library(&self.0).map_err(|e| MathEvalError::new(MathEvalErrorKind::Runtime, e.message))?;
        tracks.reference_line(name)
    }
}

/// One [`LapJson`] as the `[lap]` axis reads it (C2 §3.6.1). `lap_time_secs`
/// comes from the recorded `lap_time_ms`, **not** from the bounds: a
/// neutral-zone visit is already subtracted from `lap_time_ms`, so the two
/// differ on exactly the laps where it matters.
pub fn lap_span(lap: &LapJson) -> LapSpan {
    LapSpan {
        lap_number: lap.lap_number,
        start_secs: lap.start_time_secs,
        end_secs: lap.end_time_secs,
        lap_time_secs: lap.lap_time_ms as f64 / 1000.0,
        sectors: lap.sectors.iter().map(|s| (s.start_time_secs, s.end_time_secs)).collect(),
        excluded: !lap.kind.is_normal(),
    }
}

/// The laps of `laps` that a window `[start, end)` (seconds) covers, in lap
/// order. Overlap, not containment, and half-open on both sides: a lap counts
/// when it shares any time with the window.
pub fn laps_in_window(laps: &[LapJson], (start, end): (f64, f64)) -> Vec<LapSpan> {
    laps.iter().filter(|l| l.start_time_secs < end && l.end_time_secs > start).map(lap_span).collect()
}

/// The [`MathLapContext`] of one resolved window `bounds` (seconds, session
/// relative) over a session whose `session.json` is `doc` (`None` when absent
/// or unreadable — a session with no laps).
///
/// `main_lap_bounds` is the one window and `main_lap_number` is `Some(1)`: a
/// window is *the* selected span, not "the Nth lap". `laps` is every lap the
/// window covers, each keeping its number; `session_laps` is every lap of the
/// session, so the lap functions number against the whole session whatever the
/// window. Never a row context. A lap in `doc`'s `ignored_lap_numbers` is
/// [`LapSpan::excluded`], like an out or in lap. Tracks are read from the library
/// at `data_root` when an expression names one.
pub fn window_lap_context(data_root: &Path, doc: Option<&SessionJson>, bounds: (f64, f64)) -> MathLapContext {
    let ignored: &[u32] = doc.map_or(&[][..], |d| d.ignored_lap_numbers.as_slice());
    let mark = |span: LapSpan| LapSpan { excluded: span.excluded || ignored.contains(&span.lap_number), ..span };
    let laps = doc.map(|d| laps_in_window(&d.laps, bounds)).unwrap_or_default().into_iter().map(mark).collect();
    MathLapContext {
        main_lap_bounds: vec![bounds],
        main_sectors: Vec::new(),
        main_lap_number: Some(1),
        overlay: Vec::new(),
        baseline_row: None,
        laps,
        row_lap: None,
        session_laps: Some(doc.map(|d| d.laps.iter().map(lap_span).map(mark).collect()).unwrap_or_default()),
        tracks: Some(Arc::new(LibraryTracks(data_root.to_path_buf()))),
    }
}

/// The whole recorded span of the session stored in `session_dir`, seconds:
/// `[first sample, last sample + 1 µs)`, from `data.parquet`'s `t` column
/// statistics (a footer read, no decode). `(0, 0)` for a file with no rows.
///
/// # Errors
/// The file cannot be opened or its footer read.
pub fn whole_session_bounds(session_dir: &Path) -> Result<(f64, f64), ParquetStoreError> {
    Ok(match read_time_axis_bounds(session_dir)? {
        Some((start, last)) => (start as f64 / 1e6, (last + 1) as f64 / 1e6),
        None => (0.0, 0.0),
    })
}

/// [`window_lap_context`] for a whole-session window (C1 §6.1 `span =
/// session`) when `data.parquet` is not available: every lap of `doc` is in
/// the window. Used for a member whose demanded definitions read no channel
/// (lap and sector statistics come from `session.json` alone, session-sets
/// spec §4.2).
pub fn whole_session_context_without_data(data_root: &Path, doc: Option<&SessionJson>) -> MathLapContext {
    window_lap_context(data_root, doc, (f64::NEG_INFINITY, f64::INFINITY))
}

/// Opens session `id` of the library at `root` over its whole recording: its
/// channels read lazily, its bike's calibration and the physics solver's
/// outputs applied, its laps from `session.json`.
pub fn open_library_session(root: &Path, id: &str) -> Result<(SessionHandle, MathLapContext), ParquetStoreError> {
    let dir = root.join("sessions").join(id);
    let handle = open_session_lazy(&dir)?;
    let json = std::fs::read(dir.join("session.json")).ok().and_then(|b| parse_session_json(&b).ok());
    crate::estimated::apply_estimated_channels(root, id, &handle);
    let bounds = whole_session_bounds(&dir)?;
    Ok((handle, window_lap_context(root, json.as_ref(), bounds)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lap(n: u32, start: f64, end: f64) -> LapJson {
        LapJson {
            lap_number: n,
            kind: Default::default(),
            start_timestamp_ms: 0,
            end_timestamp_ms: 0,
            raw_elapsed_ms: 0,
            lap_time_ms: ((end - start) * 1000.0) as i64,
            start_time_secs: start,
            end_time_secs: end,
            sectors: Vec::new(),
            neutral_zone_visits: Vec::new(),
        }
    }

    #[test]
    fn laps_in_window_a_lap_ending_at_the_window_start_is_not_in_it() {
        // Act
        let got = laps_in_window(&[lap(1, 0.0, 10.0), lap(2, 10.0, 20.0)], (10.0, 30.0));

        // Assert
        assert_eq!(got.iter().map(|l| l.lap_number).collect::<Vec<_>>(), vec![2]);
    }

    #[test]
    fn whole_session_context_without_data_every_lap_and_never_a_row() {
        // Arrange
        let mut doc = idl_rs::store::session_json::empty_session_json("s");
        doc.laps = vec![lap(1, 5.0, 10.0), lap(2, 10.0, 20.0)];

        // Act
        let ctx = whole_session_context_without_data(Path::new(""), Some(&doc));

        // Assert
        assert_eq!(ctx.laps.len(), 2);
        assert_eq!(ctx.session_laps.as_ref().map(Vec::len), Some(2));
        assert_eq!(ctx.row_lap, None);
    }

    #[test]
    fn window_lap_context_out_and_ignored_laps_are_listed_but_excluded() {
        // Arrange — lap 1 an out lap, lap 3 ignored by the rider.
        let mut doc = idl_rs::store::session_json::empty_session_json("s");
        doc.laps = vec![
            LapJson { kind: idl_rs::laps::LapKind::Out, ..lap(1, 0.0, 10.0) },
            lap(2, 10.0, 20.0),
            lap(3, 20.0, 30.0),
        ];
        doc.ignored_lap_numbers = vec![3];

        // Act
        let ctx = whole_session_context_without_data(Path::new(""), Some(&doc));

        // Assert
        let excluded: Vec<bool> = ctx.laps.iter().map(|l| l.excluded).collect();
        assert_eq!(excluded, vec![true, false, true]);
        let session: Vec<bool> = ctx.session_laps.unwrap().iter().map(|l| l.excluded).collect();
        assert_eq!(session, vec![true, false, true]);
    }
}
