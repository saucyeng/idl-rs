//! A `table` cell evaluated in one window (C2 §4): the planned rows and their
//! results, with `[name]` resolving to the workbook's definitions first and
//! the session's channels second (ruling Q6, 2026-10-28).
//!
//! **Where Q6 was lost.** idl0's tables saw math channels because the app
//! evaluated every math channel *into the session's math store*
//! (`SessionHandle::store_math`, `workbook::apply`) before a table read the
//! same handle, so `[Name]` found them as channels. Workbook v3 resolves
//! definitions in their own overlay (`resolve.rs`) and never writes them to
//! the handle, and the first v3 table wiring (`idl1-bridge`
//! `table_cell_value`, 2026-09-04, `8d737fe`) evaluated tables against the
//! bare handle — so from then on a table saw channels only. C2 §4 kept
//! idl0's "`[Channel]` refs" wording, which read as channels-only once
//! definitions were no longer channels. This module is the shared fix: the
//! app's per-window path and the CLI both build table values here.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::math::eval::{LapSpan, MathLapContext};
use crate::math::ValueAxis;
use crate::session::handle::SessionHandle;
use crate::table::{
    evaluate_table_with_definitions, plan_rows, resolve_baseline_row, CellResult, DefinitionValue, DefinitionValues,
    RowBinding, RowData, RowSource, TableModel, WindowLaps,
};

use super::AxisKind;
use super::{CellEvalResult, WorkbookDoc};

/// Every evaluated definition in `cells`, by name, as a table cell reads it:
/// its value, or its error message when it failed. A name defined twice
/// keeps its first definition in document order (R49) whatever that one's
/// outcome, as a math cell's `[name]` does — a failed first definition is
/// never replaced by a later one, nor by a channel.
pub fn definition_values(cells: &[CellEvalResult]) -> DefinitionValues {
    let mut out = DefinitionValues::default();
    for def in cells.iter().flat_map(|c| c.defs.iter()) {
        if out.0.contains_key(&def.name) {
            continue;
        }
        let entry = match (&def.value, &def.error) {
            (Some(view), _) => Ok(DefinitionValue {
                samples: view.v.clone(),
                sample_rate_hz: def.sample_rate_hz.unwrap_or(0.0),
                t_us: view.t_us.clone(),
                axis: if view.axis == AxisKind::Lap { ValueAxis::Lap } else { ValueAxis::Time },
            }),
            (None, Some(e)) => Err(e.message.clone()),
            (None, None) => Err("no value".to_string()),
        };
        out.0.insert(def.name.clone(), entry);
    }
    out
}

/// A whole ride opened for the authored rows that name it (C2 §4 `context`).
pub struct RowSession {
    /// The ride.
    pub handle: SessionHandle,
    /// Its whole-session context; a row's lap is found in `laps`.
    pub lap_ctx: MathLapContext,
    /// The workbook's definitions evaluated in that ride: at least the names
    /// [`row_session_demand`] listed for it.
    pub definitions: DefinitionValues,
}

/// The rides [`row_session_demand`] asked for, by session id; `Err` is why one
/// could not be opened, in words the rider reads in the table.
pub type RowSessions = HashMap<String, Result<RowSession, String>>;

/// The ride an authored row names: `None` for a row with no context, or an
/// empty id, which both read the window's own ride.
fn row_ride(row: &crate::table::Row) -> Option<&str> {
    row.context.as_ref().map(|c| c.session_id.as_str()).filter(|id| !id.is_empty())
}

/// Whether authored `model` binds a row to a lap of the window's own ride
/// that the window does not cover. All of that ride's lap rows then read the
/// whole ride, so the rows stay comparable with each other and the table does
/// not change with the lap selected.
fn leaves_the_window(model: &TableModel, session_id: &str, window_laps: &[LapSpan]) -> bool {
    model.row_source == RowSource::Authored
        && model.rows.iter().any(|row| {
            row_ride(row).is_none_or(|id| id == session_id)
                && row
                    .context
                    .as_ref()
                    .and_then(|c| c.lap_number)
                    .is_some_and(|n| window_laps.iter().all(|l| l.lap_number != n))
        })
}

/// The rides `doc`'s authored table rows read beyond the window over
/// `session_id` (whose laps are `lap_ctx.laps`), each with the workbook
/// definitions those tables name. The caller opens each one over its whole
/// recording and hands them to [`evaluate_table_in_window`]. The window's own
/// ride is listed when a row names a lap outside the window. Empty for a
/// workbook with no such rows, which is nearly all of them.
pub fn row_session_demand(
    doc: &WorkbookDoc,
    session_id: &str,
    lap_ctx: &MathLapContext,
) -> BTreeMap<String, BTreeSet<String>> {
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for model in doc.cells.iter().filter_map(|c| c.table.as_ref()) {
        if model.row_source != RowSource::Authored {
            continue;
        }
        let mut rides: BTreeSet<&str> = model.rows.iter().filter_map(row_ride).filter(|id| *id != session_id).collect();
        if leaves_the_window(model, session_id, &lap_ctx.laps) {
            rides.insert(session_id);
        }
        if rides.is_empty() {
            continue;
        }
        let formulas = model
            .columns
            .iter()
            .filter_map(|c| c.template.as_deref())
            .chain(model.cells.iter().flatten().filter_map(|c| c.formula.as_deref()));
        let names: BTreeSet<String> = formulas
            .flat_map(crate::math::channel_refs)
            .filter(|name| doc.defs.iter().any(|d| &d.name == name))
            .collect();
        for ride in rides {
            out.entry(ride.to_string()).or_default().extend(names.iter().cloned());
        }
    }
    out
}

/// Evaluates table `model` in the window `handle`/`lap_ctx` describe: rows
/// planned by C2 §4's `rowSource` rule over the window's laps, each row's
/// `[name]` resolving to `definitions` first. Returns the planned model (the
/// rows actually evaluated) and one result per cell. A `rowSource:
/// "sessions"` table plans no rows here; it is a set table
/// ([`super::set_eval`]).
///
/// An authored row reads the ride and lap its `context` names, from `rides`
/// ([`row_session_demand`]) when that is not in this window. A ride or lap
/// that is not there is an error in the row's cells.
pub fn evaluate_table_in_window(
    model: &TableModel,
    definitions: &DefinitionValues,
    handle: &SessionHandle,
    lap_ctx: &MathLapContext,
    rides: &RowSessions,
) -> (TableModel, Vec<Vec<CellResult>>) {
    let own_id = handle.metadata().session_id;
    let windows = [WindowLaps { session_id: own_id.clone(), laps: lap_ctx.laps.clone() }];
    let (planned, mut bindings) = plan_rows(model, &lap_ctx.laps, &windows);
    let mut data = vec![RowData { handle, definitions, unavailable: None }; planned.rows.len()];
    let mut errors: Vec<Option<String>> = vec![None; planned.rows.len()];
    if model.row_source == RowSource::Authored {
        let own_whole = leaves_the_window(model, &own_id, &lap_ctx.laps);
        for (r, row) in planned.rows.iter().enumerate() {
            let Some(context) = &row.context else { continue };
            let ride = row_ride(row).unwrap_or(&own_id);
            let is_own = ride == own_id;
            if is_own && (context.lap_number.is_none() || !own_whole) {
                continue;
            }
            match rides.get(ride) {
                Some(Ok(other)) => {
                    data[r] = RowData { handle: &other.handle, definitions: &other.definitions, unavailable: None };
                    bindings[r] = RowBinding::default();
                    if let Some(n) = context.lap_number {
                        match other.lap_ctx.laps.iter().find(|l| l.lap_number == n) {
                            Some(lap) => {
                                bindings[r] = RowBinding { window: Some((lap.start_secs, lap.end_secs)), lap: Some(lap.clone()) };
                            }
                            None => errors[r] = Some(format!("ride {ride} has no lap {n}")),
                        }
                    }
                }
                // This ride's own lap, in the window: it needs nothing opened.
                _ if is_own && bindings[r].lap.is_some() => {}
                Some(Err(why)) => errors[r] = Some(why.clone()),
                None if is_own => {
                    errors[r] = Some(format!("lap {} is not in the selection", context.lap_number.unwrap_or_default()));
                }
                None => errors[r] = Some(format!("ride {ride} is not open here")),
            }
        }
    }
    for (row, why) in data.iter_mut().zip(&errors) {
        row.unavailable = why.as_deref();
    }
    let baseline = resolve_baseline_row(&planned, &bindings);
    let results = evaluate_table_with_definitions(&data, &planned, &bindings, baseline);
    (planned, results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::handle::{ChannelInput, SessionMetaInput};
    use crate::table::{Cell, Column, Row};
    use crate::workbook::v3::{eval_cells, parse_workbook};

    fn channel(id: &str, samples: Vec<f64>) -> ChannelInput {
        let t_us = (0..samples.len() as i64).map(|i| i * 1_000_000).collect();
        ChannelInput { channel_id: id.into(), sample_rate_hz: 1.0, samples, t_us, source_kind: "test".into() }
    }

    fn handle(samples: Vec<f64>) -> SessionHandle {
        SessionHandle::from_channels(
            SessionMetaInput { session_id: "s1".into(), device_id: None, timestamp_utc_ms: 0, config_checksum: None },
            vec![channel("Fork", samples), channel("Speed", vec![1.0, 2.0, 3.0])],
        )
    }

    fn one_row_table(template: &str) -> TableModel {
        TableModel {
            columns: vec![Column { id: "c0".into(), name: Some("x".into()), template: Some(template.into()) }],
            rows: vec![Row { id: "r0".into(), context: None }],
            cells: vec![vec![Cell::default()]],
            row_source: Default::default(),
            main_row_id: None,
            row_group: None,
        }
    }

    const MD: &str = "---\nid: 9f3c1e2d-4b6a-4f1c-9c3d-2a7e8f9b0c1d\nname: T\n---\n\n```math id=aaaaaaaa\nfork_max = max([Fork])\nSpeed = 42\ndoubled = [Fork] * 2\n```\n";

    #[test]
    fn table_template_naming_a_definition_reads_the_definition_not_an_unknown_channel() {
        // Arrange
        let h = handle(vec![1.0, 5.0, 3.0]);
        let (doc, structural) = parse_workbook(MD).unwrap();
        let cells = eval_cells(&doc, &structural, &h, &MathLapContext::empty());

        // Act
        let (_, results) =
            evaluate_table_in_window(&one_row_table("[fork_max] + 1"), &definition_values(&cells), &h, &MathLapContext::empty(), &RowSessions::new());

        // Assert
        assert_eq!(results[0][0], CellResult { value: Some(6.0), error: None });
    }

    #[test]
    fn table_template_a_full_rate_definition_is_reduced_in_the_cell() {
        // Arrange
        let h = handle(vec![1.0, 5.0, 3.0]);
        let (doc, structural) = parse_workbook(MD).unwrap();
        let cells = eval_cells(&doc, &structural, &h, &MathLapContext::empty());

        // Act
        let (_, results) =
            evaluate_table_in_window(&one_row_table("max([doubled])"), &definition_values(&cells), &h, &MathLapContext::empty(), &RowSessions::new());

        // Assert
        assert_eq!(results[0][0].value, Some(10.0));
    }

    #[test]
    fn table_template_a_definition_named_like_a_channel_wins_over_the_channel() {
        // Arrange
        let h = handle(vec![1.0, 5.0, 3.0]);
        let (doc, structural) = parse_workbook(MD).unwrap();
        let cells = eval_cells(&doc, &structural, &h, &MathLapContext::empty());

        // Act
        let (_, results) =
            evaluate_table_in_window(&one_row_table("max([Speed])"), &definition_values(&cells), &h, &MathLapContext::empty(), &RowSessions::new());

        // Assert
        assert_eq!(results[0][0].value, Some(42.0));
    }

    #[test]
    fn table_template_a_failed_definition_named_like_a_channel_is_its_error_never_the_channel() {
        // Arrange — `Speed` fails (unknown function), and a `Speed` channel exists.
        let md = MD.replace("Speed = 42", "Speed = nosuchfn(1)");
        let h = handle(vec![1.0, 5.0, 3.0]);
        let (doc, structural) = parse_workbook(&md).unwrap();
        let cells = eval_cells(&doc, &structural, &h, &MathLapContext::empty());

        // Act
        let (_, results) =
            evaluate_table_in_window(&one_row_table("max([Speed])"), &definition_values(&cells), &h, &MathLapContext::empty(), &RowSessions::new());

        // Assert
        assert_eq!(results[0][0].value, None);
        assert!(results[0][0].error.as_deref().unwrap().starts_with("[Speed] failed:"), "{:?}", results[0][0]);
    }

    #[test]
    fn definition_values_a_duplicated_name_whose_first_definition_failed_keeps_the_failure() {
        // Arrange
        let md = "---\nid: 9f3c1e2d-4b6a-4f1c-9c3d-2a7e8f9b0c1d\nname: T\n---\n\n```math id=aaaaaaaa\nSpeed = nosuchfn(1)\n```\n\n```math id=bbbbbbbb\nSpeed = 7\n```\n";
        let h = handle(vec![1.0]);
        let (doc, structural) = parse_workbook(md).unwrap();
        let cells = eval_cells(&doc, &structural, &h, &MathLapContext::empty());

        // Act
        let defs = definition_values(&cells);

        // Assert
        assert!(defs.0["Speed"].is_err());
    }

    #[test]
    fn table_template_a_name_that_is_no_definition_still_reads_the_channel() {
        // Arrange
        let h = handle(vec![1.0, 5.0, 3.0]);

        // Act
        let (_, results) = evaluate_table_in_window(
            &one_row_table("max([Fork])"),
            &DefinitionValues::default(),
            &h,
            &MathLapContext::empty(),
            &RowSessions::new(),
        );

        // Assert
        assert_eq!(results[0][0].value, Some(5.0));
    }

    /// A lap `n` spanning `[start, end)` seconds.
    fn lap(n: u32, start: f64, end: f64) -> LapSpan {
        LapSpan { lap_number: n, start_secs: start, end_secs: end, lap_time_secs: end - start, sectors: vec![], excluded: false }
    }

    fn laps(laps: Vec<LapSpan>) -> MathLapContext {
        MathLapContext { laps, ..MathLapContext::empty() }
    }

    /// A one-column table of `template`, one row per `(ride, lap)`.
    fn bound_table(template: &str, rows: &[(&str, Option<u32>)]) -> TableModel {
        TableModel {
            rows: rows
                .iter()
                .map(|(id, n)| Row {
                    id: format!("{id}-{n:?}"),
                    context: Some(crate::table::RowContext { session_id: id.to_string(), lap_number: *n }),
                })
                .collect(),
            cells: vec![vec![Cell::default()]; rows.len()],
            ..one_row_table(template)
        }
    }

    /// The workbook `MD` evaluated over a whole ride, as a caller opens one.
    fn ride(samples: Vec<f64>, spans: Vec<LapSpan>) -> RowSession {
        let h = handle(samples);
        let (doc, structural) = parse_workbook(MD).unwrap();
        let definitions = definition_values(&eval_cells(&doc, &structural, &h, &MathLapContext::empty()));
        RowSession { handle: h, lap_ctx: laps(spans), definitions }
    }

    #[test]
    fn table_rows_bound_to_two_rides_each_read_their_own_ride_and_lap() {
        // Arrange: lap 1 is a different stretch and a different ride per row.
        let own = ride(vec![1.0, 2.0, 3.0, 4.0], vec![lap(1, 0.0, 1.0)]);
        let rides = RowSessions::from([("s2".to_string(), Ok(ride(vec![10.0, 20.0, 30.0, 40.0], vec![lap(1, 2.0, 3.0)])))]);
        let rows = [("s1", Some(1)), ("s2", Some(1)), ("s2", None)];

        // Act
        let raw = evaluate_table_in_window(&bound_table("max([Fork])", &rows), &own.definitions, &own.handle, &own.lap_ctx, &rides).1;
        let defs = evaluate_table_in_window(&bound_table("max([doubled])", &rows), &own.definitions, &own.handle, &own.lap_ctx, &rides).1;

        // Assert
        assert_eq!(raw.iter().map(|r| r[0].value).collect::<Vec<_>>(), [Some(2.0), Some(40.0), Some(40.0)]);
        assert_eq!(defs.iter().map(|r| r[0].value).collect::<Vec<_>>(), [Some(4.0), Some(80.0), Some(80.0)]);
    }

    #[test]
    fn table_row_whose_ride_or_lap_is_missing_is_an_error_never_another_rides_number() {
        // Arrange
        let own = ride(vec![1.0, 2.0], vec![lap(1, 0.0, 1.0)]);
        let rides = RowSessions::from([
            ("gone".to_string(), Err("ride gone is not on this device".to_string())),
            ("s2".to_string(), Ok(ride(vec![5.0, 6.0], vec![lap(1, 0.0, 1.0)]))),
        ]);
        let table = bound_table("max([Fork])", &[("gone", Some(1)), ("s2", Some(7)), ("unasked", Some(1)), ("s1", Some(9))]);

        // Act
        let (_, results) = evaluate_table_in_window(&table, &own.definitions, &own.handle, &own.lap_ctx, &rides);

        // Assert
        assert!(results.iter().all(|r| r[0].value.is_none()), "{results:?}");
        assert_eq!(results[0][0].error.as_deref(), Some("ride gone is not on this device"));
        assert_eq!(results[1][0].error.as_deref(), Some("ride s2 has no lap 7"));
        assert!(results[2][0].error.is_some() && results[3][0].error.is_some());
    }

    #[test]
    fn table_of_a_rides_laps_with_one_lap_selected_reads_the_same_as_with_the_whole_ride() {
        // Arrange
        let spans = vec![lap(1, 0.0, 1.0), lap(2, 2.0, 3.0)];
        let samples = vec![1.0, 2.0, 3.0, 4.0];
        let whole = ride(samples.clone(), spans.clone());
        let rides = RowSessions::from([("s1".to_string(), Ok(ride(samples, spans.clone())))]);
        let table = bound_table("max([doubled])", &[("s1", Some(1)), ("s1", Some(2))]);
        // Lap 2 selected: its window's own definitions hold something else.
        let windowed = DefinitionValues(HashMap::from([("doubled".to_string(), Err("not this one".to_string()))]));

        // Act
        let all = evaluate_table_in_window(&table, &whole.definitions, &whole.handle, &whole.lap_ctx, &RowSessions::new()).1;
        let one = evaluate_table_in_window(&table, &windowed, &whole.handle, &laps(vec![spans[1].clone()]), &rides).1;

        // Assert
        assert_eq!(all, one);
        assert_eq!(all[0][0].value, Some(4.0));
    }

    #[test]
    fn row_session_demand_lists_other_rides_and_laps_outside_the_window_with_the_definitions_read() {
        // Arrange
        let md = |rows: &str| {
            format!("{MD}\n```table id=bbbbbbbb\n{{\"columns\":[{{\"id\":\"c\",\"template\":\"max([doubled])-min([Fork])\"}}],\"rows\":[{rows}],\"cells\":[[{{}}]]}}\n```\n")
        };
        let doc = |rows: &str| parse_workbook(&md(rows)).unwrap().0;
        let window = laps(vec![lap(2, 0.0, 1.0)]);
        let names = BTreeSet::from(["doubled".to_string()]);

        // Act / Assert
        let other = doc(r#"{"id":"r","context":{"sessionId":"s2","lapNumber":1}}"#);
        assert_eq!(row_session_demand(&other, "s1", &window), BTreeMap::from([("s2".to_string(), names.clone())]));
        let outside = doc(r#"{"id":"r","context":{"sessionId":"s1","lapNumber":1}}"#);
        assert_eq!(row_session_demand(&outside, "s1", &window), BTreeMap::from([("s1".to_string(), names)]));
        let inside = doc(r#"{"id":"r","context":{"sessionId":"s1","lapNumber":2}}"#);
        assert!(row_session_demand(&inside, "s1", &window).is_empty());
    }
}
