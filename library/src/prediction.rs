//! What a setup change was expected to do, written down before the ride, and
//! whether the ride agreed.
//!
//! A [`Prediction`] names a metric (a maths expression that reduces a lap to
//! one number), the change expected in it, the laps it is measured against
//! and what made it. It lives in the bike's file beside the log entry that
//! makes the change, and is never edited: a wrong one goes with its note.
//!
//! [`check`] measures the metric lap by lap before and after the change and
//! compares the means with Student's two-sample t interval at 95 %, one
//! spread shared by both sides (so one lap on one side can lean on the
//! other's). It assumes laps vary independently and equally on both sides;
//! what differs between days (trail, weather, tyres, rider) is not in that
//! spread, and the result says so when the laps come from different rides.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use idl_rs::math::eval::evaluate_scalar;
use idl_rs::math::units::{UnitLabel, UnknownReason};
use idl_rs::store::parquet::read_session_metadata;
use idl_rs::store::session_json::{effective_start_ms, read_session_json, SessionJson};
use idl_rs::workbook::v3::resolve::resolve_workbook_units;
use idl_rs::workbook::v3::MathCellDef;

use crate::bikelog::{is_valid_id, read_bike_file, running_sheet, save_prediction, BikeFile, BikeLogError, BikeLogErrorKind};
use crate::session_context::{open_library_session, whole_session_bounds, window_lap_context};

/// The expected effect of one setup change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Prediction {
    /// Unique id; sorts by creation time.
    pub prediction_id: String,
    /// The log entry that makes the change.
    pub entry_id: String,
    /// When it was written, UTC ms.
    pub created_at_ms: i64,
    /// A maths expression that gives one number for a lap, e.g.
    /// `max([Rear travel (mm)])`.
    pub metric: String,
    /// The metric's unit; "" for a ratio or a count.
    pub unit: String,
    /// What the metric is expected to do.
    pub expected: Expected,
    /// Half-width of the range expected with about 95 % confidence, in `unit`.
    pub uncertainty: f64,
    /// The laps before the change it is measured against.
    pub baseline: Baseline,
    /// What made it.
    pub model: PredictionModel,
    /// The conversation holding the reasoning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation_id: Option<String>,
}

/// An expected change (after less before) or an expected value after.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Expected {
    /// After less before.
    Change(f64),
    /// The value after.
    Value(f64),
}

/// The laps a change is measured against.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Baseline {
    /// The ride.
    pub session_id: String,
    /// Its laps, 1-based; empty for a ride without laps, taken whole.
    #[serde(default)]
    pub laps: Vec<u32>,
}

/// What made a prediction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionModel {
    /// The command run, or a few words for a judgement.
    pub command: String,
    /// The engine's version then.
    pub engine_version: String,
}

/// The union of two copies' predictions, by id. They are never edited, so
/// the same id is the same prediction.
pub fn merge_predictions(a: &[Prediction], b: &[Prediction]) -> Vec<Prediction> {
    let by_id: BTreeMap<&str, &Prediction> = b.iter().chain(a).map(|p| (p.prediction_id.as_str(), p)).collect();
    by_id.into_values().cloned().collect()
}

/// Why a prediction could not be made or checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictionErrorKind {
    /// No such bike, entry, ride or prediction, or nothing ridden since.
    NotFound,
    /// The prediction doesn't make sense as given.
    Invalid,
    /// The metric can't be measured.
    Metric,
    /// Reading or writing failed.
    Io,
}

/// A failure, with a sentence for the user.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionError {
    /// What kind.
    pub kind: PredictionErrorKind,
    /// What happened.
    pub message: String,
}

impl std::fmt::Display for PredictionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PredictionError {}

fn err(kind: PredictionErrorKind, message: impl Into<String>) -> PredictionError {
    PredictionError { kind, message: message.into() }
}

impl From<BikeLogError> for PredictionError {
    fn from(e: BikeLogError) -> Self {
        let kind = if e.kind == BikeLogErrorKind::InvalidId { PredictionErrorKind::NotFound } else { PredictionErrorKind::Io };
        err(kind, e.message)
    }
}

/// The metric over one lap.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LapValue {
    /// The ride.
    pub session_id: String,
    /// The lap, 1-based; none for a ride without laps, taken whole.
    pub lap: Option<u32>,
    /// The metric; none where the lap has no data for it.
    pub value: Option<f64>,
}

/// One side of the comparison.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Side {
    /// Every lap measured.
    pub laps: Vec<LapValue>,
    /// Mean of the laps with a value.
    pub mean: f64,
    /// Lap-to-lap standard deviation; none under two laps.
    pub sd: Option<f64>,
}

impl Side {
    fn new(laps: Vec<LapValue>) -> Option<Side> {
        let v: Vec<f64> = laps.iter().filter_map(|l| l.value).collect();
        if v.is_empty() {
            return None;
        }
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let sd = (v.len() > 1).then(|| (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt());
        Some(Side { laps, mean, sd })
    }

    /// Laps with a value.
    fn n(&self) -> usize {
        self.laps.iter().filter(|l| l.value.is_some()).count()
    }
}

/// Whether the ride agreed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// The measured change agrees with the predicted one, and the laps are
    /// steady enough to tell.
    Matched,
    /// The measured change and the predicted one don't overlap.
    Missed,
    /// Lap-to-lap variation is too large, or the laps too few, to say.
    NotDistinguishable,
}

impl Verdict {
    /// In words.
    pub fn as_str(self) -> &'static str {
        match self {
            Verdict::Matched => "matched",
            Verdict::Missed => "missed",
            Verdict::NotDistinguishable => "not distinguishable from normal variation",
        }
    }
}

/// A prediction against the rides since.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Check {
    /// The prediction.
    pub prediction: Prediction,
    /// Before the change.
    pub before: Side,
    /// After it, up to the bike's next setup change.
    pub after: Side,
    /// `after`'s mean less `before`'s.
    pub measured_change: f64,
    /// The change the prediction expects.
    pub expected_change: f64,
    /// Half-width of the measured change's 95 % interval; none with one lap a side.
    pub noise: Option<f64>,
    /// Whether they agree.
    pub verdict: Verdict,
    /// Why, in a sentence.
    pub reason: String,
    /// What else could explain the difference.
    pub cautions: Vec<String>,
}

/// Student's t, 97.5 % quantile, for `df` degrees of freedom from 1.
fn t_975(df: usize) -> f64 {
    const T: [f64; 30] = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
        2.045, 2.042,
    ];
    // past the table the first term of its expansion in 1/df is good to 0.002
    T.get(df.saturating_sub(1)).copied().unwrap_or(1.960 + 2.372 / df as f64)
}

/// The 95 % half-width of the difference of two means of `n` laps, the lap
/// spread pooled over both sides; none without two laps on either side.
fn noise(n: [usize; 2], sd: [Option<f64>; 2]) -> Option<f64> {
    let df = (n[0] + n[1]).checked_sub(2).filter(|d| *d > 0)?;
    let squares: f64 = n.iter().zip(sd).map(|(n, sd)| sd.map_or(0.0, |s| s * s * (n - 1) as f64)).sum();
    Some(t_975(df) * (squares / df as f64 * (1.0 / n[0] as f64 + 1.0 / n[1] as f64)).sqrt())
}

/// The verdict on a measured change `d` ± `noise` against an expected one
/// `e` ± `u`, and why.
fn judge(d: f64, noise: Option<f64>, e: f64, u: f64, unit: &str) -> (Verdict, String) {
    let Some(h) = noise else {
        return (Verdict::NotDistinguishable, "one lap on each side: nothing shows how much this number varies from lap to lap".into());
    };
    let measured = format!("measured {d:+.3} ± {h:.3} {unit}");
    let expected = format!("expected {e:+.3} ± {u:.3} {unit}");
    if (d - e).abs() > h + u {
        return (Verdict::Missed, format!("{measured} and {expected} don't overlap"));
    }
    // a predicted effect has to stand clear of none, a predicted non-effect has to be pinned as tightly as it was stated
    let told_apart = if e.abs() > u { d.abs() > h && h <= e.abs() } else { h <= u };
    if told_apart {
        (Verdict::Matched, format!("{measured} agrees with {expected}"))
    } else {
        (Verdict::NotDistinguishable, format!("{measured} covers {expected}, but is too wide to tell it from {}; more laps narrow it", if e.abs() > u { "no change or a much larger one" } else { "a real change" }))
    }
}

/// One lap (or a whole ride without laps) that can be measured.
#[derive(Debug, Clone)]
struct RideLap {
    lap: Option<u32>,
    start_ms: i64,
    /// The track it was ridden on, when known.
    track: Option<String>,
    /// Seconds in the ride.
    bounds: (f64, f64),
}

fn session_doc(data_root: &Path, session_id: &str) -> Result<SessionJson, PredictionError> {
    if !is_valid_id(session_id) {
        return Err(err(PredictionErrorKind::NotFound, format!("{session_id:?} is not a session id")));
    }
    read_session_json(&data_root.join("sessions").join(session_id).join("session.json")).map_err(|e| err(PredictionErrorKind::NotFound, format!("no session {session_id}: {}", e.message)))
}

/// A ride's laps, out, in and ignored ones left out.
fn ride_laps(data_root: &Path, session_id: &str, doc: &SessionJson) -> Result<Vec<RideLap>, PredictionError> {
    let dir = data_root.join("sessions").join(session_id);
    if doc.laps.is_empty() {
        let io = |m: String| err(PredictionErrorKind::Io, format!("{session_id}: {m}"));
        let start = read_session_metadata(&dir.join("data.parquet")).map_err(|e| io(e.message))?.timestamp_utc_ms;
        let bounds = whole_session_bounds(&dir).map_err(|e| io(e.message))?;
        return Ok(vec![RideLap { lap: None, start_ms: effective_start_ms(doc, start), track: None, bounds }]);
    }
    let track = |at: i64| doc.track_visits.iter().find(|v| (v.start_timestamp_ms..=v.end_timestamp_ms).contains(&at)).map(|v| v.track_id.clone());
    Ok(doc
        .laps
        .iter()
        .filter(|l| l.kind.is_normal() && !doc.ignored_lap_numbers.contains(&l.lap_number))
        .map(|l| RideLap { lap: Some(l.lap_number), start_ms: l.start_timestamp_ms, track: track((l.start_timestamp_ms + l.end_timestamp_ms) / 2), bounds: (l.start_time_secs, l.end_time_secs) })
        .collect())
}

/// `metric` over each of `laps`, and its unit as the engine knows it.
fn measure(data_root: &Path, session_id: &str, doc: &SessionJson, laps: &[RideLap], metric: &str) -> Result<(Vec<LapValue>, UnitLabel), PredictionError> {
    let (handle, _) = open_library_session(data_root, session_id).map_err(|e| err(PredictionErrorKind::Io, format!("{session_id}: {}", e.message)))?;
    let values = laps
        .iter()
        .map(|l| {
            let v = evaluate_scalar(metric, &handle, &window_lap_context(data_root, Some(doc), l.bounds)).map_err(|e| err(PredictionErrorKind::Metric, format!("{metric} over {session_id}{}: {}", l.lap.map_or(String::new(), |n| format!(" lap {n}")), e.message)))?;
            Ok(LapValue { session_id: session_id.to_string(), lap: l.lap, value: Some(v).filter(|v| v.is_finite()) })
        })
        .collect::<Result<Vec<_>, PredictionError>>()?;
    let def = MathCellDef { cell_id: String::new(), name: "metric".into(), expr_text: metric.to_string(), label: None, unit_annotation: None, order: 0 };
    let unit = resolve_workbook_units(&[def], &Default::default(), &handle).into_values().next().map_or(UnitLabel::Unknown { reason: UnknownReason::NoSourceUnit.describe() }, |(u, _)| UnitLabel::from(&u));
    Ok((values, unit))
}

/// The setup at `at_ms`, without what doesn't change how the bike rides:
/// sag readings and notes.
fn setup_at(file: &BikeFile, at_ms: i64) -> BTreeMap<String, serde_json::Value> {
    let mut v = running_sheet(&file.entries, at_ms).values;
    v.retain(|k, _| !k.ends_with(".sag_mm") && !k.ends_with(".notes"));
    v
}

/// The keys that differ between two setups.
fn differing(a: &BTreeMap<String, serde_json::Value>, b: &BTreeMap<String, serde_json::Value>) -> BTreeSet<String> {
    a.keys().chain(b.keys()).filter(|k| a.get(*k) != b.get(*k)).cloned().collect()
}

/// When the change in `entry_id` was made, UTC ms.
fn change_time(file: &BikeFile, entry_id: &str) -> Result<i64, PredictionError> {
    file.entries
        .iter()
        .find(|e| e.entry_id == entry_id)
        .and_then(|e| e.current())
        .filter(|v| !v.deleted)
        .map(|v| v.at_ms)
        .ok_or_else(|| err(PredictionErrorKind::NotFound, format!("{} has no log entry {entry_id:?}, or it was deleted", file.bike.bike_id)))
}

/// What [`predict`] is given.
#[derive(Debug, Clone)]
pub struct NewPrediction {
    /// The log entry that makes the change.
    pub entry_id: String,
    /// See [`Prediction::metric`].
    pub metric: String,
    /// The unit; none takes the engine's.
    pub unit: Option<String>,
    /// See [`Prediction::expected`].
    pub expected: Expected,
    /// See [`Prediction::uncertainty`].
    pub uncertainty: f64,
    /// The ride before the change.
    pub baseline_session: String,
    /// Its laps to measure against; none given, all of them.
    pub baseline_laps: Vec<u32>,
    /// See [`PredictionModel::command`].
    pub command: String,
    /// See [`Prediction::conversation_id`].
    pub conversation_id: Option<String>,
}

/// A prediction written down, with the metric before the change.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Predicted {
    /// The prediction.
    pub prediction: Prediction,
    /// The metric over the baseline laps.
    pub before: Side,
    /// The smallest change as many laps again could tell from none; none
    /// with one lap.
    pub smallest_visible_change: Option<f64>,
}

/// Records what the change in a log entry is expected to do. The metric is
/// measured over the baseline laps first, so one that can't be measured is
/// refused here, not after the ride. With `dry_run` nothing is written.
pub fn predict(data_root: &Path, bike_id: &str, new: &NewPrediction, now_ms: i64, dry_run: bool) -> Result<Predicted, PredictionError> {
    let invalid = |m: String| err(PredictionErrorKind::Invalid, m);
    let file = read_bike_file(data_root, bike_id)?;
    let change_ms = change_time(&file, &new.entry_id)?;
    let (Expected::Change(x) | Expected::Value(x)) = new.expected;
    if !x.is_finite() || !(new.uncertainty.is_finite() && new.uncertainty > 0.0) {
        return Err(invalid("a prediction needs a finite expected number and an uncertainty above 0".into()));
    }
    let id = &new.baseline_session;
    let doc = session_doc(data_root, id)?;
    if doc.bike_id != bike_id {
        return Err(invalid(format!("{id} was not ridden on {bike_id} (its bike: {:?}); set it with `session set-meta --bike-id`", doc.bike_id)));
    }
    let mut laps = ride_laps(data_root, id, &doc)?;
    if !new.baseline_laps.is_empty() {
        if let Some(n) = new.baseline_laps.iter().find(|n| !laps.iter().any(|l| l.lap == Some(**n))) {
            return Err(invalid(format!("{id} has no counted lap {n} (out, in and ignored laps don't count)")));
        }
        laps.retain(|l| l.lap.is_some_and(|n| new.baseline_laps.contains(&n)));
        if let Some(l) = laps.iter().find(|l| l.start_ms >= change_ms) {
            return Err(invalid(format!("lap {} was ridden after the change: a baseline comes before it", l.lap.unwrap_or(0))));
        }
    }
    laps.retain(|l| l.start_ms < change_ms);
    if laps.is_empty() {
        return Err(invalid(format!("{id} has no counted laps before the change")));
    }
    if laps.iter().map(|l| &l.track).collect::<BTreeSet<_>>().len() > 1 {
        return Err(invalid(format!("{id}'s laps are on different tracks: name the laps of one")));
    }

    let (values, engine_unit) = measure(data_root, id, &doc, &laps, &new.metric)?;
    let before = Side::new(values).ok_or_else(|| err(PredictionErrorKind::Metric, format!("{} has no value over any baseline lap", new.metric)))?;
    let unit = match (&new.unit, engine_unit) {
        (Some(u), UnitLabel::Known { text }) if *u != text => return Err(invalid(format!("{} is in {text}, not {u}", new.metric))),
        (_, UnitLabel::Known { text }) => text,
        (Some(u), _) => u.clone(),
        (None, UnitLabel::Dimensionless) => String::new(),
        (None, UnitLabel::Unknown { reason }) => return Err(invalid(format!("the unit of {} isn't known ({reason}): give it", new.metric))),
    };
    let prediction = Prediction {
        prediction_id: crate::bikelog::new_id(now_ms),
        entry_id: new.entry_id.clone(),
        created_at_ms: now_ms,
        metric: new.metric.clone(),
        unit,
        expected: new.expected,
        uncertainty: new.uncertainty,
        baseline: Baseline { session_id: id.clone(), laps: laps.iter().filter_map(|l| l.lap).collect() },
        model: PredictionModel { command: new.command.clone(), engine_version: env!("CARGO_PKG_VERSION").to_string() },
        conversation_id: new.conversation_id.clone(),
    };
    if !dry_run {
        save_prediction(data_root, bike_id, &prediction)?;
    }
    let smallest_visible_change = noise([before.n(); 2], [before.sd; 2]);
    Ok(Predicted { prediction, before, smallest_visible_change })
}

/// Measures prediction `prediction_id` against the laps ridden since its
/// change, on the baseline's track and up to the bike's next setup change;
/// with `sessions`, only those rides.
pub fn check(data_root: &Path, bike_id: &str, prediction_id: &str, sessions: &[String]) -> Result<Check, PredictionError> {
    let file = read_bike_file(data_root, bike_id)?;
    let p = file.predictions.iter().find(|p| p.prediction_id == prediction_id).cloned().ok_or_else(|| err(PredictionErrorKind::NotFound, format!("{bike_id} has no prediction {prediction_id:?}")))?;
    let change_ms = change_time(&file, &p.entry_id)?;
    let setup = setup_at(&file, change_ms);
    let next_change_ms = file
        .entries
        .iter()
        .filter_map(|e| e.current().filter(|v| !v.deleted).map(|v| v.at_ms))
        .filter(|&at| at > change_ms && setup_at(&file, at) != setup)
        .min()
        .unwrap_or(i64::MAX);

    let base_id = &p.baseline.session_id;
    let doc = session_doc(data_root, base_id)?;
    let whole = p.baseline.laps.is_empty();
    let base: Vec<RideLap> = ride_laps(data_root, base_id, &doc)?.into_iter().filter(|l| l.lap.map_or(whole, |n| p.baseline.laps.contains(&n))).collect();
    let Some(first) = base.first() else {
        return Err(err(PredictionErrorKind::NotFound, format!("{base_id} no longer has the baseline laps {:?}", p.baseline.laps)));
    };
    let before = Side::new(measure(data_root, base_id, &doc, &base, &p.metric)?.0).ok_or_else(|| err(PredictionErrorKind::Metric, format!("{} has no value over any baseline lap", p.metric)))?;

    let ids: Vec<String> = if sessions.is_empty() {
        let mut ids: Vec<String> = std::fs::read_dir(data_root.join("sessions")).into_iter().flatten().flatten().filter_map(|d| d.file_name().into_string().ok()).collect();
        ids.sort_unstable();
        ids
    } else {
        sessions.to_vec()
    };
    let mut after = Vec::new();
    let mut first_after_ms = i64::MAX;
    for id in &ids {
        let doc = match session_doc(data_root, id) {
            Ok(d) if d.bike_id == bike_id => d,
            Ok(d) if !sessions.is_empty() => return Err(err(PredictionErrorKind::Invalid, format!("{id} was not ridden on {bike_id} (its bike: {:?})", d.bike_id))),
            Err(e) if !sessions.is_empty() => return Err(e),
            _ => continue,
        };
        // a ride whose data is on another device can't be measured here
        if !data_root.join("sessions").join(id).join("data.parquet").is_file() {
            continue;
        }
        let laps: Vec<RideLap> = ride_laps(data_root, id, &doc)?.into_iter().filter(|l| l.start_ms >= change_ms && l.start_ms < next_change_ms && l.lap.is_none() == whole && l.track == first.track).collect();
        let Some(start) = laps.iter().map(|l| l.start_ms).min() else { continue };
        first_after_ms = first_after_ms.min(start);
        after.extend(measure(data_root, id, &doc, &laps, &p.metric)?.0);
    }
    let after = Side::new(after).ok_or_else(|| {
        err(PredictionErrorKind::NotFound, format!("nothing to check yet: no counted lap on {bike_id}{} between this change and the next has a value for {}", first.track.as_ref().map_or(String::new(), |t| format!(" on track {t}")), p.metric))
    })?;

    let measured_change = after.mean - before.mean;
    let expected_change = match p.expected {
        Expected::Change(c) => c,
        Expected::Value(v) => v - before.mean,
    };
    let noise = noise([before.n(), after.n()], [before.sd, after.sd]);
    let (verdict, reason) = judge(measured_change, noise, expected_change, p.uncertainty, &p.unit);

    let mut cautions = Vec::new();
    if p.created_at_ms >= first_after_ms {
        cautions.push("the prediction was written after the ride it is checked against".to_string());
    }
    let mut others = differing(&setup_at(&file, first.start_ms), &setup);
    for k in differing(&setup_at(&file, change_ms - 1), &setup) {
        others.remove(&k);
    }
    if !others.is_empty() {
        cautions.push(format!("the setup differs in more than this change: {}", others.into_iter().collect::<Vec<_>>().join(", ")));
    }
    if after.laps.iter().any(|l| &l.session_id != base_id) {
        cautions.push("before and after are different rides: trail, weather and rider differences between them are not in the lap-to-lap spread".to_string());
    }
    if first.track.is_none() {
        cautions.push("the baseline is on no known track, so nothing says the laps after are the same trail".to_string());
    }
    let missing = before.laps.iter().chain(&after.laps).filter(|l| l.value.is_none()).count();
    if missing > 0 {
        cautions.push(format!("{missing} lap(s) had no value for the metric and are left out"));
    }
    Ok(Check { prediction: p, before, after, measured_change, expected_change, noise, verdict, reason, cautions })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bikelog::{new_note, save_bike, save_bike_file, save_entry, Bike};
    use idl_rs::session::{Channel, RawColumn, Session, SourceFormat, TimestampSource};
    use idl_rs::store::session_json::{empty_session_json, LapJson, TrackVisitJson};
    use serde_json::json;
    use std::path::PathBuf;

    /// Seconds in each lap a test ride has.
    const LAP_S: i64 = 10;
    const CHANGE_MS: i64 = 1_000_000;

    fn root() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("idl-prediction-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        save_bike(&dir, &Bike { bike_id: "gt".into(), name: "GT".into(), name_updated_at_ms: 1, ..Default::default() }).unwrap();
        dir
    }

    /// A ride on `gt` from `start_ms` whose `Travel` peaks at each of `peaks` in turn, one lap each.
    fn ride(root: &Path, id: &str, start_ms: i64, track: &str, peaks: &[f64]) {
        let samples: Vec<f64> = peaks.iter().flat_map(|p| (0..LAP_S).map(move |i| if i == LAP_S / 2 { *p } else { 1.0 })).collect();
        let session = Session {
            session_id: id.to_string(),
            device_id: None,
            timestamp_utc_ms: start_ms,
            timestamp_source: TimestampSource::Header,
            config_checksum: None,
            source_format: SourceFormat::Idl0,
            blob_sha256: format!("blob-{id}"),
            channels: vec![Channel {
                channel_id: "Travel".to_string(),
                t_us: (0..samples.len() as i64).map(|i| i * 1_000_000).collect(),
                t_recorded_us: None,
                nominal_rate_hz: 1.0,
                column: RawColumn::F64(samples),
                source_kind: "test".to_string(),
                unit: "mm".to_string(),
                gaps: Vec::new(),
            }],
        };
        idl_rs::store::parquet::write_session_parquet(root, &session, "0.1.0").unwrap();
        let mut doc = empty_session_json(id);
        doc.bike_id = "gt".into();
        let span = |i: i64| (i * LAP_S, (i + 1) * LAP_S);
        doc.laps = (0..peaks.len() as i64)
            .map(|i| {
                let (a, b) = span(i);
                LapJson { lap_number: i as u32 + 1, kind: Default::default(), start_timestamp_ms: start_ms + a * 1000, end_timestamp_ms: start_ms + b * 1000, raw_elapsed_ms: LAP_S * 1000, lap_time_ms: LAP_S * 1000, start_time_secs: a as f64, end_time_secs: b as f64, sectors: Vec::new(), neutral_zone_visits: Vec::new() }
            })
            .collect();
        doc.track_visits = vec![TrackVisitJson { visit_id: format!("v-{id}"), track_id: track.into(), start_timestamp_ms: start_ms, end_timestamp_ms: start_ms + peaks.len() as i64 * LAP_S * 1000, laps: Vec::new() }];
        std::fs::write(root.join("sessions").join(id).join("session.json"), serde_json::to_vec(&doc).unwrap()).unwrap();
    }

    fn change(root: &Path, key: &str, value: i64, at_ms: i64) -> String {
        save_entry(root, &new_note("gt", "", [(key.to_string(), json!(value))].into(), at_ms, "test", at_ms)).unwrap().entry_id
    }

    fn expecting(entry_id: &str, change: f64, uncertainty: f64) -> NewPrediction {
        NewPrediction {
            entry_id: entry_id.to_string(),
            metric: "max([Travel])".into(),
            unit: None,
            expected: Expected::Change(change),
            uncertainty,
            baseline_session: "before".into(),
            baseline_laps: Vec::new(),
            command: "sim run gt --set shock.psi=210".into(),
            conversation_id: Some("chat-1".into()),
        }
    }

    /// A baseline, a change, the rides after, and the check of the prediction.
    fn checked(before: &[f64], after: &[f64], change_by: f64, uncertainty: f64) -> Check {
        let root = root();
        ride(&root, "before", 100_000, "hill", before);
        let entry = change(&root, "shock.psi", 210, CHANGE_MS);
        let made = predict(&root, "gt", &expecting(&entry, change_by, uncertainty), CHANGE_MS, false).unwrap();
        ride(&root, "after", 2_000_000, "hill", after);
        let c = check(&root, "gt", &made.prediction.prediction_id, &[]).unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        c
    }

    #[test]
    fn check_a_clear_change_as_predicted_is_matched() {
        // Arrange / Act
        let c = checked(&[150.0, 151.0, 149.0], &[140.0, 141.0, 139.0], -10.0, 3.0);

        // Assert
        assert_eq!(c.verdict, Verdict::Matched, "{}", c.reason);
        assert!((c.measured_change + 10.0).abs() < 1e-9);
        assert_eq!((c.before.sd, c.after.sd), (Some(1.0), Some(1.0)));
        // t(4) = 2.776 times sqrt(2/3)
        assert!((c.noise.unwrap() - 2.776 * (2.0_f64 / 3.0).sqrt()).abs() < 1e-9);
        assert_eq!(c.prediction.unit, "mm");
        assert_eq!(c.cautions.len(), 1, "{:?}", c.cautions);
    }

    #[test]
    fn check_a_clear_change_the_other_way_is_missed() {
        // Arrange / Act
        let c = checked(&[150.0, 151.0, 149.0], &[156.0, 157.0, 155.0], -10.0, 3.0);

        // Assert
        assert_eq!(c.verdict, Verdict::Missed, "{}", c.reason);
    }

    #[test]
    fn check_no_change_on_steady_laps_misses_a_predicted_one() {
        // Arrange / Act
        let c = checked(&[150.0, 151.0, 149.0], &[150.0, 151.0, 149.0], -10.0, 3.0);

        // Assert
        assert_eq!(c.verdict, Verdict::Missed, "{}", c.reason);
    }

    #[test]
    fn check_a_change_within_the_lap_to_lap_spread_is_not_distinguishable() {
        // Arrange / Act
        let c = checked(&[150.0, 140.0, 160.0], &[140.0, 150.0, 130.0], -10.0, 3.0);

        // Assert
        assert_eq!(c.verdict, Verdict::NotDistinguishable, "{}", c.reason);
    }

    #[test]
    fn check_one_lap_a_side_never_gives_a_match_or_a_miss() {
        // Arrange / Act
        let c = checked(&[150.0], &[140.0], -10.0, 3.0);

        // Assert
        assert_eq!((c.verdict, c.noise), (Verdict::NotDistinguishable, None));
        assert!(c.reason.contains("one lap on each side"));
    }

    #[test]
    fn check_one_lap_after_leans_on_the_baselines_spread() {
        // Arrange / Act
        let c = checked(&[150.0, 151.0, 149.0], &[130.0], -20.0, 3.0);

        // Assert: t(2) = 4.303 times sqrt(1/3 + 1)
        assert!((c.noise.unwrap() - 4.303 * (4.0_f64 / 3.0).sqrt()).abs() < 1e-9);
        assert_eq!(c.verdict, Verdict::Matched, "{}", c.reason);
    }

    #[test]
    fn judge_a_predicted_non_effect_needs_laps_as_steady_as_it_was_stated() {
        // Arrange / Act
        let pinned = judge(0.2, Some(0.5), 0.0, 1.0, "mm").0;
        let loose = judge(0.2, Some(3.0), 0.0, 1.0, "mm").0;
        let real = judge(5.0, Some(1.0), 0.0, 1.0, "mm").0;

        // Assert
        assert_eq!((pinned, loose, real), (Verdict::Matched, Verdict::NotDistinguishable, Verdict::Missed));
    }

    #[test]
    fn judge_an_interval_too_wide_to_size_the_change_is_no_match() {
        // Arrange / Act: clear of zero, and covers the prediction, by being 26 wide
        let v = judge(-30.0, Some(26.0), -5.0, 1.0, "mm").0;

        // Assert
        assert_eq!(v, Verdict::NotDistinguishable);
    }

    #[test]
    fn check_leaves_out_other_tracks_and_laps_after_the_next_change_but_not_a_sag_reading() {
        // Arrange
        let root = root();
        ride(&root, "before", 100_000, "hill", &[150.0, 151.0, 149.0]);
        let entry = change(&root, "shock.psi", 210, CHANGE_MS);
        let made = predict(&root, "gt", &expecting(&entry, -10.0, 3.0), CHANGE_MS, false).unwrap();
        change(&root, "shock.sag_mm", 17, 1_500_000);
        ride(&root, "after", 2_000_000, "hill", &[140.0, 141.0]);
        ride(&root, "elsewhere", 2_500_000, "park", &[90.0]);
        change(&root, "shock.lsc", 5, 3_000_000);
        ride(&root, "later", 4_000_000, "hill", &[100.0]);

        // Act
        let c = check(&root, "gt", &made.prediction.prediction_id, &[]).unwrap();

        // Assert
        assert!(c.after.laps.iter().all(|l| l.session_id == "after"), "{:?}", c.after.laps);
        assert_eq!(c.after.laps.len(), 2);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn check_says_when_the_setup_differs_in_more_or_the_prediction_came_late() {
        // Arrange
        let root = root();
        ride(&root, "before", 100_000, "hill", &[150.0, 151.0]);
        change(&root, "fork.lsc", 5, 500_000);
        let entry = change(&root, "shock.psi", 210, CHANGE_MS);
        ride(&root, "after", 2_000_000, "hill", &[140.0, 141.0]);
        let made = predict(&root, "gt", &expecting(&entry, -10.0, 3.0), 3_000_000, false).unwrap();

        // Act
        let c = check(&root, "gt", &made.prediction.prediction_id, &["after".to_string()]).unwrap();

        // Assert
        assert!(c.cautions.iter().any(|c| c.contains("written after")), "{:?}", c.cautions);
        assert!(c.cautions.iter().any(|c| c.ends_with("this change: fork.lsc")), "{:?}", c.cautions);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn check_before_any_ride_and_after_its_note_is_deleted_is_not_found() {
        // Arrange
        let root = root();
        ride(&root, "before", 100_000, "hill", &[150.0, 151.0]);
        let entry = change(&root, "shock.psi", 210, CHANGE_MS);
        let id = predict(&root, "gt", &expecting(&entry, -10.0, 3.0), CHANGE_MS, false).unwrap().prediction.prediction_id;

        // Act
        let unridden = check(&root, "gt", &id, &[]).unwrap_err();
        let mut file = read_bike_file(&root, "gt").unwrap();
        let v = file.entries[0].versions[0].clone();
        file.entries[0].versions.push(crate::bikelog::EntryVersion { version_id: "gone".into(), parents: vec![v.version_id.clone()], deleted: true, updated_at_ms: v.updated_at_ms + 1, ..v });
        save_bike_file(&root, &file).unwrap();
        let withdrawn = check(&root, "gt", &id, &[]).unwrap_err();

        // Assert
        assert!(unridden.kind == PredictionErrorKind::NotFound && unridden.message.contains("nothing to check yet"), "{unridden}");
        assert!(withdrawn.message.contains("deleted"), "{withdrawn}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn predict_refuses_what_could_not_be_checked() {
        // Arrange
        let root = root();
        ride(&root, "before", 100_000, "hill", &[150.0, 151.0]);
        let entry = change(&root, "shock.psi", 210, CHANGE_MS);
        let good = expecting(&entry, -10.0, 3.0);
        let refusal = |p: NewPrediction| predict(&root, "gt", &p, CHANGE_MS, false).unwrap_err();

        // Act
        let channel = refusal(NewPrediction { metric: "[Travel]".into(), ..good.clone() });
        let unknown = refusal(NewPrediction { metric: "max([Nope])".into(), ..good.clone() });
        let unit = refusal(NewPrediction { unit: Some("psi".into()), ..good.clone() });
        let lap = refusal(NewPrediction { baseline_laps: vec![9], ..good.clone() });
        let sure = refusal(NewPrediction { uncertainty: 0.0, ..good.clone() });
        let entryless = refusal(NewPrediction { entry_id: "nope".into(), ..good.clone() });

        // Assert
        assert_eq!((channel.kind, unknown.kind), (PredictionErrorKind::Metric, PredictionErrorKind::Metric));
        assert!(unit.message.contains("is in mm"), "{unit}");
        assert!(lap.message.contains("no counted lap 9"), "{lap}");
        assert_eq!((sure.kind, entryless.kind), (PredictionErrorKind::Invalid, PredictionErrorKind::NotFound));
        assert!(read_bike_file(&root, "gt").unwrap().predictions.is_empty());
        std::fs::remove_dir_all(&root).unwrap();
    }

    fn prediction(id: &str) -> Prediction {
        Prediction {
            prediction_id: id.into(),
            entry_id: "e".into(),
            created_at_ms: 5,
            metric: "max([Travel])".into(),
            unit: "mm".into(),
            expected: Expected::Value(140.0),
            uncertainty: 3.0,
            baseline: Baseline { session_id: "s".into(), laps: vec![1, 2] },
            model: PredictionModel { command: "sim run".into(), engine_version: "0".into() },
            conversation_id: None,
        }
    }

    #[test]
    fn predictions_round_trip_through_the_bike_file_and_an_empty_list_is_not_written() {
        // Arrange
        let mut file = BikeFile::new(Bike { bike_id: "gt".into(), ..Default::default() });
        let plain = String::from_utf8(file.to_vec().unwrap()).unwrap();
        file.predictions = vec![prediction("p1")];

        // Act
        let bytes = file.to_vec().unwrap();

        // Assert
        assert_eq!(BikeFile::from_slice(&bytes).unwrap(), file);
        assert!(!plain.contains("predictions"));
        assert!(String::from_utf8(bytes).unwrap().contains("\"value\": 140.0"));
    }

    #[test]
    fn predictions_made_on_two_devices_both_survive_either_merge() {
        // Arrange: the third copy went through a build that doesn't know predictions
        let mut phone = BikeFile::new(Bike { bike_id: "gt".into(), ..Default::default() });
        let mut desk = phone.clone();
        let stripped = phone.clone();
        phone.predictions = vec![prediction("p1"), prediction("p3")];
        desk.predictions = vec![prediction("p2"), prediction("p3")];

        // Act
        let merged = phone.merge(&desk);

        // Assert
        assert_eq!(merged.predictions.iter().map(|p| p.prediction_id.as_str()).collect::<Vec<_>>(), ["p1", "p2", "p3"]);
        assert_eq!(merged, desk.merge(&phone));
        assert_eq!(stripped.merge(&merged).predictions, merged.predictions);
    }
}
