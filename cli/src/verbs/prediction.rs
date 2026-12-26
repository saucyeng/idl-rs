//! `bike predict` and `bike check`: what a setup change should do, written
//! down before the ride, and whether the ride agreed.

use clap::ArgMatches;
use idl_library::prediction::{self, Expected, NewPrediction, Prediction, PredictionError, PredictionErrorKind, Side};
use idl_rs::time::now_ms;
use serde_json::json;

use super::{many, opt_number, opt_text, text, Ctx, VerbOutput};
use crate::envelope::{CliError, ErrorKind};

impl From<PredictionError> for CliError {
    fn from(e: PredictionError) -> Self {
        let kind = match e.kind {
            PredictionErrorKind::NotFound => ErrorKind::NotFound,
            PredictionErrorKind::Invalid => ErrorKind::InvalidInput,
            PredictionErrorKind::Metric => ErrorKind::Eval,
            PredictionErrorKind::Io => ErrorKind::Io,
        };
        CliError::new(kind, e.message)
    }
}

/// A prediction in a line: the metric and what it is expected to do.
pub fn expectation(p: &Prediction) -> String {
    match p.expected {
        Expected::Change(c) => format!("{} to change by {c:+} ± {} {}", p.metric, p.uncertainty, p.unit),
        Expected::Value(v) => format!("{} to be {v} ± {} {}", p.metric, p.uncertainty, p.unit),
    }
}

fn side_line(name: &str, s: &Side, unit: &str) -> String {
    let laps = s.laps.iter().filter_map(|l| l.value).map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(", ");
    let sd = s.sd.map_or("no spread from one lap".to_string(), |sd| format!("lap-to-lap SD {sd:.3}"));
    format!("{name}: mean {:.3} {unit}, {sd} (laps: {laps})", s.mean)
}

/// `bike predict` — record what a logged change should do.
pub fn predict(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let root = ctx.data_dir()?;
    let needed = |name: &str| opt_text(m, name).filter(|t| !t.trim().is_empty()).ok_or_else(|| CliError::usage(format!("a prediction needs --{name}")));
    let expected = match (opt_number(m, "expect-change")?, opt_number(m, "expect-value")?) {
        (Some(c), None) => Expected::Change(c),
        (None, Some(v)) => Expected::Value(v),
        _ => return Err(CliError::usage("give either --expect-change or --expect-value")),
    };
    let new = NewPrediction {
        entry_id: text(m, "entry_id")?,
        metric: needed("metric")?,
        unit: opt_text(m, "unit"),
        expected,
        uncertainty: opt_number(m, "plus-minus")?.ok_or_else(|| CliError::usage("a prediction needs --plus-minus: how sure it is"))?,
        baseline_session: needed("baseline")?,
        baseline_laps: super::session::lap_numbers(m, "baseline-lap")?,
        command: needed("model")?,
        conversation_id: opt_text(m, "conversation"),
    };
    let done = prediction::predict(root, &text(m, "bike_id")?, &new, now_ms(), ctx.dry_run)?;
    let p = &done.prediction;
    let lines = [
        if ctx.dry_run { "would record a prediction:".to_string() } else { format!("recorded prediction {}:", p.prediction_id) },
        format!("  {}", expectation(p)),
        format!("  {}", side_line("before", &done.before, &p.unit)),
        match done.smallest_visible_change {
            Some(c) => format!("  as many laps after it can show a change of about {c:.3} {} or more", p.unit),
            None => "  one baseline lap shows no lap-to-lap spread: ride several laps after the change".to_string(),
        },
    ];
    Ok(VerbOutput::new(lines.join("\n"), json!({ "predicted": done, "written": !ctx.dry_run })))
}

/// `bike check` — a prediction against the laps ridden since.
pub fn check(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let root = ctx.data_dir()?;
    let c = prediction::check(root, &text(m, "bike_id")?, &text(m, "prediction_id")?, &many(m, "session"))?;
    let unit = &c.prediction.unit;
    let mut lines = vec![format!("{}: {}", c.verdict.as_str(), c.reason), format!("  predicted: {}", expectation(&c.prediction)), format!("  {}", side_line("before", &c.before, unit)), format!("  {}", side_line("after", &c.after, unit))];
    lines.extend(c.cautions.iter().map(|w| format!("  caution: {w}")));
    Ok(VerbOutput::new(lines.join("\n"), json!({ "check": c, "statistics": "difference of lap means; 95 % Student t interval with one lap spread pooled over both sides" })))
}
