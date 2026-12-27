//! The `sim` verbs: a saved bike in the simulator, as it is or beside a
//! what-if (`--set`) or another bike (`--versus`).

use clap::ArgMatches;
use idl_library::simulate::{bump_metrics, gear_table, replay_metrics, sag_metrics, suspension, Metric, SavedBike, SimulateError, SimulateErrorKind, CHANGED_COVERS, KINEMATICS_COVERS, RUN_COVERS, SAG_COVERS, SAG_FIELDS};
use idl_rs::sim::excite::BumpTrain;
use idl_rs::sim::model::{BumpRide, RECORDED_FIELDS, REAR_END_FIELDS};
use idl_rs::time::now_ms;
use serde_json::{json, Value};

use super::{changes, opt_integer, opt_text, text, Ctx, VerbOutput};
use crate::envelope::{CliError, ErrorKind};

impl From<SimulateError> for CliError {
    fn from(e: SimulateError) -> Self {
        let kind = match e.kind {
            SimulateErrorKind::NotFound => ErrorKind::NotFound,
            SimulateErrorKind::Unusable => ErrorKind::InvalidInput,
            SimulateErrorKind::Io => ErrorKind::Io,
        };
        CliError::new(kind, e.message)
    }
}

impl From<idl_rs::sim::SimError> for CliError {
    fn from(e: idl_rs::sim::SimError) -> Self {
        SimulateError::from(e).into()
    }
}

/// One bike's result: what it was, its summary numbers and the rest.
struct Outcome {
    label: String,
    set: Value,
    metrics: Vec<Metric>,
    /// Assumptions standing in for missing values.
    assumed: Vec<String>,
    /// Setup-sheet values the bike has that the model leaves out.
    ignored: Vec<String>,
    /// Curves or other results beside the metrics.
    detail: Value,
}

impl Outcome {
    fn new(bike: &SavedBike, metrics: Vec<Metric>, assumed: Vec<String>, fields: &[&str], detail: Value) -> Outcome {
        let set = bike.set.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(", ");
        let id = &bike.file.bike.bike_id;
        Outcome { label: if set.is_empty() { id.clone() } else { format!("{id} with {set}") }, set: json!(bike.set), metrics, assumed, ignored: bike.ignored(fields), detail }
    }

    fn json(&self) -> Value {
        json!({ "bike": self.label, "set": self.set, "metrics": self.metrics, "assumed": self.assumed, "ignored_fields": self.ignored, "detail": self.detail })
    }
}

/// The bikes to run: the one named, and the one it is compared with when
/// `--set` or `--versus` asks for it. `--set` changes the second.
fn bikes(ctx: &Ctx, m: &ArgMatches, at_ms: i64, with: impl Fn(&SavedBike) -> Result<SavedBike, SimulateError>, changed: bool) -> Result<Vec<SavedBike>, CliError> {
    let root = ctx.data_dir()?;
    let first = SavedBike::load(root, &text(m, "bike_id")?, at_ms)?;
    let other = opt_text(m, "versus").map(|id| SavedBike::load(root, &id, at_ms)).transpose()?;
    let second = match (other, changed) {
        (None, false) => None,
        (other, true) => Some(with(other.as_ref().unwrap_or(&first))?),
        (other, false) => other,
    };
    Ok(std::iter::once(first).chain(second).collect())
}

fn number(v: Option<f64>) -> String {
    v.map_or("-".into(), |v| if v.abs() >= 100.0 { format!("{v:.0}") } else { format!("{v:.2}") })
}

/// One or two outcomes: a table of metrics, their difference when there are two.
fn report(covers: &str, input: Value, outcomes: &[Outcome], extra: String) -> VerbOutput {
    let [first, rest @ ..] = outcomes else { unreachable!("a report has a bike") };
    let mut lines = vec![outcomes.iter().map(|o| o.label.as_str()).collect::<Vec<_>>().join("  against  ")];
    let mut comparison = Vec::new();
    for (i, a) in first.metrics.iter().enumerate() {
        let name = if a.unit.is_empty() { a.name.to_string() } else { format!("{} ({})", a.name, a.unit) };
        let mut line = format!("  {name:<42} {:>9}", number(a.value));
        if let Some(b) = rest.first().map(|o| &o.metrics[i]) {
            let change = a.value.zip(b.value).map(|(a, b)| b - a);
            line.push_str(&format!(" {:>9}  change {:>9}", number(b.value), number(change)));
            comparison.push(json!({ "name": a.name, "unit": a.unit, "first": a.value, "second": b.value, "change": change }));
        }
        lines.push(line);
    }
    if !extra.is_empty() {
        lines.push(extra);
    }
    for o in outcomes {
        lines.extend(o.assumed.iter().map(|a| format!("  assumed for {}: {a}", o.label)));
        if !o.ignored.is_empty() {
            lines.push(format!("  not used from {}'s setup: {}", o.label, o.ignored.join(", ")));
        }
    }
    lines.push(covers.to_string());
    let comparison = if rest.is_empty() { Value::Null } else { json!(comparison) };
    VerbOutput::new(lines.join("\n"), json!({ "covers": covers, "input": input, "bikes": outcomes.iter().map(Outcome::json).collect::<Vec<_>>(), "comparison": comparison }))
}

/// `sim sag` — static sag and spring forces.
pub fn sag(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let set = changes(m, "set")?;
    let at_ms = opt_integer(m, "at").unwrap_or_else(now_ms);
    let bikes = bikes(ctx, m, at_ms, |b| b.with_sag_values(&set), !set.is_empty())?;
    let mut tests = Vec::new();
    let outcomes: Vec<Outcome> = bikes
        .iter()
        .map(|b| {
            let s = suspension(&b.file, &b.model, &b.params);
            if tests.is_empty() {
                tests.extend(s.tests.iter().map(|t| format!("  measured {}: {} sag {:.1} mm at {} psi, predicted {:.1} mm", b.file.bike.bike_id, t.end, t.measured_mm, t.psi, t.predicted_mm)));
            }
            Outcome::new(b, sag_metrics(&s), s.assumed.clone(), SAG_FIELDS, json!(s))
        })
        .collect();
    Ok(report(SAG_COVERS, json!({ "at_ms": at_ms }), &outcomes, tests.join("\n")))
}

/// `sim kinematics` — one gear through travel.
pub fn kinematics(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let samples = opt_integer(m, "samples").unwrap_or(9);
    if !(2..=81).contains(&samples) {
        return Err(CliError::usage(format!("--samples takes 2 to 81; got {samples}")));
    }
    let cog = cog(m)?;
    let bikes = bikes(ctx, m, now_ms(), |b| Ok(b.clone()), false)?;
    let mut tables = Vec::new();
    let outcomes = bikes
        .iter()
        .map(|b| {
            let (t, metrics) = gear_table(&b.model, b.gear(cog)?, samples as usize)?;
            let o = |v: Option<f64>| number(v);
            tables.push(format!("  {} on the {}-tooth cog\n  travel mm  leverage  growth mm  kickback deg  cage deg  anti-squat %", b.file.bike.bike_id, t.teeth));
            for i in 0..t.travel_mm.len() {
                tables.push(format!("  {:>9.0}  {:>8}  {:>9.2}  {:>12.2}  {:>8.1}  {:>12}", t.travel_mm[i], o(t.leverage[i]), t.growth_mm[i], t.kickback_deg[i], t.cage_deg[i], o(t.anti_squat_pct[i])));
            }
            Ok(Outcome::new(b, metrics, Vec::new(), &[], json!(t)))
        })
        .collect::<Result<Vec<_>, CliError>>()?;
    Ok(report(KINEMATICS_COVERS, json!({ "samples": samples }), &outcomes, tables.join("\n")))
}

fn cog(m: &ArgMatches) -> Result<Option<u32>, CliError> {
    opt_integer(m, "cog").map(|t| u32::try_from(t).map_err(|_| CliError::usage(format!("--cog takes a number of teeth; got {t}")))).transpose()
}

/// `sim run` — bumps, or a stretch of a recorded ride.
pub fn run(ctx: &Ctx, m: &ArgMatches) -> Result<VerbOutput, CliError> {
    let set = changes(m, "set")?;
    let cog = cog(m)?;
    if let Some(session_id) = opt_text(m, "session") {
        if !set.is_empty() && opt_text(m, "versus").is_some() {
            return Err(CliError::usage("a recorded ride takes --set (its shock changed) or --versus (another bike's chain), not both"));
        }
        let (Some(from), Some(to)) = (opt_integer(m, "from-ms"), opt_integer(m, "to-ms")) else {
            return Err(CliError::usage("--session needs --from-ms and --to-ms, at most 120 s apart"));
        };
        let cutoff = idl_rs::sim::replay::DEFAULT_CUTOFF_HZ;
        let r = idl_library::replay::replay(ctx.data_dir()?, &session_id, from as f64 / 1000.0, to as f64 / 1000.0, cutoff, true, &mut |phase| eprintln!("{phase}"))?;
        // the setup it was ridden with, unless told
        let at_ms = opt_integer(m, "at").unwrap_or(r.start_ms);
        let bikes = bikes(ctx, m, at_ms, |b| b.with_recorded_values(&set), !set.is_empty())?;
        let outcomes = bikes
            .iter()
            .map(|b| {
                let (excitation, assumed, fields) = if b.set.is_empty() {
                    (r.excitation.clone(), Vec::new(), &[][..])
                } else {
                    let (rear, assumed) = b.model.rear_end(&b.params)?;
                    (b.model.change_recorded(&bikes[0].model.rear_end(&bikes[0].params)?.0, &rear, &r.excitation)?, assumed, RECORDED_FIELDS)
                };
                let (ridden, chain) = b.model.run_recorded(b.gear(cog)?, &excitation, &mut |_| {})?;
                Ok(Outcome::new(b, replay_metrics(&ridden.travel_m, &chain), assumed, fields, json!({ "cog_teeth": b.model.bike.drivetrain.cassette_teeth[chain.gear] })))
            })
            .collect::<Result<Vec<_>, CliError>>()?;
        let note = format!("  mean speed {:.1} km/h; {:.0} % of the stretch's travel was not solved and is bridged", r.mean_speed_mps * 3.6, r.unsolved * 100.0);
        let covers = if set.is_empty() { RUN_COVERS.to_string() } else { format!("{RUN_COVERS} {CHANGED_COVERS}") };
        let input = json!({ "session_id": session_id, "from_ms": from, "to_ms": to, "mean_speed_mps": r.mean_speed_mps, "travel_unsolved": r.unsolved });
        return Ok(report(&covers, input, &outcomes, note));
    }
    if opt_integer(m, "from-ms").is_some() || opt_integer(m, "to-ms").is_some() {
        return Err(CliError::usage("--from-ms and --to-ms cut a ride: give --session"));
    }
    let at_ms = opt_integer(m, "at").unwrap_or_else(now_ms);
    let value = |name: &str| opt_integer(m, name).unwrap_or(0) as f64;
    let train = BumpTrain {
        speed_mps: value("speed-kmh") / 3.6,
        count: u32::try_from(opt_integer(m, "count").unwrap_or(0)).unwrap_or(0),
        spacing_s: value("spacing-ms") / 1000.0,
        ..BumpTrain::default()
    };
    let bump = BumpRide { height_m: value("bump-height-mm") / 1000.0, length_m: value("bump-length-mm") / 1000.0, pedal_torque_nm: value("pedal-nm"), cadence_rpm: value("cadence-rpm") };
    let bikes = bikes(ctx, m, at_ms, |b| b.with_bump_values(&set), !set.is_empty())?;
    let outcomes = bikes
        .iter()
        .map(|b| {
            let (rear, assumed) = b.model.rear_end(&b.params)?;
            // the prescribed train's depth and sag play no part in a ride
            let input = BumpTrain { depth_m: 0.0, sag_m: 0.0, ..train };
            let r = b.model.run_bumps(b.gear(cog)?, &rear, &input, &bump, &mut |_| {})?;
            Ok(Outcome::new(b, bump_metrics(&r), assumed, REAR_END_FIELDS, json!({ "cog_teeth": b.model.bike.drivetrain.cassette_teeth[r.chain.gear] })))
        })
        .collect::<Result<Vec<_>, CliError>>()?;
    let input = json!({
        "bump_height_mm": value("bump-height-mm"), "bump_length_mm": value("bump-length-mm"), "count": train.count, "spacing_ms": value("spacing-ms"),
        "speed_kmh": value("speed-kmh"), "pedal_nm": value("pedal-nm"), "cadence_rpm": value("cadence-rpm"),
    });
    Ok(report(RUN_COVERS, input, &outcomes, String::new()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use idl_library::bikelog::{save_bike, save_drivetrain, save_linkage, set_parameters, Bike};

    /// A library holding `gt` (190 psi in the shock) and `idler`, a copy with another chainring.
    fn library() -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("idl-cli-sim-{}-{}", std::process::id(), idl_library::bikelog::new_id(now_ms())));
        let (linkage, drivetrain) = idl_rs::sim::model::sample_drawing();
        for (id, teeth) in [("gt", 32), ("idler", 28)] {
            save_bike(&root, &Bike { bike_id: id.into(), name: id.into(), name_updated_at_ms: 1, ..Default::default() }).unwrap();
            save_linkage(&root, id, &linkage).unwrap();
            save_drivetrain(&root, id, &idl_rs::calibration::drivetrain::Drivetrain { chainring_teeth: teeth, ..drivetrain.clone() }).unwrap();
        }
        set_parameters(&root, "gt", &[("shock.psi".to_string(), json!(190)), ("fork.lsc".to_string(), json!(8))].into(), "", "test", 10).unwrap();
        root
    }

    /// Runs one `sim` command against `root`, `error` holding its message.
    fn sim(root: &std::path::Path, args: &[&str]) -> Result<VerbOutput, String> {
        let argv = ["idl-rs", "sim"].iter().chain(args).map(|s| s.to_string()).chain(["--data-dir".to_string(), root.display().to_string()]);
        let parsed = crate::verbs::augment(clap::Command::new("idl-rs")).try_get_matches_from(argv).map_err(|e| e.to_string())?;
        let (verb, m) = parsed.subcommand().unwrap().1.subcommand().unwrap();
        let ctx = Ctx::from_matches(m);
        match verb {
            "sag" => sag(&ctx, m),
            "kinematics" => kinematics(&ctx, m),
            _ => run(&ctx, m),
        }
        .map_err(|e| e.message)
    }

    #[test]
    fn run_a_what_if_compares_with_the_bike_as_it_is_and_says_what_it_ignores() {
        // Arrange
        let root = library();

        // Act
        let out = sim(&root, &["run", "gt", "--set", "shock.psi=215", "--count", "1", "--bump-height-mm", "-50"]).unwrap();

        // Assert
        let sag = &out.data["comparison"][0];
        assert_eq!(sag["name"], "Rear wheel sag");
        assert!(sag["change"].as_f64().unwrap() < 0.0, "{sag}");
        assert_eq!(out.data["bikes"][0]["ignored_fields"], json!(["fork.lsc"]));
        assert_eq!(out.data["bikes"][1]["set"], json!({ "shock.psi": 215 }));
        assert!(out.text.contains("no fork or front wheel"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_value_that_could_not_change_the_answer_is_refused() {
        // Arrange
        let root = library();

        // Act
        let fork = sim(&root, &["run", "gt", "--set", "fork.psi=80"]).err().unwrap();
        let both = sim(&root, &["run", "gt", "--session", "s", "--from-ms", "0", "--to-ms", "9", "--set", "shock.psi=215", "--versus", "idler"]).err().unwrap();
        let drawn = sim(&root, &["kinematics", "gt", "--set", "shock.psi=215"]).err().unwrap();

        // Assert
        assert!(fork.contains("does not use fork.psi"), "{fork}");
        assert!(both.contains("not both"), "{both}");
        assert!(drawn.contains("--set"), "{drawn}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn kinematics_versus_another_bike_compares_them_and_alone_has_no_comparison() {
        // Arrange
        let root = library();

        // Act
        let alone = sim(&root, &["kinematics", "gt", "--samples", "3"]).unwrap();
        let both = sim(&root, &["kinematics", "gt", "--versus", "idler", "--cog", "52"]).unwrap();

        // Assert
        assert!(alone.data["comparison"].is_null());
        assert_eq!(alone.data["bikes"][0]["detail"]["travel_mm"], json!([0.0, 80.0, 160.0]));
        let kickback = both.data["comparison"].as_array().unwrap().iter().find(|r| r["name"] == "Pedal kickback, peak").unwrap();
        assert!(kickback["change"].as_f64().unwrap().abs() > 0.0, "{kickback}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn sag_more_fork_pressure_changes_the_fork_alone() {
        // Arrange
        let root = library();

        // Act
        let out = sim(&root, &["sag", "gt", "--set", "fork.psi=95"]).unwrap();

        // Assert
        let change = |name: &str| out.data["comparison"].as_array().unwrap().iter().find(|r| r["name"] == name).unwrap()["change"].as_f64().unwrap();
        assert!(change("Fork sag") < 0.0);
        assert_eq!(change("Shock sag"), 0.0);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
