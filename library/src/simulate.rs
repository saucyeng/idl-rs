//! The simulator over a library's bikes: a saved bike (or an unsaved
//! drawing) with its parameters at a moment, what-if values on top, and the
//! springs, sag, bumps and replays run from it. The CLI's `sim` commands and
//! the app's Simulate tab share it.

use std::path::Path;

use serde::Serialize;

use idl_rs::calibration::params::{self, mass_table, number, ParamKind, Params};
use idl_rs::sim::dynamics::DynResult;
use idl_rs::sim::kinematics::gear_curves;
use idl_rs::sim::model::{BumpRun, Model, DEFAULT_COG_HEIGHT_M, DEFAULT_COG_SHARE, RECORDED_FIELDS, REAR_END_FIELDS};
use idl_rs::sim::suspension::{air_spring, fit, fork_axial_share, leverage_ratio, rear_sag_travel_m, rear_wheel_force_n, shock_stroke, wheel_loads_n, AirSpring, End, SagTest, G, N_DYNAMIC, N_STATIC, PSI_PA};
use idl_rs::sim::SimError;

use crate::bikelog::{effective_parameters, read_bike_file, sag_measurements, BikeFile, BikeLogError, BikeLogErrorKind};

/// What a bump run or a replay models, for every output that shows one.
pub const RUN_COVERS: &str = "The rear end and the chain only, in the bike's side plane: no fork or front wheel, no frame pitch, no rider movement. The suspension drives the chain; the chain does not push back. Damping per click and tyre stiffness are placeholders until measured, and the chain's peaks are chaotic: compare differences, not absolute numbers, and never one peak.";

/// What a recorded ride re-run with another shock setup leaves out.
pub const CHANGED_COVERS: &str = "With a changed shock, the wheel keeps the path it had and the frame every other load: the rider, the line and the speed don't react, and the wheel doesn't leave the ground sooner or later.";

/// What the sag calculation models.
pub const SAG_COVERS: &str = "Static air springs and weight only, fork and shock: no friction, no damping, no movement. A coil spring rate is not used.";

/// What the kinematics model.
pub const KINEMATICS_COVERS: &str = "The rear linkage and the chain's path only. It reads the bike's linkage and drivetrain; no setup-sheet value changes it.";

/// The parameters [`suspension`] reads for the bike as ridden.
pub const SAG_FIELDS: &[&str] = &[
    "fork.psi", "fork.travel_mm", "fork.volume_reducers",
    "fork.piston_area_cm2", "fork.positive_volume_cc", "fork.negative_volume_cc", "fork.reducer_cc",
    "shock.psi", "shock.volume_spacers",
    "shock.piston_area_cm2", "shock.positive_volume_cc", "shock.negative_volume_cc", "shock.spacer_cc",
    "geometry.head_angle_deg",
    "front_tyre.mass_kg", "front_tyre.insert_kg", "front_tyre.sealant_kg",
    "rear_tyre.mass_kg", "rear_tyre.insert_kg", "rear_tyre.sealant_kg",
    "wheels.front.hub_kg", "wheels.front.spokes_kg", "wheels.front.rim_kg", "wheels.front.axle_kg",
    "wheels.rear.hub_kg", "wheels.rear.spokes_kg", "wheels.rear.rim_kg", "wheels.rear.axle_kg",
    "mass.bike_kg", "mass.frame_kg", "mass.fork_kg",
    "mass.front_rotor_kg", "mass.front_caliper_kg", "mass.rear_rotor_kg", "mass.rear_caliper_kg", "mass.cassette_kg", "mass.derailleur_kg",
    "rider.mass_kg",
];

/// Why a simulation could not be set up or run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimulateErrorKind {
    /// No such bike.
    NotFound,
    /// The bike's drawing, a what-if value or the input can't be used.
    Unusable,
    /// Reading the bike's file failed.
    Io,
}

/// A failure, with a sentence for the user.
#[derive(Debug, Clone, PartialEq)]
pub struct SimulateError {
    /// What kind.
    pub kind: SimulateErrorKind,
    /// What happened.
    pub message: String,
}

impl std::fmt::Display for SimulateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SimulateError {}

fn unusable(message: impl Into<String>) -> SimulateError {
    SimulateError { kind: SimulateErrorKind::Unusable, message: message.into() }
}

impl From<SimError> for SimulateError {
    fn from(e: SimError) -> Self {
        unusable(e.message)
    }
}

impl From<BikeLogError> for SimulateError {
    fn from(e: BikeLogError) -> Self {
        let kind = match e.kind {
            BikeLogErrorKind::InvalidId => SimulateErrorKind::NotFound,
            BikeLogErrorKind::Parse => SimulateErrorKind::Unusable,
            _ => SimulateErrorKind::Io,
        };
        SimulateError { kind, message: e.message }
    }
}

/// A saved bike as it was at a moment, ready to simulate.
#[derive(Debug, Clone)]
pub struct SavedBike {
    /// Its file.
    pub file: BikeFile,
    /// Its drawing in the simulator.
    pub model: Model,
    /// Its parameters at that moment, what-if values on top.
    pub params: Params,
    /// The what-if values.
    pub set: Params,
}

impl SavedBike {
    /// `bike_id` as it was at `at_ms` (UTC). Errors: an unknown bike, or one
    /// whose linkage or drivetrain hasn't been drawn.
    pub fn load(data_root: &Path, bike_id: &str, at_ms: i64) -> Result<SavedBike, SimulateError> {
        let file = read_bike_file(data_root, bike_id)?;
        let missing = |what: &str| unusable(format!("{bike_id} has no {what}: draw it in the app's Simulate tab first"));
        let linkage = file.linkage.as_ref().ok_or_else(|| missing("linkage"))?;
        let drivetrain = file.drivetrain.as_ref().ok_or_else(|| missing("drivetrain"))?;
        let model = Model::new(linkage, drivetrain, DEFAULT_COG_HEIGHT_M)?;
        let params = effective_parameters(&file, at_ms);
        Ok(SavedBike { file, model, params, set: Params::new() })
    }

    /// This bike with `set` on top, for a ride over bumps.
    pub fn with_bump_values(&self, set: &Params) -> Result<SavedBike, SimulateError> {
        self.with(set, REAR_END_FIELDS, |p| Ok(self.model.rear_end(p)?.0))
    }

    /// This bike with `set` on top, for a recorded ride re-run with it.
    pub fn with_recorded_values(&self, set: &Params) -> Result<SavedBike, SimulateError> {
        self.with(set, RECORDED_FIELDS, |p| Ok(self.model.rear_end(p)?.0))
    }

    /// This bike with `set` on top, for its static sag.
    pub fn with_sag_values(&self, set: &Params) -> Result<SavedBike, SimulateError> {
        self.with(set, SAG_FIELDS, |p| Ok(Springs::new(&self.model, p, &mut Vec::new())))
    }

    /// `set` on top of the parameters. Every value has to reach the model:
    /// one outside `fields`, or one that leaves `inputs` (what the model is
    /// given) as it was, is an error.
    fn with<T: PartialEq>(&self, set: &Params, fields: &[&str], inputs: impl Fn(&Params) -> Result<T, SimulateError>) -> Result<SavedBike, SimulateError> {
        for (key, value) in set {
            let spec = params::spec(key).ok_or_else(|| unusable(format!("{key} is not a setup field; this model uses: {}", fields.join(", "))))?;
            if !fields.contains(&key.as_str()) {
                return Err(unusable(format!("this model does not use {key}, so it can't say what changing it does; it uses: {}", fields.join(", "))));
            }
            if spec.kind == ParamKind::Number && !value.as_f64().is_some_and(|v| v >= 0.0) {
                return Err(unusable(format!("{key} needs a number, 0 or more, not {value}")));
            }
        }
        let params = params::overlay(&self.params, set);
        let all = inputs(&params)?;
        for key in set.keys() {
            let mut without = params.clone();
            match self.params.get(key) {
                Some(v) => without.insert(key.clone(), v.clone()),
                None => without.remove(key),
            };
            if inputs(&without)? == all {
                return Err(unusable(format!("setting {key} to {} changes nothing here: the model already has that value, or another field it needs is missing", set[key])));
            }
        }
        Ok(SavedBike { params, set: set.clone(), ..self.clone() })
    }

    /// The setup-sheet values this bike has that `fields` leaves out.
    pub fn ignored(&self, fields: &[&str]) -> Vec<String> {
        self.params.keys().filter(|k| params::spec(k).is_some_and(|s| s.logged) && !fields.contains(&k.as_str())).cloned().collect()
    }

    /// The gear (0 = smallest cog) with a `teeth`-tooth cog; none given, the
    /// middle of the cassette.
    pub fn gear(&self, teeth: Option<u32>) -> Result<usize, SimulateError> {
        let cogs = &self.model.bike.drivetrain.cassette_teeth;
        match teeth {
            None => Ok(cogs.len() / 2),
            Some(t) => cogs.iter().position(|c| *c == t).ok_or_else(|| unusable(format!("{} has no {t}-tooth cog; it has {cogs:?}", self.file.bike.bike_id))),
        }
    }
}

/// One number a run is summed up by.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Metric {
    /// What it is.
    pub name: &'static str,
    /// Its unit; "" for a count.
    pub unit: &'static str,
    /// Its value; none where the run doesn't give one.
    pub value: Option<f64>,
}

fn metric(name: &'static str, unit: &'static str, value: impl Into<Option<f64>>) -> Metric {
    Metric { name, unit, value: value.into().filter(|v| v.is_finite()) }
}

fn chain_metrics(r: &DynResult) -> [Metric; 5] {
    let s = &r.summary;
    [
        metric("Chain hits on the frame", "", s.impacts as f64),
        metric("Clutch slip, total", "deg", s.clutch_slip_deg),
        metric("Top span tension, peak", "N", s.max_top_tension_n),
        metric("Pedal force from the chain, peak", "N", s.max_pedal_force_n),
        metric("Lower span deflection, peak", "mm", s.max_lower_deflection_mm),
    ]
}

/// The numbers a ride over bumps is summed up by.
pub fn bump_metrics(run: &BumpRun) -> Vec<Metric> {
    let r = &run.ride;
    let max = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let n = r.tyre_n.len() as f64;
    let mean = r.tyre_n.iter().sum::<f64>() / n;
    let sd = (r.tyre_n.iter().map(|f| (f - mean).powi(2)).sum::<f64>() / n).sqrt();
    let mut out = vec![
        metric("Rear wheel sag", "mm", r.sag_m * 1000.0),
        metric("Rear wheel travel, peak", "mm", max(&r.excitation.travel_m) * 1000.0),
        metric("Shock force, peak", "N", max(&r.shock_n)),
        metric("Rear tyre load variation (SD of mean)", "%", 100.0 * sd / mean),
        metric("Rear tyre off the ground", "% of time", 100.0 * r.tyre_n.iter().filter(|f| **f <= 0.0).count() as f64 / n),
        metric("Rim strikes", "", r.rim_strikes as f64),
    ];
    out.extend(chain_metrics(&run.chain));
    out
}

/// The numbers a recorded stretch is summed up by: the travel it moved
/// through, m, and the chain on it.
pub fn replay_metrics(travel_m: &[f64], chain: &DynResult) -> Vec<Metric> {
    let mut sorted = travel_m.to_vec();
    sorted.sort_by(f64::total_cmp);
    let at = |share: f64| sorted.get(((sorted.len().max(1) - 1) as f64 * share).round() as usize).map(|s| s * 1000.0);
    let mut out = vec![
        metric("Rear wheel travel, mean", "mm", travel_m.iter().sum::<f64>() / travel_m.len() as f64 * 1000.0),
        metric("Rear wheel travel, 95th percentile", "mm", at(0.95)),
        metric("Rear wheel travel, peak", "mm", at(1.0)),
    ];
    out.extend(chain_metrics(chain));
    out
}

/// One gear's kinematics at even steps of travel.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GearTable {
    /// Cog teeth.
    pub teeth: u32,
    /// Rear wheel travel, mm.
    pub travel_mm: Vec<f64>,
    /// Wheel travel per shock stroke; null without shock eyes.
    pub leverage: Vec<Option<f64>>,
    /// Chain growth, mm.
    pub growth_mm: Vec<f64>,
    /// Pedal kickback, deg of crank.
    pub kickback_deg: Vec<f64>,
    /// Derailleur cage angle, deg forward of drawn.
    pub cage_deg: Vec<f64>,
    /// Anti-squat, %; null where undefined.
    pub anti_squat_pct: Vec<Option<f64>>,
}

/// `gear`'s kinematics at `samples` travels, with the numbers they are summed up by.
pub fn gear_table(model: &Model, gear: usize, samples: usize) -> Result<(GearTable, Vec<Metric>), SimulateError> {
    use idl_rs::sim::kinematics::anti_squat_pct;
    let c = gear_curves(&model.bike, model.gear(gear), samples.clamp(2, 81), &|i| model.bike.drivetrain.rollers[i].enabled)?;
    let anti_squat_pct: Vec<Option<f64>> = c.squat_angle_deg.iter().map(|a| a.map(|a| anti_squat_pct(a, model.cog_height_m, model.wheelbase_m))).collect();
    let leverage: Vec<Option<f64>> = c.travel_mm.iter().map(|t| leverage_ratio(&model.bike, t / 1000.0).filter(|v| v.is_finite())).collect();
    let peak = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ends = |v: &[Option<f64>]| (v.first().copied().flatten(), v.last().copied().flatten());
    let ((l0, l1), (a0, a1)) = (ends(&leverage), ends(&anti_squat_pct));
    let metrics = vec![
        metric("Leverage ratio, topped out", "", l0),
        metric("Leverage ratio, full travel", "", l1),
        metric("Chain growth, peak", "mm", peak(&c.growth_mm)),
        metric("Pedal kickback, peak", "deg", peak(&c.kickback_deg)),
        metric("Anti-squat, topped out", "%", a0),
        metric("Anti-squat, full travel", "%", a1),
    ];
    Ok((GearTable { teeth: c.teeth, travel_mm: c.travel_mm, leverage, growth_mm: c.growth_mm, kickback_deg: c.kickback_deg, cage_deg: c.cage_deg, anti_squat_pct }, metrics))
}

/// One end's spring as fitted to the logged sag measurements.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SpringFit {
    /// Air piston area, cm².
    pub piston_area_cm2: f64,
    /// Positive chamber at top-out with no spacers, cc.
    pub positive_volume_cc: f64,
    /// Negative chamber at top-out, cc.
    pub negative_volume_cc: f64,
    /// Root-mean-square miss between measured and predicted sag, mm.
    pub rms_mm: f64,
    /// 1: the area only (one measurement); 2: area and positive volume.
    pub unknowns: usize,
    /// The fitted values as parameters, ready to save on the bike.
    pub values: Params,
}

/// One logged sag measurement beside what the springs predict for it now.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SagTestResult {
    /// When it was measured, UTC ms.
    pub at_ms: i64,
    /// "fork" or "shock".
    pub end: &'static str,
    /// Pressure then, psi.
    pub psi: f64,
    /// Carried mass then, kg.
    pub carried_kg: f64,
    /// Measured sag (stroke), mm.
    pub measured_mm: f64,
    /// Predicted by the current parameters, mm.
    pub predicted_mm: f64,
    /// Predicted by the fit, mm.
    pub fitted_mm: Option<f64>,
}

/// One end's predicted sag.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Sag {
    /// Stroke at sag, mm (the shaft or the stanchion, what a rider measures).
    pub stroke_mm: f64,
    /// As a share of the stroke, %.
    pub pct: f64,
    /// Rear only: the wheel's travel at sag, mm.
    pub wheel_mm: Option<f64>,
}

/// The springs, the static loads and the sag they give, and the springs
/// fitted to the logged sag measurements.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Suspension {
    /// Rear wheel travel samples, mm.
    pub travel_mm: Vec<f64>,
    /// Shock stroke at each travel, mm; empty without both shock eyes.
    pub shock_stroke_mm: Vec<f64>,
    /// Leverage ratio at each travel.
    pub leverage: Vec<f64>,
    /// Rear wheel force at each travel, N, static (slow).
    pub rear_force_n: Vec<f64>,
    /// The same over a bump (fast, adiabatic), N.
    pub rear_force_fast_n: Vec<f64>,
    /// Fork stroke samples, mm.
    pub fork_mm: Vec<f64>,
    /// Fork force along its legs at each stroke, N, static.
    pub fork_force_n: Vec<f64>,
    /// The same over a bump, N.
    pub fork_force_fast_n: Vec<f64>,
    /// Rider and bike, kg (no pack: a sag test's pack stays out of the bike as ridden).
    pub mass_kg: f64,
    /// Static load on each wheel less its unsprung weight, N (front, rear).
    pub sprung_load_n: [f64; 2],
    /// The share of the weight on the rear wheel, %.
    pub rear_pct: f64,
    /// Rear sag at the current shock pressure.
    pub rear_sag: Option<Sag>,
    /// Fork sag at the current fork pressure.
    pub fork_sag: Option<Sag>,
    /// Every logged sag measurement.
    pub tests: Vec<SagTestResult>,
    /// The fork's spring fitted to its measurements.
    pub fork_fit: Option<SpringFit>,
    /// The shock's.
    pub shock_fit: Option<SpringFit>,
    /// Assumptions standing in for missing parameters, in words.
    pub assumed: Vec<String>,
}

/// The number at `key`, or `default`, said once in `assumed`.
fn number_or(p: &Params, key: &str, default: f64, what: &str, assumed: &mut Vec<String>) -> f64 {
    number(p, key).unwrap_or_else(|| {
        let said = format!("{what}: {default}");
        if !assumed.contains(&said) {
            assumed.push(said);
        }
        default
    })
}

/// Rider and bike (kg) and the sprung load on each wheel (N, front and
/// rear). `carried` counts what the rider carried for a sag test; the log
/// keeps the last test's pack, so the bike as ridden leaves it out.
fn loads(model: &Model, p: &Params, carried: bool, assumed: &mut Vec<String>) -> (f64, f64, f64) {
    let m = mass_table(p);
    let pack = if carried { number(p, "rider.carried_kg").unwrap_or(0.0) } else { 0.0 };
    let mass = number_or(p, "mass.bike_kg", 16.0, "bike mass (kg)", assumed) + number_or(p, "rider.mass_kg", 75.0, "rider mass in kit (kg)", assumed) + pack;
    let (f, r) = wheel_loads_n(mass, model.cog_x_m, model.wheelbase_m);
    (mass, (f - m.front_unsprung_kg * G).max(0.0), (r - m.rear_unsprung_kg * G).max(0.0))
}

/// Everything the static springs of the bike as ridden are worked out from.
#[derive(Debug, Clone, PartialEq)]
struct Springs {
    mass_kg: f64,
    front_n: f64,
    rear_n: f64,
    fork: AirSpring,
    fork_pa: f64,
    /// Share of the front load along the fork's legs.
    axial: f64,
    /// None without both shock eyes.
    shock: Option<AirSpring>,
    shock_pa: f64,
}

impl Springs {
    fn new(model: &Model, p: &Params, assumed: &mut Vec<String>) -> Springs {
        let hta = number_or(p, "geometry.head_angle_deg", 64.0, "head angle (°)", assumed);
        let fork_stroke = number_or(p, "fork.travel_mm", 160.0, "fork travel (mm)", assumed) / 1000.0;
        let (mass_kg, front_n, rear_n) = loads(model, p, false, assumed);
        let shock_stroke = shock_stroke(&model.bike, model.bike.travel_max_m).filter(|s| *s > 1e-3);
        Springs {
            mass_kg,
            front_n,
            rear_n,
            fork: air_spring(p, End::Fork, fork_stroke),
            fork_pa: number_or(p, "fork.psi", 80.0, "fork pressure (psi)", assumed) * PSI_PA,
            axial: fork_axial_share(hta),
            shock: shock_stroke.map(|st| air_spring(p, End::Shock, st)),
            shock_pa: number_or(p, "shock.psi", 200.0, "shock pressure (psi)", assumed) * PSI_PA,
        }
    }
}

/// The suspension of a drawing with parameters `p`, beside the sag
/// measurements in `file`'s log.
pub fn suspension(file: &BikeFile, model: &Model, p: &Params) -> Suspension {
    /// When, the fit's input, psi and carried mass (kg).
    type LoggedSag = (i64, SagTest, f64, f64);

    let bike = &model.bike;
    let mut assumed = Vec::new();
    if !model.cog_placed {
        assumed.push(format!("centre of mass {:.0} % of the wheelbase ahead of the rear axle (place the centre of mass point)", 100.0 * DEFAULT_COG_SHARE));
    }
    let s = Springs::new(model, p, &mut assumed);
    let fork_stroke = s.fork.stroke_m;

    let n = 41;
    let travel: Vec<f64> = (0..n).map(|i| bike.travel_max_m * i as f64 / (n - 1) as f64).collect();
    let fork_x: Vec<f64> = (0..n).map(|i| fork_stroke * i as f64 / (n - 1) as f64).collect();
    let fx = s.fork.stroke_under(s.fork_pa, s.front_n * s.axial);
    let mut out = Suspension {
        travel_mm: travel.iter().map(|t| t * 1000.0).collect(),
        shock_stroke_mm: Vec::new(),
        leverage: Vec::new(),
        rear_force_n: Vec::new(),
        rear_force_fast_n: Vec::new(),
        fork_mm: fork_x.iter().map(|x| x * 1000.0).collect(),
        fork_force_n: fork_x.iter().map(|&x| s.fork.force_n(s.fork_pa, x, N_STATIC)).collect(),
        fork_force_fast_n: fork_x.iter().map(|&x| s.fork.force_n(s.fork_pa, x, N_DYNAMIC)).collect(),
        mass_kg: s.mass_kg,
        sprung_load_n: [s.front_n, s.rear_n],
        rear_pct: 100.0 * (1.0 - model.cog_x_m / model.wheelbase_m).clamp(0.0, 1.0),
        rear_sag: None,
        fork_sag: Some(Sag { stroke_mm: fx * 1000.0, pct: 100.0 * fx / fork_stroke, wheel_mm: None }),
        tests: Vec::new(),
        fork_fit: None,
        shock_fit: None,
        assumed: Vec::new(),
    };
    if let Some(shock) = &s.shock {
        for &t in &travel {
            out.shock_stroke_mm.push(shock_stroke(bike, t).unwrap_or(0.0) * 1000.0);
            out.leverage.push(leverage_ratio(bike, t).unwrap_or(f64::NAN));
            out.rear_force_n.push(rear_wheel_force_n(bike, shock, s.shock_pa, t, N_STATIC).unwrap_or(f64::NAN));
            out.rear_force_fast_n.push(rear_wheel_force_n(bike, shock, s.shock_pa, t, N_DYNAMIC).unwrap_or(f64::NAN));
        }
        if let Some(t) = rear_sag_travel_m(bike, shock, s.shock_pa, s.rear_n) {
            let x = shock_stroke(bike, t).unwrap_or(0.0);
            out.rear_sag = Some(Sag { stroke_mm: x * 1000.0, pct: 100.0 * x / shock.stroke_m, wheel_mm: Some(t * 1000.0) });
        }
    }

    // the logged measurements, each with the parameters of its day
    let mut fork_tests: Vec<LoggedSag> = Vec::new();
    let mut shock_tests: Vec<LoggedSag> = Vec::new();
    for m in sag_measurements(file) {
        let (_, f_n, r_n) = loads(model, &m.params, true, &mut assumed);
        let carried = number(&m.params, "rider.carried_kg").unwrap_or(0.0);
        if let (true, Some(sag), Some(psi)) = (m.fork, number(&m.params, "fork.sag_mm"), number(&m.params, "fork.psi")) {
            let spacers = number(&m.params, "fork.volume_reducers").unwrap_or(0.0);
            fork_tests.push((m.at_ms, SagTest { gauge_pa: psi * PSI_PA, load_n: f_n * s.axial, stroke_m: sag / 1000.0, spacers }, psi, carried));
        }
        if let (true, Some(sag), Some(psi), Some(shock)) = (m.shock, number(&m.params, "shock.sag_mm"), number(&m.params, "shock.psi"), &s.shock) {
            // the wheel's travel at the measured stroke, then the shock's force there through the leverage
            let x = (sag / 1000.0).min(shock.stroke_m);
            let (mut a, mut b) = (0.0, bike.travel_max_m);
            for _ in 0..60 {
                let mid = 0.5 * (a + b);
                if shock_stroke(bike, mid).unwrap_or(0.0) < x {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            let lr = leverage_ratio(bike, 0.5 * (a + b)).unwrap_or(1.0);
            let spacers = number(&m.params, "shock.volume_spacers").unwrap_or(0.0);
            shock_tests.push((m.at_ms, SagTest { gauge_pa: psi * PSI_PA, load_n: r_n * lr, stroke_m: x, spacers }, psi, carried));
        }
    }

    // fit each end, and set each measurement beside the current and fitted predictions
    let spacer_m3 = |key: &str, default_cc: f64| number(p, key).unwrap_or(default_cc) * 1e-6;
    let ends: [(End, Option<AirSpring>, &Vec<LoggedSag>, f64, &str); 2] = [
        (End::Fork, Some(s.fork), &fork_tests, spacer_m3("fork.reducer_cc", 10.0), "fork.volume_reducers"),
        (End::Shock, s.shock, &shock_tests, spacer_m3("shock.spacer_cc", 3.0), "shock.volume_spacers"),
    ];
    for (end, spring, tests, per, spacers_key) in ends {
        let Some(spring) = spring else { continue };
        let ts: Vec<SagTest> = tests.iter().map(|t| t.1).collect();
        let fitted = fit(&spring, &ts, per);
        let now_spacers = number(p, spacers_key).unwrap_or(0.0);
        for (at_ms, t, psi, carried) in tests {
            let at = |s: &AirSpring, base: f64| AirSpring { positive_m3: s.positive_m3 - (t.spacers - base) * per, ..*s }.stroke_under(t.gauge_pa, t.load_n) * 1000.0;
            out.tests.push(SagTestResult {
                at_ms: *at_ms,
                end: end.prefix(),
                psi: *psi,
                carried_kg: *carried,
                measured_mm: t.stroke_m * 1000.0,
                predicted_mm: at(&spring, now_spacers),
                fitted_mm: fitted.map(|f| at(&f.spring, ts[0].spacers)),
            });
        }
        let Some(f) = fitted else { continue };
        let k = end.prefix();
        let positive = f.spring.positive_m3 + ts[0].spacers * per;
        let round = |v: f64, places: i32| (v * 10f64.powi(places)).round() / 10f64.powi(places);
        let values: Params = [
            (format!("{k}.piston_area_cm2"), serde_json::json!(round(f.spring.area_m2 * 1e4, 2))),
            (format!("{k}.positive_volume_cc"), serde_json::json!(round(positive * 1e6, 1))),
            (format!("{k}.negative_volume_cc"), serde_json::json!(round(f.spring.negative_m3 * 1e6, 1))),
        ]
        .into();
        let v = SpringFit { piston_area_cm2: f.spring.area_m2 * 1e4, positive_volume_cc: positive * 1e6, negative_volume_cc: f.spring.negative_m3 * 1e6, rms_mm: f.rms_m * 1000.0, unknowns: f.unknowns, values };
        match end {
            End::Fork => out.fork_fit = Some(v),
            End::Shock => out.shock_fit = Some(v),
        }
    }
    if s.shock.is_none() {
        assumed.push("no rear spring: place both shock eyes".into());
    }
    out.assumed = assumed;
    out
}

/// The numbers the springs and sag are summed up by.
pub fn sag_metrics(s: &Suspension) -> Vec<Metric> {
    let last = |v: &[f64]| v.last().copied();
    let rear = s.rear_sag.as_ref();
    let fork = s.fork_sag.as_ref();
    vec![
        metric("Shock sag", "mm", rear.map(|r| r.stroke_mm)),
        metric("Shock sag", "%", rear.map(|r| r.pct)),
        metric("Rear wheel sag", "mm", rear.and_then(|r| r.wheel_mm)),
        metric("Rear wheel force at full travel, fast", "N", last(&s.rear_force_fast_n)),
        metric("Fork sag", "mm", fork.map(|f| f.stroke_mm)),
        metric("Fork sag", "%", fork.map(|f| f.pct)),
        metric("Fork force at full travel, fast", "N", last(&s.fork_force_fast_n)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bikelog::{save_bike, save_drivetrain, save_linkage, set_parameters, Bike};
    use idl_rs::calibration::params::PARAMS;
    use idl_rs::sim::model::sample_drawing;
    use serde_json::json;

    fn saved(values: &[(&str, serde_json::Value)]) -> SavedBike {
        let root = std::env::temp_dir().join(format!("idl-simulate-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        save_bike(&root, &Bike { bike_id: "gt".into(), name: "GT".into(), name_updated_at_ms: 1, ..Default::default() }).unwrap();
        let (l, d) = sample_drawing();
        save_linkage(&root, "gt", &l).unwrap();
        save_drivetrain(&root, "gt", &d).unwrap();
        if !values.is_empty() {
            set_parameters(&root, "gt", &params_of(values), "", "test", 10).unwrap();
        }
        let bike = SavedBike::load(&root, "gt", 20).unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        bike
    }

    fn params_of(values: &[(&str, serde_json::Value)]) -> Params {
        values.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    #[test]
    fn a_what_if_the_model_does_not_use_is_an_error_naming_what_it_uses() {
        // Arrange
        let bike = saved(&[]);

        // Act
        let fork = bike.with_bump_values(&params_of(&[("fork.lsc", json!(5))])).unwrap_err();
        let typo = bike.with_bump_values(&params_of(&[("rear_shock.psi", json!(200))])).unwrap_err();
        let coil = bike.with_sag_values(&params_of(&[("shock.spring_rate", json!(500))])).unwrap_err();

        // Assert
        assert!(fork.message.contains("does not use fork.lsc") && fork.message.contains("shock.psi"), "{fork}");
        assert!(typo.message.contains("not a setup field"), "{typo}");
        assert!(coil.message.contains("does not use shock.spring_rate"), "{coil}");
    }

    #[test]
    fn a_what_if_that_leaves_the_model_as_it_was_is_an_error() {
        // Arrange: one light part is below the least unsprung mass believed, so it is not used
        let bike = saved(&[("shock.psi", json!(190))]);

        // Act
        let same = bike.with_bump_values(&params_of(&[("shock.psi", json!(190))]));
        let unread = bike.with_bump_values(&params_of(&[("shock.psi", json!(200)), ("wheels.rear.hub_kg", json!(0.3))]));
        let negative = bike.with_bump_values(&params_of(&[("shock.lsc", json!(-2))]));

        // Assert
        assert!(same.unwrap_err().message.contains("changes nothing"));
        assert!(unread.unwrap_err().message.contains("wheels.rear.hub_kg"));
        assert!(negative.unwrap_err().message.contains("0 or more"));
    }

    #[test]
    fn a_recorded_what_if_takes_the_shock_but_not_a_mass_or_a_tyre() {
        // Arrange
        let bike = saved(&[("shock.psi", json!(190))]);

        // Act
        let shock = bike.with_recorded_values(&params_of(&[("shock.psi", json!(215))]));
        let mass = bike.with_recorded_values(&params_of(&[("rider.mass_kg", json!(90))]));
        let tyre = bike.with_recorded_values(&params_of(&[("rear_tyre.psi", json!(20))]));

        // Assert
        assert_eq!(shock.unwrap().params["shock.psi"], json!(215));
        assert!(mass.unwrap_err().message.contains("does not use rider.mass_kg"));
        assert!(tyre.unwrap_err().message.contains("does not use rear_tyre.psi"));
    }

    #[test]
    fn a_what_if_leaves_the_saved_bike_alone_and_lists_what_the_model_ignores() {
        // Arrange
        let bike = saved(&[("shock.psi", json!(190)), ("fork.lsc", json!(8))]);

        // Act
        let changed = bike.with_bump_values(&params_of(&[("shock.psi", json!(210))])).unwrap();

        // Assert
        assert_eq!((&bike.params["shock.psi"], &changed.params["shock.psi"]), (&json!(190), &json!(210)));
        assert_eq!(changed.ignored(REAR_END_FIELDS), vec!["fork.lsc".to_string()]);
    }

    #[test]
    fn the_springs_read_exactly_the_fields_listed() {
        // Arrange
        let bike = saved(&[]);
        let full: Params = PARAMS
            .iter()
            .map(|p| (p.key.to_string(), if p.kind == ParamKind::Text { json!("x") } else { json!(2.0) }))
            .chain(["fork", "shock"].iter().flat_map(|k| [(format!("{k}.positive_volume_cc"), json!(900.0)), (format!("{k}.piston_area_cm2"), json!(10.0))]))
            .chain([("fork.travel_mm".to_string(), json!(160.0)), ("geometry.head_angle_deg".to_string(), json!(64.0)), ("rider.mass_kg".to_string(), json!(80.0))])
            .collect();
        let base = Springs::new(&bike.model, &full, &mut Vec::new());

        // Act
        let mut read: Vec<&str> = PARAMS
            .iter()
            .filter(|p| {
                let mut one = full.clone();
                one.insert(p.key.to_string(), full[p.key].as_f64().map_or(json!("DH"), |v| json!(v * 1.1)));
                Springs::new(&bike.model, &one, &mut Vec::new()) != base
            })
            .map(|p| p.key)
            .collect();

        // Assert
        let mut listed = SAG_FIELDS.to_vec();
        read.sort_unstable();
        listed.sort_unstable();
        assert_eq!(read, listed);
    }

    #[test]
    fn suspension_more_fork_pressure_sags_less_and_leaves_the_rear_alone() {
        // Arrange
        let bike = saved(&[("fork.psi", json!(70))]);
        let changed = bike.with_sag_values(&params_of(&[("fork.psi", json!(85))])).unwrap();

        // Act
        let a = suspension(&bike.file, &bike.model, &bike.params);
        let b = suspension(&changed.file, &changed.model, &changed.params);

        // Assert
        assert!(b.fork_sag.unwrap().pct < a.fork_sag.unwrap().pct);
        assert_eq!(a.rear_sag, b.rear_sag);
    }

    #[test]
    fn suspension_a_logged_sag_measurement_is_fitted_exactly() {
        // Arrange
        let bike = saved(&[("shock.psi", json!(190)), ("shock.sag_mm", json!(17)), ("rider.carried_kg", json!(3))]);

        // Act
        let s = suspension(&bike.file, &bike.model, &bike.params);

        // Assert
        assert_eq!(s.tests.len(), 1);
        assert!((s.tests[0].fitted_mm.unwrap() - 17.0).abs() < 0.1, "{:?}", s.tests[0]);
        assert_eq!(s.shock_fit.unwrap().unknowns, 1);
    }

    #[test]
    fn load_a_bike_without_a_drawing_says_what_is_missing() {
        // Arrange
        let root = std::env::temp_dir().join(format!("idl-simulate-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        save_bike(&root, &Bike { bike_id: "gt".into(), name: "GT".into(), name_updated_at_ms: 1, ..Default::default() }).unwrap();

        // Act
        let undrawn = SavedBike::load(&root, "gt", 0).unwrap_err();
        let unknown = SavedBike::load(&root, "nope", 0).unwrap_err();

        // Assert
        assert!(undrawn.message.contains("no linkage"), "{undrawn}");
        assert_eq!(unknown.kind, SimulateErrorKind::NotFound);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn gear_a_cog_the_cassette_lacks_is_an_error_and_none_is_the_middle() {
        // Arrange
        let bike = saved(&[]);

        // Act / Assert
        assert_eq!(bike.gear(Some(52)).unwrap(), 11);
        assert_eq!(bike.gear(None).unwrap(), 6);
        assert!(bike.gear(Some(11)).unwrap_err().message.contains("no 11-tooth cog"));
    }
}
