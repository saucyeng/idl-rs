//! A bike's drawing (linkage and drivetrain) and parameters put into the
//! simulator, and the runs made with them: the one path the CLI and the app
//! share. Lengths in metres in the bike side plane, as the rest of [`super`].

use serde::Serialize;

use super::bike::SimBike;
use super::dynamics::{simulate, DynConfig, DynResult};
use super::excite::{BumpTrain, Excitation};
use super::kinematics::{anti_squat_pct, drawn_snapshot, gear_curves, snapshot_near, GearCurves, Snapshot};
use super::path::chain_fit;
use super::ride::{changed_travel, ride_pedalling, Damper, Pedalling, RearEnd, RideOut, Terrain};
use super::suspension::{air_spring, shock_stroke, wheel_loads_n, End, G, PSI_PA};
use super::tyre::{Insert, Tyre};
use super::{SimError, SimErrorKind};
use crate::calibration::drivetrain::Drivetrain;
use crate::calibration::linkage::Linkage;
use crate::calibration::params::{mass_table, number, Params};

/// A rider and trail bike's centre of mass above the ground, m: a typical
/// figure for a drawing without the centre of mass placed.
pub const DEFAULT_COG_HEIGHT_M: f64 = 1.1;

/// The centre of mass ahead of the rear axle as a share of the wheelbase,
/// for a drawing without it placed.
pub const DEFAULT_COG_SHARE: f64 = 0.4;

/// Longest bump-train run, s.
pub const MAX_RUN_S: f64 = 120.0;

/// Rate the excitations are sampled at, Hz.
const RATE_HZ: f64 = 1000.0;

/// The parameters [`Model::rear_end`] reads, and so the only ones that can
/// change a ride over bumps.
pub const REAR_END_FIELDS: &[&str] = &[
    "shock.psi", "shock.volume_spacers", "shock.lsc", "shock.hsc", "shock.lsr", "shock.hsr",
    "shock.piston_area_cm2", "shock.positive_volume_cc", "shock.negative_volume_cc", "shock.spacer_cc",
    "rear_tyre.psi", "rear_tyre.model", "rear_tyre.width_in", "rear_tyre.insert_height_mm",
    "rear_tyre.mass_kg", "rear_tyre.insert_kg", "rear_tyre.sealant_kg",
    "wheels.rear.hub_kg", "wheels.rear.spokes_kg", "wheels.rear.rim_kg", "wheels.rear.axle_kg",
    "mass.bike_kg", "mass.frame_kg", "mass.rear_rotor_kg", "mass.rear_caliper_kg", "mass.cassette_kg", "mass.derailleur_kg",
    "rider.mass_kg",
];

/// The parameters a recorded ride can be re-run with ([`Model::change_recorded`]):
/// the shock's. The rest of [`REAR_END_FIELDS`] is mass, or a tyre whose
/// path the recording holds.
pub const RECORDED_FIELDS: &[&str] = &[
    "shock.psi", "shock.volume_spacers", "shock.lsc", "shock.hsc", "shock.lsr", "shock.hsr",
    "shock.piston_area_cm2", "shock.positive_volume_cc", "shock.negative_volume_cc", "shock.spacer_cc",
];

/// The rear wheel riding over bumps instead of following a prescribed
/// travel: each bump's shape and the pedalling. A [`BumpTrain`] gives the
/// speed, count, spacing and lead.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BumpRide {
    /// Each bump's height, m (negative: a step down).
    pub height_m: f64,
    /// Each bump's length along the trail, m.
    pub length_m: f64,
    /// Mean crank torque while riding, N·m; 0 coasts.
    pub pedal_torque_nm: f64,
    /// Cadence, rpm (held to 10-200).
    pub cadence_rpm: f64,
}

impl Default for BumpRide {
    fn default() -> Self {
        BumpRide { height_m: 0.08, length_m: 0.6, pedal_torque_nm: 0.0, cadence_rpm: 80.0 }
    }
}

/// A run over bumps: how the rear end rode and what the chain did.
#[derive(Debug, Clone)]
pub struct BumpRun {
    /// The rear end's motion and forces, at 1 kHz.
    pub ride: RideOut,
    /// The ground it rode over.
    pub terrain: Terrain,
    /// The chain on the travel that gave.
    pub chain: DynResult,
}

/// Every gear through travel, and one gear drawn at each sample.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Kinematics {
    /// Every gear's curves through travel.
    pub gears: Vec<GearCurves>,
    /// Gears that don't close the loop, with why.
    pub failed: Vec<(usize, String)>,
    /// Anti-squat, percent, per gear (as `gears`) and travel sample; null
    /// where the squat line is undefined.
    pub anti_squat_pct: Vec<Vec<Option<f64>>>,
    /// The centre of mass height anti-squat used, m.
    pub cog_height_m: f64,
    /// The chosen gear drawn at each travel sample where the loop closes, in metres.
    pub snapshots: Vec<Snapshot>,
    /// The travels (mm) where the chosen gear's loop doesn't close, with why.
    pub unclosed: Vec<(f64, String)>,
    /// The bike as photographed (topped out, the photo's gear, the cage at
    /// its drawn angle); null when it can't be drawn.
    pub drawn: Option<Snapshot>,
    /// The chain's links.
    pub chain_links: u32,
    /// Chain lengths (links) that fit every gear through travel.
    pub chain_fit: Option<(f64, f64)>,
}

/// One bike ready to simulate.
#[derive(Debug, Clone)]
pub struct Model {
    /// The linkage and drivetrain put together.
    pub bike: SimBike,
    /// Wheelbase, m.
    pub wheelbase_m: f64,
    /// Centre of mass ahead of the rear axle, m.
    pub cog_x_m: f64,
    /// Centre of mass above the ground, m.
    pub cog_height_m: f64,
    /// Whether the drawing places the centre of mass (else typical figures).
    pub cog_placed: bool,
}

fn bad(message: impl Into<String>) -> SimError {
    SimError::new(SimErrorKind::Excitation, message)
}

impl Model {
    /// The model of a drawing. `cog_height_m` stands in when the drawing
    /// doesn't place the centre of mass.
    pub fn new(linkage: &Linkage, drivetrain: &Drivetrain, cog_height_m: f64) -> Result<Model, SimError> {
        let bike = SimBike::new(linkage, drivetrain)?;
        let p = &linkage.points_m;
        // above the ground line: rear to front tyre contact, a wheel radius under each axle, topped out
        let height = p.centre_of_mass.map(|c| {
            let r = drivetrain.wheel_radius_m;
            let (a, b) = ([p.rear_axle[0], p.rear_axle[1] - r], [p.front_axle[0], p.front_axle[1] - r]);
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            (dx * (c[1] - a[1]) - dy * (c[0] - a[0])) / dx.hypot(dy).max(1e-9)
        });
        Ok(Model {
            bike,
            wheelbase_m: linkage.wheelbase_m,
            cog_x_m: p.centre_of_mass.map_or(DEFAULT_COG_SHARE * linkage.wheelbase_m, |c| c[0]),
            cog_height_m: height.unwrap_or(cog_height_m),
            cog_placed: height.is_some(),
        })
    }

    fn enabled(&self) -> impl Fn(usize) -> bool + '_ {
        |i| self.bike.drivetrain.rollers[i].enabled
    }

    /// `gear`, held to the cassette's (0 = smallest cog).
    pub fn gear(&self, gear: usize) -> usize {
        gear.min(self.bike.drivetrain.cassette_teeth.len() - 1)
    }

    fn anti_squat(&self, curves: &GearCurves) -> Vec<Option<f64>> {
        curves.squat_angle_deg.iter().map(|a| a.map(|a| anti_squat_pct(a, self.cog_height_m, self.wheelbase_m))).collect()
    }

    /// Every gear through travel at `samples` (2-81) travels, with `gear` drawn at each.
    pub fn kinematics(&self, gear: usize, samples: usize) -> Kinematics {
        let enabled = self.enabled();
        let samples = samples.clamp(2, 81);
        let (mut gears, mut failed) = (Vec::new(), Vec::new());
        for g in 0..self.bike.drivetrain.cassette_teeth.len() {
            match gear_curves(&self.bike, g, samples, &enabled) {
                Ok(c) => gears.push(c),
                Err(e) => failed.push((g, e.message)),
            }
        }
        let gear = self.gear(gear);
        let mut snapshots: Vec<Snapshot> = Vec::with_capacity(samples);
        let mut unclosed = Vec::new();
        for k in 0..samples {
            let s = self.bike.travel_max_m * k as f64 / (samples - 1) as f64;
            let near = snapshots.last().map_or(0.0, |p| p.cage_deg.to_radians());
            match snapshot_near(&self.bike, s, gear, near, &enabled) {
                Ok(snap) => snapshots.push(snap),
                Err(e) => unclosed.push((s * 1000.0, e.message)),
            }
        }
        Kinematics {
            anti_squat_pct: gears.iter().map(|g| self.anti_squat(g)).collect(),
            gears,
            failed,
            cog_height_m: self.cog_height_m,
            snapshots,
            unclosed,
            drawn: drawn_snapshot(&self.bike, &enabled).ok(),
            chain_links: self.bike.drivetrain.chain_links,
            chain_fit: chain_fit(&self.bike, &enabled),
        }
    }

    /// The rear end from the bike's parameters, with the defaults and
    /// assumptions that stood in for missing ones, in words.
    pub fn rear_end(&self, p: &Params) -> Result<(RearEnd, Vec<String>), SimError> {
        let mut assumed = Vec::new();
        let mut or = |key: &str, default: f64, what: &str| {
            number(p, key).unwrap_or_else(|| {
                assumed.push(format!("{what}: {default}"));
                default
            })
        };
        let stroke = shock_stroke(&self.bike, self.bike.travel_max_m)
            .filter(|s| *s > 1e-3)
            .ok_or_else(|| SimError::new(SimErrorKind::Linkage, "riding needs the shock: place both shock eyes"))?;
        let mass = or("mass.bike_kg", 16.0, "bike mass (kg)") + or("rider.mass_kg", 75.0, "rider mass in kit (kg)");
        let m = mass_table(p);
        let unsprung = if m.rear_unsprung_kg > 0.5 { m.rear_unsprung_kg } else { or("", 4.5, "rear unsprung mass (kg)") };
        let (_, rear_n) = wheel_loads_n(mass, self.cog_x_m, self.wheelbase_m);
        let psi = or("shock.psi", 200.0, "shock pressure (psi)");
        let tyre_psi = or("rear_tyre.psi", 25.0, "rear tyre (psi)");
        let width_in = or("rear_tyre.width_in", 2.4, "rear tyre width (in)");
        // a DH-type casing from the model's name; the casing and insert stiffnesses are assumed
        let dh = p.get("rear_tyre.model").and_then(|v| v.as_str()).is_some_and(|m| ["dh", "dd", "downhill", "double down", "super gravity"].iter().any(|k| m.to_lowercase().contains(k)));
        let insert_mm = number(p, "rear_tyre.insert_height_mm").unwrap_or(if number(p, "rear_tyre.insert_kg").unwrap_or(0.0) > 0.0 { 25.0 } else { 0.0 });
        let mut tyre = Tyre::mtb_29(width_in, tyre_psi, dh, false);
        if insert_mm > 0.0 {
            tyre.insert = Some(Insert { height_m: insert_mm / 1000.0, stiffness_n_m: 60_000.0 });
        }
        assumed.push(format!("tyre: {} casing{}, its stiffness and the insert's assumed", if dh { "DH" } else { "trail" }, if insert_mm > 0.0 { format!(", a {insert_mm:.0} mm insert") } else { String::new() }));
        // clicks from closed open the damper about 8 % each from twice the
        // default when closed: a placeholder curve until the shock is identified
        let scale = |key: &str| number(p, key).map_or(1.0, |c| 0.92_f64.powf(c.max(0.0) - 8.0));
        let d = Damper::default();
        let damper = Damper { lsc_ns_m: d.lsc_ns_m * scale("shock.lsc"), hsc_ns_m: d.hsc_ns_m * scale("shock.hsc"), lsr_ns_m: d.lsr_ns_m * scale("shock.lsr"), hsr_ns_m: d.hsr_ns_m * scale("shock.hsr"), knee_mps: d.knee_mps };
        assumed.push("damping from clicks: a placeholder curve (8 % per click, 8 clicks = typical)".into());
        if !self.cog_placed {
            assumed.push(format!("centre of mass {:.0} % of the wheelbase ahead of the rear axle", 100.0 * DEFAULT_COG_SHARE));
        }
        let rear = RearEnd {
            sprung_kg: (rear_n / G - unsprung).max(1.0),
            unsprung_kg: unsprung,
            spring: air_spring(p, End::Shock, stroke),
            gauge_pa: psi * PSI_PA,
            damper,
            tyre,
        };
        Ok((rear, assumed))
    }

    fn check_train(&self, input: &BumpTrain) -> Result<(), SimError> {
        let ok = (1..=200).contains(&input.count) && input.spacing_s > 0.0 && input.compress_s > 0.0 && input.rebound_s > 0.0 && input.depth_m <= self.bike.travel_max_m + 1e-9 && input.sag_m >= 0.0;
        if !ok {
            return Err(bad("the bumps need 1-200 hits, positive times, and a depth within the travel"));
        }
        if input.duration_s() > MAX_RUN_S {
            return Err(bad(format!("a run is at most {MAX_RUN_S} s")));
        }
        Ok(())
    }

    /// The chain on the motion `exc`; `progress` hears the fraction done.
    fn chain(&self, gear: usize, exc: &Excitation, progress: &mut dyn FnMut(f64)) -> Result<DynResult, SimError> {
        simulate(&self.bike, self.gear(gear), &self.enabled(), exc, &DynConfig::default(), &mut |f| {
            progress(f);
            true
        })
    }

    /// The chain through a train of hits whose rear travel is prescribed.
    pub fn run_prescribed(&self, gear: usize, input: &BumpTrain, progress: &mut dyn FnMut(f64)) -> Result<DynResult, SimError> {
        self.check_train(input)?;
        self.chain(gear, &input.excitation(RATE_HZ), progress)
    }

    /// The rear end `rear` riding over bumps shaped as `ride` at the train's
    /// speed, count and spacing, then the chain on the travel that gives.
    pub fn run_bumps(&self, gear: usize, rear: &RearEnd, input: &BumpTrain, ride: &BumpRide, progress: &mut dyn FnMut(f64)) -> Result<BumpRun, SimError> {
        self.check_train(input)?;
        if !(ride.length_m > 0.05 && ride.height_m.abs() <= 1.0) {
            return Err(bad("a bump needs a length over 5 cm and a height within a metre"));
        }
        let terrain = Terrain::bumps(input.count, ride.height_m, ride.length_m, input.spacing_s * input.speed_mps, input.lead_s * input.speed_mps);
        // pedalling: the gear's anti-squat through travel decides how much the drive squats the rear
        let pedal = if ride.pedal_torque_nm > 0.0 {
            let gear = self.gear(gear);
            let curves = gear_curves(&self.bike, gear, 17, &self.enabled())?;
            let d = &self.bike.drivetrain;
            Some(Pedalling {
                torque_nm: ride.pedal_torque_nm,
                cadence_rpm: ride.cadence_rpm.clamp(10.0, 200.0),
                chainring_teeth: d.chainring_teeth,
                cog_teeth: d.cassette_teeth[gear],
                wheel_radius_m: d.wheel_radius_m,
                cog_height_m: self.cog_height_m,
                wheelbase_m: self.wheelbase_m,
                anti_squat: curves.travel_mm.iter().zip(self.anti_squat(&curves)).filter_map(|(t, a)| a.map(|a| (t / 1000.0, a))).collect(),
            })
        } else {
            None
        };
        let out = ride_pedalling(&self.bike, rear, &terrain, input.speed_mps, input.duration_s() + 0.3, RATE_HZ, pedal.as_ref())?;
        let chain = self.chain(gear, &out.excitation, progress)?;
        Ok(BumpRun { ride: out, terrain, chain })
    }

    /// A stretch recorded with the rear end `before` as it would have moved
    /// with `after`'s shock, the wheel's path and every other load kept
    /// ([`changed_travel`]).
    pub fn change_recorded(&self, before: &RearEnd, after: &RearEnd, recorded: &Excitation) -> Result<Excitation, SimError> {
        recorded.validate()?;
        let (n, t) = (recorded.t_s.len(), &recorded.t_s);
        let travel_m = changed_travel(&self.bike, before, after, &recorded.travel_m, (n - 1) as f64 / (t[n - 1] - t[0]))?;
        Ok(Excitation { travel_m, ..recorded.clone() })
    }

    /// The chain over a recorded stretch, its travel held within this bike's.
    /// Returns the motion used and the result.
    pub fn run_recorded(&self, gear: usize, recorded: &Excitation, progress: &mut dyn FnMut(f64)) -> Result<(Excitation, DynResult), SimError> {
        let mut exc = recorded.clone();
        for s in &mut exc.travel_m {
            *s = s.min(self.bike.travel_max_m);
        }
        let r = self.chain(gear, &exc, progress)?;
        Ok((exc, r))
    }
}

/// A GT Force-shaped linkage and a typical drivetrain, for tests.
#[cfg(any(test, feature = "test-fixtures"))]
pub fn sample_drawing() -> (Linkage, Drivetrain) {
    use crate::calibration::linkage::LinkagePoints;
    let linkage = Linkage {
        updated_at_ms: 1,
        points_m: LinkagePoints {
            front_axle: [1.28, 0.0],
            rear_axle: [0.0, 0.0],
            main_pivot: [0.43717, 0.08031],
            horst: [0.07805, -0.01296],
            ss_rocker: [0.37094, 0.18068],
            rocker_frame: [0.48793, 0.19457],
            shock_frame: Some([0.52277, 0.04682]),
            shock_rocker: Some([0.55827, 0.25971]),
            imu0: [0.47677, 0.36738],
            fork_pod: None,
            rear_pod: None,
            centre_of_mass: None,
        },
        wheelbase_m: 1.28,
        rear_travel_m: 0.16,
        front_travel_m: None,
        shock_eye_to_eye_m: None,
        source_image: None,
    };
    (linkage, Drivetrain::typical([0.43, -0.02], 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::params::{ParamKind, PARAMS};
    use serde_json::json;

    fn model() -> Model {
        let (l, d) = sample_drawing();
        Model::new(&l, &d, DEFAULT_COG_HEIGHT_M).unwrap()
    }

    #[test]
    fn rear_end_reads_exactly_the_fields_it_lists() {
        // Arrange: every number set, so no field hides behind another's absence
        let m = model();
        let full: Params = PARAMS
            .iter()
            .map(|p| (p.key.to_string(), if p.kind == ParamKind::Text { json!("trail") } else { json!(2.0) }))
            .chain([("shock.positive_volume_cc".to_string(), json!(400.0)), ("shock.piston_area_cm2".to_string(), json!(16.0)), ("mass.bike_kg".to_string(), json!(60.0)), ("rider.mass_kg".to_string(), json!(80.0))])
            .collect();
        let base = m.rear_end(&full).unwrap().0;

        // Act
        let mut read: Vec<&str> = PARAMS
            .iter()
            .filter(|p| {
                let mut one = full.clone();
                let now = full[p.key].as_f64();
                one.insert(p.key.to_string(), now.map_or(json!("DH"), |v| json!(v * 1.5)));
                m.rear_end(&one).unwrap().0 != base
            })
            .map(|p| p.key)
            .collect();

        // Assert
        let mut listed = REAR_END_FIELDS.to_vec();
        read.sort_unstable();
        listed.sort_unstable();
        assert_eq!(read, listed);
    }

    #[test]
    fn run_bumps_more_shock_pressure_sags_less() {
        // Arrange
        let m = model();
        let input = BumpTrain { count: 1, lead_s: 0.1, ..BumpTrain::default() };
        let rear = |psi: f64| m.rear_end(&[("shock.psi".to_string(), json!(psi))].into()).unwrap().0;

        // Act
        let soft = m.run_bumps(5, &rear(170.0), &input, &BumpRide::default(), &mut |_| {}).unwrap();
        let firm = m.run_bumps(5, &rear(220.0), &input, &BumpRide::default(), &mut |_| {}).unwrap();

        // Assert
        assert!(firm.ride.sag_m < soft.ride.sag_m, "{} {}", firm.ride.sag_m, soft.ride.sag_m);
        assert!(!firm.chain.channels.is_empty());
    }

    #[test]
    fn run_recorded_travel_past_the_bikes_is_held_at_its_end() {
        // Arrange
        let m = model();
        let n = 200;
        let exc = Excitation { t_s: (0..n).map(|i| i as f64 / 1000.0).collect(), travel_m: vec![0.3; n], fx: vec![0.0; n], fy: vec![G; n], omega: vec![0.0; n], speed_mps: vec![5.0; n] };

        // Act
        let (used, _) = m.run_recorded(5, &exc, &mut |_| {}).unwrap();

        // Assert
        assert!(used.travel_m.iter().all(|s| (*s - 0.16).abs() < 1e-12));
    }

    #[test]
    fn a_drawing_without_shock_eyes_cannot_ride_bumps() {
        // Arrange
        let (mut l, d) = sample_drawing();
        l.points_m.shock_frame = None;
        let m = Model::new(&l, &d, DEFAULT_COG_HEIGHT_M).unwrap();

        // Act
        let r = m.rear_end(&Params::new());

        // Assert
        assert_eq!(r.unwrap_err().kind, SimErrorKind::Linkage);
    }
}
