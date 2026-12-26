//! What the solved attitude and velocity say about the riding: lean, heading,
//! direction of travel, slide angle, body acceleration, the bar angle a turn
//! needs and understeer, and what straight-line riding leaves to correct in
//! the bike's calibration.
//!
//! Signs: roll + leaning right, pitch + nose up, heading and course degrees
//! clockwise from north, slip + nose right of travel, steer + bars left, long
//! accel + speeding up, lat accel + to the right.

use nalgebra::{Matrix3, Rotation3, UnitQuaternion};

use super::bike::Bike;
use super::la::{M3, V3};
use super::pipeline::bike_axes;

/// Standard gravity, m/s^2.
const G_MPS2: f64 = 9.80665;
/// Below this speed at the rear wheel, course, slip and steer needed are blank, m/s.
pub const COURSE_MIN_SPEED_MPS: f64 = 3.0;
/// Slowest turn (rad/s about the vertical) understeer is given for: below it "toward the turn"
/// has no direction.
const UNDERSTEER_MIN_TURN_RATE: f64 = 0.05;
/// Slowest riding that says which way the bike goes straight, m/s (15 km/h).
const STRAIGHT_MIN_SPEED_MPS: f64 = 15.0 / 3.6;
/// Fastest turn that counts as riding straight, rad/s about the vertical.
const STRAIGHT_MAX_TURN_RATE: f64 = 0.05;
/// Least straight riding a calibration is corrected from, s.
const STRAIGHT_MIN_S: f64 = 30.0;
/// Largest forward correction believed, deg: beyond it the frame is not a mount error off.
const FORWARD_MAX_DEG: f64 = 20.0;

/// The frame's attitude and motion at one grid sample (NaN where not solved).
#[derive(Clone, Copy, Debug)]
pub struct NavState {
    /// Bike axes (X forward, Y left, Z up) -> nav (X north, Y west, Z up).
    pub r: M3<f64>,
    /// Velocity at IMU0, nav, m/s.
    pub v: V3<f64>,
    /// Acceleration at IMU0, nav, m/s^2.
    pub vd: V3<f64>,
    /// Angular rate, nav, rad/s.
    pub w: V3<f64>,
}

impl NavState {
    /// Not solved.
    pub const NAN: NavState = NavState { r: M3([[f64::NAN; 3]; 3]), v: V3([f64::NAN; 3]), vd: V3([f64::NAN; 3]), w: V3([f64::NAN; 3]) };
}

/// The bike's dimensions these outputs need.
#[derive(Clone, Copy, Debug)]
pub struct Chassis {
    /// From IMU0 to the rear pod in the bike's level plane, bike axes, m. Travel direction is read
    /// there: a yawing frame sweeps its front sideways, and at the rear wheel the angle left is
    /// the rear tyre's slide.
    pub rear: V3<f64>,
    /// Steering axis from the bike's vertical, rad.
    pub caster_rad: f64,
    /// Wheelbase topped out, m; None leaves steer needed and understeer blank.
    pub wheelbase_m: Option<f64>,
}

impl Chassis {
    /// From the solver's bike and the calibration's wheelbase.
    pub fn new(bike: &Bike<f64>, wheelbase_m: Option<f64>) -> Self {
        let lever = bike_axes(bike).t() * bike.rear_lever;
        Chassis {
            rear: V3([lever.0[0], lever.0[1], 0.0]),
            caster_rad: bike.steer_axis.unit().dot(bike.up.unit()).clamp(-1.0, 1.0).acos(),
            wheelbase_m,
        }
    }
}

/// The riding output channels: id and unit, in [`riding_outputs`]' order.
pub const RIDING_CHANNELS: [(&str, &str); 10] = [
    ("Physics roll (deg)", "deg"),
    ("Physics pitch (deg)", "deg"),
    ("Physics heading (deg)", "deg"),
    ("Physics course (deg)", "deg"),
    ("Physics slip (deg)", "deg"),
    ("Physics speed (m/s)", "m/s"),
    ("Physics long accel (g)", "g"),
    ("Physics lat accel (g)", "g"),
    ("Physics steer needed (deg)", "deg"),
    ("Physics understeer (deg)", "deg"),
];
/// Places in [`RIDING_CHANNELS`] that [`straight_line_trims`] reads.
const HEADING: usize = 2;
const SLIP: usize = 4;
const SPEED: usize = 5;

/// Degrees into (-180, 180].
fn wrap_deg(d: f64) -> f64 {
    (d + 540.0).rem_euclid(360.0) - 180.0
}

/// One sample's outputs in [`RIDING_CHANNELS`]' order; `steer_rad` is the solved bar angle.
pub fn riding_outputs(s: &NavState, c: &Chassis, steer_rad: f64) -> [f64; 10] {
    if !s.r.0[0][0].is_finite() {
        return [f64::NAN; 10];
    }
    let m = Matrix3::from_fn(|i, j| s.r.0[i][j]);
    // roll about X, pitch about Y (positive tips the nose down), yaw about up (toward west)
    let (roll, pitch, yaw) = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(m)).euler_angles();
    let heading = (-yaw).to_degrees().rem_euclid(360.0);
    let speed = |v: V3<f64>| v.0[0].hypot(v.0[1]);
    let accel = s.r.t() * s.vd.scale(1.0 / G_MPS2);
    let mut out = [roll.to_degrees(), -pitch.to_degrees(), heading, f64::NAN, f64::NAN, speed(s.v), accel.0[0], -accel.0[1], f64::NAN, f64::NAN];
    let rear = s.v + s.w.cross(s.r * c.rear);
    if speed(rear) >= COURSE_MIN_SPEED_MPS {
        let course = (-rear.0[1]).atan2(rear.0[0]).to_degrees().rem_euclid(360.0);
        out[3] = course;
        out[4] = wrap_deg(heading - course);
        if let Some(wheelbase) = c.wheelbase_m {
            let (needed, under) = kinematic_steer(wheelbase, s.w.0[2], speed(rear), roll, c.caster_rad, steer_rad);
            out[8] = needed.to_degrees();
            out[9] = under.map_or(f64::NAN, f64::to_degrees);
        }
    }
    out
}

/// The bar angle a bike that does not slide needs, rad (left positive), and the understeer
/// angle, rad (None while turning slower than [`UNDERSTEER_MIN_TURN_RATE`]).
///
/// A wheelbase `p` following a circle with neither tyre slipping has its front wheel steered, on
/// the ground, by `atan(p turn_rate / speed)` (turn rate about the vertical, speed at the rear
/// wheel). About an axis leaning back by `caster`, on a bike leaned by `lean`, a bar angle of 1
/// steers the ground track by `cos caster / cos lean`, to first order: trail, tyre section and
/// the wheelbase shortening with fork travel are left out, so understeer compares corners and
/// setups with each other, not with zero. Positive: the front is pushing.
pub fn kinematic_steer(wheelbase: f64, turn_rate: f64, speed: f64, lean: f64, caster: f64, steer: f64) -> (f64, Option<f64>) {
    let on_ground = (wheelbase * turn_rate / speed).atan();
    let bars_per_ground = lean.cos() / caster.cos();
    let under = (turn_rate.abs() >= UNDERSTEER_MIN_TURN_RATE).then(|| (steer / bars_per_ground - on_ground) * turn_rate.signum());
    (on_ground * bars_per_ground, under)
}

/// What a ride's straight-line riding says is left to correct in the bike's calibration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StraightLineTrims {
    /// How far to turn the calibration's forward, deg anticlockwise seen from above, for straight
    /// riding to read zero slip. None with under 30 s of straight riding above 15 km/h, or when
    /// the answer is over 20 deg.
    pub forward_deg: Option<f64>,
    /// What the bars read going straight, deg.
    pub steer_zero_deg: Option<f64>,
}

/// The trims from each sample's [`riding_outputs`] and steer (deg), `dt` s apart: medians, so
/// slides and crosswind in a few straights do not move them.
pub fn straight_line_trims(riding: &[[f64; 10]], steer_deg: &[f64], dt: f64) -> StraightLineTrims {
    let half = ((0.5 / dt).round() as usize).max(1);
    let stride = ((0.02 / dt).round() as usize).max(1); // 50 a second is plenty for a median
    let straight: Vec<usize> = (half..riding.len().saturating_sub(half))
        .step_by(stride)
        .filter(|&i| {
            let turned = wrap_deg(riding[i + half][HEADING] - riding[i - half][HEADING]).to_radians();
            (turned / (2.0 * half as f64 * dt)).abs() <= STRAIGHT_MAX_TURN_RATE && riding[i][SPEED] >= STRAIGHT_MIN_SPEED_MPS
        })
        .collect();
    let median = |value: &dyn Fn(usize) -> f64| {
        let mut v: Vec<f64> = straight.iter().map(|&i| value(i)).filter(|x| x.is_finite()).collect();
        if (v.len() * stride) as f64 * dt < STRAIGHT_MIN_S {
            return None;
        }
        v.sort_by(f64::total_cmp);
        Some(v[v.len() / 2])
    };
    StraightLineTrims { forward_deg: median(&|i| riding[i][SLIP]).filter(|d| d.abs() <= FORWARD_MAX_DEG), steer_zero_deg: median(&|i| steer_deg[i]) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimate::physics::la::exp;

    const CHASSIS: Chassis = Chassis { rear: V3([-0.7, 0.0, 0.0]), caster_rad: 0.45, wheelbase_m: Some(1.25) };

    /// Rotation by `deg` about unit axis `k` (0 X, 1 Y, 2 Z).
    fn about(k: usize, deg: f64) -> M3<f64> {
        let mut w = [0.0; 3];
        w[k] = deg.to_radians();
        exp(V3(w))
    }

    fn state(r: M3<f64>, v: [f64; 3]) -> NavState {
        NavState { r, v: V3(v), vd: V3([0.0; 3]), w: V3([0.0; 3]) }
    }

    #[test]
    fn riding_outputs_leaned_right_and_climbing_eastward_read_positive_with_heading_90() {
        // Arrange: yaw -90 deg (forward east), nose up 10, leaned right 30
        let r = about(2, -90.0) * about(1, -10.0) * about(0, 30.0);

        // Act
        let o = riding_outputs(&state(r, [0.0, -8.0, 0.0]), &CHASSIS, 0.0);

        // Assert
        for (got, want) in o.iter().zip([30.0, 10.0, 90.0, 90.0, 0.0, 8.0, 0.0, 0.0]) {
            assert!((got - want).abs() < 1e-9, "{o:?}");
        }
    }

    #[test]
    fn riding_outputs_acceleration_is_forward_and_to_the_right_whatever_the_heading() {
        // Arrange: heading west; speeding up at 0.5 g and turning right (toward north) at 0.3 g
        let mut s = state(about(2, 90.0), [0.0, 8.0, 0.0]);
        s.vd = V3([0.3 * G_MPS2, 0.5 * G_MPS2, 0.0]);

        // Act
        let o = riding_outputs(&s, &CHASSIS, 0.0);

        // Assert
        assert!((o[6] - 0.5).abs() < 1e-9 && (o[7] - 0.3).abs() < 1e-9, "{o:?}");
    }

    #[test]
    fn riding_outputs_course_is_the_rear_wheels_not_the_sweeping_frames() {
        // Arrange: heading north at 7 m/s with the rear going straight ahead while the frame yaws
        // left at 1 rad/s, so IMU0, 0.7 m ahead, also moves west at 0.7 m/s
        let mut s = state(M3::eye(), [7.0, 0.7, 0.0]);
        s.w = V3([0.0, 0.0, 1.0]);

        // Act
        let o = riding_outputs(&s, &CHASSIS, 0.0);

        // Assert
        assert!(o[4].abs() < 1e-9, "slip {}", o[4]);
    }

    #[test]
    fn riding_outputs_walking_pace_leaves_course_slip_and_steer_needed_blank() {
        // Act
        let o = riding_outputs(&state(M3::eye(), [2.0, 0.0, 0.0]), &CHASSIS, 0.1);

        // Assert
        assert!(o[0].is_finite() && o[2].is_finite());
        assert!([3, 4, 8, 9].iter().all(|&i| o[i].is_nan()), "{o:?}");
    }

    #[test]
    fn kinematic_steer_upright_vertical_axis_is_the_bicycle_model_angle() {
        // Act
        let (needed, under) = kinematic_steer(1.2, 0.5, 6.0, 0.0, 0.0, 0.1);

        // Assert
        assert!((needed - 0.1_f64.atan()).abs() < 1e-12);
        assert!((under.unwrap() - (0.1 - 0.1_f64.atan())).abs() < 1e-12);
    }

    #[test]
    fn kinematic_steer_more_lock_than_the_turn_needs_is_understeer_either_way_round() {
        // Act
        let left = kinematic_steer(1.2, 0.5, 6.0, -0.3, 0.45, 0.2).1.unwrap();
        let right = kinematic_steer(1.2, -0.5, 6.0, 0.3, 0.45, -0.2).1.unwrap();

        // Assert
        assert!(left > 0.0);
        assert!((left - right).abs() < 1e-12);
    }

    #[test]
    fn kinematic_steer_opposite_lock_is_oversteer() {
        // Act
        let (_, under) = kinematic_steer(1.2, 0.5, 6.0, -0.3, 0.45, -0.1);

        // Assert
        assert!(under.unwrap() < 0.0);
    }

    #[test]
    fn kinematic_steer_going_straight_has_no_understeer_angle() {
        // Act + Assert
        assert_eq!(kinematic_steer(1.2, 0.01, 6.0, 0.0, 0.45, 0.02).1, None);
    }

    /// 100 Hz riding at `speed`: 40 s straight reading `slip` and `steer`, then 40 s turning at
    /// 20 deg/s reading 30 deg of both.
    fn ride(slip: f64, steer: f64, speed: f64) -> (Vec<[f64; 10]>, Vec<f64>) {
        (0..8000)
            .map(|i| {
                let turning = i >= 4000;
                let mut o = [0.0; 10];
                o[HEADING] = if turning { (355.0 + (i - 4000) as f64 * 0.2).rem_euclid(360.0) } else { 355.0 };
                o[SLIP] = if turning { 30.0 } else { slip };
                o[SPEED] = speed;
                (o, if turning { 30.0 } else { steer })
            })
            .unzip()
    }

    #[test]
    fn straight_line_trims_are_the_medians_riding_straight_and_ignore_the_corners() {
        // Arrange
        let (riding, steer) = ride(-4.0, 1.5, 8.0);

        // Act
        let t = straight_line_trims(&riding, &steer, 0.01);

        // Assert
        assert_eq!(t, StraightLineTrims { forward_deg: Some(-4.0), steer_zero_deg: Some(1.5) });
    }

    #[test]
    fn straight_line_trims_too_slow_too_short_or_too_far_off_are_absent() {
        // Arrange
        let (slow, steer) = ride(-4.0, 1.5, 3.5);
        let (riding, _) = ride(-4.0, 1.5, 8.0);
        let (sideways, _) = ride(45.0, 1.5, 8.0);

        // Act + Assert
        let none = StraightLineTrims { forward_deg: None, steer_zero_deg: None };
        assert_eq!(straight_line_trims(&slow, &steer, 0.01), none);
        assert_eq!(straight_line_trims(&riding[2000..], &steer[2000..], 0.01), none);
        assert_eq!(straight_line_trims(&sideways, &steer, 0.01).forward_deg, None);
    }
}
