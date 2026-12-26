//! The bike for the physics estimator, from a calibration, the bike's linkage
//! (if it has one) and the calibration's physics fit (if fitted). Mirrors the
//! PyTorch reference's `Bike.__init__` and `gt_force()`.

use super::bike::{Bike, Rear};
use super::fourbar::{fourbar, FourBarError};
use super::la::{exp, quat_to_mat, V3};
use crate::calibration::bike::CalibrationFit;
use crate::calibration::linkage::{Linkage, PhysicsFit};

/// Default distance of the fork pod beside the steering axis before a fit, m (a guess).
pub const STEER_OFFSET_M: f64 = 0.06;
/// Default crown-to-fork-pod length at top-out before a fit, m (a guess).
pub const BEND_LEN_M: f64 = 0.45;
/// Bushing overlap at top-out, m (a guess, not measured; only
/// [`Bike::bend_compliance`] uses it).
pub const BUSH_OVERLAP_M: f64 = 0.10;
/// Prior sigmas of the fitted geometry: steer point (m), bending length (m),
/// linkage scale. From the PyTorch reference's `FITTABLE`.
pub const GEOMETRY_SIGMA: [f64; 5] = [0.05, 0.05, 0.05, 0.15, 0.07];

/// The geometry the estimator fits: steer point (3, m), bending length (m),
/// linkage scale, in that order.
pub type Geometry = [f64; 5];

/// Why a bike could not be set up.
#[derive(Debug, Clone, PartialEq)]
pub enum SetupError {
    /// The calibration has no forward direction (only IMU0 was recorded).
    NoForward,
    /// The calibration has no fork pod (IMU1) or no rear pod (IMU2).
    MissingPod {
        /// The IMU index missing.
        imu_index: u8,
    },
    /// The linkage cannot be used.
    Linkage(FourBarError),
}

fn unit(v: [f64; 3]) -> V3<f64> {
    V3::<f64>::from_f64(v).unit()
}

/// The bike: calibration mounts and lever arms, the linkage's 4-bar (or the
/// generic rear without one), and the fitted geometry (or the defaults).
pub fn bike(cal: &CalibrationFit, linkage: Option<&Linkage>, fit: Option<&PhysicsFit>, rear_travel_m: f64) -> Result<Bike<f64>, SetupError> {
    let up = unit(cal.up);
    let fwd = unit(cal.forward.ok_or(SetupError::NoForward)?);
    let axis = cal.steer_axis.map(unit).unwrap_or(up);
    let pod = |i: u8| cal.imus.iter().find(|p| p.imu_index == i).ok_or(SetupError::MissingPod { imu_index: i });
    let (fork, rear) = (pod(1)?, pod(2)?);
    let r1 = V3::from_f64(fork.lever_m);
    let r2 = V3::from_f64(rear.lever_m);
    let lat = axis.cross(fwd).unit();
    let rear_path = match linkage {
        Some(l) => Rear::FourBar(fourbar(&l.points_m, rear_travel_m).map_err(SetupError::Linkage)?),
        None => Rear::Generic { axis: up.cross(fwd).unit(), pivot: r2.scale(0.6), rot_per_m: 0.25, dir: up },
    };
    // the fork pod was fitted with the bars wherever they were held; the steering zero turns its
    // mount to where they are straight
    let straight = exp(axis.scale(cal.steer_zero_deg.unwrap_or(0.0).to_radians()));
    let mut b = Bike {
        up,
        fwd,
        steer_axis: axis,
        steer_point: r1 + lat.scale(STEER_OFFSET_M),
        fork_mount: straight * quat_to_mat(fork.mount),
        fork_lever: r1,
        bend_len: BEND_LEN_M,
        bush_overlap: BUSH_OVERLAP_M,
        bend_vs_travel: true,
        rear_mount: quat_to_mat(rear.mount),
        rear_lever: r2,
        rear: rear_path,
        link_scale: linkage.map_or(1.0, Linkage::scale_prior),
        mount_err_fork: V3::zero(),
        mount_err_rear: V3::zero(),
    };
    if let Some(f) = fit {
        b = with_geometry(&b, &[f.steer_point[0], f.steer_point[1], f.steer_point[2], f.bend_len_m, f.link_scale]);
    }
    Ok(b)
}

/// The bike's fitted geometry.
pub fn geometry(b: &Bike<f64>) -> Geometry {
    let p = b.steer_point.0;
    [p[0], p[1], p[2], b.bend_len, b.link_scale]
}

/// `b` with geometry `g`.
pub fn with_geometry(b: &Bike<f64>, g: &Geometry) -> Bike<f64> {
    let mut out = b.clone();
    out.steer_point = V3([g[0], g[1], g[2]]);
    out.bend_len = g[3];
    out.link_scale = g[4];
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::bike::{ImuFit, BIKE_CALIBRATION_VERSION};
    use crate::estimate::physics::bike::{NL, PSI};

    #[test]
    fn bike_with_a_steering_zero_reads_bars_that_were_at_that_angle_as_straight() {
        // Arrange: the fork pod read 6 deg to the right with the bars straight
        let pod = |imu_index, lever_m| ImuFit { imu_index, mount: [0.8, 0.6, 0.0, 0.0], lever_m, rate_residual_rad_s: None, up_disagreement_deg: 0.0 };
        let cal = CalibrationFit {
            version: BIKE_CALIBRATION_VERSION,
            up: [0.0, 0.0, 1.0],
            forward: Some([1.0, 0.0, 0.0]),
            forward_from: None,
            forward_trim_deg: None,
            steer_axis: Some([-0.4, 0.0, 0.9]),
            steer_zero_deg: None,
            wheelbase_m: None,
            imu0_gyro_bias_rad_s: [0.0; 3],
            imus: vec![pod(1, [0.8, 0.0, -0.2]), pod(2, [-0.4, 0.0, -0.3])],
        };
        let mut turned = [0.0; NL];
        turned[PSI] = -6f64.to_radians();
        let before = bike(&cal, None, None, 0.16).unwrap().front_pose(&turned).0;

        // Act
        let after = bike(&cal.with_steer_zero(-6.0), None, None, 0.16).unwrap().front_pose(&[0.0; NL]).0;

        // Assert
        for (a, b) in after.0.iter().flatten().zip(before.0.iter().flatten()) {
            assert!((a - b).abs() < 1e-12, "{after:?} vs {before:?}");
        }
    }
}
