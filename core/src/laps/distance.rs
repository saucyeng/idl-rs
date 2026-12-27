//! Metres along a track's reference line at each GPS fix, so that two runs of
//! one trail can be compared at the same place.
//!
//! The nearest point on the line gives the place, but a fix is 2–4 m out along
//! the trail, and differently on every run. Travelled distance (GPS speed or
//! wheel turns, integrated) is smooth over tens of metres and drifts over
//! hundreds. A Kalman smoother joins them: travelled distance carries the
//! position from fix to fix, and the fixes stop it drifting.

use crate::gps::GpsFix;
use crate::tracks::geometry::closest_point_on_polyline;

/// Metres per degree of latitude.
const M_PER_DEG: f64 = 111_320.0;
/// A fix further than this from the line is not on the track, metres. Matches
/// [`crate::tracks::VisitParams`]'s default.
const MAX_OFF_LINE_M: f64 = 30.0;
/// Along-trail error of a fix, metres (1 sigma).
const FIX_SIGMA_M: f64 = 3.0;
/// Growth of travelled distance's error, m² per metre travelled. With
/// [`FIX_SIGMA_M`] it averages the fixes over about 60 m either way.
const DRIFT_M2_PER_M: f64 = 0.0025;
/// How far a run's travelled distance is from the line's own length, as a
/// ratio (1 sigma): tyre size, and the line a rider takes through corners.
const SCALE_SIGMA: f64 = 0.05;
/// Travelled distance and the fixes disagree by more than this when the bike
/// is not riding the track forwards (pushed back up, or a second start).
/// Smoothing starts again there, metres.
const RESTART_M: f64 = 15.0;

/// Metres along `line` at each of `fixes`, `NaN` where the bike is more than
/// 30 m from the line, before its start or past its end.
///
/// `travelled_m` is a running distance at the same fixes, metres; only its
/// changes matter. `NaN` in it, or in a fix, gives `NaN` there. The two slices
/// are read up to the shorter one's length. A `line` of fewer than two points
/// has no positions.
pub fn position_along(fixes: &[GpsFix], travelled_m: &[f64], line: &[GpsFix]) -> Vec<f64> {
    let nearest = project(fixes, line);
    let mut out = vec![f64::NAN; fixes.len()];
    let mut from = 0;
    while from < nearest.len().min(travelled_m.len()) {
        if nearest[from].is_nan() || travelled_m[from].is_nan() {
            from += 1;
            continue;
        }
        let stretch = smooth_stretch(&nearest[from..], &travelled_m[from..]);
        out[from..from + stretch.len()].copy_from_slice(&stretch);
        from += stretch.len();
    }
    out
}

/// Arc length, metres, of each fix's nearest point on `line`; `NaN` off the
/// line. A fix nearest one of the line's two ends is off it: every fix beyond
/// the end lands on that same point.
fn project(fixes: &[GpsFix], line: &[GpsFix]) -> Vec<f64> {
    let Some(origin) = line.first() else { return vec![f64::NAN; fixes.len()] };
    let lon_scale = M_PER_DEG * origin.lat.to_radians().cos();
    let north: Vec<f64> = line.iter().map(|p| (p.lat - origin.lat) * M_PER_DEG).collect();
    let east: Vec<f64> = line.iter().map(|p| (p.lon - origin.lon) * lon_scale).collect();
    let mut arc = vec![0.0];
    for k in 1..line.len() {
        arc.push(arc[k - 1] + (north[k] - north[k - 1]).hypot(east[k] - east[k - 1]));
    }
    let length = arc[arc.len() - 1];
    fixes
        .iter()
        .map(|f| {
            let (n, e) = ((f.lat - origin.lat) * M_PER_DEG, (f.lon - origin.lon) * lon_scale);
            let p = closest_point_on_polyline(n, e, &north, &east);
            // a NaN fix is infinitely far from the line
            if p.dist_sq > MAX_OFF_LINE_M * MAX_OFF_LINE_M {
                return f64::NAN;
            }
            let s = arc[p.segment_index] + p.t * (arc[p.segment_index + 1] - arc[p.segment_index]);
            if s > 0.0 && s < length { s } else { f64::NAN }
        })
        .collect()
}

/// Position `s` (metres) and `scale`, the metres of line per metre travelled,
/// with their covariance.
#[derive(Clone, Copy)]
struct State {
    s: f64,
    scale: f64,
    p_ss: f64,
    p_sc: f64,
    p_cc: f64,
}

/// The smoothed positions of the stretch starting at index 0: up to the first
/// `NaN`, or the first fix [`RESTART_M`] from where travelled distance says.
/// Never empty when the first pair is a number.
fn smooth_stretch(nearest: &[f64], travelled_m: &[f64]) -> Vec<f64> {
    let fix_var = FIX_SIGMA_M * FIX_SIGMA_M;
    let first = State { s: nearest[0], scale: 1.0, p_ss: fix_var, p_sc: 0.0, p_cc: SCALE_SIGMA * SCALE_SIGMA };
    // Per fix: the metres travelled to it, the state predicted there, and the
    // state once its GPS position is counted.
    let mut steps = vec![(0.0, first, first)];
    for i in 1..nearest.len().min(travelled_m.len()) {
        let d = travelled_m[i] - travelled_m[i - 1];
        let (_, _, a) = steps[i - 1];
        let predicted = State {
            s: a.s + d * a.scale,
            scale: a.scale,
            // the 1e-6 keeps it invertible while the bike stands still
            p_ss: a.p_ss + 2.0 * d * a.p_sc + d * d * a.p_cc + DRIFT_M2_PER_M * d.abs() + 1e-6,
            p_sc: a.p_sc + d * a.p_cc,
            p_cc: a.p_cc,
        };
        let miss = nearest[i] - predicted.s;
        if miss.is_nan() || miss.abs() > RESTART_M {
            break;
        }
        let (k_s, k_c) = (predicted.p_ss / (predicted.p_ss + fix_var), predicted.p_sc / (predicted.p_ss + fix_var));
        let updated = State {
            s: predicted.s + k_s * miss,
            scale: predicted.scale + k_c * miss,
            p_ss: (1.0 - k_s) * predicted.p_ss,
            p_sc: (1.0 - k_s) * predicted.p_sc,
            p_cc: predicted.p_cc - k_c * predicted.p_sc,
        };
        steps.push((d, predicted, updated));
    }

    // Backwards (Rauch–Tung–Striebel), so each position also uses the fixes after it.
    let mut out = vec![0.0; steps.len()];
    let (_, _, last) = steps[steps.len() - 1];
    let (mut s, mut scale) = (last.s, last.scale);
    out[steps.len() - 1] = s;
    for i in (0..steps.len() - 1).rev() {
        let (d, p, _) = steps[i + 1];
        let (_, _, a) = steps[i];
        let det = p.p_ss * p.p_cc - p.p_sc * p.p_sc;
        // cov(state here, state predicted there)
        let (c_ss, c_cs) = (a.p_ss + d * a.p_sc, a.p_sc + d * a.p_cc);
        let (e_s, e_c) = ((s - p.s) / det, (scale - p.scale) / det);
        s = a.s + c_ss * (p.p_cc * e_s - p.p_sc * e_c) + a.p_sc * (p.p_ss * e_c - p.p_sc * e_s);
        scale = a.scale + c_cs * (p.p_cc * e_s - p.p_sc * e_c) + a.p_cc * (p.p_ss * e_c - p.p_sc * e_s);
        out[i] = s;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fix `east_m`, `north_m` from 42° N, 76° W.
    fn at(east_m: f64, north_m: f64) -> GpsFix {
        GpsFix {
            timestamp_ms: 0,
            lat: 42.0 + north_m / M_PER_DEG,
            lon: -76.0 + east_m / (M_PER_DEG * 42f64.to_radians().cos()),
        }
    }

    /// 200 m east, then 200 m north.
    fn corner() -> Vec<GpsFix> {
        vec![at(0.0, 0.0), at(200.0, 0.0), at(200.0, 200.0)]
    }

    /// Where `s` metres along [`corner`] is.
    fn on_corner(s: f64) -> GpsFix {
        if s <= 200.0 { at(s, 0.0) } else { at(200.0, s - 200.0) }
    }

    #[test]
    fn position_along_a_clean_run_reads_metres_from_the_lines_start() {
        // Arrange
        let s: Vec<f64> = (1..80).map(|i| i as f64 * 5.0).collect();
        let fixes: Vec<GpsFix> = s.iter().map(|&s| on_corner(s)).collect();

        // Act
        let got = position_along(&fixes, &s, &corner());

        // Assert
        assert_eq!(got.len(), s.len());
        assert!(got.iter().zip(&s).all(|(g, s)| (g - s).abs() < 0.05), "{got:?}");
    }

    #[test]
    fn position_along_fixes_wandering_4_m_with_a_wheel_reading_4_percent_long_is_within_1_5_m() {
        // Arrange — an error that swings every 30 m, as GPS error does along a trail.
        let s: Vec<f64> = (2..198).map(|i| i as f64 * 2.0).collect();
        let fixes: Vec<GpsFix> = s.iter().map(|&s| on_corner((s + 4.0 * (s / 30.0 * std::f64::consts::TAU).sin()).clamp(0.5, 399.5))).collect();
        let travelled: Vec<f64> = s.iter().map(|s| 1000.0 + s * 1.04).collect();

        // Act
        let got = position_along(&fixes, &travelled, &corner());

        // Assert
        let worst = got.iter().zip(&s).map(|(g, s)| (g - s).abs()).fold(0.0, f64::max);
        assert!(worst < 1.5, "worst error {worst} m");
    }

    #[test]
    fn position_along_off_the_line_or_beyond_its_ends_is_nan() {
        // Arrange — before the start, 31 m beside it, on it, past the finish, no fix.
        let nowhere = GpsFix { timestamp_ms: 0, lat: f64::NAN, lon: f64::NAN };
        let fixes = [at(-5.0, 0.0), at(100.0, -31.0), at(100.0, 0.0), at(200.0, 210.0), nowhere];

        // Act
        let got = position_along(&fixes, &[0.0; 5], &corner());

        // Assert
        assert_eq!(got.iter().map(|s| s.is_nan()).collect::<Vec<_>>(), vec![true, true, false, true, true]);
        assert!((got[2] - 100.0).abs() < 1e-3);
    }

    #[test]
    fn position_along_pushed_back_up_follows_the_fixes_down_and_up() {
        // Arrange — ride to 150 m, push back to 50 m, ride again: distance only grows.
        let s: Vec<f64> = (1..=75).chain((25..75).rev()).chain(26..=90).map(|i| i as f64 * 2.0).collect();
        let fixes: Vec<GpsFix> = s.iter().map(|&s| on_corner(s)).collect();
        let travelled: Vec<f64> = (0..s.len()).map(|i| i as f64 * 2.0).collect();

        // Act
        let got = position_along(&fixes, &travelled, &corner());

        // Assert
        let worst = got.iter().zip(&s).map(|(g, s)| (g - s).abs()).fold(0.0, f64::max);
        assert!(worst < RESTART_M, "worst error {worst} m");
    }

    #[test]
    fn position_along_a_line_without_two_points_has_no_positions() {
        // Arrange
        let fixes = [at(1.0, 0.0)];

        // Act
        let none = position_along(&fixes, &[0.0], &[]);
        let one = position_along(&fixes, &[0.0], &[at(0.0, 0.0)]);

        // Assert
        assert!(none[0].is_nan() && one[0].is_nan());
    }
}
