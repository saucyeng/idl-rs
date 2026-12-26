//! A session's channels as the estimator's input: the three IMUs in SI units on one uniform
//! grid, each resampled by its own recorded times, and the GPS velocity fixes with the
//! receiver's latency measured from the ride.

use nalgebra::Vector3;

use crate::calibration::rigid::GRAVITY_M_S2;
use crate::math::eval::ChannelLookup;
use crate::parse::records::IMU_CHANNEL_NAMES;

/// Slowest riding whose GPS course is trusted for the latency, m/s (15 km/h).
const RIDING_MIN_SPEED_MPS: f64 = 15.0 / 3.6;

/// One IMU's uniform-rate samples in its own **sensor frame**. `gyro` rad/s, `accel` (specific force) m/s².
#[derive(Debug, Clone)]
pub struct ImuSeries {
    pub gyro: Vec<Vector3<f64>>,
    pub accel: Vec<Vector3<f64>>,
}

/// One GPS velocity fix on the recording timeline, built from the log's
/// `GPS_SpeedKmh` + `GPS_Heading` channels (speed over ground and
/// course). `time_s` is late by the receiver's latency ([`fit_gps_latency`]).
#[derive(Debug, Clone, Copy)]
pub struct GpsSample {
    /// Fix epoch on the recording timeline (the GPS record's event time), s.
    pub time_s: f64,
    /// Nav-frame velocity, m/s X = north, Y = west, Z = up; `z` is always 0
    /// (the module logs no vertical velocity).
    pub velocity: Vector3<f64>,
    /// Vertical velocity, m/s, positive up, fitted from the GPS altitude over a few
    /// seconds. None when the log has no altitude or too few fixes around this
    /// one. It does not track a jump.
    pub up_mps: Option<f64>,
}

/// Degrees-per-second → radians-per-second (gyro channels are stored in `dps`).
const DEG2RAD: f64 = std::f64::consts::PI / 180.0;

/// A channel's own mean sample rate from its recorded times, Hz (0 when it has
/// fewer than two samples or no time span).
fn recorded_rate_hz(t_us: &[i64]) -> f64 {
    match (t_us.first(), t_us.last()) {
        (Some(&a), Some(&b)) if t_us.len() >= 2 && b > a => (t_us.len() - 1) as f64 * 1e6 / (b - a) as f64,
        _ => 0.0,
    }
}

/// The run's uniform time grid, µs on the recording timeline: one point per IMU0
/// gyro sample, evenly spaced over that stream's recorded span (accel times when
/// IMU0 has no gyro axis). Returns the grid and its period in seconds, or None
/// when IMU0 is absent or its recorded times span nothing.
///
/// The three IMUs free-run on their own oscillators (461 / 463 / 468 Hz on one
/// IDL1 ride) and an IDL1 merged accel channel runs at twice its gyro's rate, so
/// a sample index means a different instant on every stream. Every channel is
/// therefore resampled onto this one grid by its recorded time.
fn imu0_grid(lookup: &dyn ChannelLookup) -> Option<(Vec<i64>, f64)> {
    let names = IMU_CHANNEL_NAMES[0];
    let ch = [3, 4, 5, 0, 1, 2].iter().find_map(|&i| lookup.lookup(names[i]))?;
    let n = ch.t_us.len().min(ch.samples.len());
    if n < 2 {
        return None;
    }
    let (first, last) = (ch.t_us[0], ch.t_us[n - 1]);
    if last <= first {
        return None;
    }
    let period_us = (last - first) as f64 / (n - 1) as f64;
    let grid = (0..n).map(|i| first + (i as f64 * period_us).round() as i64).collect();
    Some((grid, period_us / 1e6))
}

/// Resamples `v`, recorded at ascending times `t_us` (µs), onto the ascending
/// `grid_us`. Catmull-Rom cubic through the four surrounding samples where they
/// are evenly spaced (each neighbouring interval within 0.5–1.5× the bracketing
/// one); linear across a recording gap and at the two ends; held at the first /
/// last sample outside the recorded span. An empty channel reads as zeros.
fn resample_onto(t_us: &[i64], v: &[f64], grid_us: &[i64]) -> Vec<f64> {
    let n = t_us.len().min(v.len());
    if n == 0 {
        return vec![0.0; grid_us.len()];
    }
    let mut k = 0usize; // first index with t_us[k] >= the query time
    grid_us
        .iter()
        .map(|&tq| {
            while k < n && t_us[k] < tq {
                k += 1;
            }
            if k == 0 {
                return v[0];
            }
            if k >= n {
                return v[n - 1];
            }
            let (t0, t1) = (t_us[k - 1], t_us[k]);
            let h = (t1 - t0) as f64;
            if h <= 0.0 {
                return v[k];
            }
            let u = (tq - t0) as f64 / h;
            let linear = v[k - 1] + u * (v[k] - v[k - 1]);
            if k < 2 || k + 1 >= n {
                return linear;
            }
            let even = |a: i64| (a as f64) > 0.5 * h && (a as f64) < 1.5 * h;
            if !even(t0 - t_us[k - 2]) || !even(t_us[k + 1] - t1) {
                return linear;
            }
            let (p0, p1, p2, p3) = (v[k - 2], v[k - 1], v[k], v[k + 1]);
            p1 + 0.5 * u * ((p2 - p0) + u * ((2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) + u * (3.0 * (p1 - p2) + p3 - p0)))
        })
        .collect()
}

/// A channel faster than this multiple of the grid rate is low-passed before it
/// is resampled, so the content above the grid's Nyquist does not alias.
const ANTIALIAS_RATE_RATIO: f64 = 1.25;

/// Pulls one IMU's six channels (`IMU{n}_{Accel,Gyro}{X,Y,Z}`) from a lookup onto
/// `grid_us` and converts to SI sensor-frame vectors: accel `g → m/s²`, gyro
/// `dps → rad/s`. Returns None if **no** axis is present.
///
/// Each axis is resampled by its own recorded times ([`resample_onto`]). An axis
/// recorded faster than [`ANTIALIAS_RATE_RATIO`] × the grid rate (the IDL1 merged
/// accel, at twice the gyro rate) is first low-passed zero-phase at 0.4 × the
/// grid rate (4th-order Butterworth, forward-backward).
///
/// **Axis-tolerant:** an absent axis is zero-filled rather than rejecting the whole
/// IMU. Safe only for the unsprung IMUs' lateral accel, which some loggers omit.
fn imu_series_from_lookup(
    lookup: &dyn ChannelLookup,
    imu: usize,
    grid_us: &[i64],
    grid_dt: f64,
) -> Option<ImuSeries> {
    let names = IMU_CHANNEL_NAMES[imu];
    let ch: Vec<Option<crate::math::eval::LookupChannel>> = names.iter().map(|n| lookup.lookup(n)).collect();
    if ch.iter().all(|c| c.is_none()) {
        return None; // no channels for this IMU at all
    }
    let grid_rate = 1.0 / grid_dt;
    // One axis on the grid (g for accel, dps for gyro), zero-filled if absent.
    let axis = |idx: usize| -> Vec<f64> {
        let Some(c) = ch[idx].as_ref() else {
            return vec![0.0; grid_us.len()];
        };
        let n = c.samples.len().min(c.t_us.len());
        let own_rate = recorded_rate_hz(&c.t_us[..n]);
        let mut v = c.samples[..n].to_vec();
        if idx < 3 && own_rate > 0.0 {
            // **Declip** the accel axes at their own rate: hard landings rail the
            // ±32 g accelerometer, and clipped compression peaks would underestimate
            // integrated travel. The reconstruction fits a smooth pulse over each
            // clipped segment (no-op on clean data, and on a 16 g rail). Gyro is
            // not declipped.
            v = crate::clip_reconstruct::declip(&v, own_rate);
        }
        if own_rate > ANTIALIAS_RATE_RATIO * grid_rate {
            if let Ok(f) = crate::filters::lowpass(&v, 4, 0.4 * grid_rate, own_rate) {
                v = f;
            }
        }
        resample_onto(&c.t_us[..n], &v, grid_us)
    };
    let (ax, ay, az) = (axis(0), axis(1), axis(2));
    let (gx, gy, gz) = (axis(3), axis(4), axis(5));
    let n = grid_us.len();
    let accel = (0..n).map(|i| Vector3::new(ax[i], ay[i], az[i]) * GRAVITY_M_S2).collect();
    let gyro = (0..n).map(|i| Vector3::new(gx[i], gy[i], gz[i]) * DEG2RAD).collect();
    Some(ImuSeries { gyro, accel })
}

/// GPS course (degrees clockwise from north) → nav-frame unit direction. Nav frame:
/// X = north, Y = west, Z = up (right-handed), so east is −Y and course θ maps to
/// `(cos θ, −sin θ, 0)`.
fn course_to_nav(heading_deg: f64) -> Vector3<f64> {
    let th = heading_deg.to_radians();
    Vector3::new(th.cos(), -th.sin(), 0.0)
}

/// Half-width of the window the GPS vertical velocity is fitted over, s.
const GPS_UP_HALF_WINDOW_S: f64 = 2.5;

/// Vertical velocity at each fix from the GPS altitude: the least-squares slope
/// of altitude (m) against time (s, ascending) over the fixes within
/// [`GPS_UP_HALF_WINDOW_S`] either side, m/s. None where that window holds fewer
/// than three fixes or spans under 2 s.
fn altitude_slopes(times: &[f64], altitude: &[f64]) -> Vec<Option<f64>> {
    let n = times.len().min(altitude.len());
    let (mut lo, mut hi) = (0usize, 0usize);
    (0..n)
        .map(|i| {
            while times[lo] < times[i] - GPS_UP_HALF_WINDOW_S {
                lo += 1;
            }
            while hi < n && times[hi] <= times[i] + GPS_UP_HALF_WINDOW_S {
                hi += 1;
            }
            let m = hi - lo;
            if m < 3 || times[hi - 1] - times[lo] < 2.0 {
                return None;
            }
            let tm = times[lo..hi].iter().sum::<f64>() / m as f64;
            let am = altitude[lo..hi].iter().sum::<f64>() / m as f64;
            let (mut num, mut den) = (0.0, 0.0);
            for k in lo..hi {
                num += (times[k] - tm) * (altitude[k] - am);
                den += (times[k] - tm).powi(2);
            }
            (den > 0.0).then(|| num / den)
        })
        .collect()
}

/// Pulls the GPS velocity fixes from a lookup: `GPS_SpeedKmh` (km/h, physical) ×
/// `GPS_Heading` (physical degrees clockwise from north), stamped
/// with the speed channel's recorded times (seconds on the recording timeline:
/// `sample_times` for an event channel, else the channel's own `t_us`). Each fix
/// also carries a vertical velocity fitted from `GPS_Altitude` when that channel
/// is present ([`altitude_slopes`]). Fixes with `GPS_FixQuality` = 0 (no fix) are
/// dropped when that channel is present. Returns an empty vec when speed/heading
/// are unavailable — GPS aiding is optional.
fn gps_samples_from_lookup(lookup: &dyn ChannelLookup) -> Vec<GpsSample> {
    let (Some(speed), Some(heading)) = (lookup.lookup("GPS_SpeedKmh"), lookup.lookup("GPS_Heading"))
    else {
        return vec![];
    };
    let times: Vec<f64> = match lookup.sample_times("GPS_SpeedKmh") {
        Some(t) => t,
        None => speed.t_us.iter().map(|&t| t as f64 / 1e6).collect(),
    };
    let n = speed.samples.len().min(heading.samples.len()).min(times.len());
    let quality = lookup.lookup("GPS_FixQuality");
    let has_fix = |i: usize| !quality.as_ref().is_some_and(|q| q.samples.get(i).is_some_and(|&v| v < 1.0));
    // Vertical velocity from the altitude of the fixes that have a fix.
    let mut up: Vec<Option<f64>> = vec![None; n];
    if let Some(alt) = lookup.lookup("GPS_Altitude").filter(|a| a.samples.len() >= n) {
        let kept: Vec<usize> = (0..n).filter(|&i| has_fix(i)).collect();
        let t: Vec<f64> = kept.iter().map(|&i| times[i]).collect();
        let a: Vec<f64> = kept.iter().map(|&i| alt.samples[i]).collect();
        for (k, slope) in altitude_slopes(&t, &a).into_iter().enumerate() {
            up[kept[k]] = slope;
        }
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if !has_fix(i) {
            continue; // no fix — the reported speed/course are meaningless
        }
        let speed_mps = speed.samples[i] / 3.6; // km/h → m/s
        let heading_deg = heading.samples[i]; // already physical degrees
        out.push(GpsSample { time_s: times[i], velocity: speed_mps * course_to_nav(heading_deg), up_mps: up[i] });
    }
    out
}

/// All synchronized inputs for one estimator run. Every IMU series is on one
/// uniform grid of period `dt` starting at `t0_s`, in each IMU's own **sensor
/// frame**.
#[derive(Debug, Clone)]
pub struct EstimatorInput {
    /// Uniform sample period, s.
    pub dt: f64,
    /// Recording-timeline time of the first sample, s. GPS fix times are on the
    /// same timeline, so a fix at `time_s` belongs to sample `(time_s − t0_s) / dt`.
    pub t0_s: f64,
    /// Chassis/sprung IMU (required).
    pub imu0: ImuSeries,
    /// Front-unsprung IMU (drives front wheel travel; None ⇒ front states unobserved).
    pub imu1: Option<ImuSeries>,
    /// Rear-unsprung IMU (None on a hardtail).
    pub imu2: Option<ImuSeries>,
    /// GPS velocity samples (may be empty).
    pub gps: Vec<GpsSample>,
}

impl EstimatorInput {
    /// Builds an input by pulling the standard IMU channels
    /// (`IMU{0,1,2}_{Accel,Gyro}{X,Y,Z}`) and the GPS velocity fixes
    /// (`GPS_SpeedKmh` + `GPS_Heading`, at their recorded times) from a
    /// [`ChannelLookup`] (e.g. a parsed `SessionHandle`). IMU0 is required;
    /// IMU1/IMU2/GPS are optional.
    ///
    /// The grid is IMU0's gyro stream made uniform ([`imu0_grid`]); every channel
    /// of every IMU is resampled onto it by its own recorded time, so streams at
    /// different rates stay aligned for the whole ride.
    ///
    /// Returns None if IMU0 is absent or its recorded times span nothing.
    pub fn from_lookup(lookup: &dyn ChannelLookup) -> Option<EstimatorInput> {
        let (grid, dt) = imu0_grid(lookup)?;
        let imu0 = imu_series_from_lookup(lookup, 0, &grid, dt)?;
        Some(EstimatorInput {
            dt,
            t0_s: grid[0] as f64 / 1e6,
            imu0,
            imu1: imu_series_from_lookup(lookup, 1, &grid, dt),
            imu2: imu_series_from_lookup(lookup, 2, &grid, dt),
            gps: gps_samples_from_lookup(lookup),
        })
    }
}

/// Longest GPS latency [`fit_gps_latency`] looks for, s.
const GPS_LATENCY_MAX_S: f64 = 1.5;
/// Fewest pairs of consecutive fixes at riding speed for the latency to be measured.
const GPS_LATENCY_MIN_PAIRS: usize = 100;
/// Smallest correlation between the GPS course changes and the gyro's, at the
/// best latency, for it to be believed.
const GPS_LATENCY_MIN_CORR: f64 = 0.5;

/// The GPS latency, s, measured from the session itself: the shift that best
/// lines the course change between consecutive fixes up with the gyro's turn
/// about the bike's up over the same (shifted) interval.
///
/// `gyro` is IMU0's angular rate in its sensor axes on the run's grid, rad/s
/// (its offset drops out: both ends of a pair carry it); `up_sensor` is the
/// bike's up in those axes. Only pairs of consecutive fixes above
/// [`RIDING_MIN_SPEED_MPS`] are used. None when there
/// are fewer than [`GPS_LATENCY_MIN_PAIRS`] of them, the best shift correlates
/// worse than [`GPS_LATENCY_MIN_CORR`], or it sits at an end of the search
/// (0 to [`GPS_LATENCY_MAX_S`]).
pub fn fit_gps_latency(gps: &[GpsSample], gyro: &[Vector3<f64>], up_sensor: Vector3<f64>, t0_s: f64, dt: f64) -> Option<f64> {
    let n = gyro.len();
    if n < 2 || gps.len() < 2 {
        return None;
    }
    // Gyro heading, rad clockwise (a compass course): the running sum of the turn rate about up.
    let mut turned = Vec::with_capacity(n);
    let mut acc = 0.0;
    for g in gyro {
        turned.push(acc);
        acc -= g.dot(&up_sensor) * dt;
    }
    let turned_at = |t_s: f64| -> Option<f64> {
        let x = (t_s - t0_s) / dt;
        if !(x >= 0.0) || x > (n - 1) as f64 {
            return None;
        }
        let i = (x.floor() as usize).min(n - 2);
        Some(turned[i] + (turned[i + 1] - turned[i]) * (x - i as f64))
    };
    let course = |s: &GpsSample| (-s.velocity.y).atan2(s.velocity.x);
    let mut gaps: Vec<f64> = gps.windows(2).map(|w| w[1].time_s - w[0].time_s).filter(|g| *g > 0.0).collect();
    if gaps.is_empty() {
        return None;
    }
    gaps.sort_by(f64::total_cmp);
    let usual_gap = gaps[gaps.len() / 2];
    // (start, end, course change) per usable pair.
    let pairs: Vec<(f64, f64, f64)> = gps
        .windows(2)
        .filter(|w| w.iter().all(|s| s.velocity.xy().norm() >= RIDING_MIN_SPEED_MPS))
        .filter(|w| w[1].time_s > w[0].time_s && w[1].time_s - w[0].time_s <= 1.5 * usual_gap)
        .map(|w| {
            let change = (course(&w[1]) - course(&w[0]) + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
            (w[0].time_s, w[1].time_s, change)
        })
        // A course that swings faster than 2 rad/s between fixes is a receiver glitch, not a bike.
        .filter(|(a, b, change)| change.abs() <= 2.0 * (b - a))
        .collect();
    if pairs.len() < GPS_LATENCY_MIN_PAIRS {
        return None;
    }
    // Mean squared mismatch and correlation at one latency.
    let score = |latency_s: f64| -> Option<(f64, f64)> {
        let (mut count, mut sq, mut sg, mut sc, mut sgg, mut scc, mut sgc) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for &(a, b, change) in &pairs {
            let (Some(ta), Some(tb)) = (turned_at(a - latency_s), turned_at(b - latency_s)) else { continue };
            let g = tb - ta;
            count += 1.0;
            sq += (g - change).powi(2);
            sg += g;
            sc += change;
            sgg += g * g;
            scc += change * change;
            sgc += g * change;
        }
        if count < GPS_LATENCY_MIN_PAIRS as f64 {
            return None;
        }
        let cov = sgc / count - sg / count * sc / count;
        let var = (sgg / count - (sg / count).powi(2)) * (scc / count - (sc / count).powi(2));
        Some((sq / count, if var > 0.0 { cov / var.sqrt() } else { 0.0 }))
    };
    let step = 0.02;
    let steps = (GPS_LATENCY_MAX_S / step).round() as usize;
    let scores: Vec<Option<(f64, f64)>> = (0..=steps).map(|k| score(k as f64 * step)).collect();
    let best = (0..=steps).filter(|&k| scores[k].is_some()).min_by(|&a, &b| scores[a].unwrap().0.total_cmp(&scores[b].unwrap().0))?;
    let (mismatch, corr) = scores[best]?;
    if best == 0 || best == steps || corr < GPS_LATENCY_MIN_CORR {
        return None;
    }
    // The minimum of the parabola through the best step and its neighbours.
    let refine = match (scores[best - 1], scores[best + 1]) {
        (Some((lo, _)), Some((hi, _))) if lo + hi - 2.0 * mismatch > 0.0 => 0.5 * (lo - hi) / (lo + hi - 2.0 * mismatch),
        _ => 0.0,
    };
    Some((best as f64 + refine) * step)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::eval::LookupChannel;
    use approx::assert_relative_eq;
    use std::collections::HashMap;

    /// Synthetic uniform `t_us` for a test double with no real recorded time
    /// (matches [`crate::session::Channel::from_f64`]'s formula).
    fn synthetic_t_us(len: usize, rate: f64) -> std::sync::Arc<[i64]> {
        if rate > 0.0 {
            (0..len).map(|i| (i as f64 * 1_000_000.0 / rate) as i64).collect()
        } else {
            vec![0i64; len].into()
        }
    }

    /// A minimal ChannelLookup test double over a name → (samples, rate) map, with
    /// optional per-channel event times (the GPS path).
    struct FakeLookup {
        channels: HashMap<String, (Vec<f64>, f64)>,
        times: HashMap<String, Vec<f64>>,
    }

    impl ChannelLookup for FakeLookup {
        fn lookup(&self, name: &str) -> Option<LookupChannel> {
            self.channels.get(name).map(|(s, r)| {
                // Synthetic uniform t_us consistent with the declared rate —
                // this test double models no real recorded time, so a raw
                // index relabeled as µs would be wrong; derive it the same
                // way Channel::from_f64 does.
                let t_us = synthetic_t_us(s.len(), *r);
                LookupChannel { samples: s.clone().into(), sample_rate_hz: *r, t_us }
            })
        }

        fn sample_times(&self, name: &str) -> Option<Vec<f64>> {
            self.times.get(name).cloned()
        }
    }

    #[test]
    fn from_lookup_converts_units_and_builds_per_imu_series() {
        // Arrange — IMU0 only: accel reads 1 g up; gyro reads 90 dps about Z, at 200 Hz.
        let mut channels = HashMap::new();
        for (name, val) in [
            ("IMU0_AccelX", 0.0),
            ("IMU0_AccelY", 0.0),
            ("IMU0_AccelZ", 1.0), // 1 g
            ("IMU0_GyroX", 0.0),
            ("IMU0_GyroY", 0.0),
            ("IMU0_GyroZ", 90.0), // 90 dps
        ] {
            channels.insert(name.to_string(), (vec![val; 4], 200.0));
        }
        let lookup = FakeLookup { channels, times: HashMap::new() };

        // Act
        let input = EstimatorInput::from_lookup(&lookup).unwrap();

        // Assert — dt from rate; g → m/s²; dps → rad/s; IMU1/2 absent.
        assert_relative_eq!(input.dt, 1.0 / 200.0, epsilon = 1e-12);
        assert_eq!(input.imu0.accel.len(), 4);
        assert_relative_eq!(input.imu0.accel[0], Vector3::new(0.0, 0.0, GRAVITY_M_S2), epsilon = 1e-9);
        assert_relative_eq!(input.imu0.gyro[0], Vector3::new(0.0, 0.0, std::f64::consts::FRAC_PI_2), epsilon = 1e-9);
        assert!(input.imu1.is_none());
        assert!(input.imu2.is_none());
    }

    #[test]
    fn from_lookup_returns_none_without_imu0() {
        // Arrange — empty lookup.
        let lookup = FakeLookup { channels: HashMap::new(), times: HashMap::new() };

        // Act + Assert
        assert!(EstimatorInput::from_lookup(&lookup).is_none());
    }

    #[test]
    fn from_lookup_zero_fills_a_missing_axis() {
        // Arrange — IMU0 full; IMU1 present but missing AccelZ (the lateral axis on
        // some loggers). The adapter must keep IMU1 with AccelZ zero-filled.
        let mut channels = HashMap::new();
        for n in IMU_CHANNEL_NAMES[0] {
            channels.insert(n.to_string(), (vec![0.0; 3], 100.0));
        }
        for n in IMU_CHANNEL_NAMES[1] {
            if n == "IMU1_AccelZ" {
                continue; // omit the lateral axis
            }
            channels.insert(n.to_string(), (vec![2.0; 3], 100.0));
        }
        let lookup = FakeLookup { channels, times: HashMap::new() };

        // Act
        let input = EstimatorInput::from_lookup(&lookup).unwrap();

        // Assert — IMU1 present; its accel X/Y are 2 g, Z zero-filled.
        let s1 = input.imu1.expect("imu1 present despite missing one axis");
        assert_relative_eq!(s1.accel[0].x, 2.0 * GRAVITY_M_S2, epsilon = 1e-9);
        assert_relative_eq!(s1.accel[0].z, 0.0, epsilon = 1e-12);
        assert!(input.imu2.is_none());
    }

    #[test]
    fn resample_onto_a_sine_recorded_at_another_rate_reads_the_sine_at_the_grid_times() {
        // Arrange — 3 Hz sine recorded at 103 Hz; grid at 100 Hz inside its span.
        let f = |t_us: i64| (2.0 * std::f64::consts::PI * 3.0 * t_us as f64 / 1e6).sin();
        let t_us: Vec<i64> = (0..206).map(|i| (i as f64 * 1e6 / 103.0) as i64).collect();
        let v: Vec<f64> = t_us.iter().map(|&t| f(t)).collect();
        let grid: Vec<i64> = (5..190).map(|i| i * 10_000).collect();

        // Act
        let out = resample_onto(&t_us, &v, &grid);

        // Assert
        for (o, &t) in out.iter().zip(&grid) {
            assert!((o - f(t)).abs() < 1e-3, "at {t} µs: {o} vs {}", f(t));
        }
    }

    #[test]
    fn resample_onto_outside_the_recorded_span_holds_the_end_samples() {
        // Arrange
        let (t_us, v) = (vec![1_000, 2_000, 3_000], vec![1.0, 2.0, 3.0]);

        // Act
        let out = resample_onto(&t_us, &v, &[0, 1_500, 9_000]);

        // Assert — held, linear, held.
        assert_relative_eq!(out[0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(out[1], 1.5, epsilon = 1e-12);
        assert_relative_eq!(out[2], 3.0, epsilon = 1e-12);
    }

    #[test]
    fn resample_onto_across_a_recording_gap_is_linear() {
        // Arrange — even 1 ms samples, then a 10 ms gap; a cubic would overshoot.
        let t_us = vec![0, 1_000, 2_000, 12_000, 13_000, 14_000];
        let v = vec![0.0, 0.0, 0.0, 10.0, 10.0, 10.0];

        // Act
        let out = resample_onto(&t_us, &v, &[7_000]);

        // Assert
        assert_relative_eq!(out[0], 5.0, epsilon = 1e-12);
    }

    /// A lookup whose IMU0 and IMU1 `AccelZ` both record `sin(2π·t)` g, IMU0 at
    /// `rate0` Hz and IMU1 at `rate1` Hz, both for about 4 s, with `IMU0_GyroZ` at
    /// `gyro_rate` Hz.
    fn two_rate_lookup(rate0: f64, rate1: f64, gyro_rate: f64) -> FakeLookup {
        let sine = |rate: f64| -> Vec<f64> {
            (0..(4.0 * rate) as usize + 8)
                .map(|i| (2.0 * std::f64::consts::PI * synthetic_t_us(i + 1, rate)[i] as f64 / 1e6).sin())
                .collect()
        };
        let mut channels = HashMap::new();
        channels.insert("IMU0_AccelZ".to_string(), (sine(rate0), rate0));
        channels.insert("IMU1_AccelZ".to_string(), (sine(rate1), rate1));
        channels.insert("IMU0_GyroZ".to_string(), (vec![0.0; (4.0 * gyro_rate) as usize], gyro_rate));
        FakeLookup { channels, times: HashMap::new() }
    }

    #[test]
    fn from_lookup_imus_recorded_at_different_rates_the_same_index_is_the_same_instant() {
        // Arrange — the fork IMU runs 1.5 % fast, as the pods do on a real ride.
        let lookup = two_rate_lookup(400.0, 406.0, 400.0);

        // Act
        let input = EstimatorInput::from_lookup(&lookup).unwrap();

        // Assert — both IMUs saw the same sine, so on the common grid they agree
        // sample for sample (by index they would be 60 ms apart by the end).
        let imu1 = input.imu1.as_ref().unwrap();
        assert_eq!(imu1.accel.len(), input.imu0.accel.len());
        for i in 0..input.imu0.accel.len() {
            let (a0, a1) = (input.imu0.accel[i].z / GRAVITY_M_S2, imu1.accel[i].z / GRAVITY_M_S2);
            assert!((a0 - a1).abs() < 1e-3, "sample {i}: {a0} vs {a1}");
        }
    }

    #[test]
    fn from_lookup_accel_recorded_at_twice_the_gyro_rate_period_is_the_gyro_s_and_accel_stays_on_time() {
        // Arrange — an IDL1 merged accel channel: 800 Hz beside a 400 Hz gyro.
        let lookup = two_rate_lookup(800.0, 400.0, 400.0);

        // Act
        let input = EstimatorInput::from_lookup(&lookup).unwrap();

        // Assert — one sample per gyro sample, and accel sample i is the sine at
        // i·dt (it would be the sine at i·dt/2 if paired by index).
        assert_relative_eq!(input.dt, 1.0 / 400.0, epsilon = 1e-9);
        assert_eq!(input.imu0.accel.len(), input.imu0.gyro.len());
        for i in (40..input.imu0.accel.len() - 40).step_by(7) {
            let expect = (2.0 * std::f64::consts::PI * i as f64 * input.dt).sin();
            assert!((input.imu0.accel[i].z / GRAVITY_M_S2 - expect).abs() < 5e-3, "sample {i}");
        }
    }

    #[test]
    fn altitude_slopes_steady_climb_is_the_climb_rate() {
        // Arrange — 3 Hz fixes climbing at 0.5 m/s.
        let times: Vec<f64> = (0..30).map(|i| i as f64 / 3.0).collect();
        let altitude: Vec<f64> = times.iter().map(|t| 100.0 + 0.5 * t).collect();

        // Act
        let slopes = altitude_slopes(&times, &altitude);

        // Assert
        assert_eq!(slopes.len(), 30);
        for s in slopes {
            assert_relative_eq!(s.unwrap(), 0.5, epsilon = 1e-9);
        }
    }

    #[test]
    fn altitude_slopes_a_lone_fix_has_none() {
        // Arrange — one fix 30 s from its neighbours.
        let (times, altitude) = (vec![0.0, 30.0, 60.0], vec![100.0, 110.0, 120.0]);

        // Act
        let slopes = altitude_slopes(&times, &altitude);

        // Assert
        assert!(slopes.iter().all(|s| s.is_none()));
    }

    #[test]
    fn gps_samples_from_lookup_builds_nav_velocity_at_event_times() {
        // Arrange — two fixes: 3.6 km/h due east (course 90°) at t = 1.25 s, then
        // 7.2 km/h due north (course 0°) at t = 2.5 s. Heading is already
        // physical degrees ; both have fix quality 1.
        let mut channels = HashMap::new();
        channels.insert("GPS_SpeedKmh".to_string(), (vec![3.6, 7.2], 0.0));
        channels.insert("GPS_Heading".to_string(), (vec![90.0, 0.0], 0.0));
        channels.insert("GPS_FixQuality".to_string(), (vec![1.0, 1.0], 0.0));
        let mut times = HashMap::new();
        times.insert("GPS_SpeedKmh".to_string(), vec![1.25, 2.5]);
        let lookup = FakeLookup { channels, times };

        // Act
        let gps = gps_samples_from_lookup(&lookup);

        // Assert — nav frame is X = north, Y = west, Z = up: east = −Y. 3.6 km/h =
        // 1 m/s east ⇒ (0, −1, 0); 7.2 km/h north ⇒ (2, 0, 0). Times pass through.
        assert_eq!(gps.len(), 2);
        assert_relative_eq!(gps[0].time_s, 1.25, epsilon = 1e-12);
        assert_relative_eq!(gps[0].velocity, Vector3::new(0.0, -1.0, 0.0), epsilon = 1e-9);
        assert_relative_eq!(gps[1].time_s, 2.5, epsilon = 1e-12);
        assert_relative_eq!(gps[1].velocity, Vector3::new(2.0, 0.0, 0.0), epsilon = 1e-9);
    }

    #[test]
    fn gps_samples_from_lookup_drops_no_fix_samples() {
        // Arrange — first fix has quality 0 (no fix): its speed/course are garbage
        // and must be dropped; the second (quality 2) survives.
        let mut channels = HashMap::new();
        channels.insert("GPS_SpeedKmh".to_string(), (vec![99.9, 7.2], 0.0));
        channels.insert("GPS_Heading".to_string(), (vec![123.45, 0.0], 0.0));
        channels.insert("GPS_FixQuality".to_string(), (vec![0.0, 2.0], 0.0));
        let mut times = HashMap::new();
        times.insert("GPS_SpeedKmh".to_string(), vec![0.5, 1.0]);
        let lookup = FakeLookup { channels, times };

        // Act
        let gps = gps_samples_from_lookup(&lookup);

        // Assert
        assert_eq!(gps.len(), 1);
        assert_relative_eq!(gps[0].time_s, 1.0, epsilon = 1e-12);
        assert_relative_eq!(gps[0].velocity, Vector3::new(2.0, 0.0, 0.0), epsilon = 1e-9);
    }

    /// A bike weaving at 8 m/s for `seconds`: IMU0's gyro (sensor Z is up) at
    /// 100 Hz, and GPS fixes every `fix_s` whose course is the bike's heading
    /// `late_s` before the fix's own time.
    fn weaving_ride(seconds: f64, fix_s: f64, late_s: f64) -> (Vec<GpsSample>, Vec<Vector3<f64>>) {
        let dt = 0.01;
        let n = (seconds / dt) as usize;
        // Yaw (anticlockwise) is a slow weave; a compass course is its negative.
        let yaw = |t: f64| 0.9 * (t * std::f64::consts::TAU / 9.0).sin() + 0.3 * (t * std::f64::consts::TAU / 3.7).sin();
        let gyro = (0..n).map(|i| Vector3::z() * (yaw((i + 1) as f64 * dt) - yaw(i as f64 * dt)) / dt).collect();
        let fixes = (seconds / fix_s) as usize;
        let gps = (1..fixes)
            .map(|k| {
                let t = k as f64 * fix_s;
                let y = yaw(t - late_s);
                GpsSample { time_s: t, velocity: 8.0 * Vector3::new(y.cos(), y.sin(), 0.0), up_mps: None }
            })
            .collect();
        (gps, gyro)
    }

    #[test]
    fn fit_gps_latency_course_350_ms_behind_the_gyro_is_measured_to_20_ms() {
        // Arrange — a 3 Hz receiver reporting 0.35 s late.
        let (gps, gyro) = weaving_ride(120.0, 1.0 / 3.0, 0.35);

        // Act
        let latency = fit_gps_latency(&gps, &gyro, Vector3::z(), 0.0, 0.01).expect("measured");

        // Assert
        assert!((latency - 0.35).abs() < 0.02, "latency {latency} s");
    }

    #[test]
    fn fit_gps_latency_one_hertz_receiver_600_ms_late_is_measured_to_50_ms() {
        // Arrange
        let (gps, gyro) = weaving_ride(400.0, 1.0, 0.6);

        // Act
        let latency = fit_gps_latency(&gps, &gyro, Vector3::z(), 0.0, 0.01).expect("measured");

        // Assert
        assert!((latency - 0.6).abs() < 0.05, "latency {latency} s");
    }

    #[test]
    fn fit_gps_latency_too_few_fixes_is_not_measured() {
        // Arrange — 20 s at 3 Hz is 60 pairs, under the 100 needed.
        let (gps, gyro) = weaving_ride(20.0, 1.0 / 3.0, 0.35);

        // Act
        let latency = fit_gps_latency(&gps, &gyro, Vector3::z(), 0.0, 0.01);

        // Assert
        assert!(latency.is_none());
    }

    #[test]
    fn fit_gps_latency_riding_dead_straight_is_not_measured() {
        // Arrange — nothing turns, so no shift lines up better than another.
        let n = 12_000;
        let gyro = vec![Vector3::zeros(); n];
        let gps: Vec<GpsSample> =
            (1..360).map(|k| GpsSample { time_s: k as f64 / 3.0, velocity: Vector3::new(8.0, 0.0, 0.0), up_mps: None }).collect();

        // Act
        let latency = fit_gps_latency(&gps, &gyro, Vector3::z(), 0.0, 0.01);

        // Assert
        assert!(latency.is_none());
    }
}
