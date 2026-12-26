//! Variance functions — variance_time and variance_dist.
//! See lap-delta-rewrite spec §4.2.

use crate::track_projection::Projector;

/// Compares each main sample against an overlay lap's channel value at the
/// matching position on the overlay polyline.
///
/// For each main sample at position (E, N, heading), projects onto the
/// overlay reference polyline to recover `t_ref` (overlay-lap-relative time
/// in seconds), then linearly interpolates the overlay channel value at
/// the corresponding sample index. The returned vector is
/// `main_samples[i] - overlay_value_at(t_ref)`. NaN where projection fails
/// (heading mismatch, out of range), where the resolved sample index falls
/// outside the overlay channel, OR where the main sample time falls outside
/// the main lap window (`main_lap_start_sec`..`main_lap_end_sec`). Spec
/// §4.2: out-of-main-lap samples are NaN — the projector's running state
/// would otherwise lock onto wrong segments during paddock idle and inflate
/// the result to lap-time magnitudes.
///
/// `main_sample_rate_hz`: rate of `main_samples`, used to derive each
///   sample's session-relative time (`i / rate`) for the lap-window check.
/// `main_lap_start_sec` / `main_lap_end_sec`: main lap window in
///   session-relative seconds. When `start >= end` (sentinel — no main lap
///   designated) the gating is disabled and every sample is processed.
/// `main_positions`: (E_metres, N_metres, heading_rad) per main sample.
/// `overlay_reference`: (E_metres, N_metres, t_lap_seconds) per overlay
///   sample — `t_lap` is the time elapsed since the overlay lap started.
/// `overlay_sample_rate_hz`: rate of `overlay_channel` (Hz).
/// `overlay_lap_start_t_relative`: session-relative time of the overlay
///   lap's start, in seconds. Combined with `t_ref` it yields the
///   session-relative time used to index `overlay_channel`.
#[allow(clippy::too_many_arguments)]
pub fn variance_time(
    main_samples: &[f64],
    main_sample_rate_hz: f64,
    main_lap_start_sec: f64,
    main_lap_end_sec: f64,
    main_positions: &[(f64, f64, f64)],
    overlay_reference: Vec<(f64, f64, f64)>,
    overlay_channel: &[f64],
    overlay_sample_rate_hz: f64,
    overlay_lap_start_t_relative: f64,
) -> Vec<f64> {
    let mut projector = Projector::new(overlay_reference);
    let mut out = Vec::with_capacity(main_samples.len());
    let gate = main_lap_start_sec < main_lap_end_sec;
    for (i, &main_val) in main_samples.iter().enumerate() {
        if gate {
            let t = (i as f64) / main_sample_rate_hz;
            if t < main_lap_start_sec || t >= main_lap_end_sec {
                out.push(f64::NAN);
                continue;
            }
        }
        let (e, n, h) = main_positions[i];
        let proj = projector.project(e, n, h);
        match proj {
            None => out.push(f64::NAN),
            Some(r) => {
                // overlay channel sample index from t_ref + lap start
                let overlay_session_t = overlay_lap_start_t_relative + r.t_ref;
                let f = overlay_session_t * overlay_sample_rate_hz;
                let lo = f.floor() as isize;
                let frac = f - (lo as f64);
                if lo < 0 || (lo as usize) >= overlay_channel.len() {
                    out.push(f64::NAN);
                } else if frac == 0.0 {
                    out.push(main_val - overlay_channel[lo as usize]);
                } else {
                    let hi = lo as usize + 1;
                    if hi >= overlay_channel.len() {
                        out.push(f64::NAN);
                    } else {
                        let v = overlay_channel[lo as usize] * (1.0 - frac)
                            + overlay_channel[hi] * frac;
                        out.push(main_val - v);
                    }
                }
            }
        }
    }
    out
}

/// Compares each main sample against an overlay lap's channel value at the
/// matching arc length along the lap.
///
/// Linearly interpolates `overlay_samples` at the arc length
/// `main_arc_lengths[i]` and returns `main_samples[i] - overlay_value`.
/// NaN where the main arc length falls outside the overlay's range — laps
/// of different length truncate cleanly. NaN also where the main sample
/// time falls outside the main lap window (spec §4.2); when
/// `main_lap_start_sec >= main_lap_end_sec` the gating is disabled.
///
/// `main_sample_rate_hz`, `main_lap_start_sec`, `main_lap_end_sec`: see
/// `variance_time`.
/// `main_arc_lengths`, `overlay_arc_lengths`: cumulative distance from
/// each lap's start, in metres.
pub fn variance_dist(
    main_samples: &[f64],
    main_sample_rate_hz: f64,
    main_lap_start_sec: f64,
    main_lap_end_sec: f64,
    main_arc_lengths: &[f64],
    overlay_samples: &[f64],
    overlay_arc_lengths: &[f64],
) -> Vec<f64> {
    let n = main_samples.len();
    let mut out = Vec::with_capacity(n);
    if overlay_arc_lengths.len() < 2 || overlay_samples.len() < 2 {
        return vec![f64::NAN; n];
    }
    let first = overlay_arc_lengths[0];
    let last = overlay_arc_lengths[overlay_arc_lengths.len() - 1];
    let gate = main_lap_start_sec < main_lap_end_sec;
    let mut hint = 0;
    for i in 0..n {
        if gate {
            let t = (i as f64) / main_sample_rate_hz;
            if t < main_lap_start_sec || t >= main_lap_end_sec {
                out.push(f64::NAN);
                continue;
            }
        }
        let s = main_arc_lengths.get(i).copied().unwrap_or(f64::NAN);
        if s.is_nan() || s < first || s > last {
            out.push(f64::NAN);
            continue;
        }
        while hint < overlay_arc_lengths.len() - 2
            && overlay_arc_lengths[hint + 1] < s
        {
            hint += 1;
        }
        let d_lo = overlay_arc_lengths[hint];
        let d_hi = overlay_arc_lengths[hint + 1];
        if d_hi <= d_lo {
            out.push(f64::NAN);
            continue;
        }
        let frac = (s - d_lo) / (d_hi - d_lo);
        let v = overlay_samples[hint] * (1.0 - frac)
            + overlay_samples[hint + 1] * frac;
        out.push(main_samples[i] - v);
    }
    out
}

/// Returns the 1-based lap number containing the session-relative time `t`,
/// or `0` when `t` falls outside every lap window.
///
/// `laps`: `(start_s, end_s)` per lap, both expressed in session-relative
/// seconds. The end boundary is exclusive (`t < end`) so a sample landing
/// exactly on a lap boundary belongs to the next lap.
pub fn current_lap_at(laps: &[(f64, f64)], t: f64) -> u32 {
    for (i, (start, end)) in laps.iter().enumerate() {
        if t >= *start && t < *end {
            return (i + 1) as u32;
        }
    }
    0
}

/// Returns the session-relative start time (seconds) of lap `n` (1-based),
/// or `f64::NAN` for `n == 0` or out-of-range `n`.
pub fn lap_start_time(laps: &[(f64, f64)], n: u32) -> f64 {
    if n == 0 {
        return f64::NAN;
    }
    let idx = (n as usize).saturating_sub(1);
    laps.get(idx).map(|(s, _)| *s).unwrap_or(f64::NAN)
}

/// Returns the 0-based sector index containing the session-relative time
/// `t`, or `u32::MAX` as an "outside any sector" sentinel. The Dart caller
/// maps the sentinel to NaN when wrapping the result for a math channel.
///
/// `sectors`: `(start_s, end_s)` per sector, session-relative seconds. End
/// boundary is exclusive (`t < end`).
pub fn sector_number_at(sectors: &[(f64, f64)], t: f64) -> u32 {
    for (i, (start, end)) in sectors.iter().enumerate() {
        if t >= *start && t < *end {
            return i as u32;
        }
    }
    u32::MAX
}

// ============================================================================
// N-lap variance batch (one reference vs many targets)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variance_time_identity() {
        // Arrange — both laps identical: straight east, 100 m, 10 samples,
        // channel value = sample index.
        let main_samples: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let main_positions: Vec<(f64, f64, f64)> = (0..10)
            .map(|i| (i as f64 * 10.0, 0.0, 0.0))
            .collect();
        let overlay_ref: Vec<(f64, f64, f64)> = (0..=10)
            .map(|i| (i as f64 * 10.0, 0.0, i as f64))
            .collect();
        let overlay_samples: Vec<f64> = (0..10).map(|i| i as f64).collect();

        // Act — disable lap-window gating (start >= end sentinel) so every
        // sample is processed.
        let out = variance_time(
            &main_samples,
            1.0,    // main rate
            0.0,    // main lap start
            0.0,    // main lap end (sentinel: gating off)
            &main_positions,
            overlay_ref,
            &overlay_samples,
            1.0,    // overlay rate
            0.0,    // overlay lap start = t=0 session-relative
        );

        // Assert — main and overlay match exactly → diff ≈ 0.
        for v in &out {
            assert!(v.abs() < 1e-6, "expected ~0, got {}", v);
        }
    }

    #[test]
    fn variance_time_nan_outside_main_lap() {
        // Arrange — same identity setup as above, but gate samples to the
        // window [3, 7) at 1 Hz. Samples 0..2 and 7..9 must be NaN; 3..6 ≈ 0.
        let main_samples: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let main_positions: Vec<(f64, f64, f64)> = (0..10)
            .map(|i| (i as f64 * 10.0, 0.0, 0.0))
            .collect();
        let overlay_ref: Vec<(f64, f64, f64)> = (0..=10)
            .map(|i| (i as f64 * 10.0, 0.0, i as f64))
            .collect();
        let overlay_samples: Vec<f64> = (0..10).map(|i| i as f64).collect();

        // Act
        let out = variance_time(
            &main_samples,
            1.0, 3.0, 7.0,
            &main_positions,
            overlay_ref,
            &overlay_samples,
            1.0,
            0.0,
        );

        // Assert
        for (i, v) in out.iter().enumerate() {
            if i < 3 || i >= 7 {
                assert!(v.is_nan(), "expected NaN at i={}, got {}", i, v);
            } else {
                assert!(v.abs() < 1e-6, "expected ~0 at i={}, got {}", i, v);
            }
        }
    }

    #[test]
    fn variance_dist_arc_length_mismatch() {
        // Arrange — main 100 m, overlay 80 m. Main samples 0..10 in 10 m
        // increments; overlay samples 0..8 in 10 m increments.
        let main_samples = vec![1.0; 11];
        let main_arc: Vec<f64> = (0..=10).map(|i| i as f64 * 10.0).collect();
        let overlay_samples = vec![1.0; 9];
        let overlay_arc: Vec<f64> = (0..=8).map(|i| i as f64 * 10.0).collect();

        // Act — gating disabled (start >= end sentinel).
        let out = variance_dist(
            &main_samples,
            1.0,    // main rate
            0.0,    // main lap start
            0.0,    // main lap end (sentinel: gating off)
            &main_arc,
            &overlay_samples,
            &overlay_arc,
        );

        // Assert — main samples at arc 0..80 match (diff = 0); 90, 100 are NaN.
        assert_eq!(out.len(), 11);
        for i in 0..=8 {
            assert!(out[i].abs() < 1e-6);
        }
        assert!(out[9].is_nan());
        assert!(out[10].is_nan());
    }

    #[test]
    fn current_lap_in_window() {
        // Arrange — two laps with exclusive end boundaries.
        let laps = vec![
            (0.0, 10.0),  // lap 1
            (10.0, 20.0), // lap 2
        ];

        // Act + Assert
        assert_eq!(current_lap_at(&laps, 5.0), 1);
        assert_eq!(current_lap_at(&laps, 15.0), 2);
        assert_eq!(current_lap_at(&laps, 25.0), 0); // outside
    }
}
