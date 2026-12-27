//! Gate-crossing geometry: a 2D segment intersection in local metres.

use crate::gps::GpsFix;
use crate::laps::model::Gate;

/// Interpolated UTC-ms timestamps for every crossing of `gate` along `track`,
/// in chronological order. A crossing counts between the gate's posts and up to
/// `margin_m` metres past either one; a gate whose posts coincide has no
/// direction and is never crossed. `u` (parameter along the track segment) is
/// half-open on `(0, 1]` so a crossing landing exactly on a fix is counted once
/// (on the arriving segment), not twice.
pub fn find_crossings(track: &[GpsFix], gate: &Gate, margin_m: f64) -> Vec<i64> {
    const M_PER_DEG: f64 = 111_320.0;
    let lon_scale = M_PER_DEG * gate.lat1.to_radians().cos();
    // Metres east and north of the gate's first post.
    let local = |lat: f64, lon: f64| ((lon - gate.lon1) * lon_scale, (lat - gate.lat1) * M_PER_DEG);
    let (rx, ry) = local(gate.lat2, gate.lon2); // gate direction
    let width = rx.hypot(ry);
    if width == 0.0 {
        return Vec::new();
    }
    let margin = margin_m / width; // as a fraction of the gate

    let mut crossings = Vec::new();
    for w in track.windows(2) {
        let (prev, curr) = (w[0], w[1]);
        let (ax, ay) = local(prev.lat, prev.lon);
        let (bx, by) = local(curr.lat, curr.lon);
        let (sx, sy) = (bx - ax, by - ay); // track segment direction
        let rxs = rx * sy - ry * sx;
        if rxs.abs() < 1e-9 {
            continue; // parallel / collinear
        }
        let t = (ax * sy - ay * sx) / rxs; // along gate
        let u = (ax * ry - ay * rx) / rxs; // along track
        if t < -margin || t > 1.0 + margin || u <= 0.0 || u > 1.0 {
            continue;
        }
        let dt = (curr.timestamp_ms - prev.timestamp_ms) as f64;
        crossings.push(prev.timestamp_ms + (u * dt).round() as i64);
    }
    crossings
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gps::synthetic;

    #[test]
    fn find_crossings_counts_a_single_perpendicular_crossing_once() {
        // Arrange — track moves north along lon 0; gate is east-west at lat 0.05.
        let track: Vec<GpsFix> = (0..100)
            .map(|i| GpsFix { timestamp_ms: 1000 + i * 1000, lat: i as f64 * 0.001, lon: 0.0 })
            .collect();
        let gate = Gate { lat1: 0.05, lon1: -0.001, lat2: 0.05, lon2: 0.001 };

        // Act
        let xs = find_crossings(&track, &gate, 0.0);

        // Assert — exactly one crossing, at the fix where lat == 0.05 (fix 50).
        assert_eq!(xs.len(), 1);
        assert_eq!(xs[0], 1000 + 50 * 1000);
    }

    #[test]
    fn find_crossings_parallel_segment_yields_none() {
        // Arrange — track runs along lat 0.0; gate is also east-west (parallel).
        let track = vec![
            GpsFix { timestamp_ms: 0, lat: 0.0, lon: 0.0 },
            GpsFix { timestamp_ms: 1000, lat: 0.0, lon: 1.0 },
        ];
        let gate = Gate { lat1: 1.0, lon1: -1.0, lat2: 1.0, lon2: 1.0 };

        // Act + Assert
        assert!(find_crossings(&track, &gate, 0.0).is_empty());
    }

    #[test]
    fn find_crossings_past_the_end_of_the_gate_counts_only_within_the_margin() {
        // Arrange — a 10 m east-west gate, ridden north 3 m east of its end.
        let ride = synthetic::walk(0, 1000, 5.0, &[(-20.0, 13.0), (20.0, 13.0)]);
        let gate = synthetic::gate((1.0, 0.0), (1.0, 10.0));

        // Act
        let counts = [0.0, 2.9, 3.1].map(|margin_m| find_crossings(&ride, &gate, margin_m).len());

        // Assert
        assert_eq!(counts, [0, 0, 1]);
    }

    #[test]
    fn find_crossings_gate_with_coinciding_posts_yields_none() {
        // Arrange
        let ride = synthetic::walk(0, 1000, 5.0, &[(-20.0, 0.0), (20.0, 0.0)]);

        // Act + Assert
        assert!(find_crossings(&ride, &synthetic::gate((1.0, 0.0), (1.0, 0.0)), 5.0).is_empty());
    }
}
