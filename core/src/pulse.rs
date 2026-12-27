//! Cleaning a wheel-pulse event channel: dropping the extra edges a marginal
//! magnetic signal adds ([`deglitch`]), and counting the pickups a badly placed
//! sensor passes without a pulse ([`count_missed`]).
//!
//! # Extra edges
//!
//! On a real ride 1.5 % of front-wheel pulses at every speed, on road and
//! trail alike, are a second edge a few milliseconds after a real one (about
//! 0.16 of the way to the next pickup). It is tied to wheel position, not
//! time, so a firmware debounce in microseconds does not catch it, and a
//! lockout as a fraction of the *previous* interval would drop the first real
//! pulses after a locked wheel spins up again (the previous interval is then
//! the lock). The rule here compares a gap with the gaps on both sides
//! instead.
//!
//! # Missed pickups
//!
//! A sensor too far from its target misses some pickups, and how often depends
//! on the pickup: one rear sensor sees its twelve between 15 % and 97 % of the
//! time. Counting its pulses reads slow by an amount that changes within a turn,
//! and a missed pickup looks like a wheel slowing down. Two things tell them
//! apart: the other wheel's speed, and that the same pickups are missed every
//! turn. So the count is a hidden Markov model whose state is the pickup under
//! the sensor. Each pickup's detection rate is learned from the ride itself.

/// Default for [`deglitch`]'s `max_fraction`. The extra edges seen sit at
/// 0.10–0.17 of their neighbouring gaps; real gaps on a wheel whose pickups
/// alternate in spacing sit at 0.7–1.4 of their neighbours.
pub const DEFAULT_MAX_FRACTION: f64 = 0.35;

/// The indices of `t_us` (a pulse channel's recorded times, µs, ascending)
/// to keep. Pulse `i` is dropped when the gap ending at it is under
/// `max_fraction` of **both** the last kept gap before it and the gap after
/// it, so it reads as an extra edge inside one ordinary gap.
///
/// Both sides, because one side alone fails at the edges of motion:
///
/// - a wheel spinning up after a lock-up has a huge gap before its first
///   real pulse, but the gaps after it only shrink, so that pulse is never
///   short against the gap after it;
/// - under hard braking the gaps grow by a few tens of percent per pulse,
///   nowhere near `max_fraction`.
///
/// The first and last pulses are always kept.
pub fn deglitch(t_us: &[i64], max_fraction: f64) -> Vec<usize> {
    let n = t_us.len();
    if n < 3 {
        return (0..n).collect();
    }
    let gap = |a: usize, b: usize| (t_us[b] - t_us[a]) as f64;

    let mut kept = vec![0usize];
    for i in 1..n - 1 {
        let prev = *kept.last().expect("the first pulse is always kept");
        let this = gap(prev, i);
        let after = gap(i, i + 1);
        let before = kept.len().checked_sub(2).map(|k| gap(kept[k], prev));
        let extra = before.is_some_and(|b| this < max_fraction * b) && this < max_fraction * after;
        if !extra {
            kept.push(i);
        }
    }
    kept.push(n - 1);
    kept
}

/// Most pickups one gap can span. A longer gap reads as a stopped wheel or a
/// sensor that dropped out, and counts at most this many.
const MAX_STEP: usize = 8;
/// Spread of ln(this wheel's speed / the other's) while both roll. Covers
/// different tyre sizes and uneven pickup spacing.
const ROLLING_SPREAD: f64 = 0.12;
/// Weight and ln-speed scale of the tail that lets a wheel slide or lock.
const SLIP_WEIGHT: f64 = 0.03;
const SLIP_SCALE: f64 = 0.8;
/// Below this the other wheel is too slow to tell speeds apart, turns/s.
const SLOW_TURNS_PER_S: f64 = 0.4;
/// A gap longer than this says nothing about speed, s.
const LONG_GAP_S: f64 = 1.0;
/// Passes over the ride; the detection rates settle within these.
const LEARNING_PASSES: usize = 4;

/// The running count of pickups passed at each pulse of `t_us` (µs, ascending),
/// from 0 at the first, with the pickups the sensor missed counted in.
/// `other_t_us` is the pulse channel of the bike's other wheel, and `pickups`
/// how many each wheel has a turn.
///
/// A gap too long for the other wheel's speed counts as missed pickups when the
/// pickups it would skip are ones this sensor often misses, and as a slowed or
/// locked wheel otherwise. `None` when `pickups` is 0 or the other wheel has
/// fewer than three pulses to take a speed from.
pub fn count_missed(t_us: &[i64], other_t_us: &[i64], pickups: usize) -> Option<Vec<usize>> {
    let other: Vec<f64> = deglitch(other_t_us, DEFAULT_MAX_FRACTION).into_iter().map(|i| other_t_us[i] as f64 / 1e6).collect();
    if pickups == 0 || other.len() < 3 {
        return None;
    }
    if t_us.len() < 2 {
        return Some(vec![0; t_us.len()]);
    }
    // The other wheel's speed, turns/s, over two gaps: a long and a short
    // pickup spacing cancel.
    let speed: Vec<(f64, f64)> = other
        .windows(3)
        .map(|w| ((w[0] + w[2]) / 2.0, 2.0 / pickups as f64 / (w[2] - w[0]).max(1e-6)))
        .collect();
    let gaps: Vec<[f64; MAX_STEP]> = t_us
        .windows(2)
        .map(|w| {
            let (a, b) = (w[0] as f64 / 1e6, w[1] as f64 / 1e6);
            gap_log_likelihood((b - a).max(1e-6), interpolate(&speed, (a + b) / 2.0), pickups)
        })
        .collect();

    // Uneven to start with, or no pickup is different from any other.
    let mut detection: Vec<f64> = (0..pickups).map(|i| 0.62 + 0.2 * (i as f64 * 1.7).cos()).collect();
    let mut steps = Vec::new();
    for _ in 0..LEARNING_PASSES {
        let (first, found) = most_likely_steps(&gaps, &detection);
        detection = detection_rates(first, &found, pickups);
        steps = found;
    }
    let mut count = vec![0];
    for step in steps {
        count.push(count[count.len() - 1] + step);
    }
    Some(count)
}

/// Log-likelihood of a `gap_s` second gap spanning 1, 2, ... [`MAX_STEP`]
/// pickups while the other wheel turns at `other_turns_per_s`.
fn gap_log_likelihood(gap_s: f64, other_turns_per_s: f64, pickups: usize) -> [f64; MAX_STEP] {
    let trust = if gap_s > LONG_GAP_S {
        0.0
    } else if other_turns_per_s < SLOW_TURNS_PER_S {
        0.1
    } else {
        1.0
    };
    std::array::from_fn(|i| {
        let turns_per_s = (i + 1) as f64 / pickups as f64 / gap_s;
        let r = (turns_per_s / other_turns_per_s.max(0.15)).ln();
        let rolling = (-0.5 * (r / ROLLING_SPREAD).powi(2)).exp() / ROLLING_SPREAD;
        let sliding = SLIP_WEIGHT * (-r.abs() / SLIP_SCALE).exp();
        trust * (rolling + sliding + 1e-12).ln()
    })
}

/// The first pulse's pickup and the pickups each gap spans, as the single most
/// likely path (Viterbi) given each pickup's detection rate.
fn most_likely_steps(gaps: &[[f64; MAX_STEP]], detection: &[f64]) -> (usize, Vec<usize>) {
    let n = detection.len();
    let seen: Vec<f64> = detection.iter().map(|p| p.clamp(0.03, 0.97).ln()).collect();
    let missed: Vec<f64> = detection.iter().map(|p| (1.0 - p.clamp(0.03, 0.97)).ln()).collect();
    // For each pickup landed on and step size: the pickup it left, and the log
    // chance of missing those between and seeing this one.
    let arrivals: Vec<[(usize, f64); MAX_STEP]> = (0..n)
        .map(|to| {
            std::array::from_fn(|i| {
                let from = (to + n * MAX_STEP - (i + 1)) % n;
                let skipped: f64 = (1..=i).map(|j| missed[(from + j) % n]).sum();
                (from, skipped + seen[to])
            })
        })
        .collect();

    let mut score = vec![0.0; n];
    let mut best_step = vec![0u8; gaps.len() * n];
    for (g, gap) in gaps.iter().enumerate() {
        let mut next = vec![f64::NEG_INFINITY; n];
        for to in 0..n {
            for (i, &(from, chance)) in arrivals[to].iter().enumerate() {
                let s = score[from] + chance + gap[i];
                if s > next[to] {
                    next[to] = s;
                    best_step[g * n + to] = i as u8 + 1;
                }
            }
        }
        let top = next.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        score = next.iter().map(|s| s - top).collect();
    }

    let mut at = (0..n).max_by(|&a, &b| score[a].total_cmp(&score[b])).unwrap_or(0);
    let mut steps = vec![0; gaps.len()];
    for g in (0..gaps.len()).rev() {
        steps[g] = best_step[g * n + at] as usize;
        at = (at + n * MAX_STEP - steps[g]) % n;
    }
    (at, steps)
}

/// How often each pickup gave a pulse along the path that starts on pickup
/// `first`, counting one extra hit and miss each so no rate is 0 or 1.
fn detection_rates(first: usize, steps: &[usize], pickups: usize) -> Vec<f64> {
    let (mut hits, mut passes) = (vec![1.0; pickups], vec![2.0; pickups]);
    let mut at = first;
    hits[at] += 1.0;
    passes[at] += 1.0;
    for &step in steps {
        for j in 1..=step {
            passes[(at + j) % pickups] += 1.0;
        }
        at = (at + step) % pickups;
        hits[at] += 1.0;
    }
    hits.iter().zip(&passes).map(|(h, n)| h / n).collect()
}

/// `points` (`(x, y)`, ascending x) read at `x`, held flat past either end.
fn interpolate(points: &[(f64, f64)], x: f64) -> f64 {
    let hi = points.partition_point(|p| p.0 < x);
    if hi == 0 {
        return points[0].1;
    }
    let Some(b) = points.get(hi) else { return points[hi - 1].1 };
    let a = points[hi - 1];
    a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How often each of twelve pickups gives a pulse.
    const DETECTION: [f64; 12] = [0.97, 0.6, 0.9, 0.15, 0.8, 0.95, 0.3, 0.7, 0.5, 0.9, 0.2, 0.85];

    /// Two wheels over 200 s at a speed swinging between 2 and 6 turns/s. The
    /// front gives every pulse. The rear, on a tyre 4 % smaller, stops for the
    /// given spans (s) and gives pulses at [`DETECTION`]. Returns the front
    /// times, the rear times (µs) and the rear's true pickup numbers.
    fn two_wheels(locks: &[(f64, f64)]) -> (Vec<i64>, Vec<i64>, Vec<usize>) {
        let (mut front, mut rear, mut truth) = (Vec::new(), Vec::new(), Vec::new());
        let (mut front_at, mut rear_at) = (0.0f64, 0.0f64);
        let mut random = 1u64;
        for step in 0..2_000_000i64 {
            let t_s = step as f64 * 1e-4;
            let advance = (4.0 + 2.0 * (t_s / 5.0).sin()) * 12.0 * 1e-4;
            let locked = locks.iter().any(|&(a, b)| t_s >= a && t_s < b);
            let was = (front_at.floor(), rear_at.floor());
            front_at += advance;
            rear_at += if locked { 0.0 } else { advance * 1.04 };
            if front_at.floor() > was.0 {
                front.push(step * 100);
            }
            if rear_at.floor() > was.1 {
                random = random.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let pickup = rear_at.floor() as usize;
                if ((random >> 33) as f64 / (1u64 << 31) as f64) < DETECTION[pickup % 12] {
                    rear.push(step * 100);
                    truth.push(pickup);
                }
            }
        }
        (front, rear, truth)
    }

    #[test]
    fn count_missed_a_third_of_pickups_missed_counts_the_true_distance() {
        // Arrange
        let (front, rear, truth) = two_wheels(&[]);
        let turned = truth[truth.len() - 1] - truth[0];

        // Act
        let count = count_missed(&rear, &front, 12).unwrap();

        // Assert — the pulses alone read a third short.
        let error = |n: usize| (n as f64 / turned as f64 - 1.0).abs();
        assert_eq!(count.len(), rear.len());
        assert!(error(rear.len()) > 0.3, "pulses {} of {turned}", rear.len());
        assert!(error(count[count.len() - 1]) < 0.01, "counted {} of {turned}", count[count.len() - 1]);
    }

    #[test]
    fn count_missed_a_locked_wheel_is_not_counted_as_missed_pickups() {
        // Arrange — twenty locks of 0.4 s, each 14 to 29 pickups of the front.
        let locks: Vec<(f64, f64)> = (0..20).map(|i| (5.0 + 9.0 * i as f64, 5.4 + 9.0 * i as f64)).collect();
        let (front, rear, truth) = two_wheels(&locks);

        // Act
        let count = count_missed(&rear, &front, 12).unwrap();

        // Assert — over each lock the count is out by a pickup at most, on average.
        let mut off = 0;
        for &(a, b) in &locks {
            let before = rear.partition_point(|&t| (t as f64) < a * 1e6) - 1;
            let after = rear.partition_point(|&t| (t as f64) < b * 1e6);
            off += (count[after] - count[before]).abs_diff(truth[after] - truth[before]);
        }
        assert!(off <= locks.len(), "{off} pickups out over {} locks", locks.len());
    }

    #[test]
    fn count_missed_every_pickup_seen_is_the_plain_count() {
        // Arrange
        let t = regular(20_000, 600);

        // Act
        let count = count_missed(&t, &t, 12).unwrap();

        // Assert
        assert_eq!(count, (0..600).collect::<Vec<_>>());
    }

    #[test]
    fn count_missed_no_speed_from_the_other_wheel_is_none_and_no_pulses_is_empty() {
        // Act + Assert
        assert_eq!(count_missed(&regular(20_000, 9), &[0, 5], 12), None);
        assert_eq!(count_missed(&regular(20_000, 9), &regular(20_000, 9), 0), None);
        assert_eq!(count_missed(&[], &regular(20_000, 9), 12), Some(Vec::new()));
    }

    /// Pulses every `step_us` from 0, `n` of them.
    fn regular(step_us: i64, n: i64) -> Vec<i64> {
        (0..n).map(|k| k * step_us).collect()
    }

    #[test]
    fn deglitch_an_extra_edge_4_ms_after_a_pulse_is_dropped() {
        // Arrange — the Beacon road cruise: ~29 ms gaps, an edge 4 ms after one.
        let t = vec![0, 39_300, 69_900, 108_400, 141_100, 187_900, 217_000, 221_000, 261_100, 292_800, 337_800];

        // Act
        let kept = deglitch(&t, DEFAULT_MAX_FRACTION);

        // Assert
        assert_eq!(kept, vec![0, 1, 2, 3, 4, 5, 6, 8, 9, 10]);
    }

    #[test]
    fn deglitch_pickups_alternating_short_and_long_keeps_every_pulse() {
        // Arrange — gaps 18, 26, 18, 26 ... ms.
        let mut t = vec![0i64];
        for k in 0..20 {
            t.push(t.last().unwrap() + if k % 2 == 0 { 18_000 } else { 26_000 });
        }

        // Act
        let kept = deglitch(&t, DEFAULT_MAX_FRACTION);

        // Assert
        assert_eq!(kept.len(), t.len());
    }

    #[test]
    fn deglitch_a_wheel_spinning_up_after_a_lock_keeps_every_pulse() {
        // Arrange — locked for 2 s, then gaps shrinking 300, 200, 150, 120, 100 ms.
        let t = vec![0, 100_000, 2_100_000, 2_400_000, 2_600_000, 2_750_000, 2_870_000, 2_970_000, 3_070_000];

        // Act
        let kept = deglitch(&t, DEFAULT_MAX_FRACTION);

        // Assert
        assert_eq!(kept, (0..t.len()).collect::<Vec<_>>());
    }

    #[test]
    fn deglitch_steady_braking_keeps_every_pulse() {
        // Arrange — gaps growing 10 % per pulse, as under hard braking.
        let mut t = vec![0i64];
        let mut g = 20_000.0;
        for _ in 0..30 {
            t.push(t.last().unwrap() + g as i64);
            g *= 1.1;
        }

        // Act
        let kept = deglitch(&t, DEFAULT_MAX_FRACTION);

        // Assert
        assert_eq!(kept.len(), t.len());
    }

    #[test]
    fn deglitch_regular_pulses_all_kept_and_fewer_than_three_untouched() {
        // Act
        let regular_kept = deglitch(&regular(100_000, 20), DEFAULT_MAX_FRACTION);
        let tiny = deglitch(&[0, 5], DEFAULT_MAX_FRACTION);

        // Assert
        assert_eq!(regular_kept.len(), 20);
        assert_eq!(tiny, vec![0, 1]);
    }
}
