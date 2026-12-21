//! Correctness goldens: every builtin that claims a numpy or scipy
//! counterpart is evaluated on fixed inputs and compared with what numpy or
//! scipy returned for the same inputs.
//!
//! The inputs, expressions and expected outputs are in
//! `tests/fixtures/scipy_goldens.json`, written by `bench/make_goldens.py`.
//! Each case carries its own tolerance, relative to the largest absolute
//! expected value of that case. A case with a `known_difference` is expected to
//! differ, for the reason it gives, until that is settled. Method: idl1-app's
//! `docs/superpowers/specs/2026-12-20-idl1-engine-benchmarks-DRAFT.md` §3.

use std::sync::Arc;

use crate::math::eval::{evaluate, ChannelLookup, LookupChannel, MathLapContext};

/// One input channel from the golden file.
struct GoldenChannel {
    name: String,
    samples: Vec<f64>,
    rate_hz: f64,
}

/// The golden file's channels as a channel lookup, with the engine's
/// synthetic sample times (`i * 1e6 / rate`, truncated to whole microseconds),
/// which the generator reproduces for `resample`.
struct Goldens(Vec<GoldenChannel>);

impl ChannelLookup for Goldens {
    fn lookup(&self, name: &str) -> Option<LookupChannel> {
        self.0.iter().find(|c| c.name == name).map(|c| LookupChannel {
            samples: c.samples.clone().into(),
            sample_rate_hz: c.rate_hz,
            t_us: (0..c.samples.len()).map(|i| (i as f64 * 1_000_000.0 / c.rate_hz) as i64).collect::<Arc<[i64]>>(),
        })
    }
}

/// A JSON number, or NaN for `null` (JSON has no NaN; the generator writes
/// NaN as `null`).
fn number(v: &serde_json::Value) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}

/// The expected value of a case as a list: a scalar case is one value.
fn expected_values(v: &serde_json::Value) -> Vec<f64> {
    match v.as_array() {
        Some(items) => items.iter().map(number).collect(),
        None => vec![number(v)],
    }
}

/// Why `got` does not match `expected` within `tolerance` (relative to the
/// largest absolute expected value, or absolute when every expected value is
/// zero), or `None` when it matches. NaN must meet NaN.
fn mismatch(got: &[f64], expected: &[f64], tolerance: f64) -> Option<String> {
    if got.len() != expected.len() {
        return Some(format!("{} values, expected {}", got.len(), expected.len()));
    }
    let scale = expected.iter().filter(|e| e.is_finite()).fold(0.0_f64, |m, e| m.max(e.abs()));
    let limit = tolerance * if scale > 0.0 { scale } else { 1.0 };
    let mut worst: Option<(usize, f64)> = None;
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        if e.is_nan() || g.is_nan() {
            if e.is_nan() != g.is_nan() {
                return Some(format!("value {i}: got {g}, expected {e}"));
            }
            continue;
        }
        let diff = (g - e).abs();
        if diff > limit && worst.map_or(true, |(_, w)| diff > w) {
            worst = Some((i, diff));
        }
    }
    worst.map(|(i, diff)| {
        format!(
            "value {i}: got {}, expected {} (difference {diff:.3e}, limit {limit:.3e} = {tolerance:e} x {scale:.3e})",
            got[i], expected[i]
        )
    })
}

fn load() -> (Goldens, Vec<serde_json::Value>) {
    let doc: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/fixtures/scipy_goldens.json")).expect("scipy_goldens.json parses");
    let channels = doc["channels"]
        .as_object()
        .expect("channels is an object")
        .iter()
        .map(|(name, c)| GoldenChannel {
            name: name.clone(),
            samples: c["samples"].as_array().expect("samples is a list").iter().map(number).collect(),
            rate_hz: c["rate_hz"].as_f64().expect("rate_hz is a number"),
        })
        .collect();
    (Goldens(channels), doc["cases"].as_array().expect("cases is a list").clone())
}

/// Evaluates one case and says how it differs from numpy or scipy, or `None`
/// when it matches.
fn check(case: &serde_json::Value, lookup: &Goldens) -> Option<String> {
    let expr = case["expr"].as_str().expect("expr is a string");
    let tolerance = case["tolerance"].as_f64().expect("tolerance is a number");
    let expected = expected_values(&case["expected"]);
    let problem = match evaluate(expr, lookup, &MathLapContext::default()) {
        Ok(out) => mismatch(&out.samples, &expected, tolerance),
        Err(e) => Some(format!("evaluation failed: {e}")),
    };
    problem.map(|p| format!("`{expr}` against {}: {p}", case["reference"].as_str().unwrap_or("?")))
}

fn is_known_difference(case: &serde_json::Value) -> bool {
    case["known_difference"].as_str().is_some_and(|k| !k.is_empty())
}

#[test]
fn scipy_goldens_every_settled_case_matches_numpy_or_scipy_within_its_tolerance() {
    // Arrange
    let (lookup, cases) = load();
    let settled: Vec<_> = cases.iter().filter(|c| !is_known_difference(c)).collect();

    // Act
    let failures: Vec<String> = settled.iter().filter_map(|case| check(case, &lookup)).collect();

    // Assert
    assert!(settled.len() >= 50, "the golden file holds {} settled cases; expected at least 50", settled.len());
    assert!(failures.is_empty(), "{} of {} cases differ:\n{}", failures.len(), settled.len(), failures.join("\n"));
}

#[test]
fn scipy_goldens_known_difference_that_now_matches_must_lose_its_mark() {
    // Arrange
    let (lookup, cases) = load();

    // Act
    let stale: Vec<&str> = cases
        .iter()
        .filter(|c| is_known_difference(c) && check(c, &lookup).is_none())
        .filter_map(|c| c["expr"].as_str())
        .collect();

    // Assert
    assert!(stale.is_empty(), "these cases match now; remove their `known` mark in bench/make_goldens.py: {stale:?}");
}

#[test]
fn mismatch_nan_against_a_number_is_reported() {
    // Arrange
    let got = [1.0, f64::NAN];
    let expected = [1.0, 2.0];

    // Act
    let result = mismatch(&got, &expected, 1e-9);

    // Assert
    assert!(result.is_some());
}

#[test]
fn mismatch_difference_within_relative_tolerance_passes() {
    // Arrange
    let got = [100.0 + 5e-8, f64::NAN];
    let expected = [100.0, f64::NAN];

    // Act
    let result = mismatch(&got, &expected, 1e-9);

    // Assert
    assert_eq!(result, None);
}
