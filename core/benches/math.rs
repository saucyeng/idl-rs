//! Speed of workbook expressions, for comparison with numpy and scipy.
//!
//! Every case in `bench/cases.json` is evaluated with
//! `math::eval::evaluate_shared`, the entry point the workbook resolver uses, at
//! each size in that file, on one thread. (`evaluate` also copies the result and
//! its times out, which would be timed as part of every kernel.)
//! `bench/bench_numpy.py` times the matching numpy or scipy statement on inputs
//! built by the same formula, and `bench/report.py` puts the two side by side.
//! Method: idl1-app's
//! `docs/superpowers/specs/2026-12-20-idl1-engine-benchmarks-DRAFT.md` §4.
//!
//! Run: `cargo bench -p idl-rs --bench math`, or one case with
//! `cargo bench -p idl-rs --bench math -- 'welch/'`.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use idl_rs::math::eval::{evaluate_shared, ChannelLookup, LookupChannel, MathLapContext};

/// Sample rate of the bench inputs, Hz.
const RATE_HZ: f64 = 400.0;

/// Deterministic noise in -0.5..0.5 from a sample index: Knuth's
/// multiplicative hash, the same formula `bench_numpy.py` uses.
fn noise(i: u64) -> f64 {
    ((i.wrapping_mul(2_654_435_761)) & 0xffff_ffff) as f64 / 4_294_967_296.0 - 0.5
}

/// The three bench channels of `n` samples: `a` is two tones plus noise, `b`
/// a slow tone plus noise plus an offset that keeps it above zero (it is a
/// divisor), and `c` a third tone plus noise. Units are arbitrary.
fn inputs(n: usize) -> [(&'static str, Arc<[f64]>); 3] {
    let t = |i: usize| i as f64 / RATE_HZ;
    let a = (0..n).map(|i| (2.0 * PI * 5.0 * t(i)).sin() + 0.5 * (2.0 * PI * 37.0 * t(i)).sin() + 0.3 * noise(i as u64)).collect();
    let b = (0..n).map(|i| 0.8 * (2.0 * PI * 3.0 * t(i)).cos() + 0.3 * noise(i as u64 + 7) + 1.5).collect();
    let c = (0..n).map(|i| 0.5 * (2.0 * PI * 11.0 * t(i)).sin() + 0.3 * noise(i as u64 + 13)).collect();
    [("a", a), ("b", b), ("c", c)]
}

/// The bench channels as a lookup. Buffers are shared, as a session's
/// channels are, so a lookup costs a reference count and not a copy.
struct Inputs {
    channels: HashMap<&'static str, Arc<[f64]>>,
    t_us: Arc<[i64]>,
}

impl Inputs {
    fn new(n: usize) -> Self {
        Inputs {
            channels: inputs(n).into_iter().collect(),
            t_us: (0..n).map(|i| (i as f64 * 1_000_000.0 / RATE_HZ) as i64).collect(),
        }
    }
}

impl ChannelLookup for Inputs {
    fn lookup(&self, name: &str) -> Option<LookupChannel> {
        self.channels.get(name).map(|s| LookupChannel { samples: s.clone(), sample_rate_hz: RATE_HZ, t_us: self.t_us.clone() })
    }
}

fn benches(c: &mut Criterion) {
    let doc: serde_json::Value = serde_json::from_str(include_str!("../../bench/cases.json")).expect("cases.json parses");
    let sizes: Vec<usize> = doc["sizes"].as_array().expect("sizes").iter().map(|s| s.as_u64().expect("size") as usize).collect();
    let all: Vec<(usize, Inputs)> = sizes.iter().map(|&n| (n, Inputs::new(n))).collect();
    let laps = MathLapContext::default();
    let constants = HashMap::new();
    for case in doc["cases"].as_array().expect("cases") {
        let id = case["id"].as_str().expect("id");
        let expr = case["expr"].as_str().expect("expr");
        let mut group = c.benchmark_group(id);
        group.nresamples(10_000);
        for (n, lookup) in &all {
            if *n >= 1_000_000 {
                group.sample_size(10).warm_up_time(Duration::from_millis(200)).measurement_time(Duration::from_millis(1500));
            } else {
                group.sample_size(30).warm_up_time(Duration::from_millis(200)).measurement_time(Duration::from_millis(700));
            }
            group.throughput(Throughput::Elements(*n as u64));
            group.bench_with_input(BenchmarkId::from_parameter(n), lookup, |bench, lookup| {
                bench.iter(|| evaluate_shared(expr, &constants, lookup, &laps).expect("bench expression evaluates"))
            });
        }
        group.finish();
    }
}

criterion_group!(math, benches);
criterion_main!(math);
