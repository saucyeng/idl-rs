//! The in-memory [`ChannelLookup`] the tests evaluate against.

use std::sync::Arc;

use crate::math::eval::{ChannelLookup, LookupChannel};

/// Uniform `t_us` (µs) at `rate` Hz; all zero at rate 0, a scalar channel.
pub(crate) fn synthetic_t_us(len: usize, rate: f64) -> Arc<[i64]> {
    if rate > 0.0 {
        (0..len).map(|i| (i as f64 * 1_000_000.0 / rate) as i64).collect()
    } else {
        vec![0i64; len].into()
    }
}

/// `(name, samples, rate Hz)` channels, each on a uniform time axis.
pub(crate) struct Ctx(pub Vec<(String, Vec<f64>, f64)>);
impl ChannelLookup for Ctx {
    fn lookup(&self, name: &str) -> Option<LookupChannel> {
        self.0.iter().find(|(n, _, _)| n == name).map(|(_, s, r)| LookupChannel {
            samples: s.clone().into(),
            sample_rate_hz: *r,
            t_us: synthetic_t_us(s.len(), *r),
        })
    }
    fn best_time_base_dims(&self) -> Option<(usize, f64)> {
        self.0
            .iter()
            .filter(|(_, _, r)| *r > 0.0)
            .map(|(_, s, r)| (s.len(), *r))
            .fold(None, |best, (len, rate)| match best {
                Some((bl, _)) if bl >= len => best,
                _ => Some((len, rate)),
            })
    }
}

pub(crate) fn ctx(pairs: &[(&str, Vec<f64>, f64)]) -> Ctx {
    Ctx(pairs.iter().cloned().map(|(n, s, r)| (n.to_string(), s, r)).collect())
}
