//! How sure a window's solution is of its steer, heading and slide angle: the
//! marginal standard deviations from the inverse of the normal matrix at the
//! solution. They take every row's noise as independent from sample to sample,
//! which real sensor errors are not, so they are a floor on the error.

use nalgebra::DMatrix;

use super::bike::PSI;
use super::la::M3;
use super::nav::{nav_rows, NavSample, NavStart};
use super::objective::{basis, Objective, Vars};
use super::so3spline::rotation;
use super::solve::{band_backward, factor, normal_equations, schur_part, Kind, Layout, SolveError};

/// One sample's standard deviations, rad: steer, heading, slip (the last two NaN without
/// navigation, and slip where the bike is not moving).
pub type Sigmas = [f64; 3];

/// The first of [`super::nav`]'s start-attitude rows: the nav-frame attitude error.
const ATT_ERROR_ROW: usize = 9;

/// The standard deviations at every sample of `obj`'s window, at its solution `v`.
pub fn sigmas(obj: &Objective, v: &Vars) -> Result<Vec<Sigmas>, SolveError> {
    let lay = Layout::new(obj);
    let mut ne = normal_equations(obj, &lay, v, true);
    let f = factor(&ne, &lay, 0.0)?;
    ne.band = Vec::new(); // as large as the factor
    let (n, m, ng) = (lay.n_loc, lay.bw + 1, ne.ng);
    let globals = DMatrix::from_row_slice(ng, ng, &schur_part(&ne, &f, 0.0).0).cholesky().ok_or(SolveError::NotPositiveDefinite { row: n })?.inverse();
    let border: Vec<Vec<f64>> = f.w.iter().map(|col| {
        let mut x = col.clone();
        band_backward(&f.l, n, lay.bw, &mut x);
        x
    }).collect(); // A^-1 B

    // The band's inverse Z column by column from the last: Z_ij = (1/L_jj if i = j, less the sum
    // over k > j of Z_ik L_kj) / L_jj. Only the last m columns are kept, each at its index modulo m.
    let mut z = vec![0.0; m * m];
    let mut l_col = vec![0.0; m];
    let mut next = n; // columns next.. are done
    let mut out = vec![[f64::NAN; 3]; obj.spec.n];
    for t in (0..obj.spec.n).rev() {
        let wanted = functionals(obj, &lay, v, t);
        let first = wanted.iter().flatten().map(|&(p, _)| p).min().unwrap_or(next);
        while next > first {
            next -= 1;
            let j = next;
            let last = (j + lay.bw).min(n - 1);
            l_col.iter_mut().for_each(|x| *x = 0.0);
            for k in j + 1..=last {
                l_col[k % m] = f.l[k * m + (j + lay.bw - k)];
            }
            let inv = 1.0 / f.l[j * m + lay.bw];
            let sum = |z: &[f64], i: usize| z[(i % m) * m..(i % m + 1) * m].iter().zip(&l_col).map(|(a, b)| a * b).sum::<f64>();
            for i in j + 1..=last {
                let x = -sum(&z, i) * inv;
                z[(j % m) * m + i % m] = x;
            }
            for i in j + 1..=last {
                z[(i % m) * m + j % m] = z[(j % m) * m + i % m];
            }
            z[(j % m) * m + j % m] = (inv - sum(&z, j)) * inv;
        }
        for (sigma, row) in out[t].iter_mut().zip(&wanted) {
            if row.is_empty() {
                continue;
            }
            let own: f64 = row.iter().map(|&(p, a)| a * row.iter().map(|&(q, b)| z[(p % m) * m + q % m] * b).sum::<f64>()).sum();
            let u = nalgebra::DVector::from_iterator(ng, border.iter().map(|col| row.iter().map(|&(p, a)| a * col[p]).sum::<f64>()));
            *sigma = (own + (u.transpose() * &globals * &u)[(0, 0)]).max(0.0).sqrt();
        }
    }
    Ok(out)
}

/// Steer, heading and slip at sample `t` as linear functions of the local unknowns: (position,
/// derivative) pairs, empty where the quantity is not there.
fn functionals(obj: &Objective, lay: &Layout, v: &Vars, t: usize) -> [Vec<(usize, f64)>; 3] {
    let s = obj.sample(v, t);
    let (mut steer, mut heading, mut slip) = (Vec::new(), Vec::new(), Vec::new());
    let nav = obj.nav_sample(v, &s, t).map(|ns| {
        let r: M3<f64> = rotation(&ns.ctrl, ns.u);
        let here = NavStart { att: r.0, att_sigma: [1.0; 3], vel: ns.v, vel_sigma: 1.0 };
        let ns = NavSample { start: Some(&here), ..ns };
        (nav_rows(&ns, &obj.w.nav, true).j_att, ns.v)
    });
    for g in &lay.groups {
        let (b, base) = (basis(t % g.m, g.m)[0], t / g.m);
        for i in 0..4 {
            let p = g.pos[base + i];
            match (g.kind, &nav) {
                (Kind::Latent(_), _) if g.z[0] == Some(PSI) => steer.push((p, b[i] * g.scale)),
                (Kind::Att, Some((j_att, _))) => {
                    // turning about up is minus the heading
                    let d = -j_att[ATT_ERROR_ROW + 2][3 * i + g.row];
                    heading.push((p, d));
                    slip.push((p, d));
                }
                (Kind::Vel, Some((_, vel))) if g.row < 2 => {
                    // the course is minus the angle of the velocity from north toward west
                    let sq = vel[0] * vel[0] + vel[1] * vel[1];
                    slip.push((p, b[i] * [-vel[1], vel[0]][g.row] / sq));
                }
                _ => {}
            }
        }
    }
    if nav.is_some_and(|(_, vel)| vel[0].hypot(vel[1]) < super::riding::COURSE_MIN_SPEED_MPS) {
        slip.clear();
    }
    [steer, heading, slip]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimate::physics::fixture;
    use crate::estimate::physics::nav::{GpsFix, NavSpec, NavWindow};
    use crate::estimate::physics::objective::{Spec, Weights};

    #[test]
    fn sigmas_equal_the_dense_inverse_of_the_normal_matrix() {
        // Arrange: 0.2 s of a real ride with navigation, linearised at its starting values
        let doc = fixture::window_doc();
        let (mut win, centre) = fixture::window(&doc, 0..80);
        let start = NavStart { att: M3::<f64>::eye().0, att_sigma: [0.1, 0.1, 0.3], vel: [5.0, 1.0, 0.0], vel_sigma: 1.0 };
        win.nav = Some(NavWindow { gps: (0..80).map(|t| (t % 40 == 0).then_some(GpsFix { v: [5.0, 1.0, 0.0], up: true })).collect(), start });
        let spec = Spec { nav: Some(NavSpec::default()), ..Spec::standard(80, 1.0 / 400.0) };
        let obj = Objective::new(fixture::bike(&doc["bike"]), win, spec, Weights::default(), centre);
        let v = obj.initial_vars();
        let lay = Layout::new(&obj);
        let ne = normal_equations(&obj, &lay, &v, true);
        let (n, ng, bw) = (lay.n_loc, ne.ng, lay.bw);
        let full = DMatrix::from_fn(n + ng, n + ng, |i, j| {
            let (i, j) = (i.max(j), i.min(j));
            match (i < n, j < n) {
                (true, _) if i - j > bw => 0.0,
                (true, _) => ne.band[i * (bw + 1) + j + bw - i] + if i == j { 1e-9 } else { 0.0 },
                (false, true) => ne.border[j * ng + i - n],
                (false, false) => ne.c[(i - n) * ng + j - n] + if i == j { 1e-9 } else { 0.0 },
            }
        });
        let cov = full.cholesky().unwrap().inverse();

        // Act
        let got = sigmas(&obj, &v).unwrap();

        // Assert
        for t in [0, 17, 40, 79] {
            for (k, row) in functionals(&obj, &lay, &v, t).iter().enumerate() {
                let want = row.iter().map(|&(p, a)| row.iter().map(|&(q, b)| a * b * cov[(p, q)]).sum::<f64>()).sum::<f64>().sqrt();
                assert!((got[t][k] - want).abs() < 1e-6 * want, "sample {t}, quantity {k}: {} vs {want}", got[t][k]);
            }
        }
    }
}
