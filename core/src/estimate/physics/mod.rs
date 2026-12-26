//! The estimator: a differentiable model of the bike (ported from `ml/`, the
//! PyTorch reference).
//!
//! It predicts what the fork and rear pods should read, given the frame pod's measurement and latent states (travel,
//! steer, fork bending, rear and frame-pod flex); a Gauss-Newton solve picks
//! the latents that make the prediction match the recording. Travel is seen
//! through the lever arm (pod position moves with travel), so it is never
//! double-integrated. See `ml/README.md` for the method, its results and how
//! far to trust it.
//!
//! Everything is generic over [`la::Real`]: `f64` for values, num-dual's
//! hyper-dual numbers for exact time derivatives, and dual numbers on top for
//! Jacobians. The physics is written once; a solver and (later) training a
//! network both use the same residuals-and-Jacobian function.

pub mod bike;
#[cfg(test)]
mod fixture;
pub mod force_setup;
pub mod forces;
pub mod fourbar;
pub mod ground;
pub mod la;
pub mod nav;
pub mod objective;
pub mod pipeline;
pub mod readings;
pub mod riding;
pub mod run;
pub mod setup;
pub mod so3spline;
pub mod solve;
pub mod uncertainty;
