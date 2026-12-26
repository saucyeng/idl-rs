//! The bike's calibration: where each sensor sits and how it is turned
//! ([`rigid`], [`bike`]), and its suspension geometry ([`linkage`],
//! [`drivetrain`], [`geometry_table`]).

pub mod bike;
pub mod drivetrain;
pub mod json;
pub mod linkage;
pub mod geometry_table;
pub mod params;
pub mod rigid;
