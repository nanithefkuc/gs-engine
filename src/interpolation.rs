//! General nonuniform multiplicity bivariate interpolation.
//!
//! Computes nonzero minimal `(1, w)`-weighted-degree polynomials `Q(X, Y)` vanishing
//! at requested coordinates and symbol multiplicities via the unified interpolation
//! module, characteristic-exact packed Kötter recurrence, or re-encoding.

pub(crate) mod koetter;
pub(crate) mod layers;
mod matrix;
pub(crate) mod module;
mod plan;
pub(crate) mod reencode;
pub(crate) mod verify;

pub use matrix::{MatrixView, Multiplicity, MultiplicityMatrix};
pub use plan::{Interpolator, Report, Workspace};
