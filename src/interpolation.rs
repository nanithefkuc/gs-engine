//! General nonuniform multiplicity bivariate interpolation.
//!
//! Computes nonzero minimal `(1, w)`-weighted-degree polynomials `Q(X, Y)` vanishing
//! at requested coordinates and symbol multiplicities via the unified interpolation
//! module, characteristic-exact packed Kötter recurrence, or re-encoding.

pub(crate) mod koetter;
pub(crate) mod layers;
#[cfg(feature = "linear")]
mod linear;
mod matrix;
pub(crate) mod module;
mod plan;
pub(crate) mod reencode;
pub(crate) mod verify;

#[cfg(feature = "linear")]
#[cfg_attr(docsrs, doc(cfg(feature = "linear")))]
pub use linear::{LinearInterpolant, LinearInterpolator, LinearReport, LinearWorkspace};
#[cfg(feature = "linear")]
pub(crate) use linear::{validate_distinct_anchors, validate_folded_rs_orbits};
pub use matrix::{MatrixView, Multiplicity, MultiplicityMatrix};
pub use plan::{Interpolator, Report, Workspace};
