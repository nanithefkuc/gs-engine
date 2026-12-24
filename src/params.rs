//! Guruswami–Sudan parameter search, interpolation degree bounds, and resource limits.

mod bounds;
mod hermite;
#[cfg(feature = "linear")]
mod linear;
mod resources;
mod search;

pub use bounds::InterpolationBounds;
#[cfg(feature = "curve")]
pub(crate) use bounds::monomials_u128;
pub use hermite::HermiteParams;
#[cfg(feature = "linear")]
pub(crate) use linear::row_monomials;
#[cfg(feature = "linear")]
#[cfg_attr(docsrs, doc(cfg(feature = "linear")))]
pub use linear::{LinearLimits, LinearParams};
pub use resources::Resources;
pub(crate) use search::validate_limits_and_resources;
pub use search::{GsParams, Limits};
