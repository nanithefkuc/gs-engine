//! Guruswami–Sudan parameter search, interpolation degree bounds, and resource limits.

mod bounds;
mod resources;
mod search;

pub use bounds::InterpolationBounds;
#[cfg(feature = "curve")]
pub(crate) use bounds::monomials_u128;
pub use resources::Resources;
pub(crate) use search::validate_limits_and_resources;
pub use search::{GsParams, Limits};
