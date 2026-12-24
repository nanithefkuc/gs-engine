//! Decoded candidate lists, metrics, and exact log-likelihood comparison.

#[cfg(feature = "linear")]
mod affine;
mod candidates;
mod metric;

#[cfg(feature = "linear")]
#[cfg_attr(docsrs, doc(cfg(feature = "linear")))]
pub use affine::{AffineSubspace, AffineSubspaceIter, EnumerationStatus};
pub use candidates::{Candidate, CandidateList};
pub use metric::{ExactScore, Metrics};
