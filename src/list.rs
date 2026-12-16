//! Decoded candidate lists, metrics, and exact log-likelihood comparison.

mod candidates;
mod metric;

pub use candidates::{Candidate, CandidateList};
pub use metric::{ExactScore, Metrics};
