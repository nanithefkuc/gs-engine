//! Hard-decision Guruswami–Sudan algebraic list decoder.

mod decoder;
mod workspace;

pub use decoder::{CandidateOrder, Decoder, Report, Selection};
pub use workspace::Workspace;
