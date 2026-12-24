//! Hard-decision Guruswami–Sudan algebraic list decoder.

mod decoder;
mod hermite;
#[cfg(feature = "linear")]
mod linear;
mod workspace;

pub use decoder::{CandidateOrder, Decoder, Report, Selection};
pub use hermite::{HermiteDecoder, HermiteReport, HermiteWorkspace};
#[cfg(feature = "linear")]
#[cfg_attr(docsrs, doc(cfg(feature = "linear")))]
pub use linear::{DifferentialDecoder, DilationDecoder, LinearReport};
pub use workspace::Workspace;
