//! Soft-decision Kötter–Vardy algebraic list decoder.

pub(crate) mod assignment;
mod decoder;
pub(crate) mod sparse;
mod workspace;

pub use decoder::{
    Assignment, AssignmentReport, Budget, Config, Decoder, Report, UniformRowPolicy,
};
pub use sparse::{Omitted, SparseSymbol, SparseView};
pub use workspace::Workspace;
