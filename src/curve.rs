//! Algebraic-geometry (AG) curve Guruswami–Sudan hard list decoding,
//! Kötter–Vardy soft list decoding, and nonuniform multiplicity interpolation
//! over arbitrary multipoint evaluation codes `C_L(D, G)`.
//!
//! Works across all three `funcfield` presentations (`RationalField`,
//! `SimpleExtension`, `RecursiveTower`) and all finite-field characteristics in
//! `#![no_std]` + `alloc` with `#![forbid(unsafe_code)]`.

mod candidates;
mod filtration;
mod geometry;
mod gs_decoder;
mod interpolant;
mod interpolator;
mod kv_decoder;
mod params;
mod reports;
mod roots;
mod workspace;

pub use candidates::{Candidate, CandidateList};
pub use geometry::Geometry;
pub use gs_decoder::GsDecoder;
pub use interpolant::Interpolant;
pub use interpolator::Interpolator;
pub use kv_decoder::KvDecoder;
pub use params::{Bounds, HardParams};
pub use reports::{DecodeReport, InterpolationReport};
pub use workspace::Workspace;
