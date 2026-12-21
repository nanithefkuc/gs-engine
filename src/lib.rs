//! Generic-field genus-zero algebraic interpolation list-decoding engine.
//!
//! `gs-engine` composes `fgf`, `poly-ring`, `polymat`, `butterfly-fft`, and
//! `softmetric` to execute Guruswami–Sudan (GS) hard-decision decoding,
//! Kötter–Vardy (KV) soft-decision decoding, and arbitrary nonuniform
//! multiplicity bivariate interpolation over any [`fgf::FieldBuffer`] finite
//! field in `#![no_std]` plus `alloc` without `unsafe` code.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod batch;
mod cost;
mod domain;
mod evaluate;
mod geometry;
mod roots;

#[cfg(feature = "curve")]
#[cfg_attr(docsrs, doc(cfg(feature = "curve")))]
pub mod curve;
pub mod error;
pub mod gs;
#[cfg(feature = "internals")]
#[cfg_attr(docsrs, doc(cfg(feature = "internals")))]
pub mod internals;
pub mod interpolation;
pub mod kv;
pub mod list;
pub mod params;
