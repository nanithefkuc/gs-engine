//! Caller-owned reusable workspace for hard-decision GS decoding.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer};
use poly_ring::poly::Polynomial;

use crate::domain::GeometryScratch;
use crate::error::Error;
use crate::evaluate::EvalScratch;
use crate::interpolation::koetter::KoetterScratch;
use crate::interpolation::module::ModuleScratch;
use crate::interpolation::reencode::UniformReencodeScratch;
use crate::roots::RootScratch;

/// Reusable scratch storage for [`crate::gs::Decoder`] calls.
#[derive(Debug)]
pub struct Workspace<F: FieldBuffer> {
    pub(crate) geometry: GeometryScratch<F>,
    pub(crate) koetter: KoetterScratch<F>,
    pub(crate) module: ModuleScratch<F>,
    pub(crate) reencode: UniformReencodeScratch<F>,
    pub(crate) roots: RootScratch<F>,
    pub(crate) eval: EvalScratch<F>,
    pub(crate) row_bank: Vec<Polynomial<F>>,
    pub(crate) shifted_roots: Vec<Polynomial<F>>,
    pub(crate) shift_poly: Polynomial<F>,
    pub(crate) active_points: Vec<Elem<F>>,
    pub(crate) active_received: Vec<Elem<F>>,
    pub(crate) erased_mask: Vec<bool>,
    pub(crate) scored_indices: Vec<usize>,
    pub(crate) scored_distances: Vec<usize>,
}

impl<F: FieldBuffer> Workspace<F> {
    #[allow(clippy::unnecessary_wraps)]
    pub(crate) fn new() -> Result<Self, Error> {
        Ok(Self {
            geometry: GeometryScratch::new(),
            koetter: KoetterScratch::new(),
            module: ModuleScratch::new(),
            reencode: UniformReencodeScratch::new(),
            roots: RootScratch::new(),
            eval: EvalScratch::new(),
            row_bank: Vec::new(),
            shifted_roots: Vec::new(),
            shift_poly: Polynomial::zero(),
            active_points: Vec::new(),
            active_received: Vec::new(),
            erased_mask: Vec::new(),
            scored_indices: Vec::new(),
            scored_distances: Vec::new(),
        })
    }
}
