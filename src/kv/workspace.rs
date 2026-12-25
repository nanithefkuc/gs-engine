//! Caller-owned reusable workspace for soft-decision Kötter–Vardy decoding.

use alloc::vec::Vec;

use fgf::FieldBuffer;
use poly_ring::poly::Polynomial;

use crate::domain::GeometryScratch;
use crate::error::Error;
use crate::evaluate::EvalScratch;
use crate::interpolation::MultiplicityMatrix;
use crate::interpolation::koetter::KoetterScratch;
use crate::interpolation::module::ModuleScratch;
use crate::interpolation::reencode::KvReencodeScratch;
use crate::kv::assignment::AssignmentScratch;
use crate::list::Metrics;
use crate::roots::RootScratch;

/// Reusable scratch storage for [`crate::kv::Decoder`] calls.
#[derive(Debug)]
pub struct Workspace<F: FieldBuffer> {
    pub(crate) geometry: GeometryScratch<F>,
    pub(crate) assignment: AssignmentScratch<F>,
    pub(crate) koetter: KoetterScratch<F>,
    pub(crate) module: ModuleScratch<F>,
    pub(crate) reencode: KvReencodeScratch<F>,
    pub(crate) roots: RootScratch<F>,
    pub(crate) eval: EvalScratch<F>,
    pub(crate) assigned: MultiplicityMatrix<F>,
    pub(crate) row_bank: Vec<Polynomial<F>>,
    pub(crate) shifted_roots: Vec<Polynomial<F>>,
    pub(crate) shift_poly: Polynomial<F>,
    pub(crate) scored_indices: Vec<usize>,
    pub(crate) scored_metrics: Vec<Metrics>,
}

impl<F: FieldBuffer> Workspace<F> {
    pub(crate) fn with_matrix(assigned: MultiplicityMatrix<F>) -> Self {
        Self {
            geometry: GeometryScratch::new(),
            assignment: AssignmentScratch::new(),
            koetter: KoetterScratch::new(),
            module: ModuleScratch::new(),
            reencode: KvReencodeScratch::new(),
            roots: RootScratch::new(),
            eval: EvalScratch::new(),
            assigned,
            row_bank: Vec::new(),
            shifted_roots: Vec::new(),
            shift_poly: Polynomial::zero(),
            scored_indices: Vec::new(),
            scored_metrics: Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn new() -> Result<Self, Error> {
        Ok(Self::with_matrix(MultiplicityMatrix::with_capacity(0, 0)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::FiniteField;

    #[test]
    fn empty_workspace_constructs() {
        assert!(Workspace::<FiniteField<7, 1>>::new().is_ok());
    }
}
