use alloc::vec::Vec;

use butterfly_fft::basis::conversion_scratch_elements;
use butterfly_fft::kernel::ButterflyKernels;

use crate::geometry::checked_product;
use crate::interpolation::{ModuleScratch, ReencodeScratch};
use crate::{ConfigError, KoetterScratch};
use poly_ring::{AlekhnovichScratch, BivariatePolynomial, Polynomial};

/// Caller-owned reusable workspaces used by end-to-end decoding.
pub struct DecodeScratch<F: ButterflyKernels> {
    pub(crate) interpolation: KoetterScratch<F>,
    pub(crate) module: ModuleScratch<F>,
    pub(crate) interpolation_output: BivariatePolynomial<F>,
    pub(crate) roots: AlekhnovichScratch<F>,
    pub(crate) root_candidates: Vec<Polynomial<F>>,
    pub(crate) packed_evaluations: Vec<u8>,
    pub(crate) conversion: Vec<u8>,
    pub(crate) distances: Vec<usize>,
    pub(crate) reencode: ReencodeScratch<F>,
}

impl<F: ButterflyKernels> DecodeScratch<F> {
    /// Construct empty reusable decode scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            interpolation: KoetterScratch::new(),
            module: ModuleScratch::new(),
            interpolation_output: BivariatePolynomial::zero(),
            roots: AlekhnovichScratch::new(),
            root_candidates: Vec::new(),
            packed_evaluations: Vec::new(),
            conversion: Vec::new(),
            distances: Vec::new(),
            reencode: ReencodeScratch::new(),
        }
    }

    /// Retained byte capacity for batched candidate evaluations.
    #[must_use]
    pub fn evaluation_capacity_bytes(&self) -> usize {
        self.packed_evaluations.capacity()
    }

    /// Retained byte capacity for monomial-to-novel conversion scratch.
    #[must_use]
    pub fn conversion_capacity_bytes(&self) -> usize {
        self.conversion.capacity()
    }

    /// Retained candidate-list capacity for extracted roots.
    #[cfg(feature = "internals")]
    #[must_use]
    pub fn root_candidate_capacity(&self) -> usize {
        self.root_candidates.capacity()
    }

    /// Retained divide-and-conquer and Roth–Ruckenstein extraction capacity.
    #[cfg(feature = "internals")]
    #[must_use]
    pub fn root_extraction_capacity(&self) -> usize {
        self.roots.capacity()
    }

    /// Retained module-interpolation basis and `R`-power capacity.
    #[cfg(feature = "internals")]
    #[must_use]
    pub fn module_capacity(&self) -> usize {
        self.module.capacity()
    }

    /// Retained factor-reduced re-encoding basis and power capacity.
    #[cfg(feature = "internals")]
    #[must_use]
    pub fn reencode_capacity(&self) -> usize {
        self.reencode.capacity()
    }

    pub(crate) fn reserve_evaluation(
        &mut self,
        point_count: usize,
        candidate_count: usize,
    ) -> Result<(), ConfigError> {
        let row_bytes = checked_product(
            "planned candidate evaluation row bytes",
            candidate_count,
            F::BYTES,
        )?;
        let evaluation_bytes =
            checked_product("planned candidate evaluation bytes", point_count, row_bytes)?;
        let conversion_bytes = checked_product(
            "planned candidate conversion bytes",
            conversion_scratch_elements(point_count),
            row_bytes,
        )?;
        reserve_zeroed(
            &mut self.packed_evaluations,
            evaluation_bytes,
            "planned candidate evaluations",
        )?;
        reserve_zeroed(
            &mut self.conversion,
            conversion_bytes,
            "planned candidate conversion scratch",
        )?;
        reserve_zeroed(
            &mut self.distances,
            candidate_count,
            "planned candidate distances",
        )
    }
}

fn reserve_zeroed<T: Default + Clone>(
    values: &mut Vec<T>,
    required: usize,
    context: &'static str,
) -> Result<(), ConfigError> {
    if required > values.len() {
        values
            .try_reserve_exact(required - values.len())
            .map_err(|_| ConfigError::AllocationFailed {
                context,
                elements: required,
                element_size: core::mem::size_of::<T>(),
            })?;
        values.resize(required, T::default());
    }
    Ok(())
}
impl<F: ButterflyKernels> Default for DecodeScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;
    use fgf::field::Field;
    use fgf::{Gf8B, Gf16};

    use super::reserve_zeroed;
    use crate::ConfigError;

    #[test]
    fn reserve_evaluation_rejects_geometric_overflow() {
        let mut scratch = super::DecodeScratch::<Gf8B>::new();
        // A candidate row that overflows the address space fails before any
        // reservation runs.
        assert!(matches!(
            scratch.reserve_evaluation(usize::MAX, usize::MAX),
            Err(ConfigError::GeometryOverflow { .. })
        ));
        // A two-byte element width overflows the row product one step
        // earlier, at the row-bytes product itself.
        let mut wide = super::DecodeScratch::<Gf16>::new();
        assert!(matches!(
            wide.reserve_evaluation(1, usize::MAX),
            Err(ConfigError::GeometryOverflow { .. })
        ));
        // Zero geometry succeeds without retaining storage.
        scratch.reserve_evaluation(0, 0).unwrap();
        assert_eq!(scratch.evaluation_capacity_bytes(), 0);
        // A small geometry reserves zeroed storage for both buffers.
        scratch.reserve_evaluation(8, 2).unwrap();
        assert!(scratch.evaluation_capacity_bytes() >= 8 * 2 * Gf8B::BYTES);
        assert!(scratch.conversion_capacity_bytes() > 0);
    }

    #[test]
    fn reserve_zeroed_reports_unreservable_requests() {
        let mut values: Vec<u8> = Vec::new();
        assert!(matches!(
            reserve_zeroed(&mut values, usize::MAX, "test buffer"),
            Err(ConfigError::AllocationFailed { .. })
        ));
        reserve_zeroed(&mut values, 4, "test buffer").unwrap();
        assert_eq!(values, alloc::vec![0; 4]);
        // Re-reserving within capacity keeps the existing storage.
        reserve_zeroed(&mut values, 2, "test buffer").unwrap();
        assert_eq!(values.len(), 4);
    }
}
