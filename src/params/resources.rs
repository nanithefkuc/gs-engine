//! Checked resource estimates for interpolation and decoding plans.

use crate::error::Error;
use crate::geometry::{checked_add, checked_bytes, checked_mul};
use crate::params::bounds::InterpolationBounds;

/// Exact structural and byte-budget estimates for a prepared decoder or interpolation request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resources {
    constraints: usize,
    monomials: usize,
    coefficient_bytes: usize,
    scratch_bytes: usize,
    max_candidates: usize,
}

impl Resources {
    #[allow(dead_code)]
    pub(crate) fn compute(
        constraints: usize,
        bounds: InterpolationBounds,
        element_bytes: usize,
        code_length: usize,
    ) -> Result<Self, Error> {
        let monomials = bounds.monomials();
        let coefficient_bytes = checked_bytes(monomials, element_bytes, "coefficient_bytes")?;

        let rows = checked_add(bounds.y_degree(), 1, "scratch_bytes")?;
        let rows_sq = checked_mul(rows, rows, "scratch_bytes")?;
        let basis_elements = checked_mul(rows, monomials, "scratch_bytes")?.max(rows_sq);
        let basis_bytes = checked_bytes(basis_elements, element_bytes, "scratch_bytes")?;
        let domain_bytes = checked_bytes(code_length, element_bytes, "scratch_bytes")?;
        let scratch_bytes = checked_add(basis_bytes, domain_bytes, "scratch_bytes")?;

        Ok(Self {
            constraints,
            monomials,
            coefficient_bytes,
            scratch_bytes,
            max_candidates: bounds.y_degree(),
        })
    }

    /// Number of imposed linear Hasse constraints `C`.
    #[must_use]
    pub const fn constraints(&self) -> usize {
        self.constraints
    }

    /// Monomial count `A(D, l)` of the candidate space.
    #[must_use]
    pub const fn monomials(&self) -> usize {
        self.monomials
    }

    /// Upper-bound byte size of the output bivariate polynomial representation.
    #[must_use]
    pub const fn coefficient_bytes(&self) -> usize {
        self.coefficient_bytes
    }

    /// Upper-bound workspace byte size required to execute the plan.
    #[must_use]
    pub const fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    /// Upper bound on distinct list candidates (`y_degree`).
    #[must_use]
    pub const fn max_candidates(&self) -> usize {
        self.max_candidates
    }
}

#[cfg(test)]
mod tests {
    use super::Resources;
    use crate::error::Error;
    use crate::params::bounds::InterpolationBounds;

    #[test]
    fn computes_exact_structural_and_byte_estimates() {
        let bounds = InterpolationBounds::new(4, 3, 17);
        assert_eq!(bounds.monomials(), 48);

        let res = Resources::compute(45, bounds, 2, 15).unwrap();
        assert_eq!(res.constraints(), 45);
        assert_eq!(res.monomials(), 48);
        assert_eq!(res.coefficient_bytes(), 96);
        // rows = 4, basis_elements = max(4 * 48, 16) = 192, + 15 = 207 elements * 2 bytes.
        assert_eq!(res.scratch_bytes(), 414);
        assert_eq!(res.max_candidates(), 3);
    }

    #[test]
    fn scratch_handles_tall_y_degree_and_zero_weight_monotonically() {
        let low = Resources::compute(10, InterpolationBounds::new(3, 5, 6), 1, 8).unwrap();
        let high = Resources::compute(10, InterpolationBounds::new(3, 6, 6), 1, 8).unwrap();
        assert!(high.scratch_bytes() >= low.scratch_bytes());

        let zero_d = Resources::compute(0, InterpolationBounds::new(3, 4, 0), 2, 0).unwrap();
        assert_eq!(zero_d.coefficient_bytes(), 2);
        // rows = 5, rows_sq = 25 > 5 * 1.
        assert_eq!(zero_d.scratch_bytes(), 50);
    }

    #[test]
    fn compute_reports_geometry_overflow_for_huge_estimates() {
        let huge_rows = InterpolationBounds::new(1, (1usize << 32) - 1, 0);
        assert_eq!(
            Resources::compute(1, huge_rows, 1, 1),
            Err(Error::GeometryOverflow {
                resource: "scratch_bytes",
            })
        );

        let huge_coeffs = InterpolationBounds::new(0, usize::MAX / 2, 0);
        assert_eq!(
            Resources::compute(1, huge_coeffs, 2, 1),
            Err(Error::GeometryOverflow {
                resource: "coefficient_bytes",
            })
        );
    }
}
