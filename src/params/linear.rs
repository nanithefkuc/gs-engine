//! Parameter and resource ceilings for Guruswami–Wang linear-algebraic list decoding.

use alloc::vec::Vec;

use crate::error::Error;
use crate::geometry::{checked_add, checked_mul};

/// Resource limits bounding subspace dimension, candidate enumeration, and solver workspace.
#[allow(clippy::struct_field_names)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearLimits {
    max_subspace_dimension: usize,
    max_candidates: usize,
    max_workspace_bytes: usize,
}

impl LinearLimits {
    /// Construct resource ceilings for linear-algebraic interpolation and decoding.
    #[must_use]
    pub const fn new(
        max_subspace_dimension: usize,
        max_candidates: usize,
        max_workspace_bytes: usize,
    ) -> Self {
        Self {
            max_subspace_dimension,
            max_candidates,
            max_workspace_bytes,
        }
    }

    /// Maximum allowed affine solution-space dimension `d` before refusing with [`Error::ResourceLimit`].
    #[must_use]
    pub const fn max_subspace_dimension(&self) -> usize {
        self.max_subspace_dimension
    }

    /// Maximum affine-subspace size `q^d` enumerated automatically into [`crate::list::CandidateList`].
    ///
    /// When `q^d > max_candidates`, decoders report [`crate::list::EnumerationStatus::SubspaceOnly`]
    /// while returning the full exact affine subspace.
    #[must_use]
    pub const fn max_candidates(&self) -> usize {
        self.max_candidates
    }

    /// Maximum byte budget for linear-algebraic interpolation and dense solver buffers.
    #[must_use]
    pub const fn max_workspace_bytes(&self) -> usize {
        self.max_workspace_bytes
    }
}

/// Validated parameters for Guruswami–Wang linear-algebraic list decoding.
///
/// Covers both Folded Reed–Solomon codes (uniform shifts `(0, k - 1, ..., k - 1)`)
/// and Univariate Multiplicity codes (sharper Hasse shifts `(0, k - 1, k - 2, ..., k - s)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearParams {
    code_length: usize,
    block_size: usize,
    dimension: usize,
    order: usize,
    radius: usize,
    degree_bound: usize,
    hasse_shifts: bool,
}

impl LinearParams {
    /// Build minimal-degree parameters for Folded Reed–Solomon decoding at explicit `order`.
    ///
    /// Uses shifts `(0, k - 1, ..., k - 1)` over `s + 1` columns.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`], [`Error::GeometryOverflow`], or [`Error::InsufficientAgreement`].
    ///
    /// # Panics
    ///
    /// Panics if `n == 0`, `folding == 0`, `k == 0`, or `k > n * folding`.
    #[track_caller]
    pub fn folded_rs(
        n: usize,
        folding: usize,
        k: usize,
        order: usize,
        radius: usize,
        _limits: LinearLimits,
    ) -> Result<Self, Error> {
        Self::build_minimal(
            n,
            folding,
            k,
            order,
            radius,
            false,
            "LinearParams::folded_rs",
        )
    }

    /// Build Folded Reed–Solomon parameters with an explicit shifted-degree bound `degree_bound`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`], [`Error::GeometryOverflow`],
    /// [`Error::InsufficientInterpolationSpace`], or [`Error::InsufficientAgreement`].
    ///
    /// # Panics
    ///
    /// Panics if `n == 0`, `folding == 0`, `k == 0`, or `k > n * folding`.
    #[track_caller]
    pub fn folded_rs_with_degree(
        n: usize,
        folding: usize,
        k: usize,
        order: usize,
        radius: usize,
        degree_bound: usize,
        _limits: LinearLimits,
    ) -> Result<Self, Error> {
        Self::build_explicit(
            n,
            folding,
            k,
            order,
            radius,
            degree_bound,
            false,
            "LinearParams::folded_rs_with_degree",
        )
    }

    /// Build minimal-degree parameters for Univariate Multiplicity decoding at explicit `order`.
    ///
    /// Uses sharper Hasse shifts `(0, k - 1, k - 2, ..., k - s)` (clamped at `0` if `s > k`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`], [`Error::GeometryOverflow`], or [`Error::InsufficientAgreement`].
    ///
    /// # Panics
    ///
    /// Panics if `n == 0`, `multiplicity == 0`, `k == 0`, or `k > n * multiplicity`.
    #[track_caller]
    pub fn multiplicity(
        n: usize,
        multiplicity: usize,
        k: usize,
        order: usize,
        radius: usize,
        _limits: LinearLimits,
    ) -> Result<Self, Error> {
        Self::build_minimal(
            n,
            multiplicity,
            k,
            order,
            radius,
            true,
            "LinearParams::multiplicity",
        )
    }

    /// Build Univariate Multiplicity parameters with an explicit shifted-degree bound `degree_bound`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`], [`Error::GeometryOverflow`],
    /// [`Error::InsufficientInterpolationSpace`], or [`Error::InsufficientAgreement`].
    ///
    /// # Panics
    ///
    /// Panics if `n == 0`, `multiplicity == 0`, `k == 0`, or `k > n * multiplicity`.
    #[track_caller]
    pub fn multiplicity_with_degree(
        n: usize,
        multiplicity: usize,
        k: usize,
        order: usize,
        radius: usize,
        degree_bound: usize,
        _limits: LinearLimits,
    ) -> Result<Self, Error> {
        Self::build_explicit(
            n,
            multiplicity,
            k,
            order,
            radius,
            degree_bound,
            true,
            "LinearParams::multiplicity_with_degree",
        )
    }

    /// Search for the smallest feasible order `s in 1..=folding` achieving `radius` for Folded RS.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoFeasibleParameters`] or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `n == 0`, `folding == 0`, `k == 0`, or `k > n * folding`.
    #[track_caller]
    pub fn search_folded_rs(
        n: usize,
        folding: usize,
        k: usize,
        radius: usize,
        limits: LinearLimits,
    ) -> Result<Self, Error> {
        Self::search_impl(
            n,
            folding,
            k,
            radius,
            false,
            limits,
            "LinearParams::search_folded_rs",
        )
    }

    /// Search for the smallest feasible order `s in 1..=multiplicity` achieving `radius` for Multiplicity codes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoFeasibleParameters`] or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `n == 0`, `multiplicity == 0`, `k == 0`, or `k > n * multiplicity`.
    #[track_caller]
    pub fn search_multiplicity(
        n: usize,
        multiplicity: usize,
        k: usize,
        radius: usize,
        limits: LinearLimits,
    ) -> Result<Self, Error> {
        Self::search_impl(
            n,
            multiplicity,
            k,
            radius,
            true,
            limits,
            "LinearParams::search_multiplicity",
        )
    }

    fn build_minimal(
        n: usize,
        block_size: usize,
        k: usize,
        order: usize,
        radius: usize,
        hasse_shifts: bool,
        op: &'static str,
    ) -> Result<Self, Error> {
        validate_linear_shape(n, block_size, k, op);
        validate_order(order, block_size)?;
        let windows = block_size - order + 1;
        let constraints = checked_mul(n, windows, "linear constraints")?;
        let degree_bound = minimal_degree_bound(k, order, constraints, hasse_shifts)?;
        let agree = n.saturating_sub(radius);
        let score = checked_mul(windows, agree, "linear agreement score")?;
        if degree_bound >= score {
            return Err(Error::InsufficientAgreement {
                weighted_degree: degree_bound,
                agreement_score: score,
            });
        }
        Ok(Self {
            code_length: n,
            block_size,
            dimension: k,
            order,
            radius,
            degree_bound,
            hasse_shifts,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_explicit(
        n: usize,
        block_size: usize,
        k: usize,
        order: usize,
        radius: usize,
        degree_bound: usize,
        hasse_shifts: bool,
        op: &'static str,
    ) -> Result<Self, Error> {
        validate_linear_shape(n, block_size, k, op);
        validate_order(order, block_size)?;
        let windows = block_size - order + 1;
        let constraints = checked_mul(n, windows, "linear constraints")?;
        let monomials = row_monomials(degree_bound, k, order, hasse_shifts)?;
        if monomials <= constraints {
            return Err(Error::InsufficientInterpolationSpace {
                monomials,
                constraints,
            });
        }
        let agree = n.saturating_sub(radius);
        let score = checked_mul(windows, agree, "linear agreement score")?;
        if degree_bound >= score {
            return Err(Error::InsufficientAgreement {
                weighted_degree: degree_bound,
                agreement_score: score,
            });
        }
        Ok(Self {
            code_length: n,
            block_size,
            dimension: k,
            order,
            radius,
            degree_bound,
            hasse_shifts,
        })
    }

    fn search_impl(
        n: usize,
        block_size: usize,
        k: usize,
        radius: usize,
        hasse_shifts: bool,
        limits: LinearLimits,
        op: &'static str,
    ) -> Result<Self, Error> {
        validate_linear_shape(n, block_size, k, op);
        let mut best: Option<Self> = None;
        for order in 1..=block_size {
            if order.saturating_sub(1) > limits.max_subspace_dimension() {
                break;
            }
            match Self::build_minimal(n, block_size, k, order, radius, hasse_shifts, op) {
                Ok(params) => {
                    best = Some(params);
                    break;
                }
                Err(Error::InsufficientAgreement { .. }) => {}
                Err(err) => return Err(err),
            }
        }
        best.ok_or(Error::NoFeasibleParameters {
            active: n,
            dimension: k,
            radius,
        })
    }

    /// Number of blocks `N`.
    #[must_use]
    pub const fn code_length(&self) -> usize {
        self.code_length
    }

    /// Folding factor or jet multiplicity `m` per block.
    #[must_use]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    /// Total scalar coordinates `N * m`.
    #[must_use]
    pub const fn total_symbols(&self) -> usize {
        self.code_length * self.block_size
    }

    /// Message polynomial dimension `k`.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Linear interpolation order `s` (`1 <= s <= m`).
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Target block Hamming decoding radius `tau`.
    #[must_use]
    pub const fn radius(&self) -> usize {
        self.radius
    }

    /// Sliding windows or confluent Hasse constraints per block (`m - s + 1`).
    #[must_use]
    pub const fn windows_per_block(&self) -> usize {
        self.block_size - self.order + 1
    }

    /// Total imposed scalar constraints `N * (m - s + 1)`.
    #[must_use]
    pub const fn constraints(&self) -> usize {
        self.code_length * self.windows_per_block()
    }

    /// Admissible shifted-degree ceiling `D` (`D < (m - s + 1) * (N - radius)`).
    #[must_use]
    pub const fn degree_bound(&self) -> usize {
        self.degree_bound
    }

    /// Whether sharper Hasse shifts `(0, k - 1, k - 2, ..., k - s)` are used.
    #[must_use]
    pub const fn uses_hasse_shifts(&self) -> bool {
        self.hasse_shifts
    }

    /// Column shift assigned to coordinate `column` in `0..=order`.
    #[must_use]
    pub const fn shift_at(&self, column: usize) -> usize {
        if column == 0 {
            0
        } else if self.hasse_shifts {
            (self.dimension - 1).saturating_sub(column - 1)
        } else {
            self.dimension - 1
        }
    }

    /// Largest block Hamming radius certified by `(block_size, order, degree_bound, code_length)`.
    #[must_use]
    pub const fn guaranteed_radius(&self) -> usize {
        let windows = self.windows_per_block();
        let quotient = self.degree_bound / windows;
        self.code_length.saturating_sub(quotient + 1)
    }

    pub(crate) fn fill_shifts(&self, out: &mut Vec<usize>) -> Result<(), Error> {
        let cols = checked_add(self.order, 1, "linear module dimension")?;
        out.clear();
        if out.capacity() < cols {
            let bytes = checked_mul(cols, core::mem::size_of::<usize>(), "linear shift vector")?;
            out.try_reserve_exact(cols - out.capacity())
                .map_err(|_| Error::ReserveFailed { bytes })?;
        }
        for col in 0..cols {
            out.push(self.shift_at(col));
        }
        Ok(())
    }
}

#[track_caller]
fn validate_linear_shape(n: usize, block_size: usize, k: usize, op: &'static str) {
    assert!(n > 0, "{op}: code length n must be nonzero");
    assert!(block_size > 0, "{op}: block size m must be nonzero");
    let max_k = n.checked_mul(block_size);
    assert!(
        k > 0 && max_k.is_none_or(|cap| k <= cap),
        "{op}: dimension k={k} must be in 1..=n*m"
    );
}

fn validate_order(order: usize, block_size: usize) -> Result<(), Error> {
    if order == 0 || order > block_size {
        return Err(Error::InvalidOrder {
            reason: "interpolation order must satisfy 1 <= order <= block_size",
        });
    }
    Ok(())
}

/// Exact number of univariate monomials in `(B, A_0, ..., A_{s-1})` with shifted degree `<= degree_bound`.
pub(crate) fn row_monomials(
    degree_bound: usize,
    dimension: usize,
    order: usize,
    hasse_shifts: bool,
) -> Result<usize, Error> {
    let mut total = checked_add(degree_bound, 1, "linear monomials")?;
    for j in 0..order {
        let shift = if hasse_shifts {
            (dimension - 1).saturating_sub(j)
        } else {
            dimension - 1
        };
        if degree_bound >= shift {
            let count = checked_add(degree_bound - shift, 1, "linear monomials")?;
            total = checked_add(total, count, "linear monomials")?;
        }
    }
    Ok(total)
}

fn minimal_degree_bound(
    dimension: usize,
    order: usize,
    constraints: usize,
    hasse_shifts: bool,
) -> Result<usize, Error> {
    // At D = constraints, column 0 alone has constraints + 1 monomials.
    let mut lo = 0usize;
    let mut hi = constraints;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let fits = match row_monomials(mid, dimension, order, hasse_shifts) {
            Ok(count) => count > constraints,
            Err(Error::GeometryOverflow { .. }) => true,
            Err(err) => return Err(err),
        };
        if fits {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    // Confirm the selected degree does not overflow monomials (only possible if hi == usize::MAX).
    let _ = row_monomials(lo, dimension, order, hasse_shifts)?;
    Ok(lo)
}

#[cfg(test)]
mod tests {
    use super::{LinearLimits, LinearParams, row_monomials};
    use crate::error::Error;

    const GENEROUS: LinearLimits = LinearLimits::new(16, 1_000_000, usize::MAX);

    #[test]
    fn linear_limits_and_params_getters_work() {
        assert_eq!(GENEROUS.max_subspace_dimension(), 16);
        assert_eq!(GENEROUS.max_candidates(), 1_000_000);
        assert_eq!(GENEROUS.max_workspace_bytes(), usize::MAX);

        // N = 16, m = 4, k = 6, s = 3 -> w = 2, C = 32.
        // Hasse shifts: (0, 5, 4, 3). D = 10 -> 11 + 6 + 7 + 8 = 32; D = 11 -> 36 > 32.
        let mult = LinearParams::multiplicity(16, 4, 6, 3, 10, GENEROUS).unwrap();
        assert_eq!(mult.code_length(), 16);
        assert_eq!(mult.block_size(), 4);
        assert_eq!(mult.total_symbols(), 64);
        assert_eq!(mult.dimension(), 6);
        assert_eq!(mult.order(), 3);
        assert_eq!(mult.radius(), 10);
        assert_eq!(mult.windows_per_block(), 2);
        assert_eq!(mult.constraints(), 32);
        assert_eq!(mult.degree_bound(), 11);
        assert!(mult.uses_hasse_shifts());
        assert_eq!(mult.shift_at(0), 0);
        assert_eq!(mult.shift_at(1), 5);
        assert_eq!(mult.shift_at(2), 4);
        assert_eq!(mult.shift_at(3), 3);
        assert_eq!(mult.guaranteed_radius(), 10);

        // Folded RS uses uniform shifts (0, 5, 5, 5). D = 11 -> 12+7+7+7 = 33 > 32.
        let frs = LinearParams::folded_rs(16, 4, 6, 3, 10, GENEROUS).unwrap();
        assert!(!frs.uses_hasse_shifts());
        assert_eq!(frs.shift_at(1), 5);
        assert_eq!(frs.shift_at(2), 5);
        assert_eq!(frs.shift_at(3), 5);
        assert_eq!(frs.degree_bound(), 11);

        // Explicit degree bound allows the counterexample N=16, m=s=2, k=6, D=9.
        let explicit = LinearParams::multiplicity_with_degree(16, 2, 6, 2, 6, 9, GENEROUS).unwrap();
        assert_eq!(explicit.degree_bound(), 9);
        assert_eq!(row_monomials(9, 6, 2, true).unwrap(), 21);

        // Explicit too-small degree bound fails with InsufficientInterpolationSpace.
        assert!(matches!(
            LinearParams::multiplicity_with_degree(16, 2, 6, 2, 6, 7, GENEROUS),
            Err(Error::InsufficientInterpolationSpace {
                monomials: 15,
                constraints: 16,
            })
        ));
    }

    #[test]
    fn validates_order_agreement_and_search() {
        assert!(matches!(
            LinearParams::folded_rs(16, 4, 6, 0, 5, GENEROUS),
            Err(Error::InvalidOrder { .. })
        ));
        assert!(matches!(
            LinearParams::multiplicity(16, 4, 6, 5, 5, GENEROUS),
            Err(Error::InvalidOrder { .. })
        ));
        assert!(matches!(
            LinearParams::folded_rs(16, 4, 6, 3, 11, GENEROUS),
            Err(Error::InsufficientAgreement {
                weighted_degree: 11,
                agreement_score: 10,
            })
        ));
        let found = LinearParams::search_multiplicity(16, 4, 6, 10, GENEROUS).unwrap();
        assert!(found.guaranteed_radius() >= 10);
        let found_frs = LinearParams::search_folded_rs(16, 4, 6, 9, GENEROUS).unwrap();
        assert!(found_frs.guaranteed_radius() >= 9);
        assert_eq!(
            LinearParams::search_folded_rs(16, 4, 6, 15, GENEROUS),
            Err(Error::NoFeasibleParameters {
                active: 16,
                dimension: 6,
                radius: 15,
            })
        );
        // Tight max_subspace_dimension cuts off higher orders.
        let tight = LinearLimits::new(0, 1000, usize::MAX);
        assert_eq!(
            LinearParams::search_multiplicity(16, 4, 6, 10, tight),
            Err(Error::NoFeasibleParameters {
                active: 16,
                dimension: 6,
                radius: 10,
            })
        );
        // Monomial boundary when degree_bound < shift.
        assert_eq!(row_monomials(2, 6, 3, false).unwrap(), 3);
        assert_eq!(row_monomials(0, 1, 1, false).unwrap(), 2);
        let p_small = LinearParams::folded_rs(1, 1, 1, 1, 0, GENEROUS).unwrap();
        assert_eq!(p_small.degree_bound(), 0);
    }
}
