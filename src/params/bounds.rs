//! Interpolation weighted-degree and `Y`-degree bounds.

use crate::error::Error;

/// Weighted-degree and `Y`-degree box defining a bivariate interpolation monomial space
/// `N_{w}(D, l) = { X^i Y^j : 0 <= j <= l, i + w*j <= D }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterpolationBounds {
    y_weight: usize,
    y_degree: usize,
    weighted_degree: usize,
    monomials: usize,
}

impl InterpolationBounds {
    /// Construct bounds directly from `y_weight = k - 1`, `y_degree`, and `weighted_degree`.
    ///
    /// # Panics
    ///
    /// Panics if computing the monomial space cardinality overflows `usize`.
    #[track_caller]
    #[must_use]
    pub fn new(y_weight: usize, y_degree: usize, weighted_degree: usize) -> Self {
        Self::try_new(y_weight, y_degree, weighted_degree)
            .expect("InterpolationBounds::new: monomial count overflows usize")
    }

    pub(crate) fn try_new(
        y_weight: usize,
        y_degree: usize,
        weighted_degree: usize,
    ) -> Result<Self, Error> {
        let monomials = compute_monomials(y_weight, y_degree, weighted_degree)?;
        Ok(Self {
            y_weight,
            y_degree,
            weighted_degree,
            monomials,
        })
    }

    /// Construct minimal bounds admitting at least `constraints + 1` monomials within `max_y_degree`.
    ///
    /// Selects the minimal `weighted_degree` such that `A(weighted_degree, max_y_degree) > constraints`,
    /// and then the minimal `y_degree <= max_y_degree` such that `A(weighted_degree, y_degree) > constraints`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] if `constraints + 1` or the resulting monomial count overflows `usize`.
    pub fn for_cost(
        y_weight: usize,
        constraints: usize,
        max_y_degree: usize,
    ) -> Result<Self, Error> {
        let target = (constraints as u128) + 1;
        if usize::try_from(target).is_err() {
            return Err(Error::GeometryOverflow {
                resource: "interpolation monomials",
            });
        }

        // Since A(D, max_y_degree) >= A(D, 0) = D + 1, D = constraints always admits > constraints.
        let mut lo = 0usize;
        let mut hi = constraints;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let fits = monomials_u128(y_weight, max_y_degree, mid)
                .is_none_or(|count| count > constraints as u128);
            if fits {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let weighted_degree = lo;

        // Minimize y_degree in 0..=max_y_degree at the chosen weighted_degree.
        let mut l_lo = 0usize;
        let mut l_hi = max_y_degree;
        while l_lo < l_hi {
            let mid = l_lo + (l_hi - l_lo) / 2;
            let fits = monomials_u128(y_weight, mid, weighted_degree)
                .is_none_or(|count| count > constraints as u128);
            if fits {
                l_hi = mid;
            } else {
                l_lo = mid + 1;
            }
        }
        let y_degree = l_lo;

        Self::try_new(y_weight, y_degree, weighted_degree)
    }

    /// Column shift / `Y` degree weight `w = k - 1`.
    #[must_use]
    pub const fn y_weight(&self) -> usize {
        self.y_weight
    }

    /// Maximum allowed `Y`-degree `l`.
    #[must_use]
    pub const fn y_degree(&self) -> usize {
        self.y_degree
    }

    /// Maximum allowed `(1, y_weight)`-weighted total degree `D`.
    #[must_use]
    pub const fn weighted_degree(&self) -> usize {
        self.weighted_degree
    }

    /// Exact count `A(D, l)` of monomials with `(1, y_weight)`-degree at most `D` and `Y`-degree at most `l`.
    #[must_use]
    pub const fn monomials(&self) -> usize {
        self.monomials
    }
}

pub(crate) fn monomials_u128(
    y_weight: usize,
    y_degree: usize,
    weighted_degree: usize,
) -> Option<u128> {
    let h = if let Some(quotient) = weighted_degree.checked_div(y_weight) {
        y_degree.min(quotient)
    } else {
        y_degree
    };
    let h128 = h as u128;
    let d128 = weighted_degree as u128;
    let w128 = y_weight as u128;
    let base = h128.checked_add(1)?.checked_mul(d128.checked_add(1)?)?;
    let tri = if h128.is_multiple_of(2) {
        (h128 / 2).checked_mul(h128 + 1)?
    } else {
        h128.checked_mul(h128.div_ceil(2))?
    };
    let penalty = w128.checked_mul(tri)?;
    Some(base - penalty)
}

pub(crate) fn compute_monomials(
    y_weight: usize,
    y_degree: usize,
    weighted_degree: usize,
) -> Result<usize, Error> {
    let count =
        monomials_u128(y_weight, y_degree, weighted_degree).ok_or(Error::GeometryOverflow {
            resource: "interpolation monomials",
        })?;
    usize::try_from(count).map_err(|_| Error::GeometryOverflow {
        resource: "interpolation monomials",
    })
}

#[cfg(test)]
mod tests {
    use super::{InterpolationBounds, compute_monomials};
    use crate::error::Error;

    #[test]
    fn closed_form_matches_direct_enumeration() {
        for weighted_degree in 0usize..=12 {
            for y_degree in 0..=6 {
                for y_weight in 0..=5 {
                    let direct: usize = (0..=y_degree)
                        .map(|y| {
                            let yw = y * y_weight;
                            usize::from(yw <= weighted_degree)
                                * (weighted_degree.saturating_sub(yw) + 1)
                        })
                        .sum();
                    assert_eq!(
                        compute_monomials(y_weight, y_degree, weighted_degree),
                        Ok(direct)
                    );
                }
            }
        }
    }

    #[test]
    fn monomials_handles_large_intermediate_base_without_false_overflow() {
        if usize::BITS == 64 {
            let half = 1usize << 32;
            let expected = (half as u128 + 1) * (half as u128 + 2) / 2;
            assert_eq!(
                compute_monomials(1, half, half),
                Ok(usize::try_from(expected).unwrap())
            );
        }
        assert_eq!(
            compute_monomials(0, usize::MAX, 1),
            Err(Error::GeometryOverflow {
                resource: "interpolation monomials",
            })
        );
        assert_eq!(
            compute_monomials(1, usize::MAX, usize::MAX),
            Err(Error::GeometryOverflow {
                resource: "interpolation monomials",
            })
        );
    }

    #[test]
    fn for_cost_finds_minimal_weighted_degree_then_minimal_y_degree() {
        let zero = InterpolationBounds::for_cost(3, 0, 5).unwrap();
        assert_eq!(zero.weighted_degree(), 0);
        assert_eq!(zero.y_degree(), 0);
        assert_eq!(zero.monomials(), 1);

        // w = 3, C = 45, max_y_degree = 16 -> D = 15 (16+13+10+7=46 > 45) with l = 3.
        let gs = InterpolationBounds::for_cost(3, 45, 16).unwrap();
        assert_eq!(gs.weighted_degree(), 15);
        assert_eq!(gs.y_degree(), 3);
        assert_eq!(gs.monomials(), 46);

        // Capped y_degree = 2 forces larger D = 18 (19+16+13=48 > 45).
        let capped = InterpolationBounds::for_cost(3, 45, 2).unwrap();
        assert_eq!(capped.weighted_degree(), 18);
        assert_eq!(capped.y_degree(), 2);
        assert_eq!(capped.monomials(), 48);

        // Zero weight k=1 case: C = 10, max_y_degree = 3 -> D = 2, l = 3 (4 * 3 = 12 > 10).
        let w0 = InterpolationBounds::for_cost(0, 10, 3).unwrap();
        assert_eq!(w0.weighted_degree(), 2);
        assert_eq!(w0.y_degree(), 3);
        assert_eq!(w0.monomials(), 12);

        // Tight max_y_degree = 0 requires D = constraints.
        let deg0 = InterpolationBounds::for_cost(4, 10, 0).unwrap();
        assert_eq!(deg0.weighted_degree(), 10);
        assert_eq!(deg0.y_degree(), 0);
        assert_eq!(deg0.monomials(), 11);
    }

    #[test]
    fn for_cost_reports_overflow_on_unreachable_constraints() {
        assert_eq!(
            InterpolationBounds::for_cost(0, usize::MAX, 0),
            Err(Error::GeometryOverflow {
                resource: "interpolation monomials",
            })
        );
        assert_eq!(
            InterpolationBounds::for_cost(0, usize::MAX - 1, 10),
            Err(Error::GeometryOverflow {
                resource: "interpolation monomials",
            })
        );
        let max_exact = InterpolationBounds::for_cost(0, usize::MAX - 1, usize::MAX).unwrap();
        assert_eq!(max_exact.monomials(), usize::MAX);
    }

    #[test]
    fn for_cost_is_exact_and_minimal_across_grid() {
        for y_weight in 0..=4 {
            for max_y_degree in 0..=5 {
                for constraints in 0..=25 {
                    let bounds =
                        InterpolationBounds::for_cost(y_weight, constraints, max_y_degree).unwrap();
                    assert_eq!(bounds.y_weight(), y_weight);
                    assert!(bounds.y_degree() <= max_y_degree);
                    assert!(bounds.monomials() > constraints);
                    if let Some(prev_d) = bounds.weighted_degree().checked_sub(1) {
                        assert!(
                            compute_monomials(y_weight, max_y_degree, prev_d).unwrap()
                                <= constraints
                        );
                    }
                    if let Some(prev_l) = bounds.y_degree().checked_sub(1) {
                        assert!(
                            compute_monomials(y_weight, prev_l, bounds.weighted_degree()).unwrap()
                                <= constraints
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "monomial count overflows usize")]
    fn new_panics_on_monomial_overflow() {
        let _ = InterpolationBounds::new(0, usize::MAX, 1);
    }
}
