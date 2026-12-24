//! Checked parameter selection for multiplicity-weighted Hermite Guruswami–Sudan decoding.

use crate::error::Error;
use crate::geometry::{checked_mul, checked_triangular};
use crate::params::bounds::InterpolationBounds;
use crate::params::search::{
    Limits, finish_search_overflow, finish_search_result, search_candidate_key,
    search_positive_weight, search_weight_zero,
};

/// Validated multiplicity-weighted bivariate GS parameter tuple `(n, m, k, radius, w, l, D)`.
///
/// Represents interpolation in `<M, Y - R>^w` where `M(X) = prod_{i in A} (X - alpha_i)^m`
/// and `R(X)` is the Hermite interpolant of the active multiplicity-`m` blocks.
/// Each agreeing block contributes weight `m * w` toward the agreement score `m * w * (n - radius)`,
/// and the bivariate ideal imposes `m * n * w * (w + 1) / 2` linear constraints.
///
/// This parameter regime holds in every characteristic (including characteristic two).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HermiteParams {
    code_length: usize,
    block_multiplicity: usize,
    dimension: usize,
    radius: usize,
    weight: usize,
    y_degree: usize,
    weighted_degree: usize,
}

impl HermiteParams {
    /// Validate an explicit Hermite GS parameter tuple against geometry, space, agreement, and `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`],
    /// [`Error::InsufficientInterpolationSpace`], or [`Error::InsufficientAgreement`].
    ///
    /// # Panics
    ///
    /// Panics if `n == 0`, `block_multiplicity == 0`, `k == 0`, or `k > n * block_multiplicity`.
    #[allow(clippy::too_many_arguments)]
    #[track_caller]
    pub fn new(
        n: usize,
        block_multiplicity: usize,
        k: usize,
        radius: usize,
        weight: usize,
        y_degree: usize,
        weighted_degree: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        validate_hermite_shape(n, block_multiplicity, k, "HermiteParams::new");

        if weight > limits.max_multiplicity() {
            return Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: weight,
                limit: limits.max_multiplicity(),
            });
        }
        if y_degree > limits.max_y_degree() {
            return Err(Error::ResourceLimit {
                resource: "y_degree",
                required: y_degree,
                limit: limits.max_y_degree(),
            });
        }

        let total_symbols = checked_mul(n, block_multiplicity, "hermite total symbols")?;
        let w_tri = checked_triangular(weight, "hermite constraints")?;
        let constraints = checked_mul(total_symbols, w_tri, "hermite constraints")?;
        if constraints > limits.max_constraints() {
            return Err(Error::ResourceLimit {
                resource: "constraints",
                required: constraints,
                limit: limits.max_constraints(),
            });
        }

        let bounds = InterpolationBounds::try_new(k - 1, y_degree, weighted_degree)?;
        if bounds.monomials() <= constraints {
            return Err(Error::InsufficientInterpolationSpace {
                monomials: bounds.monomials(),
                constraints,
            });
        }

        let agree = n.saturating_sub(radius);
        let block_score = checked_mul(block_multiplicity, weight, "hermite agreement score")?;
        let score = checked_mul(block_score, agree, "hermite agreement score")?;
        if weighted_degree >= score {
            return Err(Error::InsufficientAgreement {
                weighted_degree,
                agreement_score: score,
            });
        }

        Ok(Self {
            code_length: n,
            block_multiplicity,
            dimension: k,
            radius,
            weight,
            y_degree,
            weighted_degree,
        })
    }

    /// Search for feasible Hermite GS parameters achieving at least `radius` block errors within `limits`.
    ///
    /// Uses exact integer Johnson feasibility checking: for `k > 1`, requires
    /// `block_multiplicity * (n - radius)^2 > n * (k - 1)` (no floating-point decisions).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoFeasibleParameters`], [`Error::ResourceLimit`], or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `n == 0`, `block_multiplicity == 0`, `k == 0`, or `k > n * block_multiplicity`.
    #[track_caller]
    pub fn search(
        n: usize,
        block_multiplicity: usize,
        k: usize,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        validate_hermite_shape(n, block_multiplicity, k, "HermiteParams::search");

        let Some(agree) = n.checked_sub(radius).filter(|&count| count > 0) else {
            return Err(Error::NoFeasibleParameters {
                active: n,
                dimension: k,
                radius,
            });
        };

        let y_weight = k - 1;
        if y_weight > 0 && !is_strictly_above_johnson(block_multiplicity, agree, n, y_weight) {
            return Err(Error::NoFeasibleParameters {
                active: n,
                dimension: k,
                radius,
            });
        }

        if limits.max_multiplicity() == 0 {
            return Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: 1,
                limit: 0,
            });
        }
        if limits.max_y_degree() == 0 {
            return Err(Error::ResourceLimit {
                resource: "y_degree",
                required: 1,
                limit: 0,
            });
        }

        search_hermite_tuple(n, block_multiplicity, k, radius, agree, y_weight, limits)
    }

    /// Number of evaluation blocks `n`.
    #[must_use]
    pub const fn code_length(&self) -> usize {
        self.code_length
    }

    /// Hasse jet multiplicity `m` stored at each evaluation block.
    #[must_use]
    pub const fn block_multiplicity(&self) -> usize {
        self.block_multiplicity
    }

    /// Total scalar jet coordinates `n * m`.
    #[must_use]
    pub const fn total_symbols(&self) -> usize {
        self.code_length * self.block_multiplicity
    }

    /// Message polynomial dimension `k` (`deg(f) < k`).
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Target block Hamming decoding radius `tau`.
    #[must_use]
    pub const fn radius(&self) -> usize {
        self.radius
    }

    /// Bivariate ideal multiplicity weight `w` in `<M, Y - R>^w`.
    #[must_use]
    pub const fn weight(&self) -> usize {
        self.weight
    }

    /// Bivariate `Y`-degree bound `l`.
    #[must_use]
    pub const fn y_degree(&self) -> usize {
        self.y_degree
    }

    /// `(1, k - 1)`-weighted total degree bound `D`.
    #[must_use]
    pub const fn weighted_degree(&self) -> usize {
        self.weighted_degree
    }

    /// Largest block decoding radius guaranteed by `(block_multiplicity, weight, weighted_degree, code_length)`.
    #[must_use]
    pub const fn guaranteed_radius(&self) -> usize {
        let Some(per_block) = self.block_multiplicity.checked_mul(self.weight) else {
            return 0;
        };
        if let Some(quotient) = self.weighted_degree.checked_div(per_block) {
            self.code_length.saturating_sub(quotient + 1)
        } else {
            0
        }
    }

    /// Corresponding [`InterpolationBounds`].
    #[must_use]
    pub fn bounds(&self) -> InterpolationBounds {
        InterpolationBounds::new(
            self.dimension.saturating_sub(1),
            self.y_degree,
            self.weighted_degree,
        )
    }
}

#[track_caller]
fn validate_hermite_shape(n: usize, block_multiplicity: usize, k: usize, op: &'static str) {
    assert!(n > 0, "{op}: code length n must be nonzero");
    assert!(
        block_multiplicity > 0,
        "{op}: block multiplicity m must be nonzero"
    );
    let max_k = n.checked_mul(block_multiplicity);
    assert!(
        k > 0 && max_k.is_none_or(|cap| k <= cap),
        "{op}: dimension k={k} must be in 1..=n*m"
    );
}

/// Exact integer test for `block_multiplicity * agree^2 > code_length * y_weight`.
fn is_strictly_above_johnson(
    block_multiplicity: usize,
    agree: usize,
    code_length: usize,
    y_weight: usize,
) -> bool {
    let mult = block_multiplicity as u128;
    let agr = agree as u128;
    let len = code_length as u128;
    let wt = y_weight as u128;

    let rhs = len.checked_mul(wt);
    let lhs = mult.checked_mul(agr).and_then(|ma| ma.checked_mul(agr));
    match (lhs, rhs) {
        (Some(lhs_val), Some(rhs_val)) => lhs_val > rhs_val,
        (Some(_), None) => false,
        (None, Some(_)) => true,
        (None, None) => {
            // Both exceed u128::MAX (only reachable on >64-bit usize); compare 256-bit products.
            let (ma_hi, ma_lo) = mul_u128_wide(mult, agr);
            let prod_l = mul_u128_wide(ma_lo, agr);
            let prod_l_hi = ma_hi.checked_mul(agr);
            let prod_r = mul_u128_wide(len, wt);
            match prod_l_hi {
                Some(hi_add) => match prod_l.0.checked_add(hi_add) {
                    Some(total_hi) => (total_hi, prod_l.1) > prod_r,
                    None => true,
                },
                None => true,
            }
        }
    }
}

/// Multiply two `u128` values into `(high, low)`.
const fn mul_u128_wide(x: u128, y: u128) -> (u128, u128) {
    const MASK: u128 = (1u128 << 64) - 1;
    let x_lo = x & MASK;
    let x_hi = x >> 64;
    let y_lo = y & MASK;
    let y_hi = y >> 64;

    let p0 = x_lo * y_lo;
    let p1 = x_lo * y_hi;
    let p2 = x_hi * y_lo;
    let p3 = x_hi * y_hi;

    let mid = (p0 >> 64) + (p1 & MASK) + (p2 & MASK);
    let lo = (p0 & MASK) | (mid << 64);
    let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);
    (hi, lo)
}

#[cfg(test)]
mod overflow_tests {
    use super::*;

    #[test]
    fn wide_johnson_check_and_guaranteed_radius_overflow_edges() {
        assert_eq!(mul_u128_wide(0, 0), (0, 0));
        assert_eq!(mul_u128_wide(u128::MAX, 2), (1, u128::MAX - 1));
        assert_eq!(mul_u128_wide(1_u128 << 64, 1_u128 << 64), (1, 0));
        // Both lhs and rhs exceed u128::MAX -> exercises 256-bit path.
        assert!(is_strictly_above_johnson(
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX
        ));
        assert!(!is_strictly_above_johnson(
            1,
            usize::MAX,
            usize::MAX,
            usize::MAX
        ));
        assert!(is_strictly_above_johnson(usize::MAX, usize::MAX, 1, 1));
        assert!(!is_strictly_above_johnson(1, 2, usize::MAX, usize::MAX));
        let overflow_p = HermiteParams {
            code_length: 10,
            block_multiplicity: usize::MAX,
            dimension: 1,
            radius: 0,
            weight: 2,
            y_degree: 1,
            weighted_degree: 1,
        };
        assert_eq!(overflow_p.guaranteed_radius(), 0);
        let zero_w = HermiteParams {
            code_length: 10,
            block_multiplicity: 1,
            dimension: 1,
            radius: 0,
            weight: 0,
            y_degree: 1,
            weighted_degree: 1,
        };
        assert_eq!(zero_w.guaranteed_radius(), 0);
    }
}

fn search_hermite_tuple(
    code_length: usize,
    block_multiplicity: usize,
    dimension: usize,
    radius: usize,
    agree: usize,
    y_weight: usize,
    limits: Limits,
) -> Result<HermiteParams, Error> {
    let Ok(total_symbols) = checked_mul(code_length, block_multiplicity, "hermite total symbols")
    else {
        return Err(Error::GeometryOverflow {
            resource: "hermite total symbols",
        });
    };

    let mut best: Option<(HermiteParams, [u128; 5])> = None;
    let mut first_limit: Option<(&'static str, usize, usize)> = None;
    let y_cap_bound = (limits.max_y_degree() as u128)
        .checked_add(1)
        .and_then(|lp1| lp1.checked_mul(agree as u128))
        .and_then(|prod| prod.checked_mul(2));

    for weight in 1..=limits.max_multiplicity() {
        let Ok(tri) = checked_triangular(weight, "hermite constraints") else {
            return finish_search_overflow(best, first_limit, "hermite constraints");
        };
        let Ok(constraints) = checked_mul(total_symbols, tri, "hermite constraints") else {
            return finish_search_overflow(best, first_limit, "hermite constraints");
        };
        if constraints > limits.max_constraints() {
            first_limit.get_or_insert(("constraints", constraints, limits.max_constraints()));
            break;
        }
        if let Some((_, best_key)) = best
            && (constraints as u128) * 2 > best_key[0]
        {
            break;
        }

        let Ok(block_score) = checked_mul(block_multiplicity, weight, "hermite agreement score")
        else {
            return finish_search_overflow(best, first_limit, "hermite agreement score");
        };
        let Ok(agree_score) = checked_mul(block_score, agree, "hermite agreement score") else {
            return finish_search_overflow(best, first_limit, "hermite agreement score");
        };
        let d_max = agree_score - 1;

        let candidate = if y_weight == 0 {
            match search_weight_zero(constraints, d_max, limits.max_y_degree(), &mut first_limit) {
                Ok(found) => found,
                Err(overflow) => return finish_search_overflow(best, first_limit, overflow),
            }
        } else {
            search_positive_weight(
                y_weight,
                constraints,
                d_max,
                limits.max_y_degree(),
                &mut first_limit,
            )
        };

        if let Some((y_deg, weighted_degree)) = candidate {
            if InterpolationBounds::try_new(y_weight, y_deg, weighted_degree).is_err() {
                return finish_search_overflow(best, first_limit, "interpolation monomials");
            }
            let key = search_candidate_key(constraints, weight, y_deg, weighted_degree);
            let params = HermiteParams {
                code_length,
                block_multiplicity,
                dimension,
                radius,
                weight,
                y_degree: y_deg,
                weighted_degree,
            };
            if best.is_none_or(|(_, current)| key < current) {
                best = Some((params, key));
            }
        }

        // A(d_max, max_y_degree) <= (max_y_degree + 1) * m * w * agree;
        // once 2 * (max_y_degree + 1) * agree <= n * (w + 1), no larger w fits.
        if let Some(lhs) = y_cap_bound
            && lhs <= (code_length as u128) * ((weight as u128) + 1)
        {
            if best.is_none() && first_limit.is_none() {
                first_limit = Some((
                    "y_degree",
                    limits.max_y_degree().saturating_add(1),
                    limits.max_y_degree(),
                ));
            }
            break;
        }
    }

    finish_search_result(best, first_limit, limits.max_multiplicity())
}

#[cfg(test)]
mod tests {
    use super::{HermiteParams, is_strictly_above_johnson};
    use crate::error::Error;
    use crate::params::{GsParams, Limits};

    const GENEROUS: Limits = Limits::new(64, 64, 1_000_000, usize::MAX, usize::MAX, 10_000, 256);

    #[test]
    fn multiplicity_one_matches_gs_params_exactly() {
        for (n, k, r) in [(15, 5, 6), (15, 5, 7), (16, 5, 6), (15, 1, 7), (15, 15, 0)] {
            let gs = GsParams::search(n, k, r, GENEROUS).unwrap();
            let hp = HermiteParams::search(n, 1, k, r, GENEROUS).unwrap();
            assert_eq!(hp.code_length(), gs.code_length());
            assert_eq!(hp.block_multiplicity(), 1);
            assert_eq!(hp.total_symbols(), n);
            assert_eq!(hp.dimension(), gs.dimension());
            assert_eq!(hp.radius(), gs.radius());
            assert_eq!(hp.weight(), gs.multiplicity());
            assert_eq!(hp.y_degree(), gs.y_degree());
            assert_eq!(hp.weighted_degree(), gs.weighted_degree());
            assert_eq!(hp.guaranteed_radius(), gs.guaranteed_radius());
            assert_eq!(hp.bounds(), gs.bounds());
        }
    }

    #[test]
    fn searches_beyond_unique_decoding_up_to_johnson_radius() {
        // N = 16, m = 2, k = 6: unique radius = floor((16 - 3)/2) = 6; Johnson allows agree = 7 -> radius = 9.
        let p9 = HermiteParams::search(16, 2, 6, 9, GENEROUS).unwrap();
        assert_eq!(p9.weight(), 3);
        assert_eq!(p9.y_degree(), 7);
        assert_eq!(p9.weighted_degree(), 41);
        assert!(p9.guaranteed_radius() >= 9);
        assert!(p9.bounds().monomials() > p9.total_symbols() * 6);

        // radius = 10 -> agree = 6, m * 36 = 72 <= 80 = 16 * 5 -> infeasible.
        assert_eq!(
            HermiteParams::search(16, 2, 6, 10, GENEROUS),
            Err(Error::NoFeasibleParameters {
                active: 16,
                dimension: 6,
                radius: 10,
            })
        );
        assert!(is_strictly_above_johnson(2, 7, 16, 5));
        assert!(!is_strictly_above_johnson(2, 6, 16, 5));

        // Explicit new validates exact limits and agreement boundaries.
        let explicit = HermiteParams::new(16, 2, 6, 9, 3, 7, 41, GENEROUS).unwrap();
        assert_eq!(explicit, p9);
        assert!(matches!(
            HermiteParams::new(16, 2, 6, 9, 3, 7, 42, GENEROUS),
            Err(Error::InsufficientAgreement {
                weighted_degree: 42,
                agreement_score: 42,
            })
        ));
        assert!(matches!(
            HermiteParams::new(16, 2, 6, 9, 3, 6, 41, GENEROUS),
            Err(Error::InsufficientInterpolationSpace { .. })
        ));
        assert_eq!(
            HermiteParams::new(16, 2, 6, 9, 3, 7, 41, Limits::new(2, 7, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: 3,
                limit: 2,
            })
        );
        assert_eq!(
            HermiteParams::new(16, 2, 6, 9, 3, 7, 41, Limits::new(3, 6, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "y_degree",
                required: 7,
                limit: 6,
            })
        );
        assert_eq!(
            HermiteParams::new(16, 2, 6, 9, 3, 7, 41, Limits::new(3, 7, 191, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "constraints",
                required: 192,
                limit: 191,
            })
        );
        // k = 1 extreme case.
        let k1 = HermiteParams::search(12, 3, 1, 11, GENEROUS).unwrap();
        assert!(k1.guaranteed_radius() >= 11);
    }

    #[test]
    fn handles_limit_and_overflow_errors() {
        assert_eq!(
            HermiteParams::search(16, 2, 6, 16, GENEROUS),
            Err(Error::NoFeasibleParameters {
                active: 16,
                dimension: 6,
                radius: 16,
            })
        );
        assert_eq!(
            HermiteParams::search(16, 2, 6, 9, Limits::new(0, 8, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: 1,
                limit: 0,
            })
        );
        assert_eq!(
            HermiteParams::search(16, 2, 6, 9, Limits::new(8, 0, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "y_degree",
                required: 1,
                limit: 0,
            })
        );
        assert_eq!(
            HermiteParams::search(16, 2, 6, 9, Limits::new(2, 16, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: 3,
                limit: 2,
            })
        );
        assert_eq!(
            HermiteParams::search(
                16,
                2,
                6,
                9,
                Limits::new(usize::MAX, 2, usize::MAX, 0, 0, 0, 0)
            ),
            Err(Error::ResourceLimit {
                resource: "y_degree",
                required: 3,
                limit: 2,
            })
        );
        let max_limits = Limits::new(
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
        );
        assert!(matches!(
            HermiteParams::search(usize::MAX, 2, 2, 0, max_limits),
            Err(Error::GeometryOverflow { .. })
        ));
    }
}
