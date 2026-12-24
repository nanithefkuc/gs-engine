//! Resource ceilings and field-independent Guruswami–Sudan parameter selection.

use crate::error::Error;
use crate::geometry::{checked_mul, checked_triangular};
use crate::params::bounds::{InterpolationBounds, monomials_u128};
use crate::params::resources::Resources;

/// Resource limits gating allocation and search in interpolation and list decoding.
#[allow(clippy::struct_field_names)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    max_multiplicity: usize,
    max_y_degree: usize,
    max_constraints: usize,
    max_coefficient_bytes: usize,
    max_scratch_bytes: usize,
    max_root_work_items: usize,
    max_output_roots: usize,
}

impl Limits {
    /// Construct resource ceilings for GS/KV parameter selection, workspace allocation, and root finding.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn new(
        max_multiplicity: usize,
        max_y_degree: usize,
        max_constraints: usize,
        max_coefficient_bytes: usize,
        max_scratch_bytes: usize,
        max_root_work_items: usize,
        max_output_roots: usize,
    ) -> Self {
        Self {
            max_multiplicity,
            max_y_degree,
            max_constraints,
            max_coefficient_bytes,
            max_scratch_bytes,
            max_root_work_items,
            max_output_roots,
        }
    }

    /// Maximum allowed multiplicity `s` (or KV column maximum).
    #[must_use]
    pub const fn max_multiplicity(&self) -> usize {
        self.max_multiplicity
    }

    /// Maximum allowed bivariate `Y`-degree `l`.
    #[must_use]
    pub const fn max_y_degree(&self) -> usize {
        self.max_y_degree
    }

    /// Maximum allowed linear Hasse constraint count `C`.
    #[must_use]
    pub const fn max_constraints(&self) -> usize {
        self.max_constraints
    }

    /// Maximum byte budget for bivariate coefficient buffers.
    #[must_use]
    pub const fn max_coefficient_bytes(&self) -> usize {
        self.max_coefficient_bytes
    }

    /// Maximum byte budget for decoder/root-extraction scratch storage.
    #[must_use]
    pub const fn max_scratch_bytes(&self) -> usize {
        self.max_scratch_bytes
    }

    /// Maximum iterative prefix work items in Roth–Ruckenstein root extraction.
    #[must_use]
    pub const fn max_root_work_items(&self) -> usize {
        self.max_root_work_items
    }

    /// Maximum distinct verified univariate polynomial roots emitted per call.
    #[must_use]
    pub const fn max_output_roots(&self) -> usize {
        self.max_output_roots
    }
}

/// Validated Guruswami–Sudan parameter tuple `(n, k, radius, s, l, D)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GsParams {
    code_length: usize,
    dimension: usize,
    radius: usize,
    multiplicity: usize,
    y_degree: usize,
    weighted_degree: usize,
}

impl GsParams {
    /// Validate an explicit parameter tuple against geometry, space, agreement, and `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`],
    /// [`Error::InsufficientInterpolationSpace`], or [`Error::InsufficientAgreement`].
    ///
    /// # Panics
    ///
    /// Panics if `n == 0`, `k == 0`, or `k > n`.
    #[track_caller]
    pub fn new(
        n: usize,
        k: usize,
        radius: usize,
        multiplicity: usize,
        y_degree: usize,
        weighted_degree: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        assert!(n > 0, "GsParams::new: code length n must be nonzero");
        assert!(
            k > 0 && k <= n,
            "GsParams::new: dimension k={k} must be in 1..={n}"
        );

        if multiplicity > limits.max_multiplicity() {
            return Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: multiplicity,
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

        let s_tri = checked_triangular(multiplicity, "gs constraints")?;
        let constraints = checked_mul(n, s_tri, "gs constraints")?;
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
        let score = checked_mul(multiplicity, agree, "gs agreement score")?;
        if weighted_degree >= score {
            return Err(Error::InsufficientAgreement {
                weighted_degree,
                agreement_score: score,
            });
        }

        Ok(Self {
            code_length: n,
            dimension: k,
            radius,
            multiplicity,
            y_degree,
            weighted_degree,
        })
    }

    /// Search for feasible GS parameters achieving at least `radius` within `limits`.
    ///
    /// Selection depends strictly on `(n, k, radius, limits)` and never reads SIMD widths.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoFeasibleParameters`], [`Error::ResourceLimit`], or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `n == 0`, `k == 0`, or `k > n`.
    #[track_caller]
    pub fn search(n: usize, k: usize, radius: usize, limits: Limits) -> Result<Self, Error> {
        assert!(n > 0, "GsParams::search: code length n must be nonzero");
        assert!(
            k > 0 && k <= n,
            "GsParams::search: dimension k={k} must be in 1..={n}"
        );

        let Some(agree) = n.checked_sub(radius).filter(|&count| count > 0) else {
            return Err(Error::NoFeasibleParameters {
                active: n,
                dimension: k,
                radius,
            });
        };

        let y_weight = k - 1;
        if y_weight > 0 && (agree as u128) * (agree as u128) <= (n as u128) * (y_weight as u128) {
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

        search_feasible_tuple(n, k, radius, agree, y_weight, limits)
    }

    /// Evaluation domain length `n`.
    #[must_use]
    pub const fn code_length(&self) -> usize {
        self.code_length
    }

    /// Reed–Solomon message dimension `k`.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Target Hamming decoding radius `tau`.
    #[must_use]
    pub const fn radius(&self) -> usize {
        self.radius
    }

    /// Uniform interpolation multiplicity `s`.
    #[must_use]
    pub const fn multiplicity(&self) -> usize {
        self.multiplicity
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

    /// Largest decoding radius guaranteed by `(multiplicity, weighted_degree, code_length)`.
    #[must_use]
    pub const fn guaranteed_radius(&self) -> usize {
        if let Some(quotient) = self.weighted_degree.checked_div(self.multiplicity) {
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

fn search_feasible_tuple(
    code_length: usize,
    dimension: usize,
    radius: usize,
    agree: usize,
    y_weight: usize,
    limits: Limits,
) -> Result<GsParams, Error> {
    let mut best: Option<(GsParams, [u128; 5])> = None;
    let mut first_limit: Option<(&'static str, usize, usize)> = None;
    let y_cap_bound = (limits.max_y_degree() as u128)
        .checked_add(1)
        .and_then(|lp1| lp1.checked_mul(agree as u128))
        .and_then(|prod| prod.checked_mul(2));

    for mult in 1..=limits.max_multiplicity() {
        let Ok(tri) = checked_triangular(mult, "gs constraints") else {
            return finish_search_overflow(best, first_limit, "gs constraints");
        };
        let Ok(constraints) = checked_mul(code_length, tri, "gs constraints") else {
            return finish_search_overflow(best, first_limit, "gs constraints");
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

        let Ok(agree_score) = checked_mul(mult, agree, "gs agreement score") else {
            return finish_search_overflow(best, first_limit, "gs agreement score");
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
            let key = search_candidate_key(constraints, mult, y_deg, weighted_degree);
            let params = GsParams {
                code_length,
                dimension,
                radius,
                multiplicity: mult,
                y_degree: y_deg,
                weighted_degree,
            };
            if best.is_none_or(|(_, current)| key < current) {
                best = Some((params, key));
            }
        }

        // Since A(d_max, max_y_degree) <= (max_y_degree + 1) * mult * agree, once
        // 2 * (max_y_degree + 1) * agree <= code_length * (mult + 1), no larger mult fits.
        if let Some(lhs) = y_cap_bound
            && lhs <= (code_length as u128) * ((mult as u128) + 1)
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

pub(crate) const fn search_candidate_key(
    constraints: usize,
    mult: usize,
    y_deg: usize,
    weighted_degree: usize,
) -> [u128; 5] {
    let l1 = (y_deg as u128) + 1;
    [
        (constraints as u128) * l1,
        l1 * l1,
        mult as u128,
        y_deg as u128,
        weighted_degree as u128,
    ]
}

pub(crate) fn finish_search_result<T>(
    best: Option<(T, [u128; 5])>,
    first_limit: Option<(&'static str, usize, usize)>,
    max_multiplicity: usize,
) -> Result<T, Error> {
    if let Some((params, _)) = best {
        return Ok(params);
    }
    if let Some((resource, required, limit)) = first_limit {
        return Err(Error::ResourceLimit {
            resource,
            required,
            limit,
        });
    }
    let Some(required) = max_multiplicity.checked_add(1) else {
        return Err(Error::GeometryOverflow {
            resource: "multiplicity",
        });
    };
    Err(Error::ResourceLimit {
        resource: "multiplicity",
        required,
        limit: max_multiplicity,
    })
}

pub(crate) fn finish_search_overflow<T>(
    best: Option<(T, [u128; 5])>,
    first_limit: Option<(&'static str, usize, usize)>,
    resource: &'static str,
) -> Result<T, Error> {
    if let Some((params, _)) = best {
        return Ok(params);
    }
    if let Some((limit_res, required, limit)) = first_limit {
        return Err(Error::ResourceLimit {
            resource: limit_res,
            required,
            limit,
        });
    }
    Err(Error::GeometryOverflow { resource })
}

pub(crate) fn search_weight_zero(
    constraints: usize,
    d_max: usize,
    max_y_degree: usize,
    first_limit: &mut Option<(&'static str, usize, usize)>,
) -> Result<Option<(usize, usize)>, &'static str> {
    let denom = (d_max as u128) + 1;
    let min_l_u128 = ((constraints as u128) / denom).max(1);
    let Ok(min_l) = usize::try_from(min_l_u128) else {
        return Err("y_degree");
    };
    if min_l > max_y_degree {
        first_limit.get_or_insert(("y_degree", min_l, max_y_degree));
        return Ok(None);
    }
    let weighted_degree = constraints / (min_l + 1);
    Ok(Some((min_l, weighted_degree)))
}

pub(crate) fn search_positive_weight(
    y_weight: usize,
    constraints: usize,
    d_max: usize,
    max_y_degree: usize,
    first_limit: &mut Option<(&'static str, usize, usize)>,
) -> Option<(usize, usize)> {
    let max_h = (d_max / y_weight).max(1);
    let max_monomials = monomials_u128(y_weight, max_h, d_max);
    if max_monomials.is_some_and(|count| count <= constraints as u128) {
        return None;
    }

    let mut l_lo = 1usize;
    let mut l_hi = max_h;
    while l_lo < l_hi {
        let mid = l_lo + (l_hi - l_lo) / 2;
        if monomials_u128(y_weight, mid, d_max).is_none_or(|count| count > constraints as u128) {
            l_hi = mid;
        } else {
            l_lo = mid + 1;
        }
    }
    let y_deg = l_lo;
    if y_deg > max_y_degree {
        first_limit.get_or_insert(("y_degree", y_deg, max_y_degree));
        return None;
    }

    let mut d_lo = 0usize;
    let mut d_hi = d_max;
    while d_lo < d_hi {
        let mid = d_lo + (d_hi - d_lo) / 2;
        if monomials_u128(y_weight, y_deg, mid).is_none_or(|count| count > constraints as u128) {
            d_hi = mid;
        } else {
            d_lo = mid + 1;
        }
    }
    Some((y_deg, d_lo))
}

#[allow(dead_code)]
pub(crate) fn validate_limits_and_resources(
    max_mult: usize,
    bounds: InterpolationBounds,
    constraints: usize,
    element_bytes: usize,
    code_length: usize,
    limits: Limits,
) -> Result<Resources, Error> {
    if max_mult > limits.max_multiplicity() {
        return Err(Error::ResourceLimit {
            resource: "multiplicity",
            required: max_mult,
            limit: limits.max_multiplicity(),
        });
    }
    if bounds.y_degree() > limits.max_y_degree() {
        return Err(Error::ResourceLimit {
            resource: "y_degree",
            required: bounds.y_degree(),
            limit: limits.max_y_degree(),
        });
    }
    if constraints > limits.max_constraints() {
        return Err(Error::ResourceLimit {
            resource: "constraints",
            required: constraints,
            limit: limits.max_constraints(),
        });
    }
    let resources = Resources::compute(constraints, bounds, element_bytes, code_length)?;
    if resources.coefficient_bytes() > limits.max_coefficient_bytes() {
        return Err(Error::ResourceLimit {
            resource: "coefficient_bytes",
            required: resources.coefficient_bytes(),
            limit: limits.max_coefficient_bytes(),
        });
    }
    if resources.scratch_bytes() > limits.max_scratch_bytes() {
        return Err(Error::ResourceLimit {
            resource: "scratch_bytes",
            required: resources.scratch_bytes(),
            limit: limits.max_scratch_bytes(),
        });
    }
    Ok(resources)
}

#[cfg(test)]
mod tests {
    use super::{GsParams, Limits, validate_limits_and_resources};
    use crate::error::Error;
    use crate::params::bounds::InterpolationBounds;

    const GENEROUS: Limits = Limits::new(64, 64, 1_000_000, usize::MAX, usize::MAX, 10_000, 256);

    #[test]
    fn limits_getters_round_trip() {
        let limits = Limits::new(3, 7, 100, 1_000, 2_000, 50, 12);
        assert_eq!(limits.max_multiplicity(), 3);
        assert_eq!(limits.max_y_degree(), 7);
        assert_eq!(limits.max_constraints(), 100);
        assert_eq!(limits.max_coefficient_bytes(), 1_000);
        assert_eq!(limits.max_scratch_bytes(), 2_000);
        assert_eq!(limits.max_root_work_items(), 50);
        assert_eq!(limits.max_output_roots(), 12);
    }

    #[test]
    fn explicit_new_validates_and_checks_all_error_arms() {
        let ok = GsParams::new(15, 5, 6, 2, 3, 17, GENEROUS).unwrap();
        assert_eq!(ok.code_length(), 15);
        assert_eq!(ok.dimension(), 5);
        assert_eq!(ok.radius(), 6);
        assert_eq!(ok.multiplicity(), 2);
        assert_eq!(ok.y_degree(), 3);
        assert_eq!(ok.weighted_degree(), 17);
        assert_eq!(ok.guaranteed_radius(), 6);
        assert_eq!(ok.bounds(), InterpolationBounds::new(4, 3, 17));

        // Exact interpolation space boundary A(17, 2, 4) = 42 <= 45 fails.
        assert_eq!(
            GsParams::new(15, 5, 6, 2, 2, 17, GENEROUS),
            Err(Error::InsufficientInterpolationSpace {
                monomials: 42,
                constraints: 45,
            })
        );

        // Exact agreement boundary D = 2 * (15 - 6) = 18 fails.
        assert_eq!(
            GsParams::new(15, 5, 6, 2, 3, 18, GENEROUS),
            Err(Error::InsufficientAgreement {
                weighted_degree: 18,
                agreement_score: 18,
            })
        );

        // Zero multiplicity and radius >= n fail agreement.
        assert_eq!(
            GsParams::new(15, 5, 6, 0, 1, 0, GENEROUS),
            Err(Error::InsufficientAgreement {
                weighted_degree: 0,
                agreement_score: 0,
            })
        );
        assert_eq!(
            GsParams::new(15, 5, 15, 1, 2, 10, GENEROUS),
            Err(Error::InsufficientAgreement {
                weighted_degree: 10,
                agreement_score: 0,
            })
        );

        // ResourceLimit checks.
        assert_eq!(
            GsParams::new(15, 5, 6, 2, 3, 17, Limits::new(1, 3, 45, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: 2,
                limit: 1,
            })
        );
        assert_eq!(
            GsParams::new(15, 5, 6, 2, 3, 17, Limits::new(2, 2, 45, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "y_degree",
                required: 3,
                limit: 2,
            })
        );
        assert_eq!(
            GsParams::new(15, 5, 6, 2, 3, 17, Limits::new(2, 3, 44, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "constraints",
                required: 45,
                limit: 44,
            })
        );

        // GeometryOverflow checks.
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
            GsParams::new(15, 5, 0, usize::MAX, 1, 0, max_limits),
            Err(Error::GeometryOverflow { .. })
        ));
    }

    #[test]
    #[should_panic(expected = "code length n must be nonzero")]
    fn new_panics_on_zero_code_length() {
        let _ = GsParams::new(0, 1, 0, 1, 1, 0, GENEROUS);
    }

    #[test]
    #[should_panic(expected = "dimension k=0")]
    fn new_panics_on_zero_dimension() {
        let _ = GsParams::new(4, 0, 0, 1, 1, 0, GENEROUS);
    }

    #[test]
    #[should_panic(expected = "dimension k=5")]
    fn new_panics_on_dimension_exceeding_n() {
        let _ = GsParams::new(4, 5, 0, 1, 1, 0, GENEROUS);
    }

    #[test]
    fn search_finds_optimal_tuples_including_k1_and_full_rate() {
        let p = GsParams::search(15, 5, 6, GENEROUS).unwrap();
        assert_eq!(p.multiplicity(), 2);
        assert_eq!(p.y_degree(), 3);
        assert_eq!(p.weighted_degree(), 17);
        assert!(p.guaranteed_radius() >= 6);
        assert!(p.bounds().monomials() > 15 * 3);

        // High-multiplicity point just inside Johnson bound: (15, 5, 7) -> agree=8, 64 > 60.
        // s=7 gives A=420 <= 420, while s=8 achieves A(63, 15, 4) = 544 > 540.
        let p7 = GsParams::search(15, 5, 7, GENEROUS).unwrap();
        assert_eq!(p7.multiplicity(), 8);
        assert_eq!(p7.y_degree(), 15);
        assert_eq!(p7.weighted_degree(), 63);
        assert!(p7.guaranteed_radius() >= 7);

        // k = 1 endpoints.
        let k1 = GsParams::search(15, 1, 7, GENEROUS).unwrap();
        assert_eq!(k1.multiplicity(), 1);
        assert_eq!(k1.y_degree(), 1);
        assert_eq!(k1.weighted_degree(), 7);
        assert!(k1.guaranteed_radius() >= 7);

        let k1_extreme = GsParams::search(15, 1, 14, GENEROUS).unwrap();
        assert_eq!(k1_extreme.multiplicity(), 1);
        assert_eq!(k1_extreme.y_degree(), 15);
        assert_eq!(k1_extreme.weighted_degree(), 0);
        assert!(k1_extreme.guaranteed_radius() >= 14);

        // Full-rate k == n, radius == 0.
        let full = GsParams::search(15, 15, 0, GENEROUS).unwrap();
        assert_eq!(full.multiplicity(), 1);
        assert_eq!(full.y_degree(), 1);
        assert_eq!(full.weighted_degree(), 14);
        assert_eq!(full.guaranteed_radius(), 0);
    }

    #[test]
    fn search_rejects_johnson_infeasible_and_reports_limits() {
        assert_eq!(
            GsParams::search(15, 5, 8, GENEROUS),
            Err(Error::NoFeasibleParameters {
                active: 15,
                dimension: 5,
                radius: 8,
            })
        );
        assert_eq!(
            GsParams::search(15, 1, 15, GENEROUS),
            Err(Error::NoFeasibleParameters {
                active: 15,
                dimension: 1,
                radius: 15,
            })
        );

        assert_eq!(
            GsParams::search(15, 5, 6, Limits::new(0, 10, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: 1,
                limit: 0,
            })
        );
        assert_eq!(
            GsParams::search(15, 5, 6, Limits::new(10, 0, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "y_degree",
                required: 1,
                limit: 0,
            })
        );
        assert_eq!(
            GsParams::search(15, 5, 6, Limits::new(1, 16, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: 2,
                limit: 1,
            })
        );
        assert_eq!(
            GsParams::search(15, 5, 6, Limits::new(usize::MAX, 2, usize::MAX, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "y_degree",
                required: 3,
                limit: 2,
            })
        );
        assert_eq!(
            GsParams::search(15, 5, 6, Limits::new(10, 10, 44, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "constraints",
                required: 45,
                limit: 44,
            })
        );

        // Large max_multiplicity with tight max_y_degree terminates cleanly without stalling.
        assert_eq!(
            GsParams::search(15, 5, 7, Limits::new(usize::MAX, 2, usize::MAX, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "y_degree",
                required: 3,
                limit: 2,
            })
        );

        // Unbounded limits on huge code length triggers GeometryOverflow cleanly.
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
            GsParams::search(usize::MAX, 2, 0, max_limits),
            Err(Error::GeometryOverflow { .. })
        ));
    }

    #[test]
    #[should_panic(expected = "code length n must be nonzero")]
    fn search_panics_on_zero_code_length() {
        let _ = GsParams::search(0, 1, 0, GENEROUS);
    }

    #[test]
    #[should_panic(expected = "dimension k=0")]
    fn search_panics_on_zero_dimension() {
        let _ = GsParams::search(4, 0, 0, GENEROUS);
    }

    #[test]
    #[should_panic(expected = "dimension k=5")]
    fn search_panics_on_dimension_exceeding_n() {
        let _ = GsParams::search(4, 5, 0, GENEROUS);
    }

    #[test]
    fn search_matches_exhaustive_oracle_across_code_grid() {
        use crate::params::bounds::compute_monomials;

        let grid_limits = Limits::new(8, 12, 50_000, usize::MAX, usize::MAX, 1_000, 128);
        for n in 1usize..=16 {
            for k in 1..=n {
                let w = k - 1;
                for radius in 0..=n {
                    let mut best_oracle: Option<(GsParams, [u128; 5])> = None;
                    for s in 1..=8 {
                        let c = n * s * (s + 1) / 2;
                        if c > grid_limits.max_constraints() {
                            break;
                        }
                        let agree_score = s * n.saturating_sub(radius);
                        for l in 1..=12 {
                            for d in 0..agree_score {
                                let m = compute_monomials(w, l, d).unwrap();
                                if m > c {
                                    let l1 = (l as u128) + 1;
                                    let key = [
                                        (c as u128) * l1,
                                        l1 * l1,
                                        s as u128,
                                        l as u128,
                                        d as u128,
                                    ];
                                    let candidate =
                                        GsParams::new(n, k, radius, s, l, d, grid_limits).unwrap();
                                    if best_oracle.is_none_or(|(_, cur)| key < cur) {
                                        best_oracle = Some((candidate, key));
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    let actual = GsParams::search(n, k, radius, grid_limits);
                    if let Some((expected, _)) = best_oracle {
                        assert_eq!(actual, Ok(expected), "n={n}, k={k}, radius={radius}");
                    } else {
                        assert!(actual.is_err(), "n={n}, k={k}, radius={radius}");
                    }
                }
            }
        }
    }

    #[test]
    fn validate_limits_and_resources_checks_every_ceiling() {
        let bounds = InterpolationBounds::new(4, 3, 17);
        let exact = validate_limits_and_resources(2, bounds, 45, 2, 15, GENEROUS).unwrap();
        assert_eq!(exact.coefficient_bytes(), 96);
        assert_eq!(exact.scratch_bytes(), 414);

        let tight_ok = Limits::new(2, 3, 45, 96, 414, 0, 0);
        assert_eq!(
            validate_limits_and_resources(2, bounds, 45, 2, 15, tight_ok),
            Ok(exact)
        );

        assert_eq!(
            validate_limits_and_resources(
                2,
                bounds,
                45,
                2,
                15,
                Limits::new(2, 3, 45, 95, 414, 0, 0)
            ),
            Err(Error::ResourceLimit {
                resource: "coefficient_bytes",
                required: 96,
                limit: 95,
            })
        );
        assert_eq!(
            validate_limits_and_resources(
                2,
                bounds,
                45,
                2,
                15,
                Limits::new(2, 3, 45, 96, 413, 0, 0)
            ),
            Err(Error::ResourceLimit {
                resource: "scratch_bytes",
                required: 414,
                limit: 413,
            })
        );
    }
}
